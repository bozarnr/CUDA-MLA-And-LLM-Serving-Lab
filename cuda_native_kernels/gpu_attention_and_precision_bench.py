"""
CUDA Native Kernels — GPU Module:
Real RTX 5070 Ti CUDA Hardware Benchmarks:
  - Experiment A: Hardware-Affinity Attention Architecture Benchmark
    (MHA vs GQA-4 vs GQA-8 vs DeepSeek-Style MLA Low-Rank KV Compression + Weight Absorption)
    measured with Interleaved CUDA Events (20 warmups + 5 randomized blocks x 30 reps)
    across T = 1024, 2048, 4096, 8192 for Prefill and Incremental Decode.
  - Experiment B: Multi-Shape Precision & Ozaki bf16x3 vs IEEE FP32 / BF16 / INT8 Symmetric
    Weight-Quantized Matmul + Shape-Specialized Kernel Dispatch across 8 representative LLM/MoE shapes.
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# Rotary Position Embedding (Decoupled & Standard)
# ============================================================================

class RotaryEmbeddingCUDA(nn.Module):
    """Precomputed Rotary Position Embedding supporting arbitrary start_pos offsets."""

    def __init__(
        self,
        dim: int,
        max_seq_len: int = 16384,
        base: float = 10000.0,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"RoPE dimension must be even, got {dim}")
        self.dim = dim
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim)
        )
        positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)  # [max_seq_len, dim // 2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [max_seq_len, dim]
        self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """
        Apply RoPE to x of shape [B, H, S, D].
        """
        seq_len = x.shape[2]
        cos = self.cos_cached[start_pos : start_pos + seq_len].unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[start_pos : start_pos + seq_len].unsqueeze(0).unsqueeze(0)
        return (x * cos) + (self._rotate_half(x) * sin)


# ============================================================================
# Pre-Allocated KV Caches
# ============================================================================

class StandardKVCache:
    """Pre-allocated contiguous KV Cache for MHA and GQA."""

    def __init__(
        self,
        batch_size: int,
        n_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.batch_size = batch_size
        self.n_kv_heads = n_kv_heads
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        self.dtype = dtype
        self.elem_size = torch.tensor([], dtype=dtype).element_size()
        self.k_cache = torch.zeros(
            (batch_size, n_kv_heads, max_seq_len, head_dim),
            device=device,
            dtype=dtype,
        )
        self.v_cache = torch.zeros(
            (batch_size, n_kv_heads, max_seq_len, head_dim),
            device=device,
            dtype=dtype,
        )

    def update(
        self, k_new: torch.Tensor, v_new: torch.Tensor, start_pos: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_len = k_new.shape[2]
        end_pos = start_pos + seq_len
        self.k_cache[:, :, start_pos:end_pos, :].copy_(k_new)
        self.v_cache[:, :, start_pos:end_pos, :].copy_(v_new)
        return self.k_cache[:, :, :end_pos, :], self.v_cache[:, :, :end_pos, :]

    def kv_bytes_for_seq_len(self, seq_len: int) -> int:
        return 2 * self.batch_size * self.n_kv_heads * seq_len * self.head_dim * self.elem_size


class MLAKVCache:
    """
    Pre-allocated compressed latent KV Cache for DeepSeek-style MLA.
    Stores ONLY [c_KV (d_kv_lora), k_pe (d_rope)] per token in a single coalesced tensor.
    """

    def __init__(
        self,
        batch_size: int,
        max_seq_len: int,
        d_kv_lora: int,
        d_rope: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.d_kv_lora = d_kv_lora
        self.d_rope = d_rope
        self.total_latent_dim = d_kv_lora + d_rope
        self.dtype = dtype
        self.elem_size = torch.tensor([], dtype=dtype).element_size()
        self.latent_rope_cache = torch.zeros(
            (batch_size, max_seq_len, self.total_latent_dim),
            device=device,
            dtype=dtype,
        )

    def update(
        self, c_kv_new: torch.Tensor, k_pe_new: torch.Tensor, start_pos: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        c_kv_new: [B, S, d_kv_lora]
        k_pe_new: [B, 1, S, d_rope]
        """
        seq_len = c_kv_new.shape[1]
        end_pos = start_pos + seq_len
        self.latent_rope_cache[:, start_pos:end_pos, : self.d_kv_lora].copy_(c_kv_new)
        self.latent_rope_cache[:, start_pos:end_pos, self.d_kv_lora :].copy_(
            k_pe_new.squeeze(1)
        )
        full_slice = self.latent_rope_cache[:, :end_pos, :]
        c_kv_all = full_slice[:, :, : self.d_kv_lora]
        k_pe_all = full_slice[:, :, self.d_kv_lora :]
        return full_slice, c_kv_all, k_pe_all

    def kv_bytes_for_seq_len(self, seq_len: int) -> int:
        return self.batch_size * seq_len * self.total_latent_dim * self.elem_size

    def latent_only_bytes_for_seq_len(self, seq_len: int) -> int:
        return self.batch_size * seq_len * self.d_kv_lora * self.elem_size


# ============================================================================
# Attention Architectures: MHA, GQA-4, GQA-8, DeepSeek-Style MLA
# ============================================================================

class GroupedQueryAttentionCUDA(nn.Module):
    """
    Exact CUDA module supporting MHA (n_kv_heads == n_q_heads) and GQA (n_kv_heads < n_q_heads).
    Uses hardware-accelerated SDPA with native GQA dispatch (enable_gqa=True).
    """

    def __init__(
        self,
        d_model: int = 4096,
        n_q_heads: int = 32,
        n_kv_heads: int = 8,
        max_seq_len: int = 16384,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if d_model % n_q_heads != 0:
            raise ValueError("d_model must be divisible by n_q_heads")
        if n_q_heads % n_kv_heads != 0:
            raise ValueError("n_q_heads must be divisible by n_kv_heads")
        self.d_model = d_model
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_q_heads // n_kv_heads
        self.head_dim = d_model // n_q_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.use_gqa = n_kv_heads < n_q_heads
        self.dtype = dtype

        self.w_q = nn.Linear(d_model, n_q_heads * self.head_dim, bias=False, device=device, dtype=dtype)
        self.w_k = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False, device=device, dtype=dtype)
        self.w_v = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False, device=device, dtype=dtype)
        self.w_o = nn.Linear(n_q_heads * self.head_dim, d_model, bias=False, device=device, dtype=dtype)
        self.rope = RotaryEmbeddingCUDA(self.head_dim, max_seq_len=max_seq_len, device=device, dtype=dtype)

    def parameter_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())

    def allocate_cache(self, batch_size: int, max_seq_len: int, device: torch.device) -> StandardKVCache:
        return StandardKVCache(
            batch_size=batch_size,
            n_kv_heads=self.n_kv_heads,
            max_seq_len=max_seq_len,
            head_dim=self.head_dim,
            device=device,
            dtype=self.dtype,
        )

    def forward_prefill(self, x: torch.Tensor, cache: StandardKVCache) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.w_q(x).view(bsz, seq_len, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = self.rope(q, start_pos=0)
        k = self.rope(k, start_pos=0)
        k_all, v_all = cache.update(k, v, start_pos=0)

        # On Windows cu128 (without Linux flash-attn), enable_gqa=True falls back to O(T^2) math SDPA
        # (21.2 GB at T=8192 -> WDDM PCIe paging). Expanding head groups dispatches O(T) CUTLASS FMHA.
        if self.use_gqa:
            k_sdp = k_all.repeat_interleave(self.n_rep, dim=1)
            v_sdp = v_all.repeat_interleave(self.n_rep, dim=1)
        else:
            k_sdp, v_sdp = k_all, v_all

        attn_out = F.scaled_dot_product_attention(
            q, k_sdp, v_sdp, is_causal=True, enable_gqa=False
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.w_o(attn_out)

    def forward_decode(
        self, x_step: torch.Tensor, cache: StandardKVCache, cur_pos: int
    ) -> torch.Tensor:
        """
        Incremental single-token decode at position cur_pos - 1 (total context length = cur_pos).
        Executes grouped batched GEMM directly over compressed [B, n_kv_heads, T, head_dim]
        so HBM reads strictly 1/n_rep KV cache bytes with zero KV duplication.
        """
        bsz = x_step.shape[0]
        write_pos = cur_pos - 1
        q = self.w_q(x_step).view(bsz, 1, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x_step).view(bsz, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x_step).view(bsz, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = self.rope(q, start_pos=write_pos)
        k = self.rope(k, start_pos=write_pos)
        k_all, v_all = cache.update(k, v, start_pos=write_pos)

        q_grouped = q.squeeze(2).view(bsz, self.n_kv_heads, self.n_rep, self.head_dim)
        scores = torch.matmul(q_grouped, k_all.transpose(-2, -1)) * self.scale
        probs = torch.softmax(scores.float(), dim=-1).to(self.dtype)
        ctx_grouped = torch.matmul(probs, v_all)  # [B, n_kv_heads, n_rep, head_dim]
        attn_out = ctx_grouped.reshape(bsz, 1, self.d_model)
        return self.w_o(attn_out)


class MultiHeadAttentionCUDA(GroupedQueryAttentionCUDA):
    """Standard Multi-Head Attention (32 Q, 32 KV heads)."""

    def __init__(
        self,
        d_model: int = 4096,
        n_heads: int = 32,
        max_seq_len: int = 16384,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__(
            d_model=d_model,
            n_q_heads=n_heads,
            n_kv_heads=n_heads,
            max_seq_len=max_seq_len,
            device=device,
            dtype=dtype,
        )


class DeepSeekMLACUDA(nn.Module):
    """
    DeepSeek-V2/V3 Style Multi-Head Latent Attention (MLA):
      - Low-rank joint KV compression: c_KV dim = d_model // 8 (512 for d_model=4096)
      - Decoupled shared Rotary Position Embedding: k_pe dim = d_rope (64)
      - Prefill: Up-projects c_KV -> (k_nope, v) and dispatches Flash/MemEff causal SDPA
      - Incremental Decode: Matrix Weight Absorption (absorbs W_uk into q_nope and W_uv
        into attention output) so full K/V tensors are NEVER materialized from HBM!
    """

    def __init__(
        self,
        d_model: int = 4096,
        n_heads: int = 32,
        d_kv_lora: Optional[int] = None,
        d_nope: int = 128,
        d_rope: int = 64,
        d_v: int = 128,
        max_seq_len: int = 16384,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_kv_lora = d_kv_lora if d_kv_lora is not None else (d_model // 8)
        self.d_nope = d_nope
        self.d_rope = d_rope
        self.d_v = d_v
        self.scale = 1.0 / math.sqrt(d_nope + d_rope)
        self.dtype = dtype

        # Query projections (content + decoupled RoPE)
        self.w_q_nope = nn.Linear(d_model, n_heads * d_nope, bias=False, device=device, dtype=dtype)
        self.w_q_pe = nn.Linear(d_model, n_heads * d_rope, bias=False, device=device, dtype=dtype)

        # Joint KV low-rank down-projection + decoupled shared RoPE key projection
        self.w_dkv = nn.Linear(d_model, self.d_kv_lora, bias=False, device=device, dtype=dtype)
        self.kv_norm = nn.RMSNorm(self.d_kv_lora, eps=1e-6, device=device, dtype=dtype)
        self.w_k_pe = nn.Linear(d_model, d_rope, bias=False, device=device, dtype=dtype)

        # Per-head KV up-projection matrices (structured [H, d_nope, d_kv_lora] & [H, d_v, d_kv_lora]
        # for seamless Weight Absorption during decode and fused GEMM up-projection during prefill)
        self.w_uk = nn.Parameter(
            torch.randn(n_heads, d_nope, self.d_kv_lora, device=device, dtype=dtype)
            * (1.0 / math.sqrt(self.d_kv_lora))
        )
        self.w_uv = nn.Parameter(
            torch.randn(n_heads, d_v, self.d_kv_lora, device=device, dtype=dtype)
            * (1.0 / math.sqrt(self.d_kv_lora))
        )

        self.w_o = nn.Linear(n_heads * d_v, d_model, bias=False, device=device, dtype=dtype)
        self.rope = RotaryEmbeddingCUDA(d_rope, max_seq_len=max_seq_len, device=device, dtype=dtype)

    def parameter_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())

    def allocate_cache(self, batch_size: int, max_seq_len: int, device: torch.device) -> MLAKVCache:
        return MLAKVCache(
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            d_kv_lora=self.d_kv_lora,
            d_rope=self.d_rope,
            device=device,
            dtype=self.dtype,
        )

    def forward_prefill(self, x: torch.Tensor, cache: MLAKVCache) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q_nope = self.w_q_nope(x).view(bsz, seq_len, self.n_heads, self.d_nope).transpose(1, 2)
        q_pe = self.w_q_pe(x).view(bsz, seq_len, self.n_heads, self.d_rope).transpose(1, 2)
        q_pe = self.rope(q_pe, start_pos=0)

        c_kv = self.kv_norm(self.w_dkv(x))  # [B, T, d_kv_lora]
        k_pe = self.w_k_pe(x).view(bsz, seq_len, 1, self.d_rope).transpose(1, 2)
        k_pe = self.rope(k_pe, start_pos=0)

        _, c_kv_all, k_pe_all = cache.update(c_kv, k_pe, start_pos=0)

        # Up-project compressed c_KV into full K_nope and V for compute-bound Prefill FlashAttention
        w_uk_flat = self.w_uk.reshape(self.n_heads * self.d_nope, self.d_kv_lora)
        w_uv_flat = self.w_uv.reshape(self.n_heads * self.d_v, self.d_kv_lora)
        k_nope = F.linear(c_kv_all, w_uk_flat).view(bsz, seq_len, self.n_heads, self.d_nope).transpose(1, 2)
        v = F.linear(c_kv_all, w_uv_flat).view(bsz, seq_len, self.n_heads, self.d_v).transpose(1, 2)

        k_pe_expanded = k_pe_all.unsqueeze(1).expand(bsz, self.n_heads, seq_len, self.d_rope)
        q = torch.cat([q_nope, q_pe], dim=-1)
        k = torch.cat([k_nope, k_pe_expanded], dim=-1)

        attn_out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, scale=self.scale
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.d_v)
        return self.w_o(attn_out)

    def forward_decode(
        self, x_step: torch.Tensor, cache: MLAKVCache, cur_pos: int
    ) -> torch.Tensor:
        """
        Matrix-Absorbed Incremental Decode:
          1. Absorbs W_uk into q_nope: q_absorbed = q_nope @ W_uk  -> [B, H, d_kv_lora]
          2. Attends directly against compressed [c_KV, k_pe] cache of shape [B, T, 576]
          3. Absorbs W_uv into latent context: out_h = latent_ctx @ W_uv^T -> [B, H, d_v]
        """
        bsz = x_step.shape[0]
        write_pos = cur_pos - 1

        q_nope = self.w_q_nope(x_step).view(bsz, 1, self.n_heads, self.d_nope).transpose(1, 2)
        q_pe = self.w_q_pe(x_step).view(bsz, 1, self.n_heads, self.d_rope).transpose(1, 2)
        q_pe = self.rope(q_pe, start_pos=write_pos)

        c_kv_step = self.kv_norm(self.w_dkv(x_step))  # [B, 1, d_kv_lora]
        k_pe_step = self.w_k_pe(x_step).view(bsz, 1, 1, self.d_rope).transpose(1, 2)
        k_pe_step = self.rope(k_pe_step, start_pos=write_pos)

        full_latent_rope, c_kv_all, _ = cache.update(c_kv_step, k_pe_step, start_pos=write_pos)

        # Absorb W_uk: [H, B, d_nope] x [H, d_nope, d_kv_lora] -> [H, B, d_kv_lora] -> [B, H, d_kv_lora]
        q_nope_hb = q_nope.squeeze(2).transpose(0, 1)
        q_absorbed = torch.bmm(q_nope_hb, self.w_uk).transpose(0, 1)  # [B, H, d_kv_lora]
        q_combined = torch.cat([q_absorbed, q_pe.squeeze(2)], dim=-1)  # [B, H, d_kv_lora + d_rope]

        # Score directly against coalesced compressed cache [B, T, d_kv_lora + d_rope]
        scores = torch.bmm(q_combined, full_latent_rope.transpose(1, 2)) * self.scale  # [B, H, T]
        probs = torch.softmax(scores.float(), dim=-1).to(self.dtype)

        # Aggregate compressed latent values [B, H, T] x [B, T, d_kv_lora] -> [B, H, d_kv_lora]
        latent_ctx = torch.bmm(probs, c_kv_all)

        # Absorb W_uv: [H, B, d_kv_lora] x [H, d_kv_lora, d_v] -> [H, B, d_v] -> [B, 1, H * d_v]
        latent_hb = latent_ctx.transpose(0, 1)
        out_heads = torch.bmm(latent_hb, self.w_uv.transpose(1, 2)).transpose(0, 1)
        out_flat = out_heads.contiguous().view(bsz, 1, self.n_heads * self.d_v)
        return self.w_o(out_flat)

    def forward_decode_unabsorbed_reference(
        self, x_step: torch.Tensor, cache: MLAKVCache, cur_pos: int
    ) -> torch.Tensor:
        """
        Reference decode that explicitly up-projects all cached c_KV tokens (for unit-testing
        exact mathematical equivalence with weight-absorbed forward_decode).
        """
        bsz = x_step.shape[0]
        write_pos = cur_pos - 1

        q_nope = self.w_q_nope(x_step).view(bsz, 1, self.n_heads, self.d_nope).transpose(1, 2)
        q_pe = self.w_q_pe(x_step).view(bsz, 1, self.n_heads, self.d_rope).transpose(1, 2)
        q_pe = self.rope(q_pe, start_pos=write_pos)

        c_kv_step = self.kv_norm(self.w_dkv(x_step))
        k_pe_step = self.w_k_pe(x_step).view(bsz, 1, 1, self.d_rope).transpose(1, 2)
        k_pe_step = self.rope(k_pe_step, start_pos=write_pos)

        _, c_kv_all, k_pe_all = cache.update(c_kv_step, k_pe_step, start_pos=write_pos)
        w_uk_flat = self.w_uk.reshape(self.n_heads * self.d_nope, self.d_kv_lora)
        w_uv_flat = self.w_uv.reshape(self.n_heads * self.d_v, self.d_kv_lora)

        k_nope = F.linear(c_kv_all, w_uk_flat).view(bsz, cur_pos, self.n_heads, self.d_nope).transpose(1, 2)
        v = F.linear(c_kv_all, w_uv_flat).view(bsz, cur_pos, self.n_heads, self.d_v).transpose(1, 2)
        k_pe_exp = k_pe_all.unsqueeze(1).expand(bsz, self.n_heads, cur_pos, self.d_rope)

        q = torch.cat([q_nope, q_pe], dim=-1)
        k = torch.cat([k_nope, k_pe_exp], dim=-1)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=self.scale)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, 1, self.n_heads * self.d_v)
        return self.w_o(attn_out)


# ============================================================================
# Interleaved CUDA Event Timing Harness
# ============================================================================

def benchmark_interleaved_cuda(
    runners: Dict[str, Callable[[], torch.Tensor]],
    warmups: int = 20,
    num_blocks: int = 5,
    reps_per_block: int = 30,
    seed: int = 2026,
) -> Dict[str, Dict[str, float]]:
    """
    Executes randomized interleaved block CUDA Event timing to eliminate GPU boost-clock /
    thermal drift bias across competing implementations.
    """
    names = list(runners.keys())
    # Warmup phase
    for _ in range(warmups):
        for name in names:
            _ = runners[name]()
    torch.cuda.synchronize()

    rng = random.Random(seed)
    block_latencies: Dict[str, List[float]] = {name: [] for name in names}

    for _ in range(num_blocks):
        order = list(names)
        rng.shuffle(order)
        for name in order:
            fn = runners[name]
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            for _ in range(reps_per_block):
                _ = fn()
            end_ev.record()
            torch.cuda.synchronize()
            mean_ms_in_block = start_ev.elapsed_time(end_ev) / float(reps_per_block)
            block_latencies[name].append(mean_ms_in_block)

    summary: Dict[str, Dict[str, float]] = {}
    for name, samples in block_latencies.items():
        sorted_s = sorted(samples)
        median_ms = statistics.median(sorted_s)
        mean_ms = statistics.mean(sorted_s)
        std_ms = statistics.stdev(sorted_s) if len(sorted_s) > 1 else 0.0
        min_ms = sorted_s[0]
        max_ms = sorted_s[-1]
        summary[name] = {
            "median_ms": round(median_ms, 5),
            "mean_ms": round(mean_ms, 5),
            "std_ms": round(std_ms, 5),
            "min_ms": round(min_ms, 5),
            "max_ms": round(max_ms, 5),
            "total_timed_reps": num_blocks * reps_per_block,
        }
    return summary


# ============================================================================
# Experiment A Runner: MHA vs GQA-4 vs GQA-8 vs DeepSeek MLA
# ============================================================================

@torch.no_grad()
def run_experiment_a_attention_benchmark(
    context_lengths: Tuple[int, ...] = (1024, 2048, 4096, 8192),
    batch_size: int = 1,
    d_model: int = 4096,
    warmups: int = 20,
    num_blocks: int = 5,
    reps_per_block: int = 30,
) -> Dict[str, Any]:
    device = torch.device("cuda")
    dtype = torch.bfloat16
    max_seq_len = max(context_lengths) + 16
    torch.manual_seed(42)

    models: Dict[str, nn.Module] = {
        "MHA": MultiHeadAttentionCUDA(d_model=d_model, n_heads=32, max_seq_len=max_seq_len, device=device, dtype=dtype).eval(),
        "GQA-4": GroupedQueryAttentionCUDA(d_model=d_model, n_q_heads=32, n_kv_heads=8, max_seq_len=max_seq_len, device=device, dtype=dtype).eval(),
        "GQA-8": GroupedQueryAttentionCUDA(d_model=d_model, n_q_heads=32, n_kv_heads=4, max_seq_len=max_seq_len, device=device, dtype=dtype).eval(),
        "MLA": DeepSeekMLACUDA(
            d_model=d_model,
            n_heads=32,
            d_kv_lora=d_model // 8,
            d_nope=64,
            d_rope=64,
            d_v=128,
            max_seq_len=max_seq_len,
            device=device,
            dtype=dtype,
        ).eval(),
    }

    caches = {
        name: model.allocate_cache(batch_size=batch_size, max_seq_len=max_seq_len, device=device)
        for name, model in models.items()
    }

    results_by_t: List[Dict[str, Any]] = []

    for seq_len in context_lengths:
        print(f"  [Exp A] Benchmarking context length T={seq_len}...", flush=True)
        x_prefill = torch.randn(batch_size, seq_len, d_model, device=device, dtype=dtype) * 0.05
        x_decode = torch.randn(batch_size, 1, d_model, device=device, dtype=dtype) * 0.05

        prefill_runners = {
            name: (lambda m=model, c=caches[name]: m.forward_prefill(x_prefill, c))
            for name, model in models.items()
        }
        prefill_warmups = warmups if seq_len < 4096 else max(6, warmups // 3)
        prefill_reps = reps_per_block if seq_len < 4096 else max(10, reps_per_block // 3)
        prefill_stats = benchmark_interleaved_cuda(
            prefill_runners,
            warmups=prefill_warmups,
            num_blocks=num_blocks,
            reps_per_block=prefill_reps,
            seed=1000 + seq_len,
        )

        # Populate prefill caches once cleanly before benchmarking incremental decode at cur_pos = seq_len
        prefill_sanity: Dict[str, Dict[str, Any]] = {}
        for name, model in models.items():
            out_p = model.forward_prefill(x_prefill, caches[name])
            prefill_sanity[name] = {
                "is_finite": bool(torch.isfinite(out_p).all().item()),
                "l2_norm": round(float(out_p.float().norm().item()), 4),
                "rms": round(float(out_p.float().pow(2).mean().sqrt().item()), 6),
            }

        decode_runners = {
            name: (lambda m=model, c=caches[name], pos=seq_len: m.forward_decode(x_decode, c, pos))
            for name, model in models.items()
        }
        decode_stats = benchmark_interleaved_cuda(
            decode_runners,
            warmups=warmups,
            num_blocks=num_blocks,
            reps_per_block=reps_per_block,
            seed=2000 + seq_len,
        )

        mha_kv_bytes = caches["MHA"].kv_bytes_for_seq_len(seq_len)
        arch_entries: Dict[str, Any] = {}

        for name, model in models.items():
            out_d = model.forward_decode(x_decode, caches[name], seq_len)
            kv_bytes = caches[name].kv_bytes_for_seq_len(seq_len)
            param_bytes = model.parameter_bytes()
            io_bytes = (x_decode.numel() + out_d.numel()) * x_decode.element_size()
            decode_med_s = decode_stats[name]["median_ms"] * 1e-3

            # Effective total HBM traffic (KV cache read + projection weights read + activation IO)
            effective_total_bw_gbps = (kv_bytes + param_bytes + io_bytes) / decode_med_s / 1e9
            kv_stream_bw_gbps = kv_bytes / decode_med_s / 1e9

            entry: Dict[str, Any] = {
                "kv_cache_bytes": kv_bytes,
                "kv_cache_mb": round(kv_bytes / (1024.0 * 1024.0), 4),
                "kv_compression_vs_mha": round(mha_kv_bytes / float(kv_bytes), 4),
                "model_param_mb": round(param_bytes / (1024.0 * 1024.0), 4),
                "prefill_latency_ms": prefill_stats[name]["median_ms"],
                "prefill_mean_ms": prefill_stats[name]["mean_ms"],
                "prefill_std_ms": prefill_stats[name]["std_ms"],
                "decode_latency_ms": decode_stats[name]["median_ms"],
                "decode_mean_ms": decode_stats[name]["mean_ms"],
                "decode_std_ms": decode_stats[name]["std_ms"],
                "effective_hbm_bw_gbps": round(effective_total_bw_gbps, 2),
                "kv_only_stream_gbps": round(kv_stream_bw_gbps, 2),
                "prefill_sanity": prefill_sanity[name],
                "decode_sanity": {
                    "is_finite": bool(torch.isfinite(out_d).all().item()),
                    "l2_norm": round(float(out_d.float().norm().item()), 4),
                    "rms": round(float(out_d.float().pow(2).mean().sqrt().item()), 6),
                },
            }
            if name == "MLA":
                entry["c_kv_latent_only_mb"] = round(
                    caches["MLA"].latent_only_bytes_for_seq_len(seq_len) / (1024.0 * 1024.0), 4
                )
            arch_entries[name] = entry

        mha_dec = arch_entries["MHA"]["decode_latency_ms"]
        for name in arch_entries:
            arch_entries[name]["decode_speedup_vs_mha"] = round(
                mha_dec / arch_entries[name]["decode_latency_ms"], 4
            )

        results_by_t.append(
            {
                "context_length": seq_len,
                "batch_size": batch_size,
                "architectures": arch_entries,
            }
        )

    return {
        "config": {
            "d_model": d_model,
            "batch_size": batch_size,
            "dtype": "bfloat16",
            "context_lengths": list(context_lengths),
            "timing_protocol": {
                "method": "Interleaved torch.cuda.Event(enable_timing=True)",
                "warmups": warmups,
                "randomized_blocks": num_blocks,
                "reps_per_block": reps_per_block,
                "total_timed_reps_per_point": num_blocks * reps_per_block,
            },
            "architecture_specs": {
                "MHA": "32 Q heads, 32 KV heads, head_dim=128",
                "GQA-4": "32 Q heads, 8 KV heads (group=4), head_dim=128",
                "GQA-8": "32 Q heads, 4 KV heads (group=8), head_dim=128",
                "MLA": "32 Q heads, compressed c_KV=512 (d_model/8) + decoupled k_pe=64, Weight-Absorbed Decode",
            },
        },
        "results": results_by_t,
    }


# ============================================================================
# Experiment B Kernels: FP32, BF16, Ozaki bf16x3, INT8 SymWeight & Dispatch
# ============================================================================

def ozaki_bf16_split(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Error-free high/low decomposition of FP32 tensor into two BF16 tensors:
      x_hi = round_to_bf16(x)
      x_lo = round_to_bf16(x - float32(x_hi))
    """
    x_hi = x.to(torch.bfloat16)
    x_lo = (x - x_hi.to(torch.float32)).to(torch.bfloat16)
    return x_hi, x_lo


def ozaki_bf16x3_matmul(
    x_fp32: torch.Tensor,
    w_fp32: torch.Tensor,
    presplit_w: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """
    Ozaki 3-pass bf16x3 high-precision FP32 matmul emulation:
      y = x_fp32 @ w_fp32.T
      acc = (x_hi @ w_hi.T) + (x_hi @ w_lo.T) + (x_lo @ w_hi.T)
    Each pass executes on BF16 Tensor Cores with full FP32 accumulation (out_dtype=torch.float32)
    and fused beta=1.0 accumulation via torch.addmm.
    """
    x_hi, x_lo = ozaki_bf16_split(x_fp32)
    if presplit_w is None:
        w_hi, w_lo = ozaki_bf16_split(w_fp32)
    else:
        w_hi, w_lo = presplit_w

    acc = torch.mm(x_hi, w_hi.T, out_dtype=torch.float32)
    acc = torch.addmm(acc, x_hi, w_lo.T, out_dtype=torch.float32)
    acc = torch.addmm(acc, x_lo, w_hi.T, out_dtype=torch.float32)
    return acc


def quantize_symmetric_int8_per_row(t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric INT8 quantization returning (q_int8, scale_fp32 [rows, 1])."""
    max_abs = t.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    scale = max_abs / 127.0
    q = torch.round(t / scale).clamp(-127.0, 127.0).to(torch.int8)
    return q, scale


def int8_sym_weight_matmul(
    x_fp32: torch.Tensor,
    w_int8_colmajor_t: torch.Tensor,
    scale_w: torch.Tensor,
) -> torch.Tensor:
    """
    Symmetric Weight-Quantized INT8 Tensor Core Matmul using torch._int_mm:
      - Quantizes input activations per-token dynamically
      - Automatically pads M <= 16 up to M=32 to satisfy cuBLASLt Tensor Core M>16 hardware constraint
      - Dequantizes INT32 accumulator to FP32 via outer scale product
    """
    m, k = x_fp32.shape
    x_q, scale_x = quantize_symmetric_int8_per_row(x_fp32)
    if m <= 16:
        pad_rows = 32 - m
        x_q_padded = F.pad(x_q, (0, 0, 0, pad_rows))
        acc_i32 = torch._int_mm(x_q_padded, w_int8_colmajor_t)[:m]
    else:
        acc_i32 = torch._int_mm(x_q, w_int8_colmajor_t)
    return acc_i32.to(torch.float32) * (scale_x * scale_w.T)


# Shape-Specialized BF16 Dispatch Strategies
def matmul_direct_tn(x_bf16: torch.Tensor, w_bf16: torch.Tensor) -> torch.Tensor:
    return torch.mm(x_bf16, w_bf16.T)


def matmul_contig_copy_nn(x_bf16: torch.Tensor, w_bf16: torch.Tensor) -> torch.Tensor:
    w_t_contig = w_bf16.T.contiguous()
    return torch.mm(x_bf16, w_t_contig)


def matmul_splitk4_batched(x_bf16: torch.Tensor, w_bf16: torch.Tensor) -> torch.Tensor:
    m, k = x_bf16.shape
    n = w_bf16.shape[0]
    splits = 4
    k_chunk = k // splits
    x_b = x_bf16.view(m, splits, k_chunk).permute(1, 0, 2).contiguous()  # [4, M, K/4]
    w_b = w_bf16.view(n, splits, k_chunk).permute(1, 2, 0)               # [4, K/4, N]
    partial = torch.bmm(x_b, w_b)                                        # [4, M, N]
    return partial.sum(dim=0)


@dataclass(frozen=True)
class BenchmarkShape:
    name: str
    category: str
    m: int
    n: int
    k: int


REPRESENTATIVE_8_SHAPES: Tuple[BenchmarkShape, ...] = (
    BenchmarkShape("Decode_16_DownProj", "Decode", 16, 4096, 8192),
    BenchmarkShape("Decode_32_GQA_QKV", "Decode", 32, 6144, 4096),
    BenchmarkShape("Decode_64_SwiGLU_GateUp", "Decode", 64, 11008, 4096),
    BenchmarkShape("MoE_Grouped_128_Expert", "MoE_Grouped", 128, 2048, 4096),
    BenchmarkShape("ChunkedPrefill_256_OutProj", "Chunked_Prefill", 256, 4096, 4096),
    BenchmarkShape("Prefill_512_GateUp", "Prefill", 512, 14336, 4096),
    BenchmarkShape("Prefill_1024_QKV", "Prefill", 1024, 6144, 4096),
    BenchmarkShape("Prefill_2048_DownProj", "Prefill", 2048, 4096, 8192),
)


def compute_error_metrics(candidate: torch.Tensor, ref_fp64: torch.Tensor) -> Dict[str, Any]:
    diff = (candidate.to(torch.float64) - ref_fp64).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    rel_l2 = float((diff.norm() / ref_fp64.norm().clamp(min=1e-12)).item())
    return {
        "max_abs_err": max_abs,
        "mean_abs_err": mean_abs,
        "rel_l2_err": rel_l2,
        "satisfies_atol_1e4": bool(max_abs < 1e-4),
    }


@torch.no_grad()
def run_experiment_b_precision_and_dispatch(
    shapes: Tuple[BenchmarkShape, ...] = REPRESENTATIVE_8_SHAPES,
    warmups: int = 15,
    num_blocks: int = 4,
    reps_per_block: int = 25,
) -> Dict[str, Any]:
    device = torch.device("cuda")
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False  # Enforce true IEEE-754 FP32 baseline

    shape_reports: List[Dict[str, Any]] = []
    try:
        for idx, shp in enumerate(shapes):
            torch.manual_seed(100 + idx)
            m, n, k = shp.m, shp.n, shp.k
            flops = 2.0 * float(m) * float(n) * float(k)

            # Standard unit-variance activation & Xavier/He scaled weights (Var(y) ~ O(1))
            x_fp32 = torch.randn(m, k, device=device, dtype=torch.float32)
            w_fp32 = torch.randn(n, k, device=device, dtype=torch.float32) * (1.0 / math.sqrt(k))

            # Ground-truth FP64 reference on GPU
            ref_fp64 = torch.mm(x_fp32.to(torch.float64), w_fp32.to(torch.float64).T)

            # Prepared tensors for precision modes
            x_bf16 = x_fp32.to(torch.bfloat16)
            w_bf16 = w_fp32.to(torch.bfloat16)
            w_hi, w_lo = ozaki_bf16_split(w_fp32)
            w_q_int8, scale_w = quantize_symmetric_int8_per_row(w_fp32)
            w_q_colmajor_t = w_q_int8.contiguous().T  # Column-major view required by torch._int_mm

            precision_runners: Dict[str, Callable[[], torch.Tensor]] = {
                "FP32_IEEE": lambda: torch.mm(x_fp32, w_fp32.T),
                "BF16_TensorCore": lambda: torch.mm(x_bf16, w_bf16.T),
                "Ozaki_bf16x3_Dynamic": lambda: ozaki_bf16x3_matmul(x_fp32, w_fp32, presplit_w=None),
                "Ozaki_bf16x3_PreSplitW": lambda: ozaki_bf16x3_matmul(x_fp32, w_fp32, presplit_w=(w_hi, w_lo)),
                "INT8_SymWeight": lambda: int8_sym_weight_matmul(x_fp32, w_q_colmajor_t, scale_w),
            }

            precision_timing = benchmark_interleaved_cuda(
                precision_runners,
                warmups=warmups,
                num_blocks=num_blocks,
                reps_per_block=reps_per_block,
                seed=5000 + idx,
            )

            precision_metrics: Dict[str, Any] = {}
            for mode_name, fn in precision_runners.items():
                out = fn()
                err = compute_error_metrics(out, ref_fp64)
                med_ms = precision_timing[mode_name]["median_ms"]
                eff_tflops = (flops / (med_ms * 1e-3)) / 1e12
                entry = {
                    "latency_ms": med_ms,
                    "mean_ms": precision_timing[mode_name]["mean_ms"],
                    "std_ms": precision_timing[mode_name]["std_ms"],
                    "effective_tflops": round(eff_tflops, 3),
                    **err,
                }
                if mode_name.startswith("Ozaki_bf16x3"):
                    entry["hardware_bf16_tc_tflops"] = round(eff_tflops * 3.0, 3)
                precision_metrics[mode_name] = entry

            oz_err = precision_metrics["Ozaki_bf16x3_Dynamic"]["max_abs_err"]
            bf_err = precision_metrics["BF16_TensorCore"]["max_abs_err"]
            precision_improvement_factor = bf_err / max(oz_err, 1e-12)

            # Shape-Specialized Dispatch Strategies (BF16 Tensor Core execution paths)
            w_t_prepacked = w_bf16.T.contiguous()
            dispatch_runners: Dict[str, Callable[[], torch.Tensor]] = {
                "Direct_TN": lambda: matmul_direct_tn(x_bf16, w_bf16),
                "ContigCopy_NN": lambda: matmul_contig_copy_nn(x_bf16, w_bf16),
                "SplitK4_Batched": lambda: matmul_splitk4_batched(x_bf16, w_bf16),
                "Prepacked_NN": lambda: torch.mm(x_bf16, w_t_prepacked),
            }
            dispatch_timing = benchmark_interleaved_cuda(
                dispatch_runners,
                warmups=warmups,
                num_blocks=num_blocks,
                reps_per_block=reps_per_block,
                seed=6000 + idx,
            )

            dispatch_metrics: Dict[str, Any] = {}
            best_strategy = None
            best_ms = float("inf")
            for strat_name, t_info in dispatch_timing.items():
                ms = t_info["median_ms"]
                tf = (flops / (ms * 1e-3)) / 1e12
                dispatch_metrics[strat_name] = {
                    "latency_ms": ms,
                    "tflops": round(tf, 3),
                }
                if ms < best_ms:
                    best_ms = ms
                    best_strategy = strat_name

            shape_reports.append(
                {
                    "shape_name": shp.name,
                    "category": shp.category,
                    "M": m,
                    "N": n,
                    "K": k,
                    "flops_gflops": round(flops / 1e9, 4),
                    "arithmetic_intensity_bf16_flops_per_byte": round(
                        flops / (2.0 * (m * k + n * k + m * n)), 2
                    ),
                    "precision_modes": precision_metrics,
                    "ozaki_vs_bf16_max_err_reduction_x": round(precision_improvement_factor, 2),
                    "ozaki_presplit_speedup_vs_fp32": round(
                        precision_metrics["FP32_IEEE"]["latency_ms"]
                        / precision_metrics["Ozaki_bf16x3_PreSplitW"]["latency_ms"],
                        3,
                    ),
                    "dispatch_strategies": dispatch_metrics,
                    "optimal_dispatch_strategy": best_strategy,
                    "optimal_speedup_vs_runtime_copy": round(
                        dispatch_metrics["ContigCopy_NN"]["latency_ms"] / best_ms, 3
                    ),
                }
            )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    return {
        "config": {
            "num_shapes": len(shapes),
            "fp32_allow_tf32": False,
            "ground_truth_oracle": "torch.float64 on CUDA",
            "ozaki_scheme": "3-pass error-free BF16 split (hi@hi + hi@lo + lo@hi) with cublasGemmEx FP32 out_dtype",
            "timing_protocol": {
                "warmups": warmups,
                "randomized_blocks": num_blocks,
                "reps_per_block": reps_per_block,
            },
        },
        "shapes": shape_reports,
    }


def collect_gpu_hardware_metadata() -> Dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for CUDA hardware benchmarks!")
    props = torch.cuda.get_device_properties(0)
    return {
        "device_name": torch.cuda.get_device_name(0),
        "compute_capability": f"{props.major}.{props.minor}",
        "sm_count": props.multi_processor_count,
        "total_vram_mb": round(props.total_memory / (1024.0 * 1024.0), 2),
        "l2_cache_mb": round(props.L2_cache_size / (1024.0 * 1024.0), 2),
        "pytorch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
    }


def run_all_gpu_benchmarks(output_json_path: Optional[Path] = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    hw = collect_gpu_hardware_metadata()
    print(f"[GPU] Running on {hw['device_name']} (SM {hw['compute_capability']}, {hw['sm_count']} SMs, L2={hw['l2_cache_mb']} MB)")

    print("[GPU] Running Experiment A: MHA vs GQA-4 vs GQA-8 vs DeepSeek MLA (T=1024..8192)...")
    exp_a = run_experiment_a_attention_benchmark()
    torch.cuda.empty_cache()

    print("[GPU] Running Experiment B: Ozaki bf16x3 vs FP32/BF16/INT8 + Multi-Shape Dispatch (8 shapes)...")
    exp_b = run_experiment_b_precision_and_dispatch()

    elapsed_s = round(time.perf_counter() - t0, 3)
    payload = {
        "hardware": hw,
        "elapsed_seconds": elapsed_s,
        "experiment_a_attention": exp_a,
        "experiment_b_precision_and_dispatch": exp_b,
    }

    if output_json_path is not None:
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        output_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[GPU] Saved GPU benchmark results -> {output_json_path} ({elapsed_s}s)")

    return payload


if __name__ == "__main__":
    default_out = Path(__file__).resolve().parent / "artifacts" / "gpu_benchmarks.json"
    run_all_gpu_benchmarks(default_out)

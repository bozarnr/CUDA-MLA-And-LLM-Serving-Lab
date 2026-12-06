"""
Comprehensive Unit Test Suite for cuda_native_kernels (37 tests).
Verifies:
  1. CUDA Attention Modules (MHA, GQA-4, GQA-8, DeepSeek MLA),
     exact KV Cache compression ratios, and MLA Weight-Absorption mathematical equivalence.
  2. Ozaki bf16x3 high-precision FP32 emulation (<1e-4 abs err vs FP64 oracle, >100x better than BF16),
     INT8 Symmetric Weight Tensor Core matmul (including M<=16 tile padding), and Shape-Specialized Dispatch.
  3. Native GCC C++17 4-Stage GEMM equivalence & speedup, `.s` assembly `vfmadd`/`vmovaps`/`addss` counts,
     AVX2 4-vs-24 ymm accumulator `[rsp` register spill detection & runtime slowdown, and SPSC 20M lossless FIFO.
  4. Binary Fault-PC Disassembler (`nm` + `objdump -d -l -M intel`) exact TILE/VEC sub-core triage
     and strict fail-closed gates (SHA-256 mismatch, out-of-bounds VMA, sub-core mismatch, mid-instruction PC).
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE_DIR = REPO_ROOT / "cuda_native_kernels"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cuda_native_kernels.elf_fault_pc_disassembler import (
    ArtifactIntegrityError,
    BinaryFaultDisassembler,
    FaultPCBoundsError,
    SubCoreMismatchError,
    SymbolResolutionError,
    UnalignedFaultPCError,
    build_binutils_env,
    compute_file_sha256,
    find_first_instruction_offset_by_prefix,
)
from cuda_native_kernels.gpu_attention_and_precision_bench import (
    REPRESENTATIVE_8_SHAPES,
    DeepSeekMLACUDA,
    GroupedQueryAttentionCUDA,
    MultiHeadAttentionCUDA,
    RotaryEmbeddingCUDA,
    benchmark_interleaved_cuda,
    compute_error_metrics,
    int8_sym_weight_matmul,
    matmul_contig_copy_nn,
    matmul_direct_tn,
    matmul_splitk4_batched,
    ozaki_bf16_split,
    ozaki_bf16x3_matmul,
    quantize_symmetric_int8_per_row,
)
from cuda_native_kernels.run_native_suite import (
    BUILD_DIR,
    EXE_EXT,
    analyze_gemm_assembly,
    analyze_register_spill_assembly,
    analyze_single_spill_kernel,
    analyze_spsc_assembly,
    compile_native_cpp_suite,
    count_gemm_instructions,
)


# ============================================================================
# 1. GPU Attention Architecture & KV Compression Tests
# ============================================================================

@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
class TestGPUAttentionArchitectures(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.device = torch.device("cuda")
        cls.dtype = torch.bfloat16

    def test_01_cuda_rtx_5070_ti_available(self) -> None:
        self.assertTrue(torch.cuda.is_available())
        props = torch.cuda.get_device_properties(0)
        self.assertGreaterEqual(props.major, 8)
        self.assertGreater(props.total_memory, 8 * 1024 * 1024 * 1024)

    @torch.no_grad()
    def test_02_mha_prefill_and_decode_shapes_and_finiteness(self) -> None:
        mha = MultiHeadAttentionCUDA(d_model=512, n_heads=8, max_seq_len=256, device=self.device, dtype=self.dtype).eval()
        cache = mha.allocate_cache(batch_size=2, max_seq_len=256, device=self.device)
        x_pre = torch.randn(2, 64, 512, device=self.device, dtype=self.dtype) * 0.1
        out_pre = mha.forward_prefill(x_pre, cache)
        self.assertEqual(tuple(out_pre.shape), (2, 64, 512))
        self.assertTrue(torch.isfinite(out_pre).all().item())

        x_dec = torch.randn(2, 1, 512, device=self.device, dtype=self.dtype) * 0.1
        out_dec = mha.forward_decode(x_dec, cache, cur_pos=65)
        self.assertEqual(tuple(out_dec.shape), (2, 1, 512))
        self.assertTrue(torch.isfinite(out_dec).all().item())

    @torch.no_grad()
    def test_03_gqa4_and_gqa8_prefill_and_decode_shapes(self) -> None:
        for n_kv in (8, 4):
            gqa = GroupedQueryAttentionCUDA(
                d_model=1024, n_q_heads=32, n_kv_heads=n_kv, max_seq_len=256, device=self.device, dtype=self.dtype
            ).eval()
            cache = gqa.allocate_cache(batch_size=2, max_seq_len=256, device=self.device)
            x_pre = torch.randn(2, 48, 1024, device=self.device, dtype=self.dtype) * 0.1
            out_pre = gqa.forward_prefill(x_pre, cache)
            self.assertEqual(tuple(out_pre.shape), (2, 48, 1024))
            self.assertGreater(out_pre.float().norm().item(), 0.0)

            x_dec = torch.randn(2, 1, 1024, device=self.device, dtype=self.dtype) * 0.1
            out_dec = gqa.forward_decode(x_dec, cache, cur_pos=49)
            self.assertEqual(tuple(out_dec.shape), (2, 1, 1024))
            self.assertTrue(torch.isfinite(out_dec).all().item())

    def test_04_kv_cache_exact_memory_compression_ratios(self) -> None:
        d_model = 4096
        seq_len = 8192
        mha = MultiHeadAttentionCUDA(d_model=d_model, n_heads=32, max_seq_len=seq_len, device=self.device, dtype=self.dtype)
        gqa4 = GroupedQueryAttentionCUDA(d_model=d_model, n_q_heads=32, n_kv_heads=8, max_seq_len=seq_len, device=self.device, dtype=self.dtype)
        gqa8 = GroupedQueryAttentionCUDA(d_model=d_model, n_q_heads=32, n_kv_heads=4, max_seq_len=seq_len, device=self.device, dtype=self.dtype)
        mla = DeepSeekMLACUDA(d_model=d_model, n_heads=32, d_kv_lora=512, d_rope=64, max_seq_len=seq_len, device=self.device, dtype=self.dtype)

        c_mha = mha.allocate_cache(1, seq_len, self.device)
        c_gqa4 = gqa4.allocate_cache(1, seq_len, self.device)
        c_gqa8 = gqa8.allocate_cache(1, seq_len, self.device)
        c_mla = mla.allocate_cache(1, seq_len, self.device)

        b_mha = c_mha.kv_bytes_for_seq_len(seq_len)
        b_gqa4 = c_gqa4.kv_bytes_for_seq_len(seq_len)
        b_gqa8 = c_gqa8.kv_bytes_for_seq_len(seq_len)
        b_mla = c_mla.kv_bytes_for_seq_len(seq_len)
        b_mla_latent_only = c_mla.latent_only_bytes_for_seq_len(seq_len)

        self.assertEqual(b_mha, 134217728)  # 128.0 MB exact
        self.assertAlmostEqual(b_mha / b_gqa4, 4.0, places=6)
        self.assertAlmostEqual(b_mha / b_gqa8, 8.0, places=6)
        self.assertAlmostEqual(b_mha / b_mla, 8192.0 / 576.0, places=5)  # 14.2222x
        self.assertAlmostEqual(b_mha / b_mla_latent_only, 16.0, places=6)

    def test_05_mla_compressed_latent_dimension(self) -> None:
        mla = DeepSeekMLACUDA(d_model=2048, n_heads=16, device=self.device, dtype=self.dtype)
        self.assertEqual(mla.d_kv_lora, 256)  # d_model / 8
        self.assertEqual(mla.d_rope, 64)

    @torch.no_grad()
    def test_06_mla_weight_absorption_exact_equivalence(self) -> None:
        torch.manual_seed(1234)
        mla = DeepSeekMLACUDA(
            d_model=1024, n_heads=8, d_kv_lora=128, d_nope=128, d_rope=64, d_v=128,
            max_seq_len=256, device=self.device, dtype=self.dtype
        ).eval()
        cache_abs = mla.allocate_cache(2, 256, self.device)
        cache_ref = mla.allocate_cache(2, 256, self.device)

        x_pre = torch.randn(2, 63, 1024, device=self.device, dtype=self.dtype) * 0.1
        _ = mla.forward_prefill(x_pre, cache_abs)
        _ = mla.forward_prefill(x_pre, cache_ref)

        x_step = torch.randn(2, 1, 1024, device=self.device, dtype=self.dtype) * 0.1
        out_absorbed = mla.forward_decode(x_step, cache_abs, cur_pos=64)
        out_unabsorbed = mla.forward_decode_unabsorbed_reference(x_step, cache_ref, cur_pos=64)

        cos_sim = torch.nn.functional.cosine_similarity(
            out_absorbed.float().flatten(), out_unabsorbed.float().flatten(), dim=0
        ).item()
        max_diff = (out_absorbed.float() - out_unabsorbed.float()).abs().max().item()
        self.assertGreater(cos_sim, 0.9999)
        self.assertLess(max_diff, 1e-2)

    @torch.no_grad()
    def test_07_mha_prefill_last_token_matches_incremental_decode(self) -> None:
        torch.manual_seed(77)
        gqa = GroupedQueryAttentionCUDA(
            d_model=512, n_q_heads=8, n_kv_heads=4, max_seq_len=128, device=self.device, dtype=self.dtype
        ).eval()
        x_full = torch.randn(1, 32, 512, device=self.device, dtype=self.dtype) * 0.1
        c_full = gqa.allocate_cache(1, 128, self.device)
        out_full = gqa.forward_prefill(x_full, c_full)

        c_inc = gqa.allocate_cache(1, 128, self.device)
        _ = gqa.forward_prefill(x_full[:, :31, :], c_inc)
        out_step = gqa.forward_decode(x_full[:, 31:32, :], c_inc, cur_pos=32)

        max_diff = (out_full[:, 31:32, :].float() - out_step.float()).abs().max().item()
        self.assertLess(max_diff, 5e-3)

    @torch.no_grad()
    def test_08_mla_prefill_last_token_matches_incremental_decode(self) -> None:
        torch.manual_seed(88)
        mla = DeepSeekMLACUDA(
            d_model=512, n_heads=8, d_kv_lora=64, d_nope=64, d_rope=32, d_v=64,
            max_seq_len=128, device=self.device, dtype=self.dtype
        ).eval()
        x_full = torch.randn(1, 32, 512, device=self.device, dtype=self.dtype) * 0.1
        c_full = mla.allocate_cache(1, 128, self.device)
        out_full = mla.forward_prefill(x_full, c_full)

        c_inc = mla.allocate_cache(1, 128, self.device)
        _ = mla.forward_prefill(x_full[:, :31, :], c_inc)
        out_step = mla.forward_decode(x_full[:, 31:32, :], c_inc, cur_pos=32)

        max_diff = (out_full[:, 31:32, :].float() - out_step.float()).abs().max().item()
        self.assertLess(max_diff, 5e-3)

    def test_09_rotary_embedding_norm_preservation(self) -> None:
        rope = RotaryEmbeddingCUDA(dim=64, max_seq_len=1024, device=self.device, dtype=torch.float32)
        x = torch.randn(2, 4, 16, 64, device=self.device, dtype=torch.float32)
        y = rope(x, start_pos=500)
        norm_diff = (x.norm(dim=-1) - y.norm(dim=-1)).abs().max().item()
        self.assertLess(norm_diff, 1e-5)

    def test_10_interleaved_cuda_timer_structure(self) -> None:
        a = torch.randn(256, 256, device=self.device, dtype=torch.bfloat16)
        stats = benchmark_interleaved_cuda(
            {"op_a": lambda: torch.mm(a, a), "op_b": lambda: a + a},
            warmups=3,
            num_blocks=2,
            reps_per_block=5,
        )
        self.assertIn("op_a", stats)
        self.assertIn("op_b", stats)
        self.assertEqual(stats["op_a"]["total_timed_reps"], 10)
        self.assertGreater(stats["op_a"]["median_ms"], 0.0)


# ============================================================================
# 2. Ozaki bf16x3 Precision & Multi-Shape Dispatch Tests
# ============================================================================

@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
class TestGPUOzakiAndPrecision(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.device = torch.device("cuda")

    def test_11_ozaki_bf16_split_error_free_reconstruction(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(256, 512, device=self.device, dtype=torch.float32)
        hi, lo = ozaki_bf16_split(x)
        self.assertEqual(hi.dtype, torch.bfloat16)
        self.assertEqual(lo.dtype, torch.bfloat16)
        recon = hi.to(torch.float32) + lo.to(torch.float32)
        rel_err = ((recon - x).norm() / x.norm()).item()
        self.assertLess(rel_err, 5e-5)

    def _verify_ozaki_vs_bf16_on_shape(self, m: int, n: int, k: int) -> None:
        torch.manual_seed(m + n + k)
        x = torch.randn(m, k, device=self.device, dtype=torch.float32)
        w = torch.randn(n, k, device=self.device, dtype=torch.float32) * (1.0 / math.sqrt(k))
        ref_fp64 = torch.mm(x.double(), w.double().T)

        oz = ozaki_bf16x3_matmul(x, w)
        bf = torch.mm(x.bfloat16(), w.bfloat16().T)

        oz_metrics = compute_error_metrics(oz, ref_fp64)
        bf_metrics = compute_error_metrics(bf, ref_fp64)

        self.assertTrue(oz_metrics["satisfies_atol_1e4"], f"Ozaki max_abs_err={oz_metrics['max_abs_err']}")
        self.assertLess(oz_metrics["max_abs_err"], 1e-4)
        self.assertGreater(bf_metrics["max_abs_err"] / oz_metrics["max_abs_err"], 100.0)

    def test_12_ozaki_bf16x3_decode_shape_precision_vs_fp64(self) -> None:
        self._verify_ozaki_vs_bf16_on_shape(16, 4096, 8192)

    def test_13_ozaki_bf16x3_moe_grouped_shape_precision_vs_fp64(self) -> None:
        self._verify_ozaki_vs_bf16_on_shape(128, 2048, 4096)

    def test_14_ozaki_bf16x3_prefill_shape_precision_vs_fp64(self) -> None:
        self._verify_ozaki_vs_bf16_on_shape(512, 4096, 4096)

    def test_15_ozaki_presplit_weight_exact_bit_identity(self) -> None:
        torch.manual_seed(99)
        x = torch.randn(64, 1024, device=self.device, dtype=torch.float32)
        w = torch.randn(512, 1024, device=self.device, dtype=torch.float32) * (1.0 / 32.0)
        w_hi, w_lo = ozaki_bf16_split(w)
        out_dyn = ozaki_bf16x3_matmul(x, w, presplit_w=None)
        out_pre = ozaki_bf16x3_matmul(x, w, presplit_w=(w_hi, w_lo))
        self.assertEqual((out_dyn - out_pre).abs().max().item(), 0.0)

    def test_16_int8_sym_weight_small_m16_tile_padding_and_large_m(self) -> None:
        torch.manual_seed(2026)
        w = torch.randn(1024, 2048, device=self.device, dtype=torch.float32) * (1.0 / math.sqrt(2048))
        w_q, scale_w = quantize_symmetric_int8_per_row(w)
        w_q_t = w_q.contiguous().T

        for m in (16, 128):
            x = torch.randn(m, 2048, device=self.device, dtype=torch.float32)
            ref = torch.mm(x.double(), w.double().T)
            out_i8 = int8_sym_weight_matmul(x, w_q_t, scale_w)
            self.assertEqual(tuple(out_i8.shape), (m, 1024))
            err = compute_error_metrics(out_i8, ref)
            self.assertLess(err["rel_l2_err"], 0.03)

    def test_17_shape_specialized_dispatch_strategies_equivalence(self) -> None:
        torch.manual_seed(55)
        x_bf = torch.randn(32, 2048, device=self.device, dtype=torch.bfloat16) * 0.1
        w_bf = torch.randn(1024, 2048, device=self.device, dtype=torch.bfloat16) * 0.1
        y_tn = matmul_direct_tn(x_bf, w_bf).float()
        y_nn = matmul_contig_copy_nn(x_bf, w_bf).float()
        y_sk = matmul_splitk4_batched(x_bf, w_bf).float()
        self.assertLess((y_tn - y_nn).abs().max().item(), 1e-2)
        self.assertLess((y_tn - y_sk).abs().max().item(), 2e-2)

    def test_18_representative_8_shapes_catalog(self) -> None:
        self.assertEqual(len(REPRESENTATIVE_8_SHAPES), 8)
        categories = {s.category for s in REPRESENTATIVE_8_SHAPES}
        self.assertEqual(categories, {"Decode", "MoE_Grouped", "Chunked_Prefill", "Prefill"})


# ============================================================================
# 3. Native C++17 GEMM, Assembly Spill Detector & SPSC/Pool Tests
# ============================================================================

class TestNativeCppAndAssembly(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.env = build_binutils_env()
        required = [
            BUILD_DIR / f"gemm_4stage_bench{EXE_EXT}",
            BUILD_DIR / "gemm_4stage_bench.s",
            BUILD_DIR / f"register_spill_bench{EXE_EXT}",
            BUILD_DIR / "register_spill_bench.s",
            BUILD_DIR / f"lockfree_spsc_and_pool_bench{EXE_EXT}",
            BUILD_DIR / "lockfree_spsc_and_pool_bench.s",
            BUILD_DIR / "heterogeneous_operator_kernels.o",
        ]
        if not all(p.exists() for p in required):
            cls.artifacts = compile_native_cpp_suite()
        else:
            cls.artifacts = {
                "gemm_exe": BUILD_DIR / f"gemm_4stage_bench{EXE_EXT}",
                "gemm_asm": BUILD_DIR / "gemm_4stage_bench.s",
                "spill_exe": BUILD_DIR / f"register_spill_bench{EXE_EXT}",
                "spill_asm": BUILD_DIR / "register_spill_bench.s",
                "spsc_exe": BUILD_DIR / f"lockfree_spsc_and_pool_bench{EXE_EXT}",
                "spsc_asm": BUILD_DIR / "lockfree_spsc_and_pool_bench.s",
                "hetero_obj": BUILD_DIR / "heterogeneous_operator_kernels.o",
            }
        native_json = MODULE_DIR / "artifacts" / "native_benchmarks.json"
        cls.cached_native = (
            json.loads(native_json.read_text(encoding="utf-8"))
            if native_json.exists()
            else None
        )

    def test_19_native_binaries_and_asm_files_exist(self) -> None:
        for key, path in self.artifacts.items():
            self.assertTrue(path.exists(), f"Missing compiled artifact {key}: {path}")
            self.assertGreater(path.stat().st_size, 100)

    def test_20_gemm_4stage_numerical_equivalence_and_speedup(self) -> None:
        proc = subprocess.run(
            [str(self.artifacts["gemm_exe"]), "--N", "256", "--reps", "5"],
            env=self.env,
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        stages = {s["name"]: s for s in data["stages"]}
        for s_name in ("Stage2_RowMajor_ikj", "Stage3_CacheTiled_64x64", "Stage4_Tiled_AVX2_FMA_4x8"):
            self.assertLess(stages[s_name]["max_diff_vs_stage1"], 1e-4)
        self.assertGreater(data["speedup_stage4_over_stage1"], 8.0)

    def test_21_gemm_assembly_stage1_scalar_vs_stage4_avx2_fma(self) -> None:
        asm_text = self.artifacts["gemm_asm"].read_text(encoding="utf-8")
        audit = analyze_gemm_assembly(asm_text)
        s1 = audit["per_stage_instruction_counts"]["gemm_stage1_naive_ijk"]
        s4 = audit["per_stage_instruction_counts"]["gemm_stage4_avx2_fma_microkernel"]

        self.assertEqual(s1["vfmadd"], 0)
        self.assertGreaterEqual(s1["addss_scalar"], 1)
        self.assertGreaterEqual(s4["vfmadd"], 16)
        self.assertGreaterEqual(s4["vmovaps"], 1)
        self.assertGreaterEqual(s4["vmovaps"] + s4["vmovups"], 16)
        self.assertGreaterEqual(s4["vbroadcastss"], 4)

    def test_22_register_spill_assembly_4_vs_24_accumulators(self) -> None:
        asm_text = self.artifacts["register_spill_bench.s" if "register_spill_bench.s" in self.artifacts else "spill_asm"].read_text(encoding="utf-8")
        audit = analyze_register_spill_assembly(asm_text)
        k4 = audit["avx2_reduction_4_accumulators"]
        k24 = audit["avx2_reduction_24_accumulators"]

        self.assertEqual(k4["hot_loop_rsp_spill_count"], 0)
        self.assertGreaterEqual(k4["hot_loop_vfmadd_count"], 4)
        self.assertEqual(k24["distinct_ymm_registers_used"], 16)
        self.assertGreaterEqual(k24["hot_loop_rsp_spill_count"], 10)
        self.assertTrue(audit["zero_hot_spills_for_4_acc"])
        self.assertTrue(audit["spills_forced_for_24_acc"])

    def test_23_register_spill_runtime_degradation_and_equivalence(self) -> None:
        proc = subprocess.run(
            [str(self.artifacts["spill_exe"]), "--steps", "800000", "--reps", "7"],
            env=self.env,
            capture_output=True,
            text=True,
            check=True,
        )
        res = json.loads(proc.stdout)
        self.assertLess(res["numerical_max_diff_1024_steps"], 1e-5)
        self.assertGreater(res["spill_slowdown_factor"], 1.05)

    def test_24_spsc_lossless_fifo_and_speedup(self) -> None:
        if self.cached_native is not None:
            full_spsc = self.cached_native["lockfree_spsc_and_memory_pool"]["benchmark"]["spsc_ring_buffer"]
            self.assertEqual(full_spsc["items_transferred"], 20000000)
            self.assertTrue(full_spsc["aligned_64b_acquire_release"]["fifo_order_verified"])
            self.assertTrue(full_spsc["aligned_64b_acquire_release"]["checksum_verified"])
            self.assertGreater(full_spsc["speedup_aligned_vs_false_shared"], 1.0)
            self.assertGreater(full_spsc["speedup_aligned_vs_mutex"], 1.5)

        proc = subprocess.run(
            [str(self.artifacts["spsc_exe"]), "--items", "2000000", "--allocs", "1000000"],
            env=self.env,
            capture_output=True,
            text=True,
            check=True,
        )
        live = json.loads(proc.stdout)["spsc_ring_buffer"]
        self.assertTrue(live["aligned_64b_acquire_release"]["fifo_order_verified"])
        self.assertTrue(live["aligned_64b_acquire_release"]["checksum_verified"])
        self.assertGreater(live["aligned_64b_acquire_release"]["mops_per_sec"], 10.0)

    def test_25_thread_local_memory_pool_speedup(self) -> None:
        proc = subprocess.run(
            [str(self.artifacts["spsc_exe"]), "--items", "500000", "--allocs", "2000000"],
            env=self.env,
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertGreater(data["memory_pool"]["speedup_vs_new_delete"], 1.2)
        self.assertIn("aarch64_asm", data["isa_memory_model_mapping"]["producer_publish_tail"])
        self.assertIn("stlr", data["isa_memory_model_mapping"]["producer_publish_tail"]["aarch64_asm"])
        self.assertIn("ldar", data["isa_memory_model_mapping"]["consumer_observe_tail"]["aarch64_asm"])

    def test_26_spsc_x86_tso_assembly_zero_mfence_zero_lock(self) -> None:
        asm_text = self.artifacts["spsc_asm"].read_text(encoding="utf-8")
        audit = analyze_spsc_assembly(asm_text)
        self.assertTrue(audit["spsc_try_push_u64"]["pure_tso_mov_verified"])
        self.assertTrue(audit["spsc_try_pop_u64"]["pure_tso_mov_verified"])

    def test_27_synthetic_spill_detector_unit_accuracy(self) -> None:
        clean_loop = [
            "clean_fn:",
            ".L2:",
            "    vmovaps ymm1, YMMWORD PTR [rcx+rax]",
            "    vfmadd231ps ymm0, ymm1, ymm2",
            "    add rax, 32",
            "    cmp rax, rdx",
            "    jne .L2",
            "    ret",
            "    .seh_endproc",
        ]
        spilled_loop = [
            "spilled_fn:",
            ".L5:",
            "    vmovaps ymm1, YMMWORD PTR [rsp+64]",
            "    vfmadd231ps ymm1, ymm2, YMMWORD PTR [rcx+rax]",
            "    vmovaps YMMWORD PTR [rsp+64], ymm1",
            "    add rax, 32",
            "    cmp rax, rdx",
            "    jne .L5",
            "    ret",
            "    .seh_endproc",
        ]
        r_clean = analyze_single_spill_kernel(clean_loop)
        r_spill = analyze_single_spill_kernel(spilled_loop)
        self.assertEqual(r_clean["hot_loop_rsp_spill_count"], 0)
        self.assertEqual(r_spill["hot_loop_rsp_spill_count"], 2)

    def test_28_synthetic_gemm_asm_counter_unit_accuracy(self) -> None:
        sample = [
            "    vmovaps ymm0, YMMWORD PTR [rcx]",
            "    vbroadcastss ymm1, DWORD PTR [rdx]",
            "    vfmadd231ps ymm2, ymm0, ymm1",
            "    vfmadd132ps ymm3, ymm0, ymm1",
            "    vaddss xmm4, xmm4, xmm5",
            "    vmulss xmm4, xmm4, xmm6",
        ]
        c = count_gemm_instructions(sample)
        self.assertEqual(c["vmovaps"], 1)
        self.assertEqual(c["vbroadcastss"], 1)
        self.assertEqual(c["vfmadd"], 2)
        self.assertEqual(c["addss_scalar"], 1)
        self.assertEqual(c["mulss_scalar"], 1)


# ============================================================================
# 4. Binary Fault-PC Disassembler & Fail-Closed Security Gates
# ============================================================================

class TestFaultPCDisassembler(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hetero_obj = BUILD_DIR / "heterogeneous_operator_kernels.o"
        cls.gemm_exe = BUILD_DIR / f"gemm_4stage_bench{EXE_EXT}"
        if not (cls.hetero_obj.exists() and cls.gemm_exe.exists()):
            compile_native_cpp_suite()
        cls.hetero_sha = compute_file_sha256(cls.hetero_obj)
        cls.disasm = BinaryFaultDisassembler(cls.hetero_obj, expected_sha256=cls.hetero_sha)

    def test_29_fused_tile_gemm_exact_fault_pc_disassembly(self) -> None:
        fma_off = find_first_instruction_offset_by_prefix(self.disasm, "fused_tile_gemm", "vfmadd")
        rep = self.disasm.resolve_fault_pc("fused_tile_gemm", fault_offset=fma_off, core_type="TILE", window_insns=3)
        self.assertEqual(rep["status"], "VERIFIED_EXACT_MATCH")
        self.assertTrue(rep["faulting_instruction"]["mnemonic"].startswith("vfmadd"))
        self.assertTrue(rep["faulting_instruction"]["is_fault_pc"])
        self.assertIsNotNone(rep["source_location"])
        self.assertIn("heterogeneous_operator_kernels.cpp", rep["source_location"])
        fault_markers = [w for w in rep["instruction_window"] if w["is_fault_pc"]]
        self.assertEqual(len(fault_markers), 1)

    def test_30_vector_epilogue_relocated_runtime_pc_normalization(self) -> None:
        sym = self.disasm.symbols["vector_epilogue"]
        target_insn = next(
            (i for i in sym.instructions if i.mnemonic.startswith(("vmax", "vmul", "vadd"))),
            sym.instructions[min(2, len(sym.instructions) - 1)],
        )
        max_off = target_insn.offset_from_symbol
        runtime_base = 0x7FF600400000
        rep = self.disasm.resolve_fault_pc(
            "vector_epilogue",
            raw_fault_pc=runtime_base + max_off,
            runtime_symbol_base=runtime_base,
            core_type="VEC",
            window_insns=2,
        )
        self.assertEqual(rep["fault_offset_hex"], f"0x{max_off:x}")
        self.assertEqual(rep["faulting_instruction"]["mnemonic"], target_insn.mnemonic)

    def test_31_gemm_exe_symbol_fault_pc_disassembly(self) -> None:
        exe_sha = compute_file_sha256(self.gemm_exe)
        exe_dis = BinaryFaultDisassembler(self.gemm_exe, expected_sha256=exe_sha)
        off = find_first_instruction_offset_by_prefix(exe_dis, "gemm_stage4_avx2_fma_microkernel", "vfmadd")
        rep = exe_dis.resolve_fault_pc("gemm_stage4_avx2_fma_microkernel", fault_offset=off)
        self.assertTrue(rep["faulting_instruction"]["mnemonic"].startswith("vfmadd"))

    def test_32_fail_closed_on_sha256_mismatch(self) -> None:
        tampered = ("f" if self.hetero_sha[0] != "f" else "0") + self.hetero_sha[1:]
        with self.assertRaises(ArtifactIntegrityError):
            _ = BinaryFaultDisassembler(self.hetero_obj, expected_sha256=tampered)

    def test_33_fail_closed_on_missing_binary(self) -> None:
        with self.assertRaises(ArtifactIntegrityError):
            _ = BinaryFaultDisassembler(BUILD_DIR / "does_not_exist_12345.o")

    def test_34_fail_closed_on_out_of_symbol_vma_and_negative_offset(self) -> None:
        sym_size = self.disasm.symbols["fused_tile_gemm"].size_bytes
        with self.assertRaises(FaultPCBoundsError):
            _ = self.disasm.resolve_fault_pc("fused_tile_gemm", fault_offset=sym_size)
        with self.assertRaises(FaultPCBoundsError):
            _ = self.disasm.resolve_fault_pc("fused_tile_gemm", fault_offset=-4)
        with self.assertRaises(SymbolResolutionError):
            _ = self.disasm.resolve_fault_pc("_non_existent_kernel", fault_offset=0)

    def test_35_fail_closed_on_subcore_mismatch(self) -> None:
        with self.assertRaises(SubCoreMismatchError):
            _ = self.disasm.resolve_fault_pc("vector_epilogue", fault_offset=0, core_type="TILE")
        with self.assertRaises(SubCoreMismatchError):
            _ = self.disasm.resolve_fault_pc("fused_tile_gemm", fault_offset=0, core_type="VEC")

    def test_36_fail_closed_on_mid_instruction_unaligned_pc(self) -> None:
        fma_off = find_first_instruction_offset_by_prefix(self.disasm, "fused_tile_gemm", "vfmadd")
        with self.assertRaises(UnalignedFaultPCError):
            _ = self.disasm.resolve_fault_pc("fused_tile_gemm", fault_offset=fma_off + 1, core_type="TILE")

    def test_37_report_json_and_sha256_manifest_integrity(self) -> None:
        report_path = MODULE_DIR / "artifacts" / "report.json"
        if report_path.exists():
            rep = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(rep["suite"], "cuda_native_kernels")
            self.assertGreaterEqual(len(rep["sha256_manifest"]), 6)
            for item in rep["sha256_manifest"][:5]:
                target = MODULE_DIR / item["path"]
                self.assertTrue(target.exists())
                actual_hash = hashlib.sha256(target.read_bytes()).hexdigest()
                self.assertEqual(actual_hash, item["sha256"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

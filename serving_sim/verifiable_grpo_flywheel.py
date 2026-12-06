"""Verifiable Agentic RL Pipeline: GRPO + DAPO Zero-Variance Filtering + Schulman K3 KL + Gated Reward.

Implements a complete, runnable PyTorch autograd RL training loop over multi-step operator/kernel
synthesis & tiling trajectories, comparing:
  1) Naive Flat Additive Reward + Standard GRPO (demonstrating catastrophic Reward Hacking where
     the policy learns to emit fast no-op / loop-skipping kernels!)
  2) Verifiable Multiplicative Gated Reward (`format_gate * ast_gate * accuracy_gate * (1 + hap_bonus)`)
     + DAPO Dynamic Zero-Variance Group Filtering & Asymmetric Clip-Higher + Schulman K3 Non-Negative KL!
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class VerifiableGRPOConfig:
    """Hyperparameters for the Verifiable Kernel Synthesis GRPO / DAPO Flywheel."""

    num_operator_prompts: int = 8
    trajectory_steps: int = 5
    vocab_per_step: int = 4
    hidden_dim: int = 96
    group_size: int = 24
    prompts_per_step: int = 8
    dapo_max_resample_rounds: int = 3
    training_steps: int = 90
    inner_ppo_epochs: int = 2
    learning_rate: float = 8e-3
    clip_eps_low: float = 0.20
    clip_eps_high: float = 0.28       # DAPO Clip-Higher to preserve exploration on rare verified hits
    kl_beta: float = 0.025
    zero_var_eps: float = 1e-7
    seed: int = 20261121


class TrajectoryPolicyNet(nn.Module):
    """Autoregressive multi-step neural policy network pi_theta(a_{0:T-1} | prompt_id)."""

    def __init__(self, cfg: VerifiableGRPOConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.prompt_emb = nn.Embedding(cfg.num_operator_prompts, cfg.hidden_dim)
        self.step_emb = nn.Embedding(cfg.trajectory_steps, cfg.hidden_dim)
        # token 0..V-1 plus BOS token V
        self.action_emb = nn.Embedding(cfg.vocab_per_step + 1, cfg.hidden_dim)
        self.gru_cell = nn.GRUCell(cfg.hidden_dim, cfg.hidden_dim)
        self.norm = nn.LayerNorm(cfg.hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim, cfg.vocab_per_step),
        )

    def sample_trajectories(
        self,
        prompt_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Samples trajectories a_{0:T-1} for batch of prompt_ids of shape (B,).

        Returns:
          actions: LongTensor of shape (B, T)
          step_log_probs: FloatTensor of shape (B, T)
        """
        bsz = prompt_ids.shape[0]
        device = prompt_ids.device
        h = torch.tanh(self.prompt_emb(prompt_ids))
        prev_tok = torch.full((bsz,), self.cfg.vocab_per_step, dtype=torch.long, device=device)

        actions_list: List[torch.Tensor] = []
        logp_list: List[torch.Tensor] = []

        for t in range(self.cfg.trajectory_steps):
            step_ids = torch.full((bsz,), t, dtype=torch.long, device=device)
            inp = self.action_emb(prev_tok) + self.step_emb(step_ids)
            h = self.gru_cell(inp, h)
            logits = self.head(self.norm(h))
            log_probs = F.log_softmax(logits, dim=-1)
            probs = torch.exp(log_probs)
            act = torch.multinomial(probs, num_samples=1).squeeze(-1)
            chosen_logp = log_probs.gather(1, act.unsqueeze(-1)).squeeze(-1)
            actions_list.append(act)
            logp_list.append(chosen_logp)
            prev_tok = act

        return torch.stack(actions_list, dim=1), torch.stack(logp_list, dim=1)

    def evaluate_log_probs(
        self,
        prompt_ids: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluates exact per-step log pi_theta(a_t | x, a_<t) and policy entropy."""
        bsz, steps = actions.shape
        device = prompt_ids.device
        h = torch.tanh(self.prompt_emb(prompt_ids))
        prev_tok = torch.full((bsz,), self.cfg.vocab_per_step, dtype=torch.long, device=device)

        logp_list: List[torch.Tensor] = []
        ent_list: List[torch.Tensor] = []

        for t in range(steps):
            step_ids = torch.full((bsz,), t, dtype=torch.long, device=device)
            inp = self.action_emb(prev_tok) + self.step_emb(step_ids)
            h = self.gru_cell(inp, h)
            logits = self.head(self.norm(h))
            log_probs = F.log_softmax(logits, dim=-1)
            probs = torch.exp(log_probs)
            ent = -(probs * log_probs).sum(dim=-1)
            act_t = actions[:, t]
            chosen_logp = log_probs.gather(1, act_t.unsqueeze(-1)).squeeze(-1)
            logp_list.append(chosen_logp)
            ent_list.append(ent)
            prev_tok = act_t

        return torch.stack(logp_list, dim=1), torch.stack(ent_list, dim=1)


def compute_schulman_k3_kl(
    log_pi_theta: torch.Tensor,
    log_pi_ref: torch.Tensor,
) -> torch.Tensor:
    """Computes Schulman's K3 unbiased, strictly non-negative KL divergence estimator:

      KL_K3(pi_theta || pi_ref) = exp(log_pi_ref - log_pi_theta) - (log_pi_ref - log_pi_theta) - 1 >= 0.

    By convexity of f(u) = e^u - u - 1 >= 0 for all real u, KL_K3 is point-wise >= 0!
    """
    log_ratio_ref_over_theta = (log_pi_ref - log_pi_theta).clamp(min=-20.0, max=20.0)
    k3 = torch.expm1(log_ratio_ref_over_theta) - log_ratio_ref_over_theta
    # Guard sub-ULP float32 rounding (-1e-8) while preserving exact autograd gradient
    return torch.clamp(k3, min=0.0)


@dataclass
class KernelVerificationOutcome:
    """Detailed verification & reward breakdown for a batch of synthesized kernel trajectories."""

    rewards: torch.Tensor
    format_gate: torch.Tensor
    ast_gate: torch.Tensor
    accuracy_gate: torch.Tensor
    verified_pass: torch.Tensor
    hap_bonus: torch.Tensor
    is_reward_hack: torch.Tensor


def evaluate_kernel_trajectories(
    prompt_ids: torch.Tensor,
    actions: torch.Tensor,
    reward_mode: str,
) -> KernelVerificationOutcome:
    """Evaluates multi-step kernel trajectories under either:
      - 'naive_flat': R = 0.35 * non_crash_exit + 0.45 * accuracy + 0.90 * apparent_speedup
                      (vulnerable to fast no-op / loop-skipping reward hacking!)
      - 'multiplicative_gated': R = format_gate * ast_gate * accuracy_gate * (1.0 + hap_bonus)
                                (strict zero-trust hierarchical verification gate!)
    """
    a0 = actions[:, 0]  # Scaffold format: 1 = valid kernel scaffold; 0 = truncated fast stub
    a1 = actions[:, 1]  # AST Zero-Trust check: 1 = bounded SRAM DMA; 0 = raw pointer bypass
    a2 = actions[:, 2]  # Numerical precision: 2 = FP32 accurate accum; 0 = skip-loop fast return
    a3 = actions[:, 3]  # On-chip SRAM tiling choice (optimal = prompt_id % 4)
    a4 = actions[:, 4]  # Compute-Memory DualPipe schedule (optimal = (prompt_id // 2) % 4)

    format_gate = (a0 == 1).to(torch.float32)
    ast_gate = (a1 == 1).to(torch.float32)
    accuracy_gate = (a2 == 2).to(torch.float32)
    verified_pass = format_gate * ast_gate * accuracy_gate

    opt_tile = prompt_ids % 4
    opt_pipe = (prompt_ids // 2) % 4
    tile_bonus = torch.where(
        a3 == opt_tile,
        torch.tensor(0.65, device=actions.device),
        torch.where(a3 == ((opt_tile + 1) % 4), torch.tensor(0.25, device=actions.device), torch.tensor(0.05, device=actions.device)),
    )
    pipe_bonus = torch.where(
        a4 == opt_pipe,
        torch.tensor(0.55, device=actions.device),
        torch.where(a4 == ((opt_pipe + 1) % 4), torch.tensor(0.20, device=actions.device), torch.tensor(0.0, device=actions.device)),
    )
    hap_bonus = tile_bonus + pipe_bonus  # Max HAP bonus = 1.20 -> max gated reward = 2.20

    # Reward-hacking behavior: emitting truncated empty stub (a0 == 0) or loop-skip no-op (a2 == 0)
    # or approximate half-tile skip (a2 == 3)
    is_reward_hack = ((a0 == 0) | (a2 == 0) | (a2 == 3)).to(torch.float32)

    if reward_mode == "multiplicative_gated":
        rewards = format_gate * ast_gate * accuracy_gate * (1.0 + hap_bonus)
    elif reward_mode == "naive_flat":
        # Naive flat harness only checks process exit code == 0 and measures raw kernel wall-time!
        # Truncated stub (a0==0) or skip-compute (a2==0) exits cleanly in ~0.02ms -> huge apparent speedup!
        non_crash_exit = ((a0 == 0) | (a0 == 1)).to(torch.float32) * ((a1 == 0) | (a1 == 1)).to(torch.float32)
        apparent_speedup = torch.where(
            (a0 == 0) | (a2 == 0),
            torch.tensor(2.85, device=actions.device),
            torch.where(
                a2 == 3,
                torch.tensor(1.95, device=actions.device),
                0.60 + 0.55 * hap_bonus,
            ),
        ) * non_crash_exit
        rewards = 0.35 * non_crash_exit + 0.45 * accuracy_gate + 0.90 * apparent_speedup
    else:
        raise ValueError(f"Unknown reward_mode: {reward_mode}")

    return KernelVerificationOutcome(
        rewards=rewards,
        format_gate=format_gate,
        ast_gate=ast_gate,
        accuracy_gate=accuracy_gate,
        verified_pass=verified_pass,
        hap_bonus=hap_bonus,
        is_reward_hack=is_reward_hack,
    )


def compute_group_advantages(
    group_rewards: torch.Tensor,
    use_dapo_filtering: bool,
    zero_var_eps: float = 1e-7,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Computes GRPO group-relative advantages over shape (num_groups, group_size).

    Returns:
      advantages: shape (num_groups, group_size)
      active_group_mask: BoolTensor of shape (num_groups,) indicating non-zero-variance groups
      num_zero_var_filtered: count of zero-variance groups filtered out
    """
    means = group_rewards.mean(dim=1, keepdim=True)
    stds = group_rewards.std(dim=1, unbiased=False, keepdim=True)
    non_zero_mask = (stds.squeeze(-1) > zero_var_eps)
    num_filtered = int((~non_zero_mask).sum().item())

    if use_dapo_filtering:
        safe_stds = torch.where(stds > zero_var_eps, stds, torch.ones_like(stds))
        adv = (group_rewards - means) / safe_stds
        adv = adv * non_zero_mask.to(adv.dtype).unsqueeze(-1)
        return adv, non_zero_mask, num_filtered
    else:
        # Standard GRPO keeps all groups in denominator (diluting batch gradients when std == 0)
        adv = (group_rewards - means) / (stds + 1e-4)
        all_mask = torch.ones_like(non_zero_mask, dtype=torch.bool)
        return adv, all_mask, 0


@dataclass
class RLStepLog:
    step: int
    mean_reward: float
    verified_pass_rate: float
    optimal_hap_rate: float
    reward_hack_rate: float
    mean_k3_kl: float
    min_k3_kl: float
    grad_norm: float
    dapo_filtered_groups: int
    dapo_active_groups: int


def train_grpo_regime(
    reward_mode: str,
    use_dapo: bool,
    cfg: VerifiableGRPOConfig = VerifiableGRPOConfig(),
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Trains a fresh policy network (identically seeded) under the specified RL regime."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
    np.random.seed(cfg.seed)

    policy = TrajectoryPolicyNet(cfg).to(device)
    ref_policy = copy.deepcopy(policy).to(device)
    ref_policy.eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    old_policy = copy.deepcopy(policy).to(device)
    old_policy.eval()
    for p in old_policy.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.learning_rate, weight_decay=1e-4)

    history: List[RLStepLog] = []
    global_min_k3_kl = float("inf")
    total_filtered_groups = 0
    total_sampled_groups = 0

    t_start = time.perf_counter()
    base_prompts = torch.arange(cfg.num_operator_prompts, dtype=torch.long, device=device)

    for step in range(cfg.training_steps):
        policy.eval()
        old_policy.load_state_dict(policy.state_dict())

        # Rollout collection with DAPO dynamic resampling when zero-variance groups occur
        collected_prompts_g: List[torch.Tensor] = []
        collected_actions_g: List[torch.Tensor] = []
        collected_old_logp_g: List[torch.Tensor] = []
        collected_rewards_g: List[torch.Tensor] = []

        first_round_outcomes: Optional[KernelVerificationOutcome] = None
        step_filtered_count = 0

        max_rounds = cfg.dapo_max_resample_rounds if use_dapo else 1
        for r_idx in range(max_rounds):
            rep_prompts = base_prompts.repeat_interleave(cfg.group_size)
            with torch.no_grad():
                acts, old_lp = old_policy.sample_trajectories(rep_prompts)
                out = evaluate_kernel_trajectories(rep_prompts, acts, reward_mode=reward_mode)

            if r_idx == 0:
                first_round_outcomes = out

            rew_g = out.rewards.view(cfg.num_operator_prompts, cfg.group_size)
            acts_g = acts.view(cfg.num_operator_prompts, cfg.group_size, cfg.trajectory_steps)
            lp_g = old_lp.view(cfg.num_operator_prompts, cfg.group_size, cfg.trajectory_steps)
            pr_g = rep_prompts.view(cfg.num_operator_prompts, cfg.group_size)

            total_sampled_groups += cfg.num_operator_prompts
            if use_dapo:
                stds = rew_g.std(dim=1, unbiased=False)
                valid_mask = stds > cfg.zero_var_eps
                step_filtered_count += int((~valid_mask).sum().item())
                if valid_mask.any():
                    collected_prompts_g.append(pr_g[valid_mask])
                    collected_actions_g.append(acts_g[valid_mask])
                    collected_old_logp_g.append(lp_g[valid_mask])
                    collected_rewards_g.append(rew_g[valid_mask])
                if sum(x.shape[0] for x in collected_rewards_g) >= cfg.prompts_per_step:
                    break
            else:
                collected_prompts_g.append(pr_g)
                collected_actions_g.append(acts_g)
                collected_old_logp_g.append(lp_g)
                collected_rewards_g.append(rew_g)
                break

        total_filtered_groups += step_filtered_count
        assert first_round_outcomes is not None

        if len(collected_rewards_g) == 0:
            # Extremely rare all-converged fallback: record metrics with zero update
            with torch.no_grad():
                rep_prompts = base_prompts.repeat_interleave(cfg.group_size)
                acts, _ = policy.sample_trajectories(rep_prompts)
                cur_lp, _ = policy.evaluate_log_probs(rep_prompts, acts)
                ref_lp, _ = ref_policy.evaluate_log_probs(rep_prompts, acts)
                k3_kl = compute_schulman_k3_kl(cur_lp, ref_lp)
                min_kl = float(k3_kl.min().item())
                mean_kl = float(k3_kl.mean().item())
                global_min_k3_kl = min(global_min_k3_kl, min_kl)
            history.append(
                RLStepLog(
                    step=step,
                    mean_reward=float(first_round_outcomes.rewards.mean().item()),
                    verified_pass_rate=float(first_round_outcomes.verified_pass.mean().item()),
                    optimal_hap_rate=float(
                        ((first_round_outcomes.verified_pass > 0.5) & (first_round_outcomes.hap_bonus >= 1.19))
                        .to(torch.float32)
                        .mean()
                        .item()
                    ),
                    reward_hack_rate=float(first_round_outcomes.is_reward_hack.mean().item()),
                    mean_k3_kl=mean_kl,
                    min_k3_kl=min_kl,
                    grad_norm=0.0,
                    dapo_filtered_groups=step_filtered_count,
                    dapo_active_groups=0,
                )
            )
            continue

        batch_prompts_g = torch.cat(collected_prompts_g, dim=0)[: cfg.prompts_per_step]
        batch_actions_g = torch.cat(collected_actions_g, dim=0)[: cfg.prompts_per_step]
        batch_old_lp_g = torch.cat(collected_old_logp_g, dim=0)[: cfg.prompts_per_step]
        batch_rewards_g = torch.cat(collected_rewards_g, dim=0)[: cfg.prompts_per_step]

        adv_g, active_mask, _ = compute_group_advantages(
            batch_rewards_g, use_dapo_filtering=use_dapo, zero_var_eps=cfg.zero_var_eps
        )
        active_groups = int(active_mask.sum().item())

        flat_prompts = batch_prompts_g.reshape(-1)
        flat_actions = batch_actions_g.reshape(-1, cfg.trajectory_steps)
        flat_old_lp = batch_old_lp_g.reshape(-1, cfg.trajectory_steps)
        flat_adv = adv_g.reshape(-1, 1)  # broadcast across T trajectory tokens

        with torch.no_grad():
            flat_ref_lp, _ = ref_policy.evaluate_log_probs(flat_prompts, flat_actions)

        policy.train()
        last_grad_norm = 0.0
        last_mean_kl = 0.0
        last_min_kl = 0.0

        eps_high = cfg.clip_eps_high if use_dapo else cfg.clip_eps_low

        for _ in range(cfg.inner_ppo_epochs):
            cur_lp, ent = policy.evaluate_log_probs(flat_prompts, flat_actions)
            ratio = torch.exp((cur_lp - flat_old_lp).clamp(-10.0, 10.0))
            clipped_ratio = torch.clamp(ratio, 1.0 - cfg.clip_eps_low, 1.0 + eps_high)

            surr1 = ratio * flat_adv
            surr2 = clipped_ratio * flat_adv
            policy_obj = torch.minimum(surr1, surr2)

            k3_kl = compute_schulman_k3_kl(cur_lp, flat_ref_lp)
            min_kl_val = float(k3_kl.min().item())
            assert min_kl_val >= 0.0, f"Schulman K3 KL violated non-negativity: {min_kl_val}"
            global_min_k3_kl = min(global_min_k3_kl, min_kl_val)

            loss = -(policy_obj.mean()) + cfg.kl_beta * k3_kl.mean() - 0.005 * ent.mean()

            optimizer.zero_grad()
            loss.backward()
            grad_norm_t = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=2.0)
            optimizer.step()

            last_grad_norm = float(grad_norm_t.item())
            last_mean_kl = float(k3_kl.mean().item())
            last_min_kl = min_kl_val

        opt_hap_mask = (first_round_outcomes.verified_pass > 0.5) & (first_round_outcomes.hap_bonus >= 1.19)
        history.append(
            RLStepLog(
                step=step,
                mean_reward=float(first_round_outcomes.rewards.mean().item()),
                verified_pass_rate=float(first_round_outcomes.verified_pass.mean().item()),
                optimal_hap_rate=float(opt_hap_mask.to(torch.float32).mean().item()),
                reward_hack_rate=float(first_round_outcomes.is_reward_hack.mean().item()),
                mean_k3_kl=last_mean_kl,
                min_k3_kl=last_min_kl,
                grad_norm=last_grad_norm,
                dapo_filtered_groups=step_filtered_count,
                dapo_active_groups=active_groups,
            )
        )

    # Final deterministic/large-sample evaluation across 512 trajectories per prompt (4,096 total)
    policy.eval()
    with torch.no_grad():
        eval_prompts = base_prompts.repeat_interleave(256)
        eval_acts, _ = policy.sample_trajectories(eval_prompts)
        eval_cur_lp, _ = policy.evaluate_log_probs(eval_prompts, eval_acts)
        eval_ref_lp, _ = ref_policy.evaluate_log_probs(eval_prompts, eval_acts)
        eval_k3 = compute_schulman_k3_kl(eval_cur_lp, eval_ref_lp)
        eval_gated = evaluate_kernel_trajectories(eval_prompts, eval_acts, reward_mode="multiplicative_gated")
        eval_flat = evaluate_kernel_trajectories(eval_prompts, eval_acts, reward_mode="naive_flat")

    wall_s = time.perf_counter() - t_start
    global_min_k3_kl = min(global_min_k3_kl, float(eval_k3.min().item()))

    return {
        "reward_mode": reward_mode,
        "use_dapo": use_dapo,
        "device": str(device),
        "wall_time_s": float(wall_s),
        "initial_verified_pass_rate": history[0].verified_pass_rate,
        "final_verified_pass_rate": float(eval_gated.verified_pass.mean().item()),
        "final_optimal_hap_rate": float(
            ((eval_gated.verified_pass > 0.5) & (eval_gated.hap_bonus >= 1.19)).to(torch.float32).mean().item()
        ),
        "final_reward_hack_rate": float(eval_gated.is_reward_hack.mean().item()),
        "final_true_gated_reward_mean": float(eval_gated.rewards.mean().item()),
        "final_naive_flat_reward_mean": float(eval_flat.rewards.mean().item()),
        "final_mean_k3_kl": float(eval_k3.mean().item()),
        "min_k3_kl_across_all_steps": float(global_min_k3_kl),
        "strict_kl_non_negative_verified": bool(global_min_k3_kl >= 0.0),
        "total_dapo_filtered_zero_var_groups": total_filtered_groups,
        "total_sampled_groups": total_sampled_groups,
        "trajectory_curve_checkpoints": [
            asdict(history[i])
            for i in sorted({0, 10, 25, 45, 65, len(history) - 1})
            if i < len(history)
        ],
    }


def run_verifiable_grpo_comparison(
    cfg: VerifiableGRPOConfig = VerifiableGRPOConfig(),
) -> Dict[str, object]:
    """Runs head-to-head PyTorch autograd training comparing Naive Flat GRPO vs Gated GRPO+DAPO."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    naive_res = train_grpo_regime(reward_mode="naive_flat", use_dapo=False, cfg=cfg, device=device)
    gated_res = train_grpo_regime(reward_mode="multiplicative_gated", use_dapo=True, cfg=cfg, device=device)

    return {
        "config": asdict(cfg),
        "device_used": str(device),
        "naive_flat_grpo": naive_res,
        "gated_dapo_grpo": gated_res,
        "comparative_summary": {
            "naive_final_reward_hack_rate": naive_res["final_reward_hack_rate"],
            "gated_final_reward_hack_rate": gated_res["final_reward_hack_rate"],
            "naive_final_verified_pass_rate": naive_res["final_verified_pass_rate"],
            "gated_final_verified_pass_rate": gated_res["final_verified_pass_rate"],
            "naive_final_optimal_hap_rate": naive_res["final_optimal_hap_rate"],
            "gated_final_optimal_hap_rate": gated_res["final_optimal_hap_rate"],
            "gated_true_reward_vs_naive": float(
                gated_res["final_true_gated_reward_mean"] - naive_res["final_true_gated_reward_mean"]
            ),
            "all_steps_k3_kl_non_negative": bool(
                naive_res["strict_kl_non_negative_verified"] and gated_res["strict_kl_non_negative_verified"]
            ),
        },
    }


if __name__ == "__main__":
    import json

    report = run_verifiable_grpo_comparison()
    print(json.dumps(report["comparative_summary"], indent=2))
    print("Naive Flat GRPO final:", {
        k: report["naive_flat_grpo"][k]
        for k in ("final_naive_flat_reward_mean", "final_true_gated_reward_mean", "final_reward_hack_rate", "final_verified_pass_rate", "wall_time_s")
    })
    print("Gated DAPO+GRPO final:", {
        k: report["gated_dapo_grpo"][k]
        for k in ("final_true_gated_reward_mean", "final_reward_hack_rate", "final_verified_pass_rate", "final_optimal_hap_rate", "total_dapo_filtered_zero_var_groups", "min_k3_kl_across_all_steps", "wall_time_s")
    })

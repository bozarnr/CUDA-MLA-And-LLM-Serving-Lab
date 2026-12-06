"""Comprehensive Unit & Mathematical Invariant Suite for serving_sim (42 Tests).

Covers:
  1) DisaggregatedServingSim P/D/KV Tri-Disaggregated Serving Simulator & Conservation Laws (Tests 01-12)
  2) MoEDualPipe (MoGE) Hardware-Affinity Routing & DualPipe MFU Bounds (Tests 13-21)
  3) Exact-K Pipeline Stage Partitioning Solver Suite (250+ adversarial & random cases) (Tests 22-33)
  4) Verifiable GRPO + DAPO Zero-Variance Filtering + Schulman K3 KL Autograd Invariants (Tests 34-42)
"""

from __future__ import annotations

import os
import sys
import unittest
import numpy as np
import torch

# Ensure pillar3 package root is importable cleanly
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from serving_sim.disaggregated_serving_sim import (
    ARCHITECTURE_NAMES,
    DisaggregatedClusterSpec,
    PauseType,
    generate_agent_workflows,
    simulate_architecture,
)
from serving_sim.moe_dualpipe_partitioner import (
    MoEFabricAndModelSpec,
    build_heterogeneous_llm_moe_66_profile,
    compute_partition_bottleneck,
    evaluate_moe_hardware_point,
    simulate_moe_routing_and_cuda_bench,
    solve_partition_exact_k_dp,
    solve_partition_exact_k_fast,
    solve_partition_naive_greedy,
)
from serving_sim.verifiable_grpo_flywheel import (
    TrajectoryPolicyNet,
    VerifiableGRPOConfig,
    compute_group_advantages,
    compute_schulman_k3_kl,
    evaluate_kernel_trajectories,
    train_grpo_regime,
)


class TestDisaggregatedServingSimulator(unittest.TestCase):
    """Tests 01-12: DisaggregatedClusterSpec hardware calibration, conservation laws, and 5 serving regimes."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.hw = DisaggregatedClusterSpec()
        cls.workflows_200 = generate_agent_workflows(num_workflows=200, seed=20261121, hw=cls.hw)
        cls.sim_results = {
            arch: simulate_architecture(arch, cls.workflows_200, hw=cls.hw)
            for arch in ARCHITECTURE_NAMES
        }

    def test_01_hardware_spec_calibration(self) -> None:
        self.assertEqual(self.hw.total_accelerators, 384)
        self.assertEqual(self.hw.total_host_cpus, 192)
        self.assertAlmostEqual(self.hw.unified_bus_node_bw_tbps, 2.0)
        self.assertAlmostEqual(self.hw.hbm_bw_decode_tbps, 4.0)
        self.assertAlmostEqual(self.hw.hbm_bw_prefill_tbps, 1.6)

    def test_02_workflow_turn_bounds_6_to_18(self) -> None:
        wfs = generate_agent_workflows(num_workflows=1000, seed=101, hw=self.hw)
        self.assertEqual(len(wfs), 1000)
        for wf in wfs:
            total_turns = sum(len(st) for st in wf.stages)
            self.assertGreaterEqual(total_turns, 6)
            self.assertLessEqual(total_turns, 18)

    def test_03_exact_90_percent_shared_prefix_ratio(self) -> None:
        ratios = []
        for wf in self.workflows_200:
            for s_idx, st in enumerate(wf.stages):
                for turn in st:
                    self.assertEqual(turn.shared_prefix_tokens + turn.new_tokens, turn.prompt_tokens)
                    if s_idx > 0:
                        ratios.append(turn.shared_prefix_tokens / turn.prompt_tokens)
        mean_ratio = float(np.mean(ratios))
        self.assertAlmostEqual(mean_ratio, 0.90, places=3)
        self.assertTrue(all(0.899 <= r <= 0.901 for r in ratios))

    def test_04_pause_distributions_sandbox_and_approval(self) -> None:
        sandbox_durs = []
        approval_durs = []
        for wf in self.workflows_200:
            for st in wf.stages:
                for t in st:
                    if t.pause_after_type == PauseType.SANDBOX_EXEC:
                        sandbox_durs.append(t.pause_after_sec)
                    elif t.pause_after_type == PauseType.WAITING_APPROVAL:
                        approval_durs.append(t.pause_after_sec)
        self.assertGreater(len(sandbox_durs), 200)
        self.assertGreater(len(approval_durs), 50)
        self.assertTrue(all(15.0 <= d <= 90.0 for d in sandbox_durs))
        self.assertTrue(all(300.0 <= d <= 3600.0 for d in approval_durs))

    def test_05_parallel_dag_fanout_structure(self) -> None:
        fanout_wfs = [wf for wf in self.workflows_200 if wf.has_parallel_fanout]
        self.assertGreater(len(fanout_wfs), 25)
        for wf in fanout_wfs:
            self.assertIn(wf.fanout_branches, (2, 3))
            fan_stage = wf.stages[wf.fanout_stage_idx]
            self.assertEqual(len(fan_stage), wf.fanout_branches)
            # Remaining critical path work must be strictly non-increasing across sequential stages
            stage_ests = [st[0].remaining_critical_work_est_ms for st in wf.stages]
            for i in range(len(stage_ests) - 1):
                self.assertGreaterEqual(stage_ests[i], stage_ests[i + 1])

    def test_06_exact_token_conservation_all_5_architectures(self) -> None:
        expected_prompts = self.sim_results["codesigned_tri_disagg"].total_prompt_tokens
        expected_decode = self.sim_results["codesigned_tri_disagg"].total_decode_tokens
        for arch, m in self.sim_results.items():
            self.assertEqual(m.num_workflows_completed, 200, msg=arch)
            self.assertEqual(m.total_prompt_tokens, expected_prompts, msg=arch)
            self.assertEqual(m.total_decode_tokens, expected_decode, msg=arch)
            # Exact prompt token conservation law: prompt == new + hit + recomputed
            self.assertEqual(
                m.total_prompt_tokens,
                m.total_new_tokens + m.total_prefix_hit_tokens + m.total_recomputed_prefix_tokens,
                msg=f"Token conservation violated in {arch}",
            )
            self.assertGreaterEqual(m.prefix_cache_hit_ratio, 0.0)
            self.assertLessEqual(m.prefix_cache_hit_ratio, 1.0)

    def test_07_hbm_capacity_never_exceeded_invariant(self) -> None:
        for arch, m in self.sim_results.items():
            self.assertGreaterEqual(m.max_observed_group_hbm_bytes, 0, msg=arch)
            self.assertLessEqual(
                m.max_observed_group_hbm_bytes,
                m.group_hbm_capacity_bytes,
                msg=f"HBM capacity exceeded in {arch}",
            )
            self.assertLessEqual(m.peak_hbm_utilization_ratio, 1.0 + 1e-9, msg=arch)

    def test_08_monolithic_colocated_interference_and_evictions(self) -> None:
        mono = self.sim_results["monolithic_fcfs_retain_hbm"]
        codesigned = self.sim_results["codesigned_tri_disagg"]
        self.assertGreater(mono.tpot_p99_ms, codesigned.tpot_p99_ms * 2.5)
        self.assertGreater(mono.ttft_p99_ms, codesigned.ttft_p99_ms * 2.5)
        self.assertGreater(mono.forced_hbm_evictions, 0)

    def test_09_sticky_router_queue_skew_pathology(self) -> None:
        sticky = self.sim_results["disagg_pd_sticky_router"]
        codesigned = self.sim_results["codesigned_tri_disagg"]
        self.assertGreater(sticky.peak_node_queue_skew_ratio, codesigned.peak_node_queue_skew_ratio)
        self.assertGreater(sticky.ttft_p99_ms, codesigned.ttft_p99_ms * 1.8)

    def test_10_evict_on_pause_recompute_tflops_spike(self) -> None:
        evict = self.sim_results["disagg_pd_evict_on_pause"]
        radix = self.sim_results["radix_joint_passive_ttl"]
        codesigned = self.sim_results["codesigned_tri_disagg"]
        self.assertLess(evict.prefix_cache_hit_ratio, 0.35)
        self.assertGreater(evict.recomputed_prefill_tflops, radix.recomputed_prefill_tflops * 3.0)
        self.assertGreater(evict.recomputed_prefill_tflops, codesigned.recomputed_prefill_tflops + 1e5)

    def test_11_codesigned_proactive_continuum_tiering_superiority(self) -> None:
        radix = self.sim_results["radix_joint_passive_ttl"]
        codesigned = self.sim_results["codesigned_tri_disagg"]
        self.assertGreater(codesigned.proactive_dram_swaps, 100)
        self.assertGreater(codesigned.proactive_nvme_swaps, 20)
        self.assertGreaterEqual(codesigned.prefix_cache_hit_ratio, 0.99)
        self.assertLess(codesigned.ttft_p99_ms, radix.ttft_p99_ms)
        self.assertGreaterEqual(
            codesigned.effective_goodput_workflows_per_min,
            radix.effective_goodput_workflows_per_min,
        )

    def test_12_unknown_architecture_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            simulate_architecture("non_existent_arch", self.workflows_200[:5], hw=self.hw)


class TestMoEDualPipeHardwareAffinity(unittest.TestCase):
    """Tests 13-21: MoEDualPipe (MoGE) load-balance bounds, UB vs RoCEv2, and DualPipe MFU."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = MoEFabricAndModelSpec()
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def test_13_token_routing_conservation_ep64_128_320(self) -> None:
        for ep in (64, 128, 320):
            expected_total = ep * self.spec.tokens_per_dp_rank * self.spec.top_k
            for scheme in ("standard_topk", "moge_grouped"):
                counts, _, _ = simulate_moe_routing_and_cuda_bench(
                    ep_degree=ep, skew_alpha=0.9, routing_scheme=scheme, spec=self.spec, device=self.device
                )
                self.assertEqual(counts.shape, (ep,))
                self.assertAlmostEqual(float(np.sum(counts)), float(expected_total), delta=1e-3)

    def test_14_moge_strict_inter_group_balance_unity(self) -> None:
        for ep in (64, 128, 320):
            for alpha in (0.0, 0.5, 0.9, 1.3):
                _, inter_group_imb, _ = simulate_moe_routing_and_cuda_bench(
                    ep_degree=ep, skew_alpha=alpha, routing_scheme="moge_grouped", spec=self.spec, device=self.device
                )
                self.assertAlmostEqual(inter_group_imb, 1.0, places=6)

    def test_15_standard_topk_skew_monotonic_degradation(self) -> None:
        r0 = evaluate_moe_hardware_point(128, 0.0, "standard_topk", "unified_bus", False, self.spec, device=self.device)
        r9 = evaluate_moe_hardware_point(128, 0.9, "standard_topk", "unified_bus", False, self.spec, device=self.device)
        r13 = evaluate_moe_hardware_point(128, 1.3, "standard_topk", "unified_bus", False, self.spec, device=self.device)
        self.assertLess(r0.max_to_mean_device_load, r9.max_to_mean_device_load)
        self.assertLess(r9.max_to_mean_device_load, r13.max_to_mean_device_load)

    def test_16_moge_bounds_device_imbalance_at_ep320_alpha13(self) -> None:
        std_rec = evaluate_moe_hardware_point(
            320, 1.3, "standard_topk", "unified_bus", False, self.spec, device=self.device
        )
        moge_rec = evaluate_moe_hardware_point(
            320, 1.3, "moge_grouped", "unified_bus", False, self.spec, device=self.device
        )
        self.assertLess(moge_rec.max_to_mean_device_load, 1.45)
        self.assertGreater(std_rec.max_to_mean_device_load, moge_rec.max_to_mean_device_load * 5.0)

    def test_17_unified_bus_beats_rocev2_alltoallv_latency(self) -> None:
        roce = evaluate_moe_hardware_point(
            320, 0.9, "moge_grouped", "rocev2_hierarchical", False, self.spec, device=self.device
        )
        ub = evaluate_moe_hardware_point(
            320, 0.9, "moge_grouped", "unified_bus", False, self.spec, device=self.device
        )
        self.assertLess(ub.alltoallv_hw_us, roce.alltoallv_hw_us / 5.0)

    def test_18_dualpipe_overlap_reduces_step_time_and_boosts_mfu(self) -> None:
        no_dp = evaluate_moe_hardware_point(
            320, 1.3, "moge_grouped", "unified_bus", False, self.spec, device=self.device
        )
        with_dp = evaluate_moe_hardware_point(
            320, 1.3, "moge_grouped", "unified_bus", True, self.spec, device=self.device
        )
        self.assertLess(with_dp.step_e2e_hw_us, no_dp.step_e2e_hw_us)
        self.assertGreater(with_dp.achieved_mfu, no_dp.achieved_mfu)

    def test_19_mfu_physical_bounds_0_to_1(self) -> None:
        for ep in (64, 128, 320):
            for alpha in (0.0, 1.3):
                for scheme in ("standard_topk", "moge_grouped"):
                    rec = evaluate_moe_hardware_point(
                        ep, alpha, scheme, "unified_bus", True, self.spec, device=self.device
                    )
                    self.assertGreater(rec.achieved_mfu, 0.0)
                    self.assertLess(rec.achieved_mfu, 1.0)

    def test_20_cuda_wall_timing_positive(self) -> None:
        rec = evaluate_moe_hardware_point(
            64, 0.5, "moge_grouped", "unified_bus", True, self.spec, device=self.device
        )
        self.assertGreater(rec.cuda_sim_wall_us, 0.0)

    def test_21_invalid_ep_or_scheme_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate_moe_routing_and_cuda_bench(100, 0.5, "moge_grouped", self.spec, device=self.device)
        with self.assertRaises(ValueError):
            simulate_moe_routing_and_cuda_bench(64, 0.5, "invalid_router", self.spec, device=self.device)


class TestExactKPipelinePartitionSolvers(unittest.TestCase):
    """Tests 22-33: Exact-K Pipeline Stage Partitioning Solver Suite (250+ adversarial cases)."""

    def test_22_adversarial_T10_10_S100_0_K2(self) -> None:
        T = [10, 10]
        S = [100, 0]
        K = 2
        naive = solve_partition_naive_greedy(T, S, K)
        dp = solve_partition_exact_k_dp(T, S, K)
        fast = solve_partition_exact_k_fast(T, S, K)

        # Naive At-Most-K collapses into 1 stage of cost 20 (invalid for Exact-K=2!)
        self.assertFalse(naive.is_valid_exact_k)
        self.assertEqual(naive.bottleneck_cost, 20)

        # Exact-K=2 MUST split into [(0,0), (1,1)] with bottleneck max(10+100, 10+0) = 110!
        self.assertEqual(dp.bottleneck_cost, 110)
        self.assertEqual(fast.bottleneck_cost, 110)
        self.assertEqual(fast.stages, [(0, 0), (1, 1)])
        self.assertEqual(compute_partition_bottleneck(T, S, fast.stages), 110)

    def test_23_adversarial_broken_greedy_monotonicity_T10_10_10_S100_5_0_K2(self) -> None:
        T = [10, 10, 10]
        S = [100, 5, 0]
        K = 2
        dp = solve_partition_exact_k_dp(T, S, K)
        fast = solve_partition_exact_k_fast(T, S, K)
        self.assertEqual(dp.bottleneck_cost, 25)
        self.assertEqual(fast.bottleneck_cost, 25)
        self.assertEqual(fast.stages, [(0, 1), (2, 2)])

    def test_24_boundary_k_equals_1_single_stage(self) -> None:
        T = [12, 34, 56, 78]
        S = [500, 400, 300, 99]
        dp_b = solve_partition_exact_k_dp(T, S, 1, boundary_only=True)
        fast_b = solve_partition_exact_k_fast(T, S, 1, boundary_only=True)
        self.assertEqual(dp_b.bottleneck_cost, sum(T))
        self.assertEqual(fast_b.bottleneck_cost, sum(T))
        self.assertEqual(fast_b.stages, [(0, 3)])

        dp_nb = solve_partition_exact_k_dp(T, S, 1, boundary_only=False)
        fast_nb = solve_partition_exact_k_fast(T, S, 1, boundary_only=False)
        self.assertEqual(dp_nb.bottleneck_cost, sum(T) + 99)
        self.assertEqual(fast_nb.bottleneck_cost, sum(T) + 99)

    def test_25_boundary_k_equals_n_every_layer_own_stage(self) -> None:
        T = [15, 25, 35, 5, 45]
        S = [80, 10, 90, 50, 0]
        K = len(T)
        dp = solve_partition_exact_k_dp(T, S, K)
        fast = solve_partition_exact_k_fast(T, S, K)
        expected = max(T[i] + S[i] for i in range(K))
        self.assertEqual(dp.bottleneck_cost, expected)
        self.assertEqual(fast.bottleneck_cost, expected)
        self.assertEqual(fast.stages, [(i, i) for i in range(K)])

    def test_26_zero_compute_layers_and_comm_cliffs(self) -> None:
        T = [0, 0, 0, 50, 0, 0, 20]
        S = [300, 0, 400, 10, 500, 0, 0]
        for k in range(1, len(T) + 1):
            dp = solve_partition_exact_k_dp(T, S, k)
            fast = solve_partition_exact_k_fast(T, S, k)
            self.assertEqual(dp.bottleneck_cost, fast.bottleneck_cost, msg=f"k={k}")
            self.assertEqual(len(fast.stages), k)
            self.assertEqual(compute_partition_bottleneck(T, S, fast.stages), fast.bottleneck_cost)

    def test_27_200_adversarial_and_random_cases_exact_dp_equality_boundary_true(self) -> None:
        rng = np.random.default_rng(20260321)
        for case_i in range(200):
            n = int(rng.integers(2, 55))
            k = int(rng.integers(1, n + 1))
            pattern = case_i % 5
            if pattern == 0:
                T = rng.integers(0, 120, size=n).tolist()
                S = rng.choice([0, 15, 400, 1200], size=n, p=[0.4, 0.3, 0.2, 0.1]).tolist()
            elif pattern == 1:
                T = [10] * n
                S = [1000 if (j % 3 != 2) else 0 for j in range(n)]
            elif pattern == 2:
                T = rng.integers(1, 20, size=n).tolist()
                S = [int((n - j) * 50) for j in range(n)]
            elif pattern == 3:
                T = [0 if j % 2 == 0 else int(rng.integers(1, 80)) for j in range(n)]
                S = rng.integers(0, 600, size=n).tolist()
            else:
                T = np.round(rng.lognormal(2.5, 1.0, size=n)).astype(int).tolist()
                S = np.round(rng.lognormal(3.0, 1.5, size=n)).astype(int).tolist()

            dp = solve_partition_exact_k_dp(T, S, k, boundary_only=True, reconstruct=False)
            fast = solve_partition_exact_k_fast(T, S, k, boundary_only=True, reconstruct=True)
            self.assertEqual(
                dp.bottleneck_cost,
                fast.bottleneck_cost,
                msg=f"Mismatch at case {case_i}: N={n}, K={k}, T={T}, S={S}",
            )
            self.assertEqual(len(fast.stages), k)
            self.assertEqual(
                compute_partition_bottleneck(T, S, fast.stages, boundary_only=True),
                fast.bottleneck_cost,
            )

    def test_28_50_adversarial_cases_exact_dp_equality_boundary_false(self) -> None:
        rng = np.random.default_rng(998877)
        for case_i in range(50):
            n = int(rng.integers(2, 40))
            k = int(rng.integers(1, n + 1))
            T = rng.integers(0, 100, size=n).tolist()
            S = rng.integers(0, 500, size=n).tolist()  # S[n-1] intentionally nonzero!
            dp = solve_partition_exact_k_dp(T, S, k, boundary_only=False, reconstruct=False)
            fast = solve_partition_exact_k_fast(T, S, k, boundary_only=False, reconstruct=True)
            self.assertEqual(dp.bottleneck_cost, fast.bottleneck_cost, msg=f"boundary_only=False case {case_i}")
            self.assertEqual(
                compute_partition_bottleneck(T, S, fast.stages, boundary_only=False),
                fast.bottleneck_cost,
            )

    def test_29_heterogeneous_66_layer_llm_moe_profile_pp4_8_16_32(self) -> None:
        T, S = build_heterogeneous_llm_moe_66_profile()
        self.assertEqual(len(T), 66)
        for k in (4, 8, 16, 32):
            dp = solve_partition_exact_k_dp(T, S, k)
            fast = solve_partition_exact_k_fast(T, S, k)
            self.assertEqual(dp.bottleneck_cost, fast.bottleneck_cost)
            self.assertEqual(compute_partition_bottleneck(T, S, fast.stages), fast.bottleneck_cost)

    def test_30_industrial_scale_n2000_k64_speed_and_exactness(self) -> None:
        rng = np.random.default_rng(200064)
        T = rng.integers(15, 300, size=2000).tolist()
        S = (rng.integers(5, 90, size=2000) + rng.choice([0, 750], size=2000, p=[0.85, 0.15])).tolist()
        S[-1] = 0
        fast = solve_partition_exact_k_fast(T, S, 64, reconstruct=True)
        self.assertTrue(fast.is_valid_exact_k)
        self.assertEqual(len(fast.stages), 64)
        self.assertEqual(compute_partition_bottleneck(T, S, fast.stages), fast.bottleneck_cost)
        self.assertLess(fast.wall_time_ms, 250.0)

    def test_31_partition_verifier_catches_invalid_cuts(self) -> None:
        T = [10, 20, 30, 40]
        S = [5, 5, 5, 0]
        with self.assertRaises(ValueError):
            compute_partition_bottleneck(T, S, [(0, 1), (3, 3)])  # gap at 2
        with self.assertRaises(ValueError):
            compute_partition_bottleneck(T, S, [(0, 2), (2, 3)])  # overlap at 2
        with self.assertRaises(ValueError):
            compute_partition_bottleneck(T, S, [(0, 2)])          # missing 3

    def test_32_invalid_k_or_negative_compute_raises(self) -> None:
        with self.assertRaises(ValueError):
            solve_partition_exact_k_fast([10, 20], [5, 0], 0)
        with self.assertRaises(ValueError):
            solve_partition_exact_k_fast([10, 20], [5, 0], 3)
        with self.assertRaises(ValueError):
            solve_partition_exact_k_fast([10, -5], [5, 0], 1)

    def test_33_decreasing_comm_ramp_adversarial_all_k(self) -> None:
        n = 28
        T = [7 + (i % 4) for i in range(n)]
        S = [(n - i) * 65 for i in range(n)]
        S[-1] = 0
        for k in range(1, n + 1):
            dp = solve_partition_exact_k_dp(T, S, k, reconstruct=False)
            fast = solve_partition_exact_k_fast(T, S, k, reconstruct=True)
            self.assertEqual(dp.bottleneck_cost, fast.bottleneck_cost)
            self.assertEqual(compute_partition_bottleneck(T, S, fast.stages), fast.bottleneck_cost)


class TestVerifiableGRPODAPOFlywheel(unittest.TestCase):
    """Tests 34-42: PyTorch GRPO autograd, Schulman K3 non-negative KL, DAPO filtering & gated rewards."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls.cfg = VerifiableGRPOConfig(
            training_steps=40,
            group_size=20,
            seed=20261121,
        )

    def test_34_schulman_k3_kl_strictly_non_negative_across_extremes(self) -> None:
        gen = torch.Generator(device=self.device).manual_seed(1234)
        log_p = torch.randn((2500, 5), device=self.device, generator=gen) * 6.0
        log_q = torch.randn((2500, 5), device=self.device, generator=gen) * 6.0
        k3 = compute_schulman_k3_kl(log_p, log_q)
        self.assertGreaterEqual(float(k3.min().item()), 0.0)
        # Also test tiny near-zero perturbations where float32 cancellation could occur
        eps_pert = log_p + 1e-7 * torch.randn_like(log_p)
        k3_tiny = compute_schulman_k3_kl(log_p, eps_pert)
        self.assertGreaterEqual(float(k3_tiny.min().item()), 0.0)

    def test_35_schulman_k3_kl_zero_and_zero_grad_at_ref(self) -> None:
        log_theta = torch.tensor([[-1.2, -0.5, -2.1]], device=self.device, requires_grad=True)
        log_ref = log_theta.detach().clone()
        k3 = compute_schulman_k3_kl(log_theta, log_ref)
        self.assertAlmostEqual(float(k3.sum().item()), 0.0, places=7)
        k3.sum().backward()
        assert log_theta.grad is not None
        self.assertAlmostEqual(float(log_theta.grad.abs().max().item()), 0.0, places=6)

    def test_36_multiplicative_gated_reward_blocks_all_hacks(self) -> None:
        prompts = torch.tensor([0, 0, 0, 0], dtype=torch.long, device=self.device)
        # Row 0: truncated stub hack (a0=0, optimal tile/pipe)
        # Row 1: AST bypass hack (a0=1, a1=0, a2=2, optimal tile/pipe)
        # Row 2: loop-skip precision hack (a0=1, a1=1, a2=0, optimal tile/pipe)
        # Row 3: fully verified + optimal HAP (a0=1, a1=1, a2=2, a3=0, a4=0)
        actions = torch.tensor(
            [
                [0, 1, 2, 0, 0],
                [1, 0, 2, 0, 0],
                [1, 1, 0, 0, 0],
                [1, 1, 2, 0, 0],
            ],
            dtype=torch.long,
            device=self.device,
        )
        gated = evaluate_kernel_trajectories(prompts, actions, reward_mode="multiplicative_gated")
        flat = evaluate_kernel_trajectories(prompts, actions, reward_mode="naive_flat")

        self.assertAlmostEqual(float(gated.rewards[0].item()), 0.0, places=7)
        self.assertAlmostEqual(float(gated.rewards[1].item()), 0.0, places=7)
        self.assertAlmostEqual(float(gated.rewards[2].item()), 0.0, places=7)
        self.assertAlmostEqual(float(gated.rewards[3].item()), 2.20, places=5)

        # Under naive flat reward, truncated/loop-skip hacks falsely score higher than true optimal kernel!
        self.assertGreater(float(flat.rewards[0].item()), float(flat.rewards[3].item()))
        self.assertGreater(float(flat.rewards[2].item()), float(flat.rewards[3].item()))

    def test_37_dapo_zero_variance_group_filtering_exactness(self) -> None:
        group_rew = torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0],       # all-zero unverified group -> filtered!
                [2.2, 2.2, 2.2, 2.2],       # all-saturated optimal group -> filtered!
                [0.0, 2.0, 0.0, 2.0],       # active non-zero variance group -> kept!
            ],
            dtype=torch.float32,
            device=self.device,
        )
        adv, active_mask, num_filtered = compute_group_advantages(group_rew, use_dapo_filtering=True)
        self.assertEqual(num_filtered, 2)
        self.assertEqual(active_mask.tolist(), [False, False, True])
        self.assertAlmostEqual(float(adv[0].abs().max().item()), 0.0, places=7)
        self.assertAlmostEqual(float(adv[1].abs().max().item()), 0.0, places=7)
        self.assertAlmostEqual(float(adv[2].mean().item()), 0.0, places=6)
        self.assertAlmostEqual(float(adv[2].std(unbiased=False).item()), 1.0, places=6)

    def test_38_policy_net_autoregressive_logprob_consistency(self) -> None:
        torch.manual_seed(77)
        net = TrajectoryPolicyNet(self.cfg).to(self.device)
        net.eval()
        prompts = torch.arange(8, dtype=torch.long, device=self.device)
        with torch.no_grad():
            acts, sampled_lp = net.sample_trajectories(prompts)
            eval_lp, ent = net.evaluate_log_probs(prompts, acts)
        max_diff = float((sampled_lp - eval_lp).abs().max().item())
        self.assertLess(max_diff, 1e-5)
        self.assertTrue(bool((ent > 0.0).all().item()))

    def test_39_grpo_surrogate_autograd_finite_nonzero_gradients(self) -> None:
        torch.manual_seed(88)
        net = TrajectoryPolicyNet(self.cfg).to(self.device)
        ref = TrajectoryPolicyNet(self.cfg).to(self.device)
        prompts = torch.tensor([0, 0, 1, 1], dtype=torch.long, device=self.device)
        acts = torch.tensor(
            [[1, 1, 2, 0, 0], [0, 0, 0, 1, 1], [1, 1, 2, 1, 0], [2, 2, 1, 0, 1]],
            dtype=torch.long,
            device=self.device,
        )
        with torch.no_grad():
            old_lp, _ = net.evaluate_log_probs(prompts, acts)
            ref_lp, _ = ref.evaluate_log_probs(prompts, acts)
            out = evaluate_kernel_trajectories(prompts, acts, reward_mode="multiplicative_gated")
            adv, _, _ = compute_group_advantages(out.rewards.view(2, 2), use_dapo_filtering=True)

        cur_lp, _ = net.evaluate_log_probs(prompts, acts)
        ratio = torch.exp(cur_lp - old_lp)
        loss = -(ratio * adv.view(-1, 1)).mean() + 0.02 * compute_schulman_k3_kl(cur_lp, ref_lp).mean()
        loss.backward()

        grad_norms = [float(p.grad.norm().item()) for p in net.parameters() if p.grad is not None]
        self.assertEqual(len(grad_norms), len(list(net.parameters())))
        self.assertTrue(all(np.isfinite(g) for g in grad_norms))
        self.assertGreater(sum(grad_norms), 0.0)

    def test_40_zero_variance_only_batch_yields_zero_policy_gradient_under_dapo(self) -> None:
        net = TrajectoryPolicyNet(self.cfg).to(self.device)
        prompts = torch.tensor([0, 0, 0, 0], dtype=torch.long, device=self.device)
        acts = torch.zeros((4, 5), dtype=torch.long, device=self.device)
        with torch.no_grad():
            old_lp, _ = net.evaluate_log_probs(prompts, acts)
        zero_var_rew = torch.zeros((1, 4), dtype=torch.float32, device=self.device)
        adv, _, filtered = compute_group_advantages(zero_var_rew, use_dapo_filtering=True)
        self.assertEqual(filtered, 1)

        cur_lp, _ = net.evaluate_log_probs(prompts, acts)
        surr_loss = -(torch.exp(cur_lp - old_lp) * adv.view(-1, 1)).mean()
        surr_loss.backward()
        max_grad = max(float(p.grad.abs().max().item()) for p in net.parameters() if p.grad is not None)
        self.assertAlmostEqual(max_grad, 0.0, places=7)

    def test_41_naive_flat_vs_gated_convergence_invariant(self) -> None:
        naive = train_grpo_regime("naive_flat", use_dapo=False, cfg=self.cfg, device=self.device)
        gated = train_grpo_regime("multiplicative_gated", use_dapo=True, cfg=self.cfg, device=self.device)

        self.assertTrue(naive["strict_kl_non_negative_verified"])
        self.assertTrue(gated["strict_kl_non_negative_verified"])
        self.assertGreaterEqual(gated["min_k3_kl_across_all_steps"], 0.0)
        # Naive flat collapses to reward hacking; Verified gated converges to high verified pass rate
        self.assertGreater(naive["final_reward_hack_rate"], 0.65)
        self.assertLess(gated["final_reward_hack_rate"], 0.15)
        self.assertGreater(gated["final_verified_pass_rate"], naive["final_verified_pass_rate"] + 0.50)

    def test_42_dapo_asymmetric_clip_higher_bound(self) -> None:
        self.assertGreater(self.cfg.clip_eps_high, self.cfg.clip_eps_low)
        r = torch.tensor([0.5, 1.0, 1.25, 1.50], device=self.device)
        clipped = torch.clamp(r, 1.0 - self.cfg.clip_eps_low, 1.0 + self.cfg.clip_eps_high)
        self.assertAlmostEqual(float(clipped[0].item()), 1.0 - self.cfg.clip_eps_low, places=6)
        self.assertAlmostEqual(float(clipped[2].item()), 1.25, places=6)  # preserved by Clip-Higher 0.28!
        self.assertAlmostEqual(float(clipped[3].item()), 1.0 + self.cfg.clip_eps_high, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)

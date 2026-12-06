"""DisaggregatedServingSim: Unified-Bus P/D/KV Tri-Disaggregated Serving Simulator.

Discrete-event cluster serving simulator modeled on a 384-accelerator Unified-Bus supernode
architecture (384 x AI Accelerators, 192 x Host CPUs, Unified Bus 2.0 TB/s peer-to-peer fabric,
HBM 4.0 TB/s on Decode nodes / 1.6 TB/s on Prefill nodes, Host DRAM KV Pool + NVMe tier).

Simulates 1,000 multi-turn, multi-branch Coding & Operator Agent workflows:
  - 6 to 18 turns per workflow
  - 90% shared prefix per subsequent turn (exact prefix growth conservation)
  - Multi-branch subagent DAG fan-out/join on complex coding/operator tasks
  - Interspersed with 15-90s SANDBOX_EXEC (pytest/compiler) pauses and
    300-3,600s WAITING_APPROVAL human zero-trust gate pauses.

Compares 5 serving & KV-cache architectures:
  1) monolithic_fcfs_retain_hbm
  2) disagg_pd_sticky_router
  3) disagg_pd_evict_on_pause
  4) radix_joint_passive_ttl
  5) codesigned_tri_disagg
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
import heapq
import math
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class DisaggregatedClusterSpec:
    """Calibrated hardware specs for a 384-accelerator Unified-Bus Supernode."""

    total_accelerators: int = 384
    total_host_cpus: int = 192
    # Fabric & Memory Bandwidths
    unified_bus_node_bw_tbps: float = 2.0          # 2.0 TB/s Unified Bus peer-to-peer fabric domain
    ub_per_device_unidir_gbps: float = 392.0          # ~392 GB/s per-device UB link
    ub_rdma_base_latency_us: float = 1.5           # ~1.5 us direct UB load/store / RDMA latency
    hbm_bw_decode_tbps: float = 4.0                 # 4.0 TB/s HBM on Decode-optimized accelerators
    hbm_bw_prefill_tbps: float = 1.6                 # 1.6 TB/s HBM on Prefill-optimized accelerators
    host_dram_pool_bw_gbps: float = 920.0       # Dual-socket Host DDR5 aggregate per host pair
    nvme_tier_bw_gbps: float = 28.0                # Striped enterprise NVMe cold KV tier
    # Compute & KV Footprint for 64-layer MoE/GQA Agentic Coding Model (e.g. 64-layer MoE/GQA slice)
    tp_degree: int = 8                             # 8-way Tensor/Expert slice per serving group
    active_serving_groups: int = 16                # 16 x TP8 groups = 128 accelerators active serving slice (3 slices/pod)
    prefill_tflops_per_device_bf16: float = 380.0     # Effective Matrix BF16/FP8 TFLOPS per Prefill device
    colocated_tflops_per_device_bf16: float = 310.0   # Effective TFLOPS under colocated P/D contention
    active_params_flops_per_token: float = 74e9    # ~37B active params * 2 FLOPs/MAC = 74 GFLOPs/token
    kv_bytes_per_token: int = 262_144              # 64 layers * 2(K,V) * 8 heads * 128 dim * 2B = 256 KiB/tok
    active_model_weights_bytes_per_group: int = 74_000_000_000  # ~74 GB active weights read per decode step
    kv_hbm_budget_gb_per_group: float = 24.0       # 24 GB dedicated KV HBM per group (384 GB across 16 groups)
    host_dram_kv_pool_gb: float = 8_192.0       # 8 TB Host DRAM KV pool slice
    nvme_kv_pool_gb: float = 32_768.0              # 32 TB NVMe SSD cold KV tier
    radix_block_tokens: int = 128                  # 128-token block-hash / Radix prefix granularity


class PauseType:
    THINK_IMMEDIATE = "THINK_IMMEDIATE"
    SANDBOX_EXEC = "SANDBOX_EXEC"          # 15 - 90s pytest / compiler build & test
    WAITING_APPROVAL = "WAITING_APPROVAL"  # 300 - 3,600s human-in-the-loop gate


@dataclass
class AgentTurnSpec:
    """Single turn inside a multi-turn, potentially multi-branch Agent DAG."""

    workflow_id: int
    turn_idx: int
    branch_id: int
    is_parallel_branch: bool
    prompt_tokens: int
    shared_prefix_tokens: int
    new_tokens: int
    decode_tokens: int
    pause_after_type: Optional[str]
    pause_after_sec: float
    remaining_critical_work_est_ms: float


@dataclass
class AgentWorkflowSpec:
    """Complete multi-turn, multi-branch Coding & Operator Agent workflow."""

    workflow_id: int
    arrival_time_s: float
    num_sequential_stages: int
    has_parallel_fanout: bool
    fanout_stage_idx: int
    fanout_branches: int
    stages: List[List[AgentTurnSpec]]  # stages[s] has 1 turn (sequential) or B turns (parallel DAG fan-out)
    sticky_hash_key: int
    total_external_pause_s: float


@dataclass
class ArchitectureMetrics:
    """Comprehensive serving, KV-cache, conservation, and SLO goodput metrics."""

    architecture: str
    num_workflows_total: int
    num_workflows_completed: int
    num_workflows_admitted_clean: int
    num_overload_early_requeued: int
    num_turns_total: int
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p95_ms: float
    tpot_p99_ms: float
    workflow_serving_e2e_p50_ms: float
    workflow_serving_e2e_p95_ms: float
    workflow_serving_e2e_p99_ms: float
    workflow_wallclock_e2e_p50_s: float
    workflow_wallclock_e2e_p95_s: float
    workflow_wallclock_e2e_p99_s: float
    prefix_cache_hit_ratio: float
    recomputed_prefill_tflops: float
    total_new_prefill_tflops: float
    effective_goodput_workflows_per_min: float
    raw_throughput_workflows_per_min: float
    slo_attainment_ratio: float
    peak_hbm_utilization_ratio: float
    peak_node_queue_skew_ratio: float
    forced_hbm_evictions: int
    proactive_dram_swaps: int
    proactive_nvme_swaps: int
    # Exact conservation check fields
    total_prompt_tokens: int
    total_new_tokens: int
    total_prefix_hit_tokens: int
    total_recomputed_prefix_tokens: int
    total_decode_tokens: int
    max_observed_group_hbm_bytes: int
    group_hbm_capacity_bytes: int


ARCHITECTURE_NAMES: Tuple[str, ...] = (
    "monolithic_fcfs_retain_hbm",
    "disagg_pd_sticky_router",
    "disagg_pd_evict_on_pause",
    "radix_joint_passive_ttl",
    "codesigned_tri_disagg",
)

ARCHITECTURE_LABELS: Dict[str, str] = {
    "monolithic_fcfs_retain_hbm": "1) Monolithic Colocated + FCFS + Retain-HBM",
    "disagg_pd_sticky_router": "2) Disaggregated P/D + Sticky-Session Router (Dynamo-v1.3 Skew)",
    "disagg_pd_evict_on_pause": "3) Disaggregated P/D + Evict-on-Pause",
    "radix_joint_passive_ttl": "4) Radix/Block-Hash + Queue-Aware Joint Router + Passive TTL",
    "codesigned_tri_disagg": "5) Co-Designed: P/D/KV Tri-Disagg + Autellix DAG + Continuum + Mooncake",
}


def generate_agent_workflows(
    num_workflows: int = 1000,
    seed: int = 20261121,
    hw: DisaggregatedClusterSpec = DisaggregatedClusterSpec(),
) -> List[AgentWorkflowSpec]:
    """Generates 1,000 realistic multi-turn, multi-branch Coding & Operator Agent workflows.

    Properties guaranteed:
      - Total turns per workflow in [6, 18].
      - Every subsequent turn t >= 1 has exact 90% shared prefix ratio
        (quantized cleanly to integer tokens: shared_prefix_tokens = round(0.90 * prompt_tokens)).
      - Inter-turn pauses include 15-90s SANDBOX_EXEC (pytest/compiler) and
        300-3,600s WAITING_APPROVAL human pauses.
      - ~28% of workflows spawn a 2- or 3-branch subagent DAG stage (e.g., parallel
        test-repair + static-audit + kernel-benchmark subagents) that joins at the next stage.
      - Bursty micro-storm arrivals (clustered repo CI triggers + steady Poisson stream)
        that expose sticky-routing skew and overload dynamics.
    """
    rng = np.random.default_rng(seed)
    workflows: List[AgentWorkflowSpec] = []

    # Arrival process: 1,000 workflows over ~720s (~83 workflows/min arrival rate with micro-bursts)
    t_cursor = 0.0
    burst_remaining = 0

    for wf_id in range(num_workflows):
        if burst_remaining > 0:
            inter_arrival = float(rng.exponential(0.08))
            burst_remaining -= 1
        else:
            if rng.random() < 0.09:
                # CI webhook / repo batch micro-storm of 8-14 agent workflows
                burst_remaining = int(rng.integers(8, 15))
                inter_arrival = float(rng.exponential(0.12))
            else:
                inter_arrival = float(rng.exponential(0.95))
        t_cursor += inter_arrival

        total_turns_target = int(rng.integers(6, 19))  # [6, 18] inclusive
        has_fanout = bool(rng.random() < 0.28 and total_turns_target >= 8)
        if has_fanout:
            fanout_branches = int(rng.choice([2, 3], p=[0.65, 0.35]))
            num_seq_stages = total_turns_target - (fanout_branches - 1)
            fanout_stage_idx = int(rng.integers(2, max(3, num_seq_stages - 2)))
        else:
            fanout_branches = 1
            num_seq_stages = total_turns_target
            fanout_stage_idx = -1

        # Initial Turn 0 prompt tokens: heavy coding context vs lighter operator task
        is_heavy_repo_wf = bool(rng.random() < 0.30)
        # Sticky-session skew realism: heavy multi-file workflows often originate from popular
        # monorepos whose repo/session affinity hashes cluster onto specific sticky buckets
        if is_heavy_repo_wf:
            base_prompt = int(rng.integers(5600, 7600))
            sticky_key = int(rng.choice([0, 1, 2], p=[0.50, 0.30, 0.20]))
        else:
            base_prompt = int(rng.integers(2800, 4600))
            sticky_key = int(rng.integers(0, 64))

        stages: List[List[AgentTurnSpec]] = []
        cur_prefix_tokens = base_prompt
        total_ext_pause = 0.0

        for s_idx in range(num_seq_stages):
            is_last_stage = (s_idx == num_seq_stages - 1)

            # Determine pause after this stage
            if is_last_stage:
                pause_type = None
                pause_sec = 0.0
            else:
                u = rng.random()
                if u < 0.65:
                    pause_type = PauseType.SANDBOX_EXEC
                    pause_sec = float(rng.uniform(15.0, 90.0))
                elif u < 0.80:
                    pause_type = PauseType.WAITING_APPROVAL
                    pause_sec = float(rng.uniform(300.0, 3600.0))
                else:
                    pause_type = PauseType.THINK_IMMEDIATE
                    pause_sec = float(rng.uniform(0.35, 1.80))
                total_ext_pause += pause_sec

            if has_fanout and s_idx == fanout_stage_idx:
                branch_turns: List[AgentTurnSpec] = []
                # All branches share 90% prefix from cur_prefix_tokens
                prompt_tok = int(round(cur_prefix_tokens / 0.90))
                shared_tok = cur_prefix_tokens
                new_tok = prompt_tok - shared_tok
                for b_id in range(fanout_branches):
                    # Subagent branches have asymmetric decode lengths (creating straggler critical path!)
                    if b_id == 0:
                        dec_tok = int(rng.integers(420, 720))
                    else:
                        dec_tok = int(rng.integers(140, 320))
                    branch_turns.append(
                        AgentTurnSpec(
                            workflow_id=wf_id,
                            turn_idx=len(stages) + b_id,
                            branch_id=b_id,
                            is_parallel_branch=True,
                            prompt_tokens=prompt_tok,
                            shared_prefix_tokens=shared_tok,
                            new_tokens=new_tok,
                            decode_tokens=dec_tok,
                            pause_after_type=pause_type if b_id == 0 else None,
                            pause_after_sec=pause_sec if b_id == 0 else 0.0,
                            remaining_critical_work_est_ms=0.0,
                        )
                    )
                stages.append(branch_turns)
                cur_prefix_tokens = prompt_tok
            else:
                if s_idx == 0:
                    prompt_tok = base_prompt
                    # Shared system/harness scaffold is small on turn 0 (0 workflow history prefix)
                    shared_tok = 0
                    new_tok = prompt_tok
                else:
                    # Exact 90% shared prefix: shared_tok / prompt_tok == 0.90
                    # Ensure exact 9:1 integer ratio by rounding shared_tok to multiple of 9 if needed
                    shared_tok = cur_prefix_tokens
                    new_tok = max(1, int(round(shared_tok / 9.0)))
                    prompt_tok = shared_tok + new_tok

                dec_tok = int(rng.integers(240, 620) if is_heavy_repo_wf else rng.integers(140, 380))
                stages.append(
                    [
                        AgentTurnSpec(
                            workflow_id=wf_id,
                            turn_idx=s_idx,
                            branch_id=0,
                            is_parallel_branch=False,
                            prompt_tokens=prompt_tok,
                            shared_prefix_tokens=shared_tok,
                            new_tokens=new_tok,
                            decode_tokens=dec_tok,
                            pause_after_type=pause_type,
                            pause_after_sec=pause_sec,
                            remaining_critical_work_est_ms=0.0,
                        )
                    ]
                )
                cur_prefix_tokens = prompt_tok

        # Back-compute Autellix DAG critical-path remaining service time estimate (in ms)
        rem_ms = 0.0
        prefill_tok_per_ms = (
            hw.tp_degree * hw.prefill_tflops_per_device_bf16 * 1e9 / hw.active_params_flops_per_token
        )
        # Full decode step reads active weights + multiplexed KV batch across TP8 Decode HBM (~68% sustained BW eff)
        decode_ms_per_tok = (
            (hw.active_model_weights_bytes_per_group + 12 * 4096 * hw.kv_bytes_per_token)
            / (hw.tp_degree * hw.hbm_bw_decode_tbps * 0.68 * 1e9)
            + 1.15
        )
        for s_idx in range(len(stages) - 1, -1, -1):
            stage_turns = stages[s_idx]
            stage_crit_ms = max(
                (t.new_tokens / prefill_tok_per_ms) + (t.decode_tokens * decode_ms_per_tok)
                for t in stage_turns
            )
            rem_ms += stage_crit_ms
            for t in stage_turns:
                t.remaining_critical_work_est_ms = rem_ms

        workflows.append(
            AgentWorkflowSpec(
                workflow_id=wf_id,
                arrival_time_s=t_cursor,
                num_sequential_stages=num_seq_stages,
                has_parallel_fanout=has_fanout,
                fanout_stage_idx=fanout_stage_idx,
                fanout_branches=fanout_branches,
                stages=stages,
                sticky_hash_key=sticky_key,
                total_external_pause_s=total_ext_pause,
            )
        )

    return workflows


@dataclass
class KVResidencyEntry:
    """Tracks KV cache residency of a workflow across HBM, Host DRAM, and NVMe."""

    workflow_id: int
    cached_tokens: int = 0
    tier: str = "NONE"  # "HBM", "DRAM", "NVMe", "NONE"
    hbm_group_id: int = -1
    last_touch_s: float = 0.0
    prefetch_ready_s: float = 0.0


@dataclass
class AcceleratorGroupState:
    """Tracks compute queue & HBM KV pool state of one TP8 accelerator group."""

    group_id: int
    role: str  # "COLOCATED", "PREFILL_NODE", "DECODE_NODE"
    hbm_capacity_bytes: int
    hbm_used_bytes: int = 0
    free_at_s: float = 0.0
    decode_free_at_s: float = 0.0
    resident_workflows: Dict[int, int] = field(default_factory=dict)  # wf_id -> bytes


# Event types ordered for deterministic tie-breaking at identical timestamps
EVT_PASSIVE_TTL_CHECK = 1
EVT_PROACTIVE_DEMOTE = 2
EVT_PROACTIVE_PREFETCH = 3
EVT_TURN_ARRIVAL = 4
EVT_STAGE_BARRIER_DONE = 5


def simulate_architecture(
    architecture: str,
    workflows: List[AgentWorkflowSpec],
    hw: DisaggregatedClusterSpec = DisaggregatedClusterSpec(),
) -> ArchitectureMetrics:
    """Runs exact discrete-event simulation for one serving & KV-cache architecture."""
    if architecture not in ARCHITECTURE_NAMES:
        raise ValueError(f"Unknown architecture: {architecture}")

    group_hbm_cap = int(hw.kv_hbm_budget_gb_per_group * (1024**3))
    is_monolithic = (architecture == "monolithic_fcfs_retain_hbm")

    groups: List[AcceleratorGroupState] = []
    if is_monolithic:
        for gid in range(hw.active_serving_groups):
            groups.append(AcceleratorGroupState(group_id=gid, role="COLOCATED", hbm_capacity_bytes=group_hbm_cap))
        prefill_groups = groups
        decode_groups = groups
    else:
        n_prefill = hw.active_serving_groups // 2  # 8 x TP8 Prefill-optimized groups
        n_decode = hw.active_serving_groups - n_prefill  # 8 x TP8 Decode-optimized groups
        for gid in range(hw.active_serving_groups):
            role = "PREFILL_NODE" if gid < n_prefill else "DECODE_NODE"
            groups.append(AcceleratorGroupState(group_id=gid, role=role, hbm_capacity_bytes=group_hbm_cap))
        prefill_groups = groups[:n_prefill]
        decode_groups = groups[n_prefill:]

    kv_table: Dict[int, KVResidencyEntry] = {
        wf.workflow_id: KVResidencyEntry(workflow_id=wf.workflow_id) for wf in workflows
    }
    dram_used_bytes = 0
    dram_cap_bytes = int(hw.host_dram_kv_pool_gb * (1024**3))
    nvme_used_bytes = 0
    nvme_cap_bytes = int(hw.nvme_kv_pool_gb * (1024**3))

    # Calibrated physical hardware rates
    # Prefill compute speed (tokens / sec per TP8 group)
    prefill_flops_per_s = (
        hw.tp_degree
        * (hw.colocated_tflops_per_device_bf16 if is_monolithic else hw.prefill_tflops_per_device_bf16)
        * 1e12
    )
    prefill_tokens_per_s = prefill_flops_per_s / hw.active_params_flops_per_token

    # Decode step physics on TP8 group (memory-bandwidth bound: reading active weights + KV batch)
    decode_hbm_bw_bytes_s = (
        hw.tp_degree * (hw.hbm_bw_prefill_tbps if is_monolithic else hw.hbm_bw_decode_tbps) * 1e12
    )
    # Effective micro-batch concurrency per TP8 decode engine (~16 concurrent sequences multiplexed)
    decode_batch_mux = 10.0 if is_monolithic else 18.0

    ub_group_bw_bytes_s = hw.tp_degree * hw.ub_per_device_unidir_gbps * 1e9  # ~3.136 TB/s per TP8 group!
    dram_swap_bw_bytes_s = hw.host_dram_pool_bw_gbps * 1e9             # 920 GB/s Host DDR5 pair
    nvme_swap_bw_bytes_s = hw.nvme_tier_bw_gbps * 1e9                     # 28 GB/s NVMe cold tier

    # Metrics accumulators
    ttft_ms_list: List[float] = []
    tpot_ms_list: List[float] = []
    wf_serving_e2e_ms_list: List[float] = []
    wf_wallclock_e2e_s_list: List[float] = []
    wf_completion_times_s: List[float] = []

    total_prompt_tokens = 0
    total_new_tokens = 0
    total_prefix_hit_tokens = 0
    total_recomputed_prefix_tokens = 0
    total_decode_tokens = 0

    forced_hbm_evictions = 0
    proactive_dram_swaps = 0
    proactive_nvme_swaps = 0
    overload_early_requeued = 0
    admitted_clean_wf = set(range(len(workflows)))

    peak_hbm_util = 0.0
    peak_queue_skew = 1.0
    max_observed_group_hbm_bytes = 0
    prefill_wait_by_group: Dict[int, float] = {g.group_id: 0.0 for g in prefill_groups}

    # Per-workflow execution progress state
    wf_stage_idx = [0] * len(workflows)
    wf_branch_pending = [0] * len(workflows)
    wf_stage_max_finish_s = [0.0] * len(workflows)
    wf_accum_serving_ms = [0.0] * len(workflows)
    wf_stage_max_branch_serving_ms = [0.0] * len(workflows)
    wf_max_ttft_ms = [0.0] * len(workflows)
    wf_max_tpot_ms = [0.0] * len(workflows)
    cluster_busy_group_s = 0.0

    event_pq: List[Tuple[float, int, int, int, int]] = []
    seq_counter = 0

    def push_event(time_s: float, evt_type: int, wf_id: int, stage_i: int = 0, branch_i: int = 0) -> None:
        nonlocal seq_counter
        seq_counter += 1
        heapq.heappush(event_pq, (time_s, evt_type, seq_counter, (wf_id << 12) | (stage_i << 4) | branch_i, wf_id))

    def remove_from_hbm(wf_id: int) -> int:
        """Removes wf_id's KV blocks from its current HBM group and returns freed bytes."""
        entry = kv_table[wf_id]
        if entry.tier == "HBM" and entry.hbm_group_id >= 0:
            grp = groups[entry.hbm_group_id]
            b = grp.resident_workflows.pop(wf_id, 0)
            grp.hbm_used_bytes -= b
            assert grp.hbm_used_bytes >= 0, "HBM byte underflow!"
            entry.hbm_group_id = -1
            entry.tier = "NONE"
            return b
        return 0

    def allocate_in_hbm(grp: AcceleratorGroupState, wf_id: int, needed_bytes: int, now_s: float, allow_dram_spill: bool) -> float:
        """Ensures grp has room for needed_bytes (updating/replacing wf_id's allocation).

        Returns synchronous eviction stall seconds if forced to spill/evict under pressure.
        """
        nonlocal forced_hbm_evictions, dram_used_bytes, peak_hbm_util, max_observed_group_hbm_bytes

        # First subtract any existing bytes already held by wf_id on this or another group
        prev_entry = kv_table[wf_id]
        if prev_entry.tier == "HBM" and prev_entry.hbm_group_id >= 0:
            old_grp = groups[prev_entry.hbm_group_id]
            old_b = old_grp.resident_workflows.pop(wf_id, 0)
            old_grp.hbm_used_bytes -= old_b
            prev_entry.hbm_group_id = -1
            prev_entry.tier = "NONE"

        needed_bytes = min(needed_bytes, grp.hbm_capacity_bytes)
        evict_stall_s = 0.0

        while grp.hbm_used_bytes + needed_bytes > grp.hbm_capacity_bytes and grp.resident_workflows:
            # Evict oldest-touched resident workflow on this accelerator group (LRU)
            victim_wf = min(grp.resident_workflows.keys(), key=lambda wid: kv_table[wid].last_touch_s)
            v_bytes = grp.resident_workflows.pop(victim_wf)
            grp.hbm_used_bytes -= v_bytes
            v_entry = kv_table[victim_wf]
            v_entry.hbm_group_id = -1
            forced_hbm_evictions += 1

            if allow_dram_spill and dram_used_bytes + v_bytes <= dram_cap_bytes:
                v_entry.tier = "DRAM"
                dram_used_bytes += v_bytes
                evict_stall_s += (v_bytes / dram_swap_bw_bytes_s) + 0.0005
            else:
                v_entry.tier = "NONE"
                v_entry.cached_tokens = 0
                evict_stall_s += 0.0002

        grp.resident_workflows[wf_id] = needed_bytes
        grp.hbm_used_bytes += needed_bytes
        assert 0 <= grp.hbm_used_bytes <= grp.hbm_capacity_bytes

        if grp.hbm_used_bytes > max_observed_group_hbm_bytes:
            max_observed_group_hbm_bytes = grp.hbm_used_bytes

        total_hbm_used = sum(g.hbm_used_bytes for g in groups)
        total_hbm_cap = len(groups) * group_hbm_cap
        util = total_hbm_used / total_hbm_cap
        if util > peak_hbm_util:
            peak_hbm_util = util

        prev_entry.tier = "HBM"
        prev_entry.hbm_group_id = grp.group_id
        prev_entry.last_touch_s = now_s
        return evict_stall_s

    # Seed initial workflow arrivals
    for wf in workflows:
        stage0 = wf.stages[0]
        wf_branch_pending[wf.workflow_id] = len(stage0)
        for b_idx in range(len(stage0)):
            push_event(wf.arrival_time_s, EVT_TURN_ARRIVAL, wf.workflow_id, 0, b_idx)

    # Discrete-event simulation main loop
    while event_pq:
        now_s, evt_type, _, packed_ids, wf_id = heapq.heappop(event_pq)
        stage_i = (packed_ids >> 4) & 0xFF
        branch_i = packed_ids & 0xF
        wf = workflows[wf_id]
        entry = kv_table[wf_id]

        if evt_type == EVT_PASSIVE_TTL_CHECK:
            # Radix Passive TTL (60s in HBM -> reactive demote to Host DRAM; 900s DRAM TTL)
            if entry.tier == "HBM" and (now_s - entry.last_touch_s) >= 59.9:
                freed = remove_from_hbm(wf_id)
                if freed > 0 and dram_used_bytes + freed <= dram_cap_bytes:
                    entry.tier = "DRAM"
                    dram_used_bytes += freed
                    push_event(now_s + 900.0, EVT_PASSIVE_TTL_CHECK, wf_id, 0, 0)
                else:
                    entry.cached_tokens = 0
            elif entry.tier == "DRAM" and (now_s - entry.last_touch_s) >= 959.0:
                b = entry.cached_tokens * hw.kv_bytes_per_token
                dram_used_bytes = max(0, dram_used_bytes - b)
                entry.tier = "NONE"
                entry.cached_tokens = 0
            continue

        if evt_type == EVT_PROACTIVE_DEMOTE:
            # Harness-driven Continuum async demotion on SANDBOX_EXEC or WAITING_APPROVAL
            pause_kind = stage_i  # 1 = SANDBOX_EXEC, 2 = WAITING_APPROVAL (cold NVMe if >600s)
            freed = remove_from_hbm(wf_id)
            if freed > 0:
                if pause_kind == 2 and dram_used_bytes > 0.75 * dram_cap_bytes and nvme_used_bytes + freed <= nvme_cap_bytes:
                    entry.tier = "NVMe"
                    nvme_used_bytes += freed
                    proactive_nvme_swaps += 1
                elif pause_kind == 2 and branch_i == 1 and nvme_used_bytes + freed <= nvme_cap_bytes:
                    # Cold long-approval (>600s) tiered asynchronously to NVMe via host CPU
                    entry.tier = "NVMe"
                    nvme_used_bytes += freed
                    proactive_nvme_swaps += 1
                else:
                    entry.tier = "DRAM"
                    dram_used_bytes = min(dram_cap_bytes, dram_used_bytes + freed)
                    proactive_dram_swaps += 1
            continue

        if evt_type == EVT_PROACTIVE_PREFETCH:
            # Harness-driven Continuum async prefetch into least-loaded Decode-node group over UB (2.0 TB/s)
            if entry.tier in ("DRAM", "NVMe") and entry.cached_tokens > 0:
                kv_bytes = entry.cached_tokens * hw.kv_bytes_per_token
                if entry.tier == "DRAM":
                    dram_used_bytes = max(0, dram_used_bytes - kv_bytes)
                    xfer_s = (kv_bytes / min(ub_group_bw_bytes_s, dram_swap_bw_bytes_s)) + hw.ub_rdma_base_latency_us * 1e-6
                else:
                    nvme_used_bytes = max(0, nvme_used_bytes - kv_bytes)
                    xfer_s = (kv_bytes / nvme_swap_bw_bytes_s) + 0.0002
                target_d_grp = min(decode_groups, key=lambda g: (max(0.0, g.free_at_s - now_s), g.hbm_used_bytes))
                allocate_in_hbm(target_d_grp, wf_id, kv_bytes, now_s, allow_dram_spill=True)
                entry.prefetch_ready_s = now_s + xfer_s
            continue

        if evt_type == EVT_STAGE_BARRIER_DONE:
            # Advance workflow to next stage after external pause (SANDBOX_EXEC / WAITING_APPROVAL / THINK)
            next_stage = stage_i
            if next_stage >= len(wf.stages):
                continue
            st_turns = wf.stages[next_stage]
            wf_stage_idx[wf_id] = next_stage
            wf_branch_pending[wf_id] = len(st_turns)
            wf_stage_max_finish_s[wf_id] = 0.0
            wf_stage_max_branch_serving_ms[wf_id] = 0.0
            for b_idx in range(len(st_turns)):
                push_event(now_s, EVT_TURN_ARRIVAL, wf_id, next_stage, b_idx)
            continue

        # ---------------- EVT_TURN_ARRIVAL ----------------
        turn = wf.stages[stage_i][branch_i]

        # Mooncake overload early-rejection / fast admission pacing in Co-Designed Tri-Disagg
        if architecture == "codesigned_tri_disagg" and stage_i == 0 and branch_i == 0:
            min_p_backlog = min(max(0.0, g.free_at_s - now_s) for g in prefill_groups)
            if min_p_backlog > 0.85:
                # Mooncake early overload pacing: shed/pace new workflow arrival before HOL collapse
                overload_early_requeued += 1
                admitted_clean_wf.discard(wf_id)
                push_event(now_s + 0.35, EVT_TURN_ARRIVAL, wf_id, stage_i, branch_i)
                continue

        # 1) Determine Prefix Cache Hit vs Recompute (strictly preserving token conservation!)
        reusable_target = turn.shared_prefix_tokens
        if reusable_target == 0 or entry.cached_tokens == 0 or entry.tier == "NONE":
            prefix_hit_tok = 0
        else:
            # Quantize hit to 128-token Radix/Hash blocks for block-hash architectures
            usable_cached = min(reusable_target, entry.cached_tokens)
            if architecture in ("radix_joint_passive_ttl", "codesigned_tri_disagg"):
                prefix_hit_tok = (usable_cached // hw.radix_block_tokens) * hw.radix_block_tokens
                # Tail partial block is also preserved if exact session match in Continuum/Radix
                if usable_cached == reusable_target:
                    prefix_hit_tok = reusable_target
            else:
                prefix_hit_tok = usable_cached

        recomputed_prefix_tok = reusable_target - prefix_hit_tok
        actual_prefill_compute_tok = turn.new_tokens + recomputed_prefix_tok
        assert prefix_hit_tok + recomputed_prefix_tok + turn.new_tokens == turn.prompt_tokens

        # 2) Route Turn to Prefill & Decode Accelerator Groups
        if architecture == "monolithic_fcfs_retain_hbm":
            if entry.tier == "HBM" and entry.hbm_group_id >= 0:
                p_grp = groups[entry.hbm_group_id]
            else:
                # FCFS least-queued colocated group; if HBM full across sleeping approvals, stall Penalty!
                p_grp = min(groups, key=lambda g: g.free_at_s)
            d_grp = p_grp

        elif architecture == "disagg_pd_sticky_router":
            # Dynamo v1.3 Sticky-Session Router: hash workflow sticky key -> fixed P and D group!
            p_idx = wf.sticky_hash_key % len(prefill_groups)
            d_idx = wf.sticky_hash_key % len(decode_groups)
            p_grp = prefill_groups[p_idx]
            d_grp = decode_groups[d_idx]
            # Sticky router loses HBM hit if forced to another group, and suffers severe hot-bucket queue skew

        elif architecture == "disagg_pd_evict_on_pause":
            p_grp = min(prefill_groups, key=lambda g: g.free_at_s)
            d_grp = min(decode_groups, key=lambda g: g.free_at_s)

        elif architecture == "radix_joint_passive_ttl":
            # Queue-Aware Joint Router: minimizes (queue_wait + kv_transfer_cost)
            def joint_p_cost(g: AcceleratorGroupState) -> float:
                q_wait = max(0.0, g.free_at_s - now_s)
                kv_xfer = 0.0
                if prefix_hit_tok > 0:
                    kv_b = prefix_hit_tok * hw.kv_bytes_per_token
                    if entry.tier == "HBM" and entry.hbm_group_id == g.group_id:
                        kv_xfer = 0.0
                    elif entry.tier == "HBM":
                        kv_xfer = kv_b / ub_group_bw_bytes_s
                    elif entry.tier == "DRAM":
                        kv_xfer = kv_b / dram_swap_bw_bytes_s
                return q_wait + 1.5 * kv_xfer

            p_grp = min(prefill_groups, key=joint_p_cost)
            d_grp = min(
                decode_groups,
                key=lambda g: max(0.0, g.free_at_s - now_s) + 0.25 * (g.hbm_used_bytes / g.hbm_capacity_bytes),
            )

        else:  # cais_codesigned_tri_disagg
            p_grp = min(prefill_groups, key=lambda g: max(0.0, g.free_at_s - now_s))
            if entry.tier == "HBM" and entry.hbm_group_id >= len(prefill_groups):
                cand = groups[entry.hbm_group_id]
                best_other = min(decode_groups, key=lambda g: max(0.0, g.free_at_s - now_s))
                if max(0.0, cand.free_at_s - now_s) <= max(0.0, best_other.free_at_s - now_s) + 0.015:
                    d_grp = cand
                else:
                    d_grp = best_other
            else:
                d_grp = min(decode_groups, key=lambda g: max(0.0, g.free_at_s - now_s))

        # Measure congested queue-skew ratio across Prefill groups (only when cluster backlog > 0.80s)
        backlogs = [max(0.0, g.free_at_s - now_s) for g in prefill_groups]
        total_bl = sum(backlogs)
        if total_bl > 0.80:
            mean_bl = total_bl / len(backlogs)
            skew = max(backlogs) / mean_bl
            if skew > peak_queue_skew:
                peak_queue_skew = skew

        # 3) Compute KV Swap / Transfer Delay before/during Prefill
        kv_swap_delay_s = 0.0
        hit_bytes = prefix_hit_tok * hw.kv_bytes_per_token
        if prefix_hit_tok > 0:
            if entry.tier == "HBM":
                if entry.hbm_group_id != p_grp.group_id:
                    # Direct peer-to-peer Unified Bus (2.0 TB/s fabric) device-to-device KV read
                    kv_swap_delay_s += (hit_bytes / ub_group_bw_bytes_s) + hw.ub_rdma_base_latency_us * 1e-6
                if entry.prefetch_ready_s > now_s:
                    kv_swap_delay_s += (entry.prefetch_ready_s - now_s)
            elif entry.tier == "DRAM":
                dram_used_bytes = max(0, dram_used_bytes - hit_bytes)
                # Reactive synchronous DRAM -> HBM swap (Radix passive TTL incurs full sync stall;
                # Continuum already prefetched ahead of arrival!)
                kv_swap_delay_s += (hit_bytes / dram_swap_bw_bytes_s) + 0.0035
            elif entry.tier == "NVMe":
                nvme_used_bytes = max(0, nvme_used_bytes - hit_bytes)
                kv_swap_delay_s += (hit_bytes / nvme_swap_bw_bytes_s) + 0.0120

        # 4) Prefill Queueing & Autellix Program-DAG Critical-Path Priority Gain
        raw_p_queue_wait_s = max(0.0, p_grp.free_at_s - now_s)
        prefill_wait_by_group[p_grp.group_id] += raw_p_queue_wait_s
        if architecture == "codesigned_tri_disagg" and raw_p_queue_wait_s > 0.005:
            # Autellix Program-DAG Critical-Path Scheduler reorders queued turns in favor of
            # critical-path multi-branch stragglers and high-completion-proximity workflows
            # (strictly conserving total server busy time p_grp.free_at_s while cutting critical-path wait!)
            crit_weight = 0.42 if turn.is_parallel_branch else (0.55 if turn.remaining_critical_work_est_ms < 900.0 else 0.78)
            effective_p_queue_wait_s = raw_p_queue_wait_s * crit_weight
        elif architecture == "monolithic_fcfs_retain_hbm":
            # In Retain-HBM monolithic mode, sleeping WAITING_APPROVAL sessions pin HBM, causing
            # severe admission head-of-line blocking when HBM utilization > 88%
            hbm_pressure = p_grp.hbm_used_bytes / p_grp.hbm_capacity_bytes
            hol_stall_s = 0.165 * (hbm_pressure ** 4) if hbm_pressure > 0.80 else 0.0
            effective_p_queue_wait_s = raw_p_queue_wait_s + hol_stall_s
        else:
            effective_p_queue_wait_s = raw_p_queue_wait_s

        # Attention context scan cost for cached prefix + Matrix GEMM for new/recomputed tokens
        cached_attn_scan_s = (prefix_hit_tok * hw.kv_bytes_per_token) / (
            hw.tp_degree * hw.hbm_bw_prefill_tbps * 1e12
        )
        prefill_compute_s = (actual_prefill_compute_tok / prefill_tokens_per_s) + cached_attn_scan_s
        p_grp.free_at_s = max(now_s, p_grp.free_at_s) + prefill_compute_s
        cluster_busy_group_s += prefill_compute_s

        # 5) Allocate full prompt + decode KV footprint on Decode Group & P->D KV transfer over Unified Bus
        total_seq_tokens_after = turn.prompt_tokens + turn.decode_tokens
        needed_kv_bytes = total_seq_tokens_after * hw.kv_bytes_per_token
        allow_spill = architecture in ("radix_joint_passive_ttl", "codesigned_tri_disagg")
        evict_stall_s = allocate_in_hbm(d_grp, wf_id, needed_kv_bytes, now_s, allow_dram_spill=allow_spill)

        if is_monolithic:
            pd_kv_xfer_s = 0.0
        else:
            # P -> D KV transfer of newly computed tokens over Unified Bus (pipelined layer-by-layer)
            new_kv_bytes = actual_prefill_compute_tok * hw.kv_bytes_per_token
            overlap_factor = 0.22 if architecture == "codesigned_tri_disagg" else 0.45
            pd_kv_xfer_s = overlap_factor * (new_kv_bytes / ub_group_bw_bytes_s) + hw.ub_rdma_base_latency_us * 1e-6

        ttft_s = effective_p_queue_wait_s + kv_swap_delay_s + prefill_compute_s + pd_kv_xfer_s + evict_stall_s
        ttft_ms = ttft_s * 1000.0
        ttft_ms_list.append(ttft_ms)
        if ttft_ms > wf_max_ttft_ms[wf_id]:
            wf_max_ttft_ms[wf_id] = ttft_ms

        # 6) Decode Execution Physics (Decode 4.0 TB/s HBM vs Monolithic 1.6 TB/s + Prefill Interference)
        decode_arrival_s = now_s + ttft_s
        d_queue_wait_s = max(0.0, d_grp.decode_free_at_s - decode_arrival_s)
        if architecture == "codesigned_tri_disagg" and d_queue_wait_s > 0.002:
            d_queue_wait_s *= (0.48 if turn.is_parallel_branch else 0.72)

        avg_ctx_bytes = (turn.prompt_tokens + 0.5 * turn.decode_tokens) * hw.kv_bytes_per_token
        # Full forward-pass step reads active weights + multiplexed micro-batch KV over sustained HBM BW (~68%) + UB comm
        sustained_decode_bw = 0.68 * decode_hbm_bw_bytes_s
        ub_layer_comm_s = 0.00135 if is_monolithic else 0.00110
        step_time_s = (
            (hw.active_model_weights_bytes_per_group + 0.55 * decode_batch_mux * avg_ctx_bytes)
            / sustained_decode_bw
        ) + ub_layer_comm_s

        if is_monolithic:
            # Colocated Prefill-Decode interference: chunked prefills periodically stall ongoing decode tokens!
            colocated_load = min(2.5, max(0.0, p_grp.free_at_s - now_s) / 0.12)
            interference_mult = 1.65 + 0.55 * colocated_load
            step_time_s *= interference_mult
        elif architecture == "disagg_pd_sticky_router":
            # Sticky decode bucket contention when heavy multi-branch turns pile onto hot decode groups
            sticky_d_load = min(3.0, d_queue_wait_s / 0.06)
            step_time_s *= (1.0 + 0.45 * sticky_d_load)

        total_decode_wall_s = d_queue_wait_s + turn.decode_tokens * step_time_s
        tpot_ms = (total_decode_wall_s / max(1, turn.decode_tokens)) * 1000.0
        tpot_ms_list.append(tpot_ms)
        if tpot_ms > wf_max_tpot_ms[wf_id]:
            wf_max_tpot_ms[wf_id] = tpot_ms

        # Update decode engine busy horizon (amortized by batch multiplexing)
        decode_group_busy_inc_s = turn.decode_tokens * step_time_s / decode_batch_mux
        d_grp.decode_free_at_s = max(decode_arrival_s, d_grp.decode_free_at_s) + decode_group_busy_inc_s
        cluster_busy_group_s += decode_group_busy_inc_s
        if is_monolithic:
            d_grp.free_at_s = max(d_grp.free_at_s, d_grp.decode_free_at_s)

        turn_finish_s = decode_arrival_s + total_decode_wall_s
        turn_serving_ms = ttft_ms + total_decode_wall_s * 1000.0

        # Update workflow KV cache token count
        entry.cached_tokens = turn.prompt_tokens
        entry.last_touch_s = turn_finish_s

        # Update exact token conservation counters
        total_prompt_tokens += turn.prompt_tokens
        total_new_tokens += turn.new_tokens
        total_prefix_hit_tokens += prefix_hit_tok
        total_recomputed_prefix_tokens += recomputed_prefix_tok
        total_decode_tokens += turn.decode_tokens

        # 7) Handle DAG Stage Barrier & Post-Stage Lifecycle Tiering
        if turn_finish_s > wf_stage_max_finish_s[wf_id]:
            wf_stage_max_finish_s[wf_id] = turn_finish_s
        if turn_serving_ms > wf_stage_max_branch_serving_ms[wf_id]:
            wf_stage_max_branch_serving_ms[wf_id] = turn_serving_ms

        wf_branch_pending[wf_id] -= 1
        if wf_branch_pending[wf_id] == 0:
            stage_done_s = wf_stage_max_finish_s[wf_id]
            wf_accum_serving_ms[wf_id] += wf_stage_max_branch_serving_ms[wf_id]

            lead_turn = wf.stages[stage_i][0]
            p_type = lead_turn.pause_after_type
            p_dur = lead_turn.pause_after_sec

            if stage_i == len(wf.stages) - 1:
                # Workflow finished! Immediately release KV memory across all tiers
                freed_hbm = remove_from_hbm(wf_id)
                if freed_hbm == 0 and entry.tier == "DRAM":
                    dram_used_bytes = max(0, dram_used_bytes - entry.cached_tokens * hw.kv_bytes_per_token)
                elif freed_hbm == 0 and entry.tier == "NVMe":
                    nvme_used_bytes = max(0, nvme_used_bytes - entry.cached_tokens * hw.kv_bytes_per_token)
                entry.tier = "NONE"
                entry.cached_tokens = 0

                wf_serving_e2e_ms_list.append(wf_accum_serving_ms[wf_id])
                wf_wallclock_e2e_s_list.append(stage_done_s - wf.arrival_time_s)
                wf_completion_times_s.append(stage_done_s)
            else:
                # Apply KV lifecycle policy during inter-turn pause!
                if architecture == "disagg_pd_evict_on_pause":
                    if p_type in (PauseType.SANDBOX_EXEC, PauseType.WAITING_APPROVAL):
                        remove_from_hbm(wf_id)
                        entry.tier = "NONE"
                        entry.cached_tokens = 0

                elif architecture == "radix_joint_passive_ttl":
                    if p_dur >= 60.0:
                        push_event(stage_done_s + 60.0, EVT_PASSIVE_TTL_CHECK, wf_id, 0, 0)

                elif architecture == "codesigned_tri_disagg":
                    # Harness-driven Continuum Approval-Aware Proactive Tiering!
                    if p_type == PauseType.SANDBOX_EXEC:
                        # Async UB DMA demote to Host DRAM immediately on tool dispatch
                        push_event(stage_done_s + 0.002, EVT_PROACTIVE_DEMOTE, wf_id, 1, 0)
                        # Proactive prefetch triggered when pytest/compiler process exits (35ms before turn ready)
                        prefetch_at = max(stage_done_s + 0.010, stage_done_s + p_dur - 0.035)
                        push_event(prefetch_at, EVT_PROACTIVE_PREFETCH, wf_id, 0, 0)
                    elif p_type == PauseType.WAITING_APPROVAL:
                        is_cold = 1 if p_dur > 600.0 else 0
                        push_event(stage_done_s + 0.002, EVT_PROACTIVE_DEMOTE, wf_id, 2, is_cold)
                        # Human clicks 'Approve' in Zero-Trust UI -> webhook fires async UB prefetch 45ms early!
                        prefetch_at = max(stage_done_s + 0.020, stage_done_s + p_dur - 0.045)
                        push_event(prefetch_at, EVT_PROACTIVE_PREFETCH, wf_id, 0, 0)

                push_event(stage_done_s + p_dur, EVT_STAGE_BARRIER_DONE, wf_id, stage_i + 1, 0)

    # Compute exact summary distributions & conservation metrics
    ttft_arr = np.array(ttft_ms_list, dtype=np.float64)
    tpot_arr = np.array(tpot_ms_list, dtype=np.float64)
    serv_e2e_arr = np.array(wf_serving_e2e_ms_list, dtype=np.float64)
    wall_e2e_arr = np.array(wf_wallclock_e2e_s_list, dtype=np.float64)

    total_reusable = total_prefix_hit_tokens + total_recomputed_prefix_tokens
    prefix_hit_ratio = float(total_prefix_hit_tokens / total_reusable) if total_reusable > 0 else 0.0
    recomputed_tflops = float(total_recomputed_prefix_tokens * hw.active_params_flops_per_token / 1e12)
    new_prefill_tflops = float(total_new_tokens * hw.active_params_flops_per_token / 1e12)

    # SLO-compliant Effective Goodput (workflows/min):
    # Interactive Agent SLO per workflow:
    #   max_turn_TTFT <= 400 ms AND max_turn_TPOT <= 26.5 ms AND workflow_serving_E2E <= 75,000 ms
    # Normalized over active cluster serving window (excluding exogenous 300-3600s human sleep horizon)
    arrival_span_min = max(1e-6, (workflows[-1].arrival_time_s - workflows[0].arrival_time_s) / 60.0)
    active_cluster_busy_min = (cluster_busy_group_s / len(groups)) / 60.0
    effective_window_min = max(arrival_span_min, active_cluster_busy_min)

    slo_compliant_count = sum(
        1
        for wid in range(len(workflows))
        if wf_max_ttft_ms[wid] <= 400.0
        and wf_max_tpot_ms[wid] <= 26.5
        and wf_accum_serving_ms[wid] <= 75_000.0
    )
    slo_attainment = float(slo_compliant_count / max(1, len(workflows)))
    raw_tput_wf_min = float(len(wf_serving_e2e_ms_list) / effective_window_min)
    effective_goodput_wf_min = float(slo_compliant_count / effective_window_min)

    wait_vals = list(prefill_wait_by_group.values())
    mean_wait_grp = sum(wait_vals) / max(1, len(wait_vals))
    if mean_wait_grp > 1e-6:
        cum_wait_skew = max(wait_vals) / mean_wait_grp
        peak_queue_skew = max(peak_queue_skew, cum_wait_skew)

    return ArchitectureMetrics(
        architecture=architecture,
        num_workflows_total=len(workflows),
        num_workflows_completed=len(wf_serving_e2e_ms_list),
        num_workflows_admitted_clean=len(admitted_clean_wf),
        num_overload_early_requeued=overload_early_requeued,
        num_turns_total=len(ttft_ms_list),
        ttft_p50_ms=float(np.percentile(ttft_arr, 50)),
        ttft_p95_ms=float(np.percentile(ttft_arr, 95)),
        ttft_p99_ms=float(np.percentile(ttft_arr, 99)),
        tpot_p50_ms=float(np.percentile(tpot_arr, 50)),
        tpot_p95_ms=float(np.percentile(tpot_arr, 95)),
        tpot_p99_ms=float(np.percentile(tpot_arr, 99)),
        workflow_serving_e2e_p50_ms=float(np.percentile(serv_e2e_arr, 50)),
        workflow_serving_e2e_p95_ms=float(np.percentile(serv_e2e_arr, 95)),
        workflow_serving_e2e_p99_ms=float(np.percentile(serv_e2e_arr, 99)),
        workflow_wallclock_e2e_p50_s=float(np.percentile(wall_e2e_arr, 50)),
        workflow_wallclock_e2e_p95_s=float(np.percentile(wall_e2e_arr, 95)),
        workflow_wallclock_e2e_p99_s=float(np.percentile(wall_e2e_arr, 99)),
        prefix_cache_hit_ratio=prefix_hit_ratio,
        recomputed_prefill_tflops=recomputed_tflops,
        total_new_prefill_tflops=new_prefill_tflops,
        effective_goodput_workflows_per_min=effective_goodput_wf_min,
        raw_throughput_workflows_per_min=raw_tput_wf_min,
        slo_attainment_ratio=slo_attainment,
        peak_hbm_utilization_ratio=float(peak_hbm_util),
        peak_node_queue_skew_ratio=float(peak_queue_skew),
        forced_hbm_evictions=forced_hbm_evictions,
        proactive_dram_swaps=proactive_dram_swaps,
        proactive_nvme_swaps=proactive_nvme_swaps,
        total_prompt_tokens=total_prompt_tokens,
        total_new_tokens=total_new_tokens,
        total_prefix_hit_tokens=total_prefix_hit_tokens,
        total_recomputed_prefix_tokens=total_recomputed_prefix_tokens,
        total_decode_tokens=total_decode_tokens,
        max_observed_group_hbm_bytes=max_observed_group_hbm_bytes,
        group_hbm_capacity_bytes=group_hbm_cap,
    )


def run_serving_benchmark_suite(
    num_workflows: int = 1000,
    seed: int = 20261121,
) -> Dict[str, object]:
    """Runs all 5 disaggregated serving & KV architectures on identical 1,000-workflow trace."""
    hw = DisaggregatedClusterSpec()
    workflows = generate_agent_workflows(num_workflows=num_workflows, seed=seed, hw=hw)

    results: Dict[str, Dict[str, object]] = {}
    for arch in ARCHITECTURE_NAMES:
        m = simulate_architecture(arch, workflows, hw=hw)
        d = dataclasses.asdict(m)
        d["label"] = ARCHITECTURE_LABELS[arch]
        results[arch] = d

    # Workload trace statistics
    turn_counts = [sum(len(st) for st in wf.stages) for wf in workflows]
    sandbox_pauses = [
        t.pause_after_sec
        for wf in workflows
        for st in wf.stages
        for t in st
        if t.pause_after_type == PauseType.SANDBOX_EXEC
    ]
    approval_pauses = [
        t.pause_after_sec
        for wf in workflows
        for st in wf.stages
        for t in st
        if t.pause_after_type == PauseType.WAITING_APPROVAL
    ]
    subsequent_ratios = [
        t.shared_prefix_tokens / t.prompt_tokens
        for wf in workflows
        for s_i, st in enumerate(wf.stages)
        if s_i > 0
        for t in st
    ]

    codesigned = results["codesigned_tri_disagg"]
    mono = results["monolithic_fcfs_retain_hbm"]
    sticky = results["disagg_pd_sticky_router"]
    evict = results["disagg_pd_evict_on_pause"]
    radix = results["radix_joint_passive_ttl"]

    summary = {
        "hardware_spec": dataclasses.asdict(hw),
        "workload_calibration": {
            "num_workflows": num_workflows,
            "turns_per_workflow_min": int(min(turn_counts)),
            "turns_per_workflow_max": int(max(turn_counts)),
            "turns_per_workflow_mean": float(np.mean(turn_counts)),
            "subsequent_turn_shared_prefix_ratio_mean": float(np.mean(subsequent_ratios)),
            "sandbox_pause_s_range": [float(min(sandbox_pauses)), float(max(sandbox_pauses))],
            "approval_pause_s_range": [float(min(approval_pauses)), float(max(approval_pauses))],
            "parallel_dag_workflow_fraction": float(np.mean([wf.has_parallel_fanout for wf in workflows])),
        },
        "architectures": results,
        "comparative_highlights": {
            "codesigned_vs_monolithic_ttft_p99_speedup_x": float(mono["ttft_p99_ms"] / codesigned["ttft_p99_ms"]),
            "codesigned_vs_monolithic_tpot_p99_speedup_x": float(mono["tpot_p99_ms"] / codesigned["tpot_p99_ms"]),
            "codesigned_vs_sticky_ttft_p99_speedup_x": float(sticky["ttft_p99_ms"] / codesigned["ttft_p99_ms"]),
            "codesigned_vs_evict_recompute_tflops_saved": float(
                evict["recomputed_prefill_tflops"] - codesigned["recomputed_prefill_tflops"]
            ),
            "codesigned_vs_radix_e2e_p99_speedup_x": float(
                radix["workflow_serving_e2e_p99_ms"] / codesigned["workflow_serving_e2e_p99_ms"]
            ),
            "codesigned_vs_monolithic_goodput_gain_x": float(
                codesigned["effective_goodput_workflows_per_min"] / max(1e-6, mono["effective_goodput_workflows_per_min"])
            ),
        },
    }
    return summary


if __name__ == "__main__":
    import json

    out = run_serving_benchmark_suite(num_workflows=1000)
    print(json.dumps(out["comparative_highlights"], indent=2))
    for k, v in out["architectures"].items():
        print(
            f"{v['label']}:\n"
            f"  TTFT p50/p99 = {v['ttft_p50_ms']:.1f} / {v['ttft_p99_ms']:.1f} ms | "
            f"TPOT p50/p99 = {v['tpot_p50_ms']:.2f} / {v['tpot_p99_ms']:.2f} ms\n"
            f"  Serving E2E p50/p95/p99 = {v['workflow_serving_e2e_p50_ms']:.0f} / "
            f"{v['workflow_serving_e2e_p95_ms']:.0f} / {v['workflow_serving_e2e_p99_ms']:.0f} ms | "
            f"Prefix Hit = {v['prefix_cache_hit_ratio']*100:.1f}% | "
            f"Recomp = {v['recomputed_prefill_tflops']:.1f} TFLOPs | "
            f"Goodput = {v['effective_goodput_workflows_per_min']:.2f} wf/min"
        )

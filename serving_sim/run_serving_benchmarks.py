"""Master Benchmark & Artifact Generator for `serving_sim`.

Executes:
  1) DisaggregatedServingSim 1,000-Workflow Tri-Disaggregated P/D/KV Simulator (5 Architectures)
  2) MoEDualPipe Hardware-Affinity Sweep (EP64/128/320 x Zipfian Skew + DualPipe)
  3) Exact-K Pipeline Stage Partitioning Solver Suite (500 Stress Graphs + N=2,000 Scale)
  4) Verifiable Agentic GRPO + DAPO + Schulman K3 KL PyTorch GPU Training Loop

Writes structured empirical results and SHA-256 file manifest to `artifacts/serving_report.json`.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import platform
import time
import unittest
from typing import Dict
import numpy as np
import torch

from serving_sim.disaggregated_serving_sim import run_serving_benchmark_suite
from serving_sim.moe_dualpipe_partitioner import (
    run_moe_dualpipe_sweep,
    run_partition_solver_benchmark_suite,
)
from serving_sim.verifiable_grpo_flywheel import run_verifiable_grpo_comparison


MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(MODULE_DIR)


def compute_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_file_manifest(root_dir: str) -> Dict[str, Dict[str, object]]:
    manifest: Dict[str, Dict[str, object]] = {}
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = [d for d in sorted(dirnames) if d not in ("__pycache__", ".pytest_cache")]
        for fname in sorted(filenames):
            if fname.endswith((".pyc", ".pyo")):
                continue
            full_path = os.path.join(dirpath, fname)
            rel_path = os.path.relpath(full_path, root_dir).replace("\\", "/")
            if rel_path == "artifacts/serving_report.json":
                continue
            manifest[rel_path] = {
                "size_bytes": os.path.getsize(full_path),
                "sha256": compute_sha256(full_path),
            }
    return manifest


def main() -> None:
    t0 = time.perf_counter()
    print("[ServingSim] 1/5 Running DisaggregatedServingSim 1,000-Workflow Tri-Disaggregated Serving Simulator...")
    serving_report = run_serving_benchmark_suite(num_workflows=1000, seed=20261121)

    print("[ServingSim] 2/5 Running MoEDualPipe (MoGE) Hardware-Affinity & DualPipe Sweep...")
    moge_report = run_moe_dualpipe_sweep()

    print("[ServingSim] 3/5 Running Exact-K Pipeline Stage Partitioning Solver Suite (500 Stress + N=2000)...")
    partition_report = run_partition_solver_benchmark_suite(
        num_stress_graphs=500, large_n=2000, large_k=64, seed=20261121
    )

    print("[ServingSim] 4/5 Running Verifiable GRPO + DAPO + Schulman K3 KL PyTorch GPU Flywheel...")
    grpo_report = run_verifiable_grpo_comparison()

    print("[ServingSim] 5/5 Running unittest suite discovery...")
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=os.path.join(REPO_ROOT, "tests"), pattern="test_serving_*.py")
    runner = unittest.TextTestRunner(verbosity=1)
    test_res = runner.run(suite)
    if not test_res.wasSuccessful():
        raise RuntimeError(
            f"Unit tests failed: failures={len(test_res.failures)}, errors={len(test_res.errors)}"
        )

    total_wall_s = time.perf_counter() - t0
    artifacts_dir = os.path.join(MODULE_DIR, "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)

    report_payload = {
        "suite": "serving_sim",
        "title": (
            "Unified-Bus P/D/KV Tri-Disaggregated Serving, Continuum Approval-Aware KV Tiering, "
            "Autellix DAG Scheduler, MoEDualPipe Hardware-Affinity Optimizer & Verifiable GRPO/DAPO RL Pipeline"
        ),
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "environment": {
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "pytorch_version": torch.__version__,
            "numpy_version": np.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "total_benchmark_wall_time_s": float(total_wall_s),
        },
        "unit_tests": {
            "tests_run": test_res.testsRun,
            "failures": len(test_res.failures),
            "errors": len(test_res.errors),
            "skipped": len(test_res.skipped),
            "all_passed": test_res.wasSuccessful(),
        },
        "module1_disaggregated_serving": serving_report,
        "module2_part_a_moe_dualpipe": moge_report,
        "module2_part_b_exact_k_partition": partition_report,
        "module3_verifiable_grpo_dapo_rl": grpo_report,
        "sha256_manifest": build_file_manifest(MODULE_DIR),
    }

    report_path = os.path.join(artifacts_dir, "serving_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    print(f"[ServingSim] Saved empirical report to {report_path} in {total_wall_s:.2f}s.")


if __name__ == "__main__":
    main()

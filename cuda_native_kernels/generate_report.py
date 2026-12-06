"""
Master Report Consolidator & SHA-256 Artifact Manifest Builder for `cuda_native_kernels`.
Combines real RTX 5070 Ti CUDA benchmark outputs (`gpu_benchmarks.json`) and
native GCC 16.1 C++17 / Assembly / Fault-PC outputs (`native_benchmarks.json`)
into `artifacts/report.json` with a complete cryptographic SHA-256 file manifest.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from cuda_native_kernels.gpu_attention_and_precision_bench import run_all_gpu_benchmarks
from cuda_native_kernels.run_native_suite import run_all_native_benchmarks

MODULE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = MODULE_DIR / "artifacts"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_sha256_manifest(exclude_rel: Tuple[str, ...] = ("artifacts/report.json",)) -> List[Dict[str, Any]]:
    manifest: List[Dict[str, Any]] = []
    excluded = {e.replace("\\", "/") for e in exclude_rel}
    for file_path in sorted(MODULE_DIR.rglob("*")):
        if not file_path.is_file():
            continue
        if any(part in ("__pycache__", "build", ".pytest_cache") for part in file_path.parts):
            continue
        rel = file_path.relative_to(MODULE_DIR).as_posix()
        if rel in excluded:
            continue
        manifest.append(
            {
                "path": rel,
                "size_bytes": file_path.stat().st_size,
                "sha256": sha256_file(file_path),
            }
        )
    return manifest


def build_pillar4_report(force_rerun: bool = False) -> Dict[str, Any]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    gpu_path = ARTIFACTS_DIR / "gpu_benchmarks.json"
    native_path = ARTIFACTS_DIR / "native_benchmarks.json"

    if force_rerun or not gpu_path.exists():
        gpu_data = run_all_gpu_benchmarks(gpu_path)
    else:
        gpu_data = json.loads(gpu_path.read_text(encoding="utf-8"))

    if force_rerun or not native_path.exists():
        native_data = run_all_native_benchmarks(native_path)
    else:
        native_data = json.loads(native_path.read_text(encoding="utf-8"))

    # Compute executive highlights directly from measured empirical numbers
    exp_a_8k = next(
        r for r in gpu_data["experiment_a_attention"]["results"] if r["context_length"] == 8192
    )["architectures"]

    ozaki_max_errs = [
        s["precision_modes"]["Ozaki_bf16x3_Dynamic"]["max_abs_err"]
        for s in gpu_data["experiment_b_precision_and_dispatch"]["shapes"]
    ]
    bf16_max_errs = [
        s["precision_modes"]["BF16_TensorCore"]["max_abs_err"]
        for s in gpu_data["experiment_b_precision_and_dispatch"]["shapes"]
    ]
    ozaki_all_pass_1e4 = all(
        s["precision_modes"]["Ozaki_bf16x3_Dynamic"]["satisfies_atol_1e4"]
        for s in gpu_data["experiment_b_precision_and_dispatch"]["shapes"]
    )
    peak_bf16_tflops = max(
        s["precision_modes"]["BF16_TensorCore"]["effective_tflops"]
        for s in gpu_data["experiment_b_precision_and_dispatch"]["shapes"]
    )
    peak_int8_tflops = max(
        s["precision_modes"]["INT8_SymWeight"]["effective_tflops"]
        for s in gpu_data["experiment_b_precision_and_dispatch"]["shapes"]
    )
    peak_ozaki_hw_tflops = max(
        s["precision_modes"]["Ozaki_bf16x3_PreSplitW"]["hardware_bf16_tc_tflops"]
        for s in gpu_data["experiment_b_precision_and_dispatch"]["shapes"]
    )

    gemm_stages = {
        st["name"]: st for st in native_data["gemm_4stage"]["benchmark"]["stages"]
    }
    spill_bench = native_data["register_spill"]["benchmark"]
    spill_asm = native_data["register_spill"]["assembly_audit"]
    spsc_bench = native_data["lockfree_spsc_and_memory_pool"]["benchmark"]

    summary_highlights = {
        "gpu_device": gpu_data["hardware"]["device_name"],
        "attention_8k_kv_cache_mb": {
            arch: exp_a_8k[arch]["kv_cache_mb"] for arch in ("MHA", "GQA-4", "GQA-8", "MLA")
        },
        "attention_8k_kv_compression_vs_mha": {
            arch: exp_a_8k[arch]["kv_compression_vs_mha"] for arch in ("MHA", "GQA-4", "GQA-8", "MLA")
        },
        "attention_8k_decode_latency_ms": {
            arch: exp_a_8k[arch]["decode_latency_ms"] for arch in ("MHA", "GQA-4", "GQA-8", "MLA")
        },
        "ozaki_bf16x3_worst_max_abs_err": max(ozaki_max_errs),
        "bf16_raw_worst_max_abs_err": max(bf16_max_errs),
        "ozaki_bf16x3_all_8_shapes_atol_1e4": ozaki_all_pass_1e4,
        "peak_rtx5070ti_bf16_tflops": peak_bf16_tflops,
        "peak_rtx5070ti_int8_tflops": peak_int8_tflops,
        "peak_rtx5070ti_ozaki_hw_tc_tflops": peak_ozaki_hw_tflops,
        "cpp_gemm_n512_stage1_gflops": gemm_stages["Stage1_Naive_ijk"]["gflops"],
        "cpp_gemm_n512_stage4_avx2_fma_gflops": gemm_stages["Stage4_Tiled_AVX2_FMA_4x8"]["gflops"],
        "cpp_gemm_stage4_speedup_over_stage1": native_data["gemm_4stage"]["benchmark"]["speedup_stage4_over_stage1"],
        "avx2_4acc_hot_loop_rsp_spills": spill_asm["avx2_reduction_4_accumulators"]["hot_loop_rsp_spill_count"],
        "avx2_24acc_hot_loop_rsp_spills": spill_asm["avx2_reduction_24_accumulators"]["hot_loop_rsp_spill_count"],
        "avx2_register_spill_slowdown_factor": spill_bench["spill_slowdown_factor"],
        "spsc_aligned_mops_per_sec": spsc_bench["spsc_ring_buffer"]["aligned_64b_acquire_release"]["mops_per_sec"],
        "spsc_speedup_vs_false_shared": spsc_bench["spsc_ring_buffer"]["speedup_aligned_vs_false_shared"],
        "spsc_speedup_vs_mutex": spsc_bench["spsc_ring_buffer"]["speedup_aligned_vs_mutex"],
        "mempool_speedup_vs_new_delete": spsc_bench["memory_pool"]["speedup_vs_new_delete"],
        "fault_pc_all_fail_closed_gates_passed": all(
            native_data["fault_pc_disassembler"]["fail_closed_gates"].values()
        ),
    }

    report = {
        "suite": "cuda_native_kernels",
        "title": "Real RTX 5070 Ti CUDA Hardware Benchmarks & Native GCC 16.1 C++17 / Assembly / ELF Fault-PC Suite",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "executive_summary": summary_highlights,
        "gpu_cuda_suite": gpu_data,
        "native_cpp_and_asm_suite": native_data,
        "sha256_manifest": build_sha256_manifest(),
    }

    report_path = ARTIFACTS_DIR / "report.json"
    with report_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(report, indent=2) + "\n")
    print(f"[Report] Wrote complete cuda_native_kernels report -> {report_path}")
    return report


if __name__ == "__main__":
    build_pillar4_report(force_rerun=False)

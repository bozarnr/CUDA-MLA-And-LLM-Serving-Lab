"""
Native GCC C++17 Compilation, Execution, Assembly (.s) Analyzer,
and ELF/COFF Fault-PC Disassembly Orchestrator.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from cuda_native_kernels.elf_fault_pc_disassembler import (
    ArtifactIntegrityError,
    BinaryFaultDisassembler,
    FaultPCBoundsError,
    SubCoreMismatchError,
    UnalignedFaultPCError,
    build_binutils_env,
    compute_file_sha256,
    find_first_instruction_offset_by_prefix,
    resolve_tool_executable,
)


MODULE_DIR = Path(__file__).resolve().parent
CPP_DIR = MODULE_DIR / "native_cpp_suite"
BUILD_DIR = CPP_DIR / "build"
EXE_EXT = ".exe" if os.name == "nt" else ""


# ============================================================================
# Assembly (.s) Function Slicing & Static Instruction Analyzers
# ============================================================================

def slice_intel_asm_functions(asm_text: str) -> Dict[str, List[str]]:
    """
    Slices GCC `-S -masm=intel` output into per-function line lists keyed by symbol name.
    Handles both Windows SEH (`.seh_proc`/`.seh_endproc`) and Linux ELF CFI (`.cfi_startproc`/`.cfi_endproc`).
    """
    functions: Dict[str, List[str]] = {}
    cur_fn: Optional[str] = None
    cur_lines: List[str] = []

    seh_proc_re = re.compile(r'^\s*\.seh_proc\s+"?([^"\s]+)"?\s*$')
    label_re = re.compile(r'^"?([A-Za-z_][A-Za-z0-9_.$]*)"?:\s*(?:#.*)?$')
    end_re = re.compile(r"^\s*\.(?:seh_endproc|cfi_endproc)\b")

    for line in asm_text.splitlines():
        m_proc = seh_proc_re.match(line)
        if m_proc:
            if cur_fn is not None and cur_lines:
                functions[cur_fn] = cur_lines
            cur_fn = m_proc.group(1)
            cur_lines = [line]
            continue

        m_lbl = label_re.match(line)
        if m_lbl and not line.startswith(".L") and cur_fn is None:
            cur_fn = m_lbl.group(1)
            cur_lines = [line]
            continue

        if cur_fn is not None:
            cur_lines.append(line)
            if end_re.match(line):
                functions[cur_fn] = cur_lines
                cur_fn = None
                cur_lines = []

    if cur_fn is not None and cur_lines:
        functions[cur_fn] = cur_lines
    return functions


def _extract_mnemonic(line: str) -> Optional[str]:
    stripped = line.strip()
    if not stripped or stripped.startswith(".") or stripped.startswith("#") or stripped.startswith("/"):
        return None
    if stripped.endswith(":"):
        return None
    tok = stripped.split(None, 1)[0].lower()
    return tok


def count_gemm_instructions(lines: List[str]) -> Dict[str, int]:
    counts = {
        "vfmadd": 0,
        "vmovaps": 0,
        "vmovups": 0,
        "vbroadcastss": 0,
        "addss_scalar": 0,
        "mulss_scalar": 0,
        "distinct_ymm_regs": 0,
    }
    ymm_set = set()
    ymm_re = re.compile(r"\bymm(\d+)\b", re.IGNORECASE)

    for ln in lines:
        mnem = _extract_mnemonic(ln)
        if mnem is None:
            continue
        for ym in ymm_re.findall(ln):
            ymm_set.add(int(ym))
        if mnem.startswith("vfmadd") and mnem.endswith("ps"):
            counts["vfmadd"] += 1
        elif mnem == "vmovaps":
            counts["vmovaps"] += 1
        elif mnem == "vmovups":
            counts["vmovups"] += 1
        elif mnem == "vbroadcastss":
            counts["vbroadcastss"] += 1
        elif mnem in ("addss", "vaddss"):
            counts["addss_scalar"] += 1
        elif mnem in ("mulss", "vmulss"):
            counts["mulss_scalar"] += 1

    counts["distinct_ymm_regs"] = len(ymm_set)
    return counts


def analyze_gemm_assembly(asm_text: str) -> Dict[str, Any]:
    fn_map = slice_intel_asm_functions(asm_text)
    target_fns = [
        "gemm_stage1_naive_ijk",
        "gemm_stage2_rowmajor_ikj",
        "gemm_stage3_tiled_64x64",
        "gemm_stage4_avx2_fma_microkernel",
    ]
    per_stage: Dict[str, Dict[str, int]] = {}
    for fn in target_fns:
        per_stage[fn] = count_gemm_instructions(fn_map.get(fn, []))

    global_counts = count_gemm_instructions(asm_text.splitlines())
    return {
        "global_instruction_counts": global_counts,
        "per_stage_instruction_counts": per_stage,
    }


def extract_hot_fma_loop_lines(fn_lines: List[str]) -> List[str]:
    """
    Finds the innermost backward-branch loop `.L<id>: ... j<cc> .L<id>` containing `vfmadd` instructions.
    """
    label_positions: Dict[str, int] = {}
    local_lbl_re = re.compile(r"^(\.L\d+):\s*$")
    cond_jmp_re = re.compile(r"^\s*j[a-z]+\s+(\.L\d+)\b", re.IGNORECASE)

    best_loop: List[str] = []
    best_vfmadd_count = -1

    for idx, line in enumerate(fn_lines):
        m_lbl = local_lbl_re.match(line.strip())
        if m_lbl:
            label_positions[m_lbl.group(1)] = idx
            continue
        m_jmp = cond_jmp_re.match(line)
        if m_jmp:
            target = m_jmp.group(1)
            if target in label_positions:
                start_idx = label_positions[target]
                candidate = fn_lines[start_idx : idx + 1]
                vfm_cnt = sum(
                    1
                    for ln in candidate
                    if (_extract_mnemonic(ln) or "").startswith("vfmadd")
                )
                if vfm_cnt > best_vfmadd_count:
                    best_vfmadd_count = vfm_cnt
                    best_loop = candidate

    return best_loop


def analyze_single_spill_kernel(fn_lines: List[str]) -> Dict[str, Any]:
    hot_loop = extract_hot_fma_loop_lines(fn_lines)
    stack_mem_re = re.compile(r"\[(?:rsp|rbp)(?:\s*[+\-]\s*[^\]]+)?\]", re.IGNORECASE)
    ymm_re = re.compile(r"\bymm(\d+)\b", re.IGNORECASE)

    hot_rsp_spills = 0
    hot_vfmadd = 0
    hot_spill_examples: List[str] = []

    for ln in hot_loop:
        mnem = _extract_mnemonic(ln)
        if mnem is None:
            continue
        if mnem.startswith("vfmadd"):
            hot_vfmadd += 1
        # Check stack spill memory operand inside hot loop (excluding nop/lea)
        if stack_mem_re.search(ln) and mnem not in ("lea", "cmp", "add", "sub"):
            hot_rsp_spills += 1
            if len(hot_spill_examples) < 6:
                hot_spill_examples.append(ln.strip())

    total_fn_rsp_refs = sum(
        1
        for ln in fn_lines
        if _extract_mnemonic(ln) is not None and stack_mem_re.search(ln)
    )
    distinct_ymm = len({int(m) for ln in fn_lines for m in ymm_re.findall(ln)})

    return {
        "hot_loop_line_count": len(hot_loop),
        "hot_loop_vfmadd_count": hot_vfmadd,
        "hot_loop_rsp_spill_count": hot_rsp_spills,
        "full_fn_stack_operand_count": total_fn_rsp_refs,
        "distinct_ymm_registers_used": distinct_ymm,
        "hot_loop_spill_instruction_samples": hot_spill_examples,
    }


def analyze_register_spill_assembly(asm_text: str) -> Dict[str, Any]:
    fn_map = slice_intel_asm_functions(asm_text)
    k4 = analyze_single_spill_kernel(fn_map.get("avx2_reduction_4_accumulators", []))
    k24 = analyze_single_spill_kernel(fn_map.get("avx2_reduction_24_accumulators", []))
    return {
        "avx2_reduction_4_accumulators": k4,
        "avx2_reduction_24_accumulators": k24,
        "zero_hot_spills_for_4_acc": (k4["hot_loop_rsp_spill_count"] == 0),
        "spills_forced_for_24_acc": (k24["hot_loop_rsp_spill_count"] > 0),
    }


def analyze_spsc_assembly(asm_text: str) -> Dict[str, Any]:
    fn_map = slice_intel_asm_functions(asm_text)
    result: Dict[str, Any] = {}
    for fn_name in ("spsc_try_push_u64", "spsc_try_pop_u64"):
        lines = fn_map.get(fn_name, [])
        mfence_cnt = 0
        lock_cnt = 0
        xchg_cnt = 0
        mov_cnt = 0
        for ln in lines:
            mnem = _extract_mnemonic(ln)
            if mnem is None:
                continue
            if mnem == "mfence":
                mfence_cnt += 1
            elif mnem == "lock" or ln.strip().lower().startswith("lock "):
                lock_cnt += 1
            elif mnem == "xchg":
                xchg_cnt += 1
            elif mnem == "mov":
                mov_cnt += 1
        result[fn_name] = {
            "mov_count": mov_cnt,
            "mfence_count": mfence_cnt,
            "lock_prefix_count": lock_cnt,
            "xchg_count": xchg_cnt,
            "pure_tso_mov_verified": (mfence_cnt == 0 and lock_cnt == 0 and xchg_cnt == 0 and mov_cnt > 0),
        }
    return result


# ============================================================================
# Compilation & Execution Pipeline
# ============================================================================

def _run_checked(cmd: List[str], env: Dict[str, str], cwd: Optional[Path] = None) -> str:
    proc = subprocess.run(
        cmd,
        env=env,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


def compile_native_cpp_suite() -> Dict[str, Path]:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    env = build_binutils_env()
    gpp = resolve_tool_executable("g++")

    artifacts: Dict[str, Path] = {
        "gemm_exe": BUILD_DIR / f"gemm_4stage_bench{EXE_EXT}",
        "gemm_asm": BUILD_DIR / "gemm_4stage_bench.s",
        "spill_exe": BUILD_DIR / f"register_spill_bench{EXE_EXT}",
        "spill_asm": BUILD_DIR / "register_spill_bench.s",
        "spsc_exe": BUILD_DIR / f"lockfree_spsc_and_pool_bench{EXE_EXT}",
        "spsc_asm": BUILD_DIR / "lockfree_spsc_and_pool_bench.s",
        "hetero_obj": BUILD_DIR / "heterogeneous_operator_kernels.o",
    }

    debug_map = f"-fdebug-prefix-map={CPP_DIR.as_posix()}=native_cpp_suite"
    debug_map_win = f"-fdebug-prefix-map={str(CPP_DIR)}=native_cpp_suite"
    pthread_flags = ["-pthread"] if os.name != "nt" else []

    # 1. 4-Stage GEMM (binary with DWARF-4 debug symbols + .s Intel assembly)
    _run_checked(
        [gpp, "-std=c++17", "-O3", "-mavx2", "-mfma", "-gdwarf-4", debug_map, debug_map_win, "gemm_4stage_bench.cpp", "-o", str(artifacts["gemm_exe"])],
        env=env, cwd=CPP_DIR,
    )
    _run_checked(
        [gpp, "-std=c++17", "-O3", "-mavx2", "-mfma", "-S", "-masm=intel", "gemm_4stage_bench.cpp", "-o", str(artifacts["gemm_asm"])],
        env=env, cwd=CPP_DIR,
    )

    # 2. Register Spill Benchmark (binary + .s Intel assembly)
    _run_checked(
        [gpp, "-std=c++17", "-O3", "-mavx2", "-mfma", "register_spill_bench.cpp", "-o", str(artifacts["spill_exe"])],
        env=env, cwd=CPP_DIR,
    )
    _run_checked(
        [gpp, "-std=c++17", "-O3", "-mavx2", "-mfma", "-S", "-masm=intel", "register_spill_bench.cpp", "-o", str(artifacts["spill_asm"])],
        env=env, cwd=CPP_DIR,
    )

    # 3. Lock-Free SPSC & Memory Pool Benchmark (binary + .s Intel assembly)
    _run_checked(
        [gpp, "-std=c++17", "-O3", "-mavx2", *pthread_flags, "lockfree_spsc_and_pool_bench.cpp", "-o", str(artifacts["spsc_exe"])],
        env=env, cwd=CPP_DIR,
    )
    _run_checked(
        [gpp, "-std=c++17", "-O3", "-mavx2", "-S", "-masm=intel", "lockfree_spsc_and_pool_bench.cpp", "-o", str(artifacts["spsc_asm"])],
        env=env, cwd=CPP_DIR,
    )

    # 4. Heterogeneous Operator Object File (fused_tile_gemm + vector_epilogue with DWARF-4 debug info)
    _run_checked(
        [gpp, "-std=c++17", "-O2", "-mavx2", "-mfma", "-gdwarf-4", debug_map, debug_map_win, "-c", "heterogeneous_operator_kernels.cpp", "-o", str(artifacts["hetero_obj"])],
        env=env, cwd=CPP_DIR,
    )

    return artifacts


def run_fault_pc_verification_suite(artifacts: Dict[str, Path]) -> Dict[str, Any]:
    """
    Executes real Fault-PC triage scenarios + fail-closed adversarial checks on
    `heterogeneous_operator_kernels.o` and `gemm_4stage_bench`.
    """
    hetero_sha = compute_file_sha256(artifacts["hetero_obj"])
    hetero_disasm = BinaryFaultDisassembler(artifacts["hetero_obj"], expected_sha256=hetero_sha)

    tile_fma_off = find_first_instruction_offset_by_prefix(hetero_disasm, "fused_tile_gemm", "vfmadd")
    tile_report = hetero_disasm.resolve_fault_pc(
        symbol_name="fused_tile_gemm",
        fault_offset=tile_fma_off,
        core_type="TILE",
        window_insns=3,
    )

    vec_max_off = find_first_instruction_offset_by_prefix(hetero_disasm, "vector_epilogue", "vmaxps")
    # Demonstrate relocated runtime Fault PC normalization (e.g. device HBM base 0x1240c0800000)
    simulated_runtime_base = 0x1240C0800000
    vec_report = hetero_disasm.resolve_fault_pc(
        symbol_name="vector_epilogue",
        raw_fault_pc=simulated_runtime_base + vec_max_off,
        runtime_symbol_base=simulated_runtime_base,
        core_type="VEC",
        window_insns=3,
    )

    gemm_sha = compute_file_sha256(artifacts["gemm_exe"])
    gemm_disasm = BinaryFaultDisassembler(artifacts["gemm_exe"], expected_sha256=gemm_sha)
    gemm_fma_off = find_first_instruction_offset_by_prefix(
        gemm_disasm, "gemm_stage4_avx2_fma_microkernel", "vfmadd"
    )
    gemm_report = gemm_disasm.resolve_fault_pc(
        symbol_name="gemm_stage4_avx2_fma_microkernel",
        fault_offset=gemm_fma_off,
        window_insns=3,
    )

    # Verify fail-closed security & correctness gates
    fail_closed_checks: Dict[str, bool] = {}

    # Gate 1: SHA-256 mismatch
    try:
        _ = BinaryFaultDisassembler(artifacts["hetero_obj"], expected_sha256="0" * 64)
        fail_closed_checks["sha256_mismatch_rejected"] = False
    except ArtifactIntegrityError:
        fail_closed_checks["sha256_mismatch_rejected"] = True

    # Gate 2: Out-of-symbol VMA offset
    try:
        _ = hetero_disasm.resolve_fault_pc("fused_tile_gemm", fault_offset=0xFFFFFF)
        fail_closed_checks["out_of_bounds_vma_rejected"] = False
    except FaultPCBoundsError:
        fail_closed_checks["out_of_bounds_vma_rejected"] = True

    # Gate 3: Sub-Core mismatch (TILE fault routed to vector_epilogue)
    try:
        _ = hetero_disasm.resolve_fault_pc("vector_epilogue", fault_offset=0, core_type="TILE")
        fail_closed_checks["subcore_mismatch_rejected"] = False
    except SubCoreMismatchError:
        fail_closed_checks["subcore_mismatch_rejected"] = True

    # Gate 4: Mid-instruction unaligned PC (1 byte into multi-byte AVX2 vfmadd instruction)
    try:
        _ = hetero_disasm.resolve_fault_pc("fused_tile_gemm", fault_offset=tile_fma_off + 1, core_type="TILE")
        fail_closed_checks["mid_instruction_unaligned_pc_rejected"] = False
    except UnalignedFaultPCError:
        fail_closed_checks["mid_instruction_unaligned_pc_rejected"] = True

    return {
        "tile_gemm_triage": tile_report,
        "vector_epilogue_relocated_triage": vec_report,
        "gemm_stage4_exe_triage": gemm_report,
        "fail_closed_gates": fail_closed_checks,
    }


def run_all_native_benchmarks(output_json_path: Optional[Path] = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    env = build_binutils_env()

    gpp_ver = _run_checked([resolve_tool_executable("g++"), "--version"], env=env).splitlines()[0]
    objdump_ver = _run_checked([resolve_tool_executable("objdump"), "--version"], env=env).splitlines()[0]
    print(f"[Native] Compiling C++17 suite with {gpp_ver} & {objdump_ver}...")
    artifacts = compile_native_cpp_suite()

    print("[Native] Running 4-Stage Progressive GEMM Benchmark (N=512)...")
    gemm_bench = json.loads(_run_checked([str(artifacts["gemm_exe"])], env=env))
    gemm_asm_analysis = analyze_gemm_assembly(artifacts["gemm_asm"].read_text(encoding="utf-8"))

    print("[Native] Running AVX2 Register Pressure & Stack Spill Benchmark (4 vs 24 ymm accumulators)...")
    spill_bench = json.loads(_run_checked([str(artifacts["spill_exe"])], env=env))
    spill_asm_analysis = analyze_register_spill_assembly(artifacts["spill_asm"].read_text(encoding="utf-8"))

    print("[Native] Running Lock-Free SPSC Ring Buffer (20M items) & Size-Class Memory Pool (10M allocs)...")
    spsc_pool_bench = json.loads(_run_checked([str(artifacts["spsc_exe"])], env=env))
    spsc_asm_analysis = analyze_spsc_assembly(artifacts["spsc_asm"].read_text(encoding="utf-8"))

    print("[Native] Running Binary Fault-PC Disassembler & Sub-Core Triage Verification...")
    fault_pc_suite = run_fault_pc_verification_suite(artifacts)

    elapsed_s = round(time.perf_counter() - t0, 3)
    payload = {
        "toolchain": {
            "gpp_version": gpp_ver,
            "objdump_version": objdump_ver,
            "flags": "-std=c++17 -O3 -mavx2 -mfma -gdwarf-4",
        },
        "elapsed_seconds": elapsed_s,
        "gemm_4stage": {
            "benchmark": gemm_bench,
            "assembly_audit": gemm_asm_analysis,
        },
        "register_spill": {
            "benchmark": spill_bench,
            "assembly_audit": spill_asm_analysis,
        },
        "lockfree_spsc_and_memory_pool": {
            "benchmark": spsc_pool_bench,
            "assembly_audit": spsc_asm_analysis,
        },
        "fault_pc_disassembler": fault_pc_suite,
    }

    if output_json_path is not None:
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        with output_json_path.open("w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(payload, indent=2) + "\n")
        print(f"[Native] Saved native benchmark & assembly results -> {output_json_path} ({elapsed_s}s)")

    return payload


if __name__ == "__main__":
    default_out = MODULE_DIR / "artifacts" / "native_benchmarks.json"
    run_all_native_benchmarks(default_out)

# CUDA-MLA-And-LLM-Serving-Lab

[![test](https://github.com/bozarnr/CUDA-MLA-And-LLM-Serving-Lab/actions/workflows/test.yml/badge.svg)](https://github.com/bozarnr/CUDA-MLA-And-LLM-Serving-Lab/actions/workflows/test.yml)

Benchmarks and prototypes for disaggregated LLM serving, MoE scheduling, exact-$K$ pipeline partitioning, verifiable RLVR training, CUDA attention (`MHA`, `GQA`, and DeepSeek-style `MLA` with ~14x KV compression), `Ozaki bf16x3` precision emulation, and C++17 `AVX2+FMA` microkernels. In cluster simulation, proactive KV tiering and DAG-aware scheduling reduce p99 TTFT by ~16x over monolithic colocated serving, while real GPU and native C++17/binutils harnesses verify every kernel and assembly invariant on hardware.

```mermaid
flowchart LR
    subgraph ServingSim["serving_sim/ (Cluster & RL Systems)"]
        S1["DisaggregatedServingSim<br/>P/D/KV + Continuum + Autellix DAG"]
        S2["MoEDualPipe & Partitioner<br/>MoGE (E=640) + Exact-K O(N log Sum)"]
        S3["Verifiable GRPO/DAPO Flywheel<br/>Gated Reward + Schulman K3 KL"]
    end
    subgraph CudaNative["cuda_native_kernels/ (GPU & C++17 Systems)"]
        C1["CUDA Attention Suite<br/>MHA vs GQA-4/8 vs DeepSeek MLA"]
        C2["Ozaki bf16x3 & INT8 Matmul<br/>8 LLM/MoE Shapes vs FP64 Oracle"]
        C3["C++17 AVX2+FMA Microkernels<br/>4-Stage GEMM, Spill Audit, SPSC/Pool"]
        C4["elf-fault-disassembler<br/>nm + objdump + Fail-Closed Gates"]
    end
    Tests["tests/ (79 pytest Tests)"] --> ServingSim
    Tests --> CudaNative
    Build["scripts/build_native.py"] --> C3
    Build --> C4
```

---

## Repository Structure

```text
CUDA-MLA-And-LLM-Serving-Lab/
├── .github/workflows/test.yml           # Linux CPU CI (Python 3.11 + GCC + pytest)
├── serving_sim/
│   ├── disaggregated_serving_sim.py     # 1,000-workflow P/D/KV tri-disaggregated simulator (5 regimes)
│   ├── moe_dualpipe_partitioner.py      # MoGE + DualPipe EP sweep & Exact-K O(N log Sum) partitioner
│   ├── verifiable_grpo_flywheel.py      # PyTorch autograd GRPO + DAPO + Schulman K3 KL + gated reward
│   ├── run_serving_benchmarks.py        # End-to-end serving_sim runner & SHA-256 manifest builder
│   └── artifacts/serving_report.json    # Structured empirical output & SHA-256 manifest
├── cuda_native_kernels/
│   ├── gpu_attention_and_precision_bench.py  # CUDA MHA/GQA/MLA & Ozaki bf16x3 / INT8 / Dispatch bench
│   ├── elf_fault_pc_disassembler.py     # Fail-closed ELF/COFF Fault-PC disassembler & sub-core triage
│   ├── run_native_suite.py              # GCC C++17 compilation, .s assembly audit & Fault-PC verification
│   ├── generate_report.py               # Consolidated CUDA + native report & SHA-256 manifest builder
│   ├── native_cpp_suite/
│   │   ├── gemm_4stage_bench.cpp        # Naive ijk -> Row-major ikj -> 64x64 Tiled -> 4x8 AVX2 FMA
│   │   ├── register_spill_bench.cpp     # 4 vs 24 live __m256 accumulators (16 ymm ceiling spill study)
│   │   ├── lockfree_spsc_and_pool_bench.cpp  # alignas(64) SPSC ring + thread-local size-class pool
│   │   └── heterogeneous_operator_kernels.cpp # Heterogeneous sub-core kernels (fused_tile_gemm / vector_epilogue)
│   └── artifacts/
│       ├── gpu_benchmarks.json
│       ├── native_benchmarks.json
│       └── report.json
├── scripts/
│   └── build_native.py                  # Compiles C++17 targets into gitignored build/ with clean DWARF paths
├── tests/
│   ├── test_serving_sim.py              # 42 unit & mathematical invariant tests
│   └── test_cuda_native_kernels.py      # 37 CUDA, C++17 assembly, precision & fail-closed Fault-PC tests
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Verified Empirical Benchmarks

### 1. Tri-Disaggregated P/D/KV Serving (`serving_sim/disaggregated_serving_sim.py`)
Simulates `1,000` multi-turn, multi-branch agentic coding workflows (`11,922` turns, `6–18` turns/workflow, exact `90.00%` subsequent-turn shared prefix, `15–90s` sandbox tool pauses, and `300–3,600s` approval gates) across `5` cluster architectures on a calibrated 384-accelerator (`2.0 TB/s` Unified Bus, `4.0 TB/s` Decode HBM / `1.6 TB/s` Prefill HBM, `8 TB` Host DRAM, `32 TB` NVMe) topology:

| Architecture | TTFT p50 / p99 (ms) | TPOT p99 (ms) | Prefix Cache Hit | Recomputed Prefill (TFLOPs) | Effective Goodput (wf/min) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1) Monolithic Colocated + FCFS + Retain-HBM** | `202.4 / 2,894.3` | `39.51` | `71.33%` | `2,038,584.5` | `2.69` |
| **2) Disaggregated P/D + Sticky-Session Router** | `96.5 / 694.0` | `14.59` | `54.96%` | `3,202,535.1` | `93.18` |
| **3) Disaggregated P/D + Evict-on-Pause** | `159.0 / 693.8` | `41.67` | `20.39%` | `5,661,042.2` | `56.59` |
| **4) Radix/Block-Hash + Joint Router + Passive TTL** | `26.7 / 396.5` | `8.26` | `92.69%` | `519,771.3` | `121.68` |
| **5) Co-Designed Tri-Disagg (`P/D/KV + Autellix DAG + Continuum + Mooncake`)** | **`23.4 / 177.0`** | **`8.11`** | **`100.00%`** | **`0.0`** | **`135.05`** |

- **`16.35x` lower TTFT p99** (`177.0 ms` vs `2,894.3 ms`) and **`4.87x` lower TPOT p99** (`8.11 ms` vs `39.51 ms`) vs monolithic colocated serving.
- **`100.00%` prefix cache hit** (`5,661,042.2 TFLOPs` of recomputed prefill eliminated vs Evict-on-Pause).

### 2. `MoEDualPipe` & Exact-$K$ Pipeline Stage Partitioner (`serving_sim/moe_dualpipe_partitioner.py`)
- **`MoEDualPipe` (`E=640`, `Top-8`, `EP320`, Zipf skew `alpha=1.3`)**: Snake-striped grouped routing + auxiliary-loss-free dynamic bias balancing reduces max-to-mean device load from **`68.33x` to `1.12x`** (`1.00x` inter-group imbalance) and lifts DualPipe MFU over `2.0 TB/s` Unified Bus to **`67.44%`** (`601.2 us` step E2E vs `1,283,161.5 us` standard Top-K over oversubscribed RoCEv2).
- **Exact-$K$ Pipeline Stage Partitioner (`O(N log N + N log(sum T + max S))`)**:
  - **`500 / 500` (`100%`)** exact minimax bottleneck match against `O(K N^2)` DP (naive greedy fails `93.8%` of stress graphs due to `At-Most-K` collapse and non-monotone activation cliffs).
  - **Industrial Scale (`N = 2,000` layers, `K = 64` stages)**: Exact bottleneck `5,920 == 5,920` in **`16.40 ms` (decision) / `18.95 ms` (full Sparse-Table RMQ reconstruction)** vs `625.17 ms` vectorized NumPy DP (**`38.13x` / `32.98x` speedup** on the staged run; `37.7x` / `32.6x` in baseline single-core benchmark).

### 3. Verifiable `GRPO` + `DAPO` + `Schulman K3` KL (`serving_sim/verifiable_grpo_flywheel.py`)
- Multiplicative zero-trust gate (`format * ast * fp32_acc * (1 + hap_bonus)`) + DAPO zero-variance group filtering + Clip-Higher (`[0.20, 0.28]`) achieves **`98.29%` verified pass rate** and **`1.03%` reward-hack rate** (vs `0.05%` pass / `99.76%` hack rate for naive flat GRPO), with **`min K3 KL = 0.0000 >= 0`** verified across all steps.

### 4. CUDA Attention (`MHA` / `GQA` / DeepSeek `MLA`) & `Ozaki bf16x3` (`cuda_native_kernels/gpu_attention_and_precision_bench.py`)
Measured on **`NVIDIA GeForce RTX 5070 Ti Laptop GPU`** (`SM 12.0`, `PyTorch 2.11.0+cu128`, interleaved `torch.cuda.Event` timing):
- **DeepSeek-Style `MLA` (`d_model=4096`, `T=8192`)**: **`14.22x` KV cache compression** (`9.0 MB` total = `8.0 MB` latent `c_KV=512` + `1.0 MB` decoupled `k_pe=64` vs `128.0 MB` MHA), with matrix-absorbed incremental decode (`cos_sim > 0.9999` vs unabsorbed reference). Discovered and bypassed Windows `cu128` `enable_gqa=True` fallback from `O(T)` CUTLASS FMHA to `O(T^2)` math SDPA.
- **`Ozaki bf16x3` FP32 Emulation (`8` LLM/MoE shapes vs `torch.float64` oracle)**: **`8 / 8` shapes satisfy `max_abs_err < 1e-4`** (worst-case `5.90e-5` vs `2.26e-2` for raw BF16 — **`382x` error reduction**). Peak hardware Tensor Core throughput: **`50.62 TFLOPS` BF16**, **`70.09 TFLOPS` INT8**, **`47.93 TFLOPS` Ozaki `bf16x3`**.

### 5. Native C++17 `AVX2+FMA`, `.s` Spill Audit, Lock-Free `SPSC`, & `elf-fault-disassembler`
Compiled with **`GCC 16.1.0`** (`-std=c++17 -O3 -mavx2 -mfma -gdwarf-4`):
- **4-Stage C++17 GEMM (`N=512`)**: Stage 1 naive `ijk` (`1.16 GFLOPS`, scalar) -> Stage 4 `64x64` tiled `4x8` AVX2 FMA microkernel (**`49.90 GFLOPS`, `43.13x` speedup**, `max_diff < 1e-4`).
- **AVX2 Register-File Spill Audit**: `4`-accumulator kernel incurs **`0` hot-loop `[rsp` spills**; `24`-accumulator kernel exceeds the `16`-register `ymm0..ymm15` ceiling, forcing **`44` hot-loop `[rsp` stack spills** and a **`1.81x` runtime slowdown**.
- **64-Byte `alignas(64)` Lock-Free `SPSC` & Arena Pool**: Transfers `20M` items losslessly at **`70.27 Mops/s`** (**`2.12x` vs `std::mutex`**, **`1.03x` vs false-shared**; verified `0` `mfence`/`lock` instructions on x86-64 TSO alongside ARMv8 `stlr`/`ldar` mapping); thread-local size-class pool achieves **`12.78x` speedup** over `new`/`delete`.
- **`elf-fault-disassembler` (`cuda_native_kernels/elf_fault_pc_disassembler.py`)**: Resolves relocated runtime Fault PCs to DWARF-4 source lines via `nm` + `objdump -d -l -M intel` with **4/4 fail-closed gates** (SHA-256 mismatch, out-of-bounds VMA, sub-core `TILE`/`VEC` mismatch, and mid-instruction unaligned PC).

---

## Quickstart & Verification

```bash
pip install -r requirements.txt

# 1. Compile the C++17 AVX2+FMA benchmarks & heterogeneous object file (into gitignored build/)
python scripts/build_native.py

# 2. Run all unit & hardware verification tests (42 serving_sim + 37 cuda_native_kernels;
#    18 CUDA-specific tests skip automatically on CPU-only runners)
pytest -v

# 3. Optional: Regenerate full JSON reports & SHA-256 manifests
python serving_sim/run_serving_benchmarks.py
python cuda_native_kernels/run_native_suite.py
python cuda_native_kernels/gpu_attention_and_precision_bench.py
python cuda_native_kernels/generate_report.py
```

*Toolchain requirements*: Python >= 3.10, PyTorch (with CUDA for GPU attention/Ozaki tests; CPU-only CI runs all 61 serving-sim, C++17 AVX2, assembly audit, and Fault-PC tests), NumPy, and GCC (`g++`, `nm`, `objdump` via MSYS2 UCRT64 on Windows or standard GNU binutils on Linux; set `BINUTILS_BIN_DIR` if not on `PATH`).

---

## Claim Boundary

- **Real Hardware Execution**: All CUDA attention (`MHA`, `GQA-4`, `GQA-8`, DeepSeek `MLA`), `Ozaki bf16x3` / `INT8` matmuls, PyTorch `GRPO/DAPO` autograd loops, C++17 `AVX2+FMA` benchmarks, `.s` assembly analyses, and `nm`/`objdump` Fault-PC triage checks execute directly on real GPU and CPU hardware (`NVIDIA GeForce RTX 5070 Ti Laptop GPU` + `GCC 16.1.0`; Linux CPU CI skips the 18 CUDA-only tests via `skipUnless(torch.cuda.is_available())`).
- **Cluster & MoE Simulations**: `DisaggregatedClusterSpec` (`384` accelerators, `2.0 TB/s` Unified Bus, `8 TB` Host DRAM, `32 TB` NVMe) and `MoEDualPipe` (`EP64`/`EP128`/`EP320` AlltoAllv + DualPipe latency) combine live PyTorch tensor routing/GroupedMatMul micro-benchmarks with calibrated discrete-event and analytical hardware performance models rather than executing on a physical 384-node cluster.
- **Standalone & Open-Source Safe**: Zero proprietary model weights, private datasets, or vendor SDKs/binaries are included; all benchmarks and tests run self-contained from public synthetic workloads and standard open-source PyTorch/GCC toolchains.

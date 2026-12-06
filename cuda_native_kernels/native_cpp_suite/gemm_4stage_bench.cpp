// Native C++17 4-Stage Progressive GEMM Benchmark (GCC 16.1 + AVX2 + FMA)
// Stage 1: Naive i-j-k (column-stride cache thrashing, scalar baseline -> vaddss/vmulss)
// Stage 2: Row-major i-k-j (stride-1 spatial locality)
// Stage 3: 64x64 L1 Cache-Tiled (temporal locality inside 32-48KB L1D)
// Stage 4: Cache-Tiled + alignas(64) + __restrict__ + 4x8 AVX2 FMA Register Microkernel
//          (_mm256_load_ps -> vmovaps, _mm256_fmadd_ps -> vfmadd*)

#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#ifdef _WIN32
#include <malloc.h>
static float* aligned_alloc_64(std::size_t count) {
    return static_cast<float*>(_aligned_malloc(count * sizeof(float), 64));
}
static void aligned_free_64(float* ptr) {
    _aligned_free(ptr);
}
#else
static float* aligned_alloc_64(std::size_t count) {
    std::size_t bytes = ((count * sizeof(float) + 63) / 64) * 64;
    return static_cast<float*>(std::aligned_alloc(64, bytes));
}
static void aligned_free_64(float* ptr) {
    std::free(ptr);
}
#endif

extern "C" {

// Stage 1: Naive i-j-k loop order (strided B[k * N + j] cache misses, scalar FP32 addss/vaddss)
__attribute__((noinline, optimize("O2,no-tree-vectorize")))
void gemm_stage1_naive_ijk(const float* A, const float* B, float* C, int N) {
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < N; ++k) {
                sum += A[i * N + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

// Stage 2: Row-major i-k-j loop order (unit-stride spatial locality on B and C rows)
__attribute__((noinline, optimize("O2,no-tree-vectorize")))
void gemm_stage2_rowmajor_ikj(const float* A, const float* B, float* C, int N) {
    std::memset(C, 0, static_cast<std::size_t>(N) * N * sizeof(float));
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < N; ++k) {
            const float a_ik = A[i * N + k];
            const float* row_b = &B[k * N];
            float* row_c = &C[i * N];
            for (int j = 0; j < N; ++j) {
                row_c[j] += a_ik * row_b[j];
            }
        }
    }
}

// Stage 3: 64x64 L1 Cache-Tiled GEMM (temporal reuse of 16KB tiles inside L1D cache)
__attribute__((noinline, optimize("O2,no-tree-vectorize")))
void gemm_stage3_tiled_64x64(const float* A, const float* B, float* C, int N) {
    constexpr int TILE = 64;
    std::memset(C, 0, static_cast<std::size_t>(N) * N * sizeof(float));
    for (int ii = 0; ii < N; ii += TILE) {
        const int i_end = std::min(ii + TILE, N);
        for (int kk = 0; kk += 0, kk < N; kk += TILE) {
            const int k_end = std::min(kk + TILE, N);
            for (int jj = 0; jj < N; jj += TILE) {
                const int j_end = std::min(jj + TILE, N);
                for (int i = ii; i < i_end; ++i) {
                    float* row_c = &C[i * N];
                    for (int k = kk; k < k_end; ++k) {
                        const float a_ik = A[i * N + k];
                        const float* row_b = &B[k * N];
                        for (int j = jj; j < j_end; ++j) {
                            row_c[j] += a_ik * row_b[j];
                        }
                    }
                }
            }
        }
    }
}

// Stage 4: 64x64 Cache-Tiled + alignas(64) + __restrict__ + 4x8 AVX2 FMA Register Microkernel
// Holds 4x8 output sub-tile in ymm registers across the entire K-tile, reusing each aligned
// 256-bit B vector (_mm256_load_ps -> vmovaps) across 4 rows via _mm256_fmadd_ps (vfmadd*).
__attribute__((noinline))
void gemm_stage4_avx2_fma_microkernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int N
) {
    A = static_cast<const float*>(__builtin_assume_aligned(A, 64));
    B = static_cast<const float*>(__builtin_assume_aligned(B, 64));
    C = static_cast<float*>(__builtin_assume_aligned(C, 64));

    constexpr int TILE = 64;
    std::memset(C, 0, static_cast<std::size_t>(N) * N * sizeof(float));

    // When N is a multiple of 8 (e.g. N=128, 256, 512), expose compile-time 32-byte row stride
    // alignment (ld = (N & ~7)) so GCC emits aligned 256-bit `vmovaps` loads/stores!
    const bool aligned_stride = ((N & 7) == 0);
    const std::size_t ld_aligned = static_cast<std::size_t>(N & ~7);

    for (int ii = 0; ii < N; ii += TILE) {
        const int i_end = std::min(ii + TILE, N);
        for (int kk = 0; kk < N; kk += TILE) {
            const int k_end = std::min(kk + TILE, N);
            for (int jj = 0; jj < N; jj += TILE) {
                const int j_end = std::min(jj + TILE, N);

                int i = ii;
                for (; i + 3 < i_end; i += 4) {
                    int j = jj;
                    if (aligned_stride) {
                        for (; j + 7 < j_end; j += 8) {
                            const std::size_t ju = static_cast<std::size_t>(j) & ~static_cast<std::size_t>(7);
                            float* c_row0 = static_cast<float*>(__builtin_assume_aligned(&C[static_cast<std::size_t>(i + 0) * ld_aligned + ju], 32));
                            float* c_row1 = static_cast<float*>(__builtin_assume_aligned(&C[static_cast<std::size_t>(i + 1) * ld_aligned + ju], 32));
                            float* c_row2 = static_cast<float*>(__builtin_assume_aligned(&C[static_cast<std::size_t>(i + 2) * ld_aligned + ju], 32));
                            float* c_row3 = static_cast<float*>(__builtin_assume_aligned(&C[static_cast<std::size_t>(i + 3) * ld_aligned + ju], 32));

                            __m256 c0 = _mm256_load_ps(c_row0);
                            __m256 c1 = _mm256_load_ps(c_row1);
                            __m256 c2 = _mm256_load_ps(c_row2);
                            __m256 c3 = _mm256_load_ps(c_row3);

                            int k = kk;
                            for (; k + 3 < k_end; k += 4) {
                                #define MICRO_STEP_ALIGNED(K_IDX) do { \
                                    const float* b_ptr = static_cast<const float*>(__builtin_assume_aligned(&B[static_cast<std::size_t>(K_IDX) * ld_aligned + ju], 32)); \
                                    const __m256 b_vec = _mm256_load_ps(b_ptr); \
                                    c0 = _mm256_fmadd_ps(_mm256_set1_ps(A[(i + 0) * N + (K_IDX)]), b_vec, c0); \
                                    c1 = _mm256_fmadd_ps(_mm256_set1_ps(A[(i + 1) * N + (K_IDX)]), b_vec, c1); \
                                    c2 = _mm256_fmadd_ps(_mm256_set1_ps(A[(i + 2) * N + (K_IDX)]), b_vec, c2); \
                                    c3 = _mm256_fmadd_ps(_mm256_set1_ps(A[(i + 3) * N + (K_IDX)]), b_vec, c3); \
                                } while (0)

                                MICRO_STEP_ALIGNED(k + 0);
                                MICRO_STEP_ALIGNED(k + 1);
                                MICRO_STEP_ALIGNED(k + 2);
                                MICRO_STEP_ALIGNED(k + 3);
                                #undef MICRO_STEP_ALIGNED
                            }
                            for (; k < k_end; ++k) {
                                const float* b_ptr = static_cast<const float*>(__builtin_assume_aligned(&B[static_cast<std::size_t>(k) * ld_aligned + ju], 32));
                                const __m256 b_vec = _mm256_load_ps(b_ptr);
                                c0 = _mm256_fmadd_ps(_mm256_set1_ps(A[(i + 0) * N + k]), b_vec, c0);
                                c1 = _mm256_fmadd_ps(_mm256_set1_ps(A[(i + 1) * N + k]), b_vec, c1);
                                c2 = _mm256_fmadd_ps(_mm256_set1_ps(A[(i + 2) * N + k]), b_vec, c2);
                                c3 = _mm256_fmadd_ps(_mm256_set1_ps(A[(i + 3) * N + k]), b_vec, c3);
                            }

                            _mm256_store_ps(c_row0, c0);
                            _mm256_store_ps(c_row1, c1);
                            _mm256_store_ps(c_row2, c2);
                            _mm256_store_ps(c_row3, c3);
                        }
                    } else {
                        for (; j + 7 < j_end; j += 8) {
                            __m256 c0 = _mm256_loadu_ps(&C[(i + 0) * N + j]);
                            __m256 c1 = _mm256_loadu_ps(&C[(i + 1) * N + j]);
                            __m256 c2 = _mm256_loadu_ps(&C[(i + 2) * N + j]);
                            __m256 c3 = _mm256_loadu_ps(&C[(i + 3) * N + j]);
                            for (int k = kk; k < k_end; ++k) {
                                const __m256 b_vec = _mm256_loadu_ps(&B[k * N + j]);
                                c0 = _mm256_fmadd_ps(_mm256_set1_ps(A[(i + 0) * N + k]), b_vec, c0);
                                c1 = _mm256_fmadd_ps(_mm256_set1_ps(A[(i + 1) * N + k]), b_vec, c1);
                                c2 = _mm256_fmadd_ps(_mm256_set1_ps(A[(i + 2) * N + k]), b_vec, c2);
                                c3 = _mm256_fmadd_ps(_mm256_set1_ps(A[(i + 3) * N + k]), b_vec, c3);
                            }
                            _mm256_storeu_ps(&C[(i + 0) * N + j], c0);
                            _mm256_storeu_ps(&C[(i + 1) * N + j], c1);
                            _mm256_storeu_ps(&C[(i + 2) * N + j], c2);
                            _mm256_storeu_ps(&C[(i + 3) * N + j], c3);
                        }
                    }
                    // Tail cleanup if N not divisible by 8
                    for (; j < j_end; ++j) {
                        for (int k = kk; k < k_end; ++k) {
                            const float b_kj = B[k * N + j];
                            C[(i + 0) * N + j] += A[(i + 0) * N + k] * b_kj;
                            C[(i + 1) * N + j] += A[(i + 1) * N + k] * b_kj;
                            C[(i + 2) * N + j] += A[(i + 2) * N + k] * b_kj;
                            C[(i + 3) * N + j] += A[(i + 3) * N + k] * b_kj;
                        }
                    }
                }
                for (; i < i_end; ++i) {
                    for (int k = kk; k < k_end; ++k) {
                        const float a_ik = A[i * N + k];
                        for (int j = jj; j < j_end; ++j) {
                            C[i * N + j] += a_ik * B[k * N + j];
                        }
                    }
                }
            }
        }
    }
}

} // extern "C"

struct StageResult {
    std::string name;
    double median_ms;
    double gflops;
    double max_diff_vs_stage1;
};

template <typename Fn>
double measure_median_ms(Fn&& fn, int warmups, int reps) {
    for (int w = 0; w < warmups; ++w) {
        fn();
    }
    std::vector<double> samples;
    samples.reserve(reps);
    for (int r = 0; r < reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        samples.push_back(ms);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

double compute_max_abs_diff(const float* ref, const float* cand, std::size_t count) {
    double max_d = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        double d = std::abs(static_cast<double>(ref[i]) - static_cast<double>(cand[i]));
        if (d > max_d) max_d = d;
    }
    return max_d;
}

int main(int argc, char** argv) {
    int N = 512;
    int reps_fast = 9;
    int reps_slow = 3;
    for (int a = 1; a < argc; ++a) {
        if (std::string(argv[a]) == "--N" && a + 1 < argc) {
            N = std::atoi(argv[++a]);
        } else if (std::string(argv[a]) == "--reps" && a + 1 < argc) {
            reps_fast = std::atoi(argv[++a]);
            reps_slow = std::max(1, reps_fast / 3);
        }
    }

    const std::size_t elems = static_cast<std::size_t>(N) * N;
    alignas(64) float* A = aligned_alloc_64(elems);
    alignas(64) float* B = aligned_alloc_64(elems);
    alignas(64) float* C_ref = aligned_alloc_64(elems);
    alignas(64) float* C_work = aligned_alloc_64(elems);

    std::mt19937 rng(42);
    const float scale = 1.0f / std::sqrt(static_cast<float>(N));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (std::size_t i = 0; i < elems; ++i) {
        A[i] = dist(rng);
        B[i] = dist(rng) * scale;
        C_ref[i] = 0.0f;
        C_work[i] = 0.0f;
    }

    const double flops = 2.0 * static_cast<double>(N) * N * N;
    std::vector<StageResult> results;

    // Stage 1
    double ms1 = measure_median_ms([&]() { gemm_stage1_naive_ijk(A, B, C_ref, N); }, 1, reps_slow);
    results.push_back({"Stage1_Naive_ijk", ms1, (flops / (ms1 * 1e-3)) / 1e9, 0.0});

    // Stage 2
    double ms2 = measure_median_ms([&]() { gemm_stage2_rowmajor_ikj(A, B, C_work, N); }, 2, reps_fast);
    double diff2 = compute_max_abs_diff(C_ref, C_work, elems);
    results.push_back({"Stage2_RowMajor_ikj", ms2, (flops / (ms2 * 1e-3)) / 1e9, diff2});

    // Stage 3
    double ms3 = measure_median_ms([&]() { gemm_stage3_tiled_64x64(A, B, C_work, N); }, 2, reps_fast);
    double diff3 = compute_max_abs_diff(C_ref, C_work, elems);
    results.push_back({"Stage3_CacheTiled_64x64", ms3, (flops / (ms3 * 1e-3)) / 1e9, diff3});

    // Stage 4
    double ms4 = measure_median_ms([&]() { gemm_stage4_avx2_fma_microkernel(A, B, C_work, N); }, 5, reps_fast * 2 + 1);
    double diff4 = compute_max_abs_diff(C_ref, C_work, elems);
    results.push_back({"Stage4_Tiled_AVX2_FMA_4x8", ms4, (flops / (ms4 * 1e-3)) / 1e9, diff4});

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "{\n";
    std::cout << "  \"N\": " << N << ",\n";
    std::cout << "  \"flops\": " << std::setprecision(1) << flops << ",\n";
    std::cout << "  \"speedup_stage4_over_stage1\": " << std::setprecision(4) << (ms1 / ms4) << ",\n";
    std::cout << "  \"stages\": [\n";
    for (std::size_t idx = 0; idx < results.size(); ++idx) {
        const auto& r = results[idx];
        std::cout << "    {\n";
        std::cout << "      \"name\": \"" << r.name << "\",\n";
        std::cout << "      \"latency_ms\": " << std::setprecision(5) << r.median_ms << ",\n";
        std::cout << "      \"gflops\": " << std::setprecision(4) << r.gflops << ",\n";
        std::cout << "      \"speedup_vs_stage1\": " << std::setprecision(4) << (ms1 / r.median_ms) << ",\n";
        std::cout << "      \"max_diff_vs_stage1\": " << std::scientific << std::setprecision(6) << r.max_diff_vs_stage1 << std::fixed << "\n";
        std::cout << "    }" << (idx + 1 < results.size() ? "," : "") << "\n";
    }
    std::cout << "  ]\n";
    std::cout << "}\n";

    aligned_free_64(A);
    aligned_free_64(B);
    aligned_free_64(C_ref);
    aligned_free_64(C_work);
    return 0;
}

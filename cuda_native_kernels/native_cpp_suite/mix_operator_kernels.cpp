// Heterogeneous MIX (AIC Cube + AIV Vector) Operator Object Kernels
// Compiled with g++ -std=c++17 -O2 -mavx2 -mfma -gdwarf-4 -c into mix_operator_kernels.o
// so elf_fault_pc_disassembler.py verifies real DWARF source lines, nm symbol bounds,
// MIX sub-core routing (_mix_aic_gemm vs _mix_aiv_epilogue), and fail-closed VMA/SHA gates.

#include <immintrin.h>
#include <cstddef>

extern "C" {

// Simulated AIC (Cube Matrix Engine) Tile GEMM Kernel
__attribute__((noinline))
void _mix_aic_gemm(
    const float* __restrict__ a_tile,
    const float* __restrict__ b_tile,
    float* __restrict__ c_tile,
    int m,
    int n,
    int k
) {
    for (int i = 0; i < m; ++i) {
        int j = 0;
        for (; j + 7 < n; j += 8) {
            __m256 acc = _mm256_loadu_ps(&c_tile[i * n + j]);
            for (int p = 0; p < k; ++p) {
                __m256 va = _mm256_set1_ps(a_tile[i * k + p]);
                __m256 vb = _mm256_loadu_ps(&b_tile[p * n + j]);
                acc = _mm256_fmadd_ps(va, vb, acc);
            }
            _mm256_storeu_ps(&c_tile[i * n + j], acc);
        }
        for (; j < n; ++j) {
            float sum = c_tile[i * n + j];
            for (int p = 0; p < k; ++p) {
                sum += a_tile[i * k + p] * b_tile[p * n + j];
            }
            c_tile[i * n + j] = sum;
        }
    }
}

// Simulated AIV (Vector Engine) Fused Bias + ReLU + Scale Epilogue Kernel
__attribute__((noinline))
void _mix_aiv_epilogue(
    const float* __restrict__ c_in,
    const float* __restrict__ bias,
    float* __restrict__ out,
    float alpha_scale,
    int elems
) {
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_scale = _mm256_set1_ps(alpha_scale);
    int idx = 0;
    for (; idx + 7 < elems; idx += 8) {
        __m256 x = _mm256_loadu_ps(&c_in[idx]);
        __m256 b = _mm256_loadu_ps(&bias[idx]);
        __m256 y = _mm256_max_ps(_mm256_add_ps(x, b), v_zero);
        y = _mm256_mul_ps(y, v_scale);
        _mm256_storeu_ps(&out[idx], y);
    }
    for (; idx < elems; ++idx) {
        float v = c_in[idx] + bias[idx];
        out[idx] = (v > 0.0f ? v : 0.0f) * alpha_scale;
    }
}

} // extern "C"

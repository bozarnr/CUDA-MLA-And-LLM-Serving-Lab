// Native C++17 AVX2 Register Pressure & Stack Spill Benchmark (GCC 16.1)
// Compares:
//   1) avx2_reduction_4_accumulators:  4 live __m256 accumulators per pass (fits in 16 ymm0..ymm15 -> 0 hot-loop [rsp spills)
//   2) avx2_reduction_24_accumulators: 24 simultaneous live __m256 accumulators (>16 ymm hardware regs -> forces [rsp+offset] spills!)
// Both kernels execute the EXACT SAME total number of 256-bit FMA operations (24 * steps * 16 FLOPs).

#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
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

constexpr std::size_t RING_SLOTS = 16; // 16 * 24 * 8 * 4B = 12 KB (L1D resident to isolate register spills)
constexpr std::size_t NUM_ACC = 24;
constexpr std::size_t VEC_WIDTH = 8;

extern "C" {

// Fits comfortably in architectural ymm0..ymm15 (uses only 4 accumulators + 2 operands = 6 ymm regs -> 0 hot-loop spills)
__attribute__((noinline))
void avx2_reduction_4_accumulators(
    const float* __restrict__ data,
    const float* __restrict__ weights,
    float* __restrict__ out,
    std::size_t steps
) {
    for (std::size_t group = 0; group < NUM_ACC; group += 4) {
        __m256 a0 = _mm256_load_ps(&out[(group + 0) * VEC_WIDTH]);
        __m256 a1 = _mm256_load_ps(&out[(group + 1) * VEC_WIDTH]);
        __m256 a2 = _mm256_load_ps(&out[(group + 2) * VEC_WIDTH]);
        __m256 a3 = _mm256_load_ps(&out[(group + 3) * VEC_WIDTH]);

        const __m256 w0 = _mm256_load_ps(&weights[(group + 0) * VEC_WIDTH]);
        const __m256 w1 = _mm256_load_ps(&weights[(group + 1) * VEC_WIDTH]);
        const __m256 w2 = _mm256_load_ps(&weights[(group + 2) * VEC_WIDTH]);
        const __m256 w3 = _mm256_load_ps(&weights[(group + 3) * VEC_WIDTH]);

        for (std::size_t s = 0; s < steps; ++s) {
            const std::size_t base = ((s & (RING_SLOTS - 1)) * NUM_ACC + group) * VEC_WIDTH;
            a0 = _mm256_fmadd_ps(_mm256_load_ps(&data[base + 0 * VEC_WIDTH]), w0, a0);
            a1 = _mm256_fmadd_ps(_mm256_load_ps(&data[base + 1 * VEC_WIDTH]), w1, a1);
            a2 = _mm256_fmadd_ps(_mm256_load_ps(&data[base + 2 * VEC_WIDTH]), w2, a2);
            a3 = _mm256_fmadd_ps(_mm256_load_ps(&data[base + 3 * VEC_WIDTH]), w3, a3);
        }

        _mm256_store_ps(&out[(group + 0) * VEC_WIDTH], a0);
        _mm256_store_ps(&out[(group + 1) * VEC_WIDTH], a1);
        _mm256_store_ps(&out[(group + 2) * VEC_WIDTH], a2);
        _mm256_store_ps(&out[(group + 3) * VEC_WIDTH], a3);
    }
}

// Exceeds 16 hardware ymm0..ymm15 registers: keeps 24 __m256 accumulators simultaneously live across
// the loop back-edge, forcing GCC's register allocator to spill/reload >=9 ymm vectors to [rsp + offset]
// inside EVERY single iteration of the hot loop!
__attribute__((noinline))
void avx2_reduction_24_accumulators(
    const float* __restrict__ data,
    const float* __restrict__ weights,
    float* __restrict__ out,
    std::size_t steps
) {
    #define DECL_LOAD_ACC(K) __m256 a##K = _mm256_load_ps(&out[(K) * VEC_WIDTH])
    DECL_LOAD_ACC(0);  DECL_LOAD_ACC(1);  DECL_LOAD_ACC(2);  DECL_LOAD_ACC(3);
    DECL_LOAD_ACC(4);  DECL_LOAD_ACC(5);  DECL_LOAD_ACC(6);  DECL_LOAD_ACC(7);
    DECL_LOAD_ACC(8);  DECL_LOAD_ACC(9);  DECL_LOAD_ACC(10); DECL_LOAD_ACC(11);
    DECL_LOAD_ACC(12); DECL_LOAD_ACC(13); DECL_LOAD_ACC(14); DECL_LOAD_ACC(15);
    DECL_LOAD_ACC(16); DECL_LOAD_ACC(17); DECL_LOAD_ACC(18); DECL_LOAD_ACC(19);
    DECL_LOAD_ACC(20); DECL_LOAD_ACC(21); DECL_LOAD_ACC(22); DECL_LOAD_ACC(23);
    #undef DECL_LOAD_ACC

    for (std::size_t s = 0; s < steps; ++s) {
        const std::size_t slot_base = (s & (RING_SLOTS - 1)) * NUM_ACC * VEC_WIDTH;
        // Cross-coupled subtle dependency via broadcast scalar tweak prevents compiler loop-fission!
        const __m256 eps = _mm256_set1_ps(1.0f);
        #define STEP_ACC(K) \
            a##K = _mm256_fmadd_ps( \
                _mm256_load_ps(&data[slot_base + (K) * VEC_WIDTH]), \
                _mm256_mul_ps(_mm256_load_ps(&weights[(K) * VEC_WIDTH]), eps), \
                a##K \
            )
        STEP_ACC(0);  STEP_ACC(1);  STEP_ACC(2);  STEP_ACC(3);
        STEP_ACC(4);  STEP_ACC(5);  STEP_ACC(6);  STEP_ACC(7);
        STEP_ACC(8);  STEP_ACC(9);  STEP_ACC(10); STEP_ACC(11);
        STEP_ACC(12); STEP_ACC(13); STEP_ACC(14); STEP_ACC(15);
        STEP_ACC(16); STEP_ACC(17); STEP_ACC(18); STEP_ACC(19);
        STEP_ACC(20); STEP_ACC(21); STEP_ACC(22); STEP_ACC(23);
        #undef STEP_ACC
        asm volatile("" : "+x"(a0), "+x"(a12), "+x"(a23));
    }

    #define STORE_ACC(K) _mm256_store_ps(&out[(K) * VEC_WIDTH], a##K)
    STORE_ACC(0);  STORE_ACC(1);  STORE_ACC(2);  STORE_ACC(3);
    STORE_ACC(4);  STORE_ACC(5);  STORE_ACC(6);  STORE_ACC(7);
    STORE_ACC(8);  STORE_ACC(9);  STORE_ACC(10); STORE_ACC(11);
    STORE_ACC(12); STORE_ACC(13); STORE_ACC(14); STORE_ACC(15);
    STORE_ACC(16); STORE_ACC(17); STORE_ACC(18); STORE_ACC(19);
    STORE_ACC(20); STORE_ACC(21); STORE_ACC(22); STORE_ACC(23);
    #undef STORE_ACC
}

} // extern "C"

template <typename Fn>
double bench_median_ms(Fn&& fn, int warmups, int reps) {
    for (int w = 0; w < warmups; ++w) fn();
    std::vector<double> times;
    times.reserve(reps);
    for (int r = 0; r < reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

int main(int argc, char** argv) {
    std::size_t steps = 4000000;
    int reps = 11;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--steps" && i + 1 < argc) {
            steps = static_cast<std::size_t>(std::atoll(argv[++i]));
        } else if (std::string(argv[i]) == "--reps" && i + 1 < argc) {
            reps = std::atoi(argv[++i]);
        }
    }

    const std::size_t data_elems = RING_SLOTS * NUM_ACC * VEC_WIDTH;
    const std::size_t out_elems = NUM_ACC * VEC_WIDTH;

    float* data = aligned_alloc_64(data_elems);
    float* weights = aligned_alloc_64(out_elems);
    float* out4 = aligned_alloc_64(out_elems);
    float* out24 = aligned_alloc_64(out_elems);

    for (std::size_t i = 0; i < data_elems; ++i) {
        data[i] = 0.001f * static_cast<float>((i % 17) - 8);
    }
    for (std::size_t i = 0; i < out_elems; ++i) {
        weights[i] = 0.01f * static_cast<float>((i % 13) + 1);
        out4[i] = 0.0f;
        out24[i] = 0.0f;
    }

    // Verify single-run numerical equivalence first
    avx2_reduction_4_accumulators(data, weights, out4, 1024);
    avx2_reduction_24_accumulators(data, weights, out24, 1024);
    double max_diff = 0.0;
    for (std::size_t i = 0; i < out_elems; ++i) {
        double d = std::abs(static_cast<double>(out4[i]) - static_cast<double>(out24[i]));
        if (d > max_diff) max_diff = d;
    }

    const double flops = static_cast<double>(steps) * NUM_ACC * VEC_WIDTH * 2.0;

    double ms_4acc = bench_median_ms([&]() {
        for (std::size_t i = 0; i < out_elems; ++i) out4[i] = 0.0f;
        avx2_reduction_4_accumulators(data, weights, out4, steps);
    }, 3, reps);

    double ms_24acc = bench_median_ms([&]() {
        for (std::size_t i = 0; i < out_elems; ++i) out24[i] = 0.0f;
        avx2_reduction_24_accumulators(data, weights, out24, steps);
    }, 3, reps);

    double gflops_4 = (flops / (ms_4acc * 1e-3)) / 1e9;
    double gflops_24 = (flops / (ms_24acc * 1e-3)) / 1e9;
    double degradation_ratio = ms_24acc / ms_4acc;

    std::cout << std::fixed << std::setprecision(5);
    std::cout << "{\n";
    std::cout << "  \"steps\": " << steps << ",\n";
    std::cout << "  \"total_fma_flops\": " << std::setprecision(1) << flops << ",\n";
    std::cout << "  \"numerical_max_diff_1024_steps\": " << std::scientific << std::setprecision(6) << max_diff << std::fixed << ",\n";
    std::cout << "  \"kernel_4_accumulators\": {\n";
    std::cout << "    \"live_ymm_accumulators\": 4,\n";
    std::cout << "    \"latency_ms\": " << std::setprecision(5) << ms_4acc << ",\n";
    std::cout << "    \"gflops\": " << std::setprecision(4) << gflops_4 << "\n";
    std::cout << "  },\n";
    std::cout << "  \"kernel_24_accumulators\": {\n";
    std::cout << "    \"live_ymm_accumulators\": 24,\n";
    std::cout << "    \"latency_ms\": " << std::setprecision(5) << ms_24acc << ",\n";
    std::cout << "    \"gflops\": " << std::setprecision(4) << gflops_24 << "\n";
    std::cout << "  },\n";
    std::cout << "  \"spill_slowdown_factor\": " << std::setprecision(4) << degradation_ratio << ",\n";
    std::cout << "  \"spill_throughput_loss_pct\": " << std::setprecision(2) << ((1.0 - (gflops_24 / gflops_4)) * 100.0) << "\n";
    std::cout << "}\n";

    aligned_free_64(data);
    aligned_free_64(weights);
    aligned_free_64(out4);
    aligned_free_64(out24);
    return 0;
}

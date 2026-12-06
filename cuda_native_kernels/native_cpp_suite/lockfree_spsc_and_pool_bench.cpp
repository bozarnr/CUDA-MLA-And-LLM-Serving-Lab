// Native C++17 Lock-Free SPSC Ring Buffer & Thread-Local Size-Class Memory Pool Benchmark
// (a) Transfers 20,000,000 items across producer/consumer threads comparing:
//       1) alignas(64) acquire/release SPSC Ring Buffer (cache-line isolated + shadow index caching)
//       2) False-Shared SPSC Ring Buffer (head & tail sharing a single 64B cache line -> MESI thrashing)
//       3) std::mutex Protected Ring Queue (OS/futex lock contention)
// (b) Benchmarks 10,000,000 mixed-size allocations across:
//       1) Thread-Local Size-Class Free-List Memory Pool (64B / 128B / 256B / 512B slabs, O(1) lock-free)
//       2) Standard ::operator new / ::operator delete
// (c) Emits x86-64 TSO (mov) vs ARMv8 AArch64 Weak Memory Order (ldar / stlr) barrier mapping.

#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <malloc.h>
#endif

// ============================================================================
// 1. alignas(64) Acquire/Release SPSC Ring Buffer
// ============================================================================

template <typename T, std::size_t CapacityPow2>
class AlignedLockFreeSPSC {
    static_assert((CapacityPow2 & (CapacityPow2 - 1)) == 0, "Capacity must be power of two");
    static constexpr std::size_t MASK = CapacityPow2 - 1;

    alignas(64) std::atomic<std::size_t> tail_{0}; // Written by producer, read by consumer
    alignas(64) std::size_t cached_head_{0};       // Producer-private shadow copy of head_

    alignas(64) std::atomic<std::size_t> head_{0}; // Written by consumer, read by producer
    alignas(64) std::size_t cached_tail_{0};       // Consumer-private shadow copy of tail_

    alignas(64) T buffer_[CapacityPow2];

public:
    bool try_push(const T& item) noexcept {
        const std::size_t cur_tail = tail_.load(std::memory_order_relaxed);
        const std::size_t next_tail = cur_tail + 1;
        if (next_tail - cached_head_ > CapacityPow2) {
            cached_head_ = head_.load(std::memory_order_acquire);
            if (next_tail - cached_head_ > CapacityPow2) {
                return false;
            }
        }
        buffer_[cur_tail & MASK] = item;
        // Release ensures buffer_[...] payload store is visible BEFORE tail_ update
        // x86-64 TSO: mov (compiler fence); AArch64: stlr!
        tail_.store(next_tail, std::memory_order_release);
        return true;
    }

    bool try_pop(T& out) noexcept {
        const std::size_t cur_head = head_.load(std::memory_order_relaxed);
        if (cur_head == cached_tail_) {
            // Acquire ensures buffer_[...] payload load happens AFTER observing tail_
            // x86-64 TSO: mov (compiler fence); AArch64: ldar!
            cached_tail_ = tail_.load(std::memory_order_acquire);
            if (cur_head == cached_tail_) {
                return false;
            }
        }
        out = buffer_[cur_head & MASK];
        head_.store(cur_head + 1, std::memory_order_release);
        return true;
    }
};

// Standalone extern "C" wrappers so assembly inspector can verify acquire/release -> mov (no mfence/lock)
extern "C" {
__attribute__((noinline))
bool spsc_try_push_u64(AlignedLockFreeSPSC<std::uint64_t, 65536>* q, std::uint64_t val) {
    return q->try_push(val);
}

__attribute__((noinline))
bool spsc_try_pop_u64(AlignedLockFreeSPSC<std::uint64_t, 65536>* q, std::uint64_t* out) {
    return q->try_pop(*out);
}
}

// ============================================================================
// 2. False-Shared SPSC Ring Buffer (head & tail colocate on 1 cache line)
// ============================================================================

template <typename T, std::size_t CapacityPow2>
class FalseSharedSPSC {
    static constexpr std::size_t MASK = CapacityPow2 - 1;

    struct alignas(64) SharedCacheLine {
        std::atomic<std::size_t> head{0};
        std::atomic<std::size_t> tail{0};
    } shared_;

    alignas(64) T buffer_[CapacityPow2];

public:
    bool try_push(const T& item) noexcept {
        const std::size_t cur_tail = shared_.tail.load(std::memory_order_relaxed);
        const std::size_t cur_head = shared_.head.load(std::memory_order_acquire);
        if (cur_tail - cur_head >= CapacityPow2) {
            return false;
        }
        buffer_[cur_tail & MASK] = item;
        shared_.tail.store(cur_tail + 1, std::memory_order_release);
        return true;
    }

    bool try_pop(T& out) noexcept {
        const std::size_t cur_head = shared_.head.load(std::memory_order_relaxed);
        const std::size_t cur_tail = shared_.tail.load(std::memory_order_acquire);
        if (cur_head == cur_tail) {
            return false;
        }
        out = buffer_[cur_head & MASK];
        shared_.head.store(cur_head + 1, std::memory_order_release);
        return true;
    }
};

// ============================================================================
// 3. Mutex-Protected Ring Queue
// ============================================================================

template <typename T, std::size_t CapacityPow2>
class MutexRingQueue {
    static constexpr std::size_t MASK = CapacityPow2 - 1;
    std::mutex mtx_;
    std::size_t head_{0};
    std::size_t tail_{0};
    T buffer_[CapacityPow2];

public:
    bool try_push(const T& item) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (tail_ - head_ >= CapacityPow2) {
            return false;
        }
        buffer_[tail_ & MASK] = item;
        ++tail_;
        return true;
    }

    bool try_pop(T& out) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (head_ == tail_) {
            return false;
        }
        out = buffer_[head_ & MASK];
        ++head_;
        return true;
    }
};

struct QueueBenchOutcome {
    double elapsed_ms;
    double mops_per_sec;
    bool fifo_order_verified;
    bool checksum_verified;
    std::uint64_t items_transferred;
};

template <typename QueueType>
QueueBenchOutcome run_queue_benchmark(std::uint64_t total_items) {
    auto queue_ptr = std::make_unique<QueueType>();
    std::atomic<bool> start_flag{false};
    std::atomic<bool> ready_consumer{false};
    bool order_ok = true;
    std::uint64_t consumer_sum = 0;

    std::thread consumer([&]() {
        ready_consumer.store(true, std::memory_order_release);
        while (!start_flag.load(std::memory_order_acquire)) {
            // spin until synchronized start
        }
        std::uint64_t expected = 0;
        std::uint64_t val = 0;
        while (expected < total_items) {
            if (queue_ptr->try_pop(val)) {
                if (val != expected) {
                    order_ok = false;
                }
                consumer_sum += val;
                ++expected;
            } else {
                #if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
                #endif
            }
        }
    });

    while (!ready_consumer.load(std::memory_order_acquire)) {}

    auto t0 = std::chrono::steady_clock::now();
    start_flag.store(true, std::memory_order_release);

    for (std::uint64_t i = 0; i < total_items; ++i) {
        while (!queue_ptr->try_push(i)) {
            #if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
            #endif
        }
    }

    consumer.join();
    auto t1 = std::chrono::steady_clock::now();

    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double mops = (static_cast<double>(total_items) / (ms * 1e-3)) / 1e6;

    // Unsigned 64-bit exact arithmetic (modulo 2^64) checksum match
    const std::uint64_t expected_sum = (total_items & 1ULL)
        ? (((total_items - 1ULL) / 2ULL) * total_items)
        : ((total_items / 2ULL) * (total_items - 1ULL));

    return {
        ms,
        mops,
        order_ok,
        (consumer_sum == expected_sum),
        total_items
    };
}

// ============================================================================
// 4. Thread-Local Size-Class Free-List Memory Pool (64B, 128B, 256B, 512B)
// ============================================================================

class ThreadLocalSizeClassPool {
    struct FreeNode {
        FreeNode* next;
    };

    static constexpr std::size_t NUM_CLASSES = 4;
    static constexpr std::size_t CLASS_SIZES[NUM_CLASSES] = {64, 128, 256, 512};
    static constexpr std::size_t CHUNKS_PER_SLAB = 1024;

    FreeNode* free_lists_[NUM_CLASSES]{nullptr, nullptr, nullptr, nullptr};
    std::vector<void*> slabs_;

    static inline int size_to_class(std::size_t bytes) noexcept {
        if (bytes <= 64) return 0;
        if (bytes <= 128) return 1;
        if (bytes <= 256) return 2;
        if (bytes <= 512) return 3;
        return -1;
    }

    void refill_slab(int cls) {
        const std::size_t blk_size = CLASS_SIZES[cls];
        const std::size_t total_bytes = blk_size * CHUNKS_PER_SLAB;
        #ifdef _WIN32
        char* raw = static_cast<char*>(_aligned_malloc(total_bytes, 64));
        #else
        char* raw = static_cast<char*>(std::aligned_alloc(64, total_bytes));
        #endif
        slabs_.push_back(raw);
        // Link blocks in forward address order for prefetcher friendliness
        for (std::size_t i = CHUNKS_PER_SLAB; i > 0; --i) {
            auto* node = reinterpret_cast<FreeNode*>(raw + (i - 1) * blk_size);
            node->next = free_lists_[cls];
            free_lists_[cls] = node;
        }
    }

public:
    ~ThreadLocalSizeClassPool() {
        for (void* s : slabs_) {
            #ifdef _WIN32
            _aligned_free(s);
            #else
            std::free(s);
            #endif
        }
    }

    inline void* allocate(std::size_t bytes) {
        const int cls = size_to_class(bytes);
        if (cls < 0) {
            return ::operator new(bytes);
        }
        FreeNode* head = free_lists_[cls];
        if (__builtin_expect(head == nullptr, 0)) {
            refill_slab(cls);
            head = free_lists_[cls];
        }
        free_lists_[cls] = head->next;
        return head;
    }

    inline void deallocate(void* ptr, std::size_t bytes) noexcept {
        const int cls = size_to_class(bytes);
        if (cls < 0) {
            ::operator delete(ptr);
            return;
        }
        auto* node = static_cast<FreeNode*>(ptr);
        node->next = free_lists_[cls];
        free_lists_[cls] = node;
    }
};

struct PoolBenchResult {
    double pool_ms;
    double pool_mops;
    double std_new_ms;
    double std_new_mops;
    double speedup_vs_new_delete;
    std::uint64_t checksum;
};

__attribute__((noinline))
PoolBenchResult run_memory_pool_benchmark(std::uint64_t total_allocs) {
    static constexpr std::size_t BATCH = 64;
    static constexpr std::size_t SIZES[4] = {48, 96, 200, 400};
    void* active_ptrs[BATCH];
    std::size_t active_sizes[BATCH];

    thread_local ThreadLocalSizeClassPool tl_pool;

    // Warmup pool slabs
    for (std::size_t i = 0; i < BATCH; ++i) {
        std::size_t sz = SIZES[i & 3];
        active_ptrs[i] = tl_pool.allocate(sz);
        active_sizes[i] = sz;
    }
    for (std::size_t i = 0; i < BATCH; ++i) {
        tl_pool.deallocate(active_ptrs[i], active_sizes[i]);
    }

    std::uint64_t checksum_pool = 0;
    auto t0 = std::chrono::steady_clock::now();
    std::uint64_t done = 0;
    while (done < total_allocs) {
        const std::size_t chunk = (total_allocs - done >= BATCH) ? BATCH : static_cast<std::size_t>(total_allocs - done);
        for (std::size_t i = 0; i < chunk; ++i) {
            const std::size_t sz = SIZES[(done + i) & 3];
            auto* p = static_cast<std::uint64_t*>(tl_pool.allocate(sz));
            p[0] = (done + i) ^ 0x9E3779B97F4A7C15ULL;
            asm volatile("" : : "r"(p) : "memory");
            active_ptrs[i] = p;
            active_sizes[i] = sz;
        }
        for (std::size_t i = 0; i < chunk; ++i) {
            auto* p = static_cast<std::uint64_t*>(active_ptrs[i]);
            checksum_pool += p[0];
            tl_pool.deallocate(p, active_sizes[i]);
        }
        done += chunk;
    }
    auto t1 = std::chrono::steady_clock::now();
    const double pool_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::uint64_t checksum_std = 0;
    auto t2 = std::chrono::steady_clock::now();
    done = 0;
    while (done < total_allocs) {
        const std::size_t chunk = (total_allocs - done >= BATCH) ? BATCH : static_cast<std::size_t>(total_allocs - done);
        for (std::size_t i = 0; i < chunk; ++i) {
            const std::size_t sz = SIZES[(done + i) & 3];
            auto* p = static_cast<std::uint64_t*>(::operator new(sz));
            p[0] = (done + i) ^ 0x9E3779B97F4A7C15ULL;
            asm volatile("" : : "r"(p) : "memory");
            active_ptrs[i] = p;
            active_sizes[i] = sz;
        }
        for (std::size_t i = 0; i < chunk; ++i) {
            auto* p = static_cast<std::uint64_t*>(active_ptrs[i]);
            checksum_std += p[0];
            ::operator delete(p);
        }
        done += chunk;
    }
    auto t3 = std::chrono::steady_clock::now();
    const double std_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

    const double pool_mops = (static_cast<double>(total_allocs) / (pool_ms * 1e-3)) / 1e6;
    const double std_mops = (static_cast<double>(total_allocs) / (std_ms * 1e-3)) / 1e6;

    return {
        pool_ms,
        pool_mops,
        std_ms,
        std_mops,
        (checksum_pool == checksum_std) ? (std_ms / pool_ms) : -1.0,
        checksum_pool
    };
}

int main(int argc, char** argv) {
    std::uint64_t items = 20000000ULL;
    std::uint64_t allocs = 10000000ULL;

    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--items" && i + 1 < argc) {
            items = std::strtoull(argv[++i], nullptr, 10);
        } else if (std::string(argv[i]) == "--allocs" && i + 1 < argc) {
            allocs = std::strtoull(argv[++i], nullptr, 10);
        }
    }

    // Warmup CPU frequency & thread pool before timed comparison
    (void)run_queue_benchmark<AlignedLockFreeSPSC<std::uint64_t, 65536>>(std::min<std::uint64_t>(items, 200000ULL));
    (void)run_queue_benchmark<FalseSharedSPSC<std::uint64_t, 65536>>(std::min<std::uint64_t>(items, 200000ULL));

    auto bench_median_queue = [&](auto tag_fn) {
        std::vector<QueueBenchOutcome> runs;
        runs.reserve(3);
        for (int r = 0; r < 3; ++r) {
            runs.push_back(tag_fn());
        }
        std::sort(runs.begin(), runs.end(), [](const QueueBenchOutcome& a, const QueueBenchOutcome& b) {
            return a.elapsed_ms < b.elapsed_ms;
        });
        return runs[1];
    };

    auto res_aligned = bench_median_queue([&]() { return run_queue_benchmark<AlignedLockFreeSPSC<std::uint64_t, 65536>>(items); });
    auto res_false_shared = bench_median_queue([&]() { return run_queue_benchmark<FalseSharedSPSC<std::uint64_t, 65536>>(items); });
    auto res_mutex = run_queue_benchmark<MutexRingQueue<std::uint64_t, 65536>>(items);
    auto res_pool = run_memory_pool_benchmark(allocs);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "{\n";
    std::cout << "  \"spsc_ring_buffer\": {\n";
    std::cout << "    \"items_transferred\": " << items << ",\n";
    std::cout << "    \"ring_capacity\": 65536,\n";
    std::cout << "    \"aligned_64b_acquire_release\": {\n";
    std::cout << "      \"elapsed_ms\": " << res_aligned.elapsed_ms << ",\n";
    std::cout << "      \"mops_per_sec\": " << res_aligned.mops_per_sec << ",\n";
    std::cout << "      \"fifo_order_verified\": " << (res_aligned.fifo_order_verified ? "true" : "false") << ",\n";
    std::cout << "      \"checksum_verified\": " << (res_aligned.checksum_verified ? "true" : "false") << "\n";
    std::cout << "    },\n";
    std::cout << "    \"false_shared_single_cacheline\": {\n";
    std::cout << "      \"elapsed_ms\": " << res_false_shared.elapsed_ms << ",\n";
    std::cout << "      \"mops_per_sec\": " << res_false_shared.mops_per_sec << ",\n";
    std::cout << "      \"fifo_order_verified\": " << (res_false_shared.fifo_order_verified ? "true" : "false") << ",\n";
    std::cout << "      \"checksum_verified\": " << (res_false_shared.checksum_verified ? "true" : "false") << "\n";
    std::cout << "    },\n";
    std::cout << "    \"mutex_ring_queue\": {\n";
    std::cout << "      \"elapsed_ms\": " << res_mutex.elapsed_ms << ",\n";
    std::cout << "      \"mops_per_sec\": " << res_mutex.mops_per_sec << ",\n";
    std::cout << "      \"fifo_order_verified\": " << (res_mutex.fifo_order_verified ? "true" : "false") << ",\n";
    std::cout << "      \"checksum_verified\": " << (res_mutex.checksum_verified ? "true" : "false") << "\n";
    std::cout << "    },\n";
    std::cout << "    \"speedup_aligned_vs_false_shared\": " << (res_false_shared.elapsed_ms / res_aligned.elapsed_ms) << ",\n";
    std::cout << "    \"speedup_aligned_vs_mutex\": " << (res_mutex.elapsed_ms / res_aligned.elapsed_ms) << "\n";
    std::cout << "  },\n";
    std::cout << "  \"memory_pool\": {\n";
    std::cout << "    \"allocations\": " << allocs << ",\n";
    std::cout << "    \"size_classes_bytes\": [64, 128, 256, 512],\n";
    std::cout << "    \"thread_local_freelist_ms\": " << res_pool.pool_ms << ",\n";
    std::cout << "    \"thread_local_freelist_mops\": " << res_pool.pool_mops << ",\n";
    std::cout << "    \"standard_new_delete_ms\": " << res_pool.std_new_ms << ",\n";
    std::cout << "    \"standard_new_delete_mops\": " << res_pool.std_new_mops << ",\n";
    std::cout << "    \"speedup_vs_new_delete\": " << res_pool.speedup_vs_new_delete << "\n";
    std::cout << "  },\n";
    std::cout << "  \"isa_memory_model_mapping\": {\n";
    std::cout << "    \"producer_publish_tail\": {\n";
    std::cout << "      \"cpp17_atomic\": \"tail_.store(next_tail, std::memory_order_release)\",\n";
    std::cout << "      \"x86_64_tso_asm\": \"mov QWORD PTR [rcx], rdx  (Hardware TSO preserves Store->Store order; compiler barrier only)\",\n";
    std::cout << "      \"aarch64_asm\": \"stlr x1, [x0]  (ARMv8 Store-Release prevents buffer[slot] store sinking past tail update)\"\n";
    std::cout << "    },\n";
    std::cout << "    \"consumer_observe_tail\": {\n";
    std::cout << "      \"cpp17_atomic\": \"tail_.load(std::memory_order_acquire)\",\n";
    std::cout << "      \"x86_64_tso_asm\": \"mov rax, QWORD PTR [rcx]  (Hardware TSO preserves Load->Load order; compiler barrier only)\",\n";
    std::cout << "      \"aarch64_asm\": \"ldar x0, [x1]  (ARMv8 Load-Acquire prevents speculative buffer[slot] load hoisting before tail check)\"\n";
    std::cout << "    },\n";
    std::cout << "    \"seq_cst_avoided_penalty\": {\n";
    std::cout << "      \"x86_64_seq_cst_store\": \"xchg / mov + lock or QWORD PTR [rsp], 0 (full store-buffer drain ~20-40 cycles avoided!)\",\n";
    std::cout << "      \"aarch64_seq_cst\": \"stlr + ldar pair (dmb ish full barrier avoided when paired with relaxed local loads)\"\n";
    std::cout << "    }\n";
    std::cout << "  }\n";
    std::cout << "}\n";

    return 0;
}

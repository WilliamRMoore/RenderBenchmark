#pragma once

/*
 * Persistent POSIX thread pool for configurable --threads N scaling.
 *
 * Design rules:
 *   - Zero heap allocations per dispatch (function pointer + void* ctx, no std::function).
 *   - Works cleanly with -fno-exceptions -fno-rtti.
 *   - When thread_count == 1: spawns ZERO threads and executes strictly inline
 *     with no mutexes, condition variables, or atomic operations.
 *   - When thread_count >= 2: spawns (N - 1) persistent helper threads; the main
 *     thread also pulls tiles so all N cores stay busy with dynamic load balancing.
 */

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <pthread.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
static inline void rb_cpu_pause() { _mm_pause(); }
#else
static inline void rb_cpu_pause() {}
#endif

static constexpr uint32_t RB_MAX_THREADS = 64u;
static constexpr uint32_t RB_SPIN_ITERS  = 4096u; /* brief spin before sleeping in kernel */

using ThreadJobFn = void (*)(uint32_t item_index, void* ctx);

struct ThreadPool {
    uint32_t  thread_count = 1;
    uint32_t  helper_count = 0;
    pthread_t helpers[RB_MAX_THREADS];

    /* Shared dispatch state (cache-line separated to avoid false sharing) */
    alignas(64) std::atomic<uint32_t> next_item{ 0 };
    alignas(64) std::atomic<uint32_t> helpers_done{ 0 };
    alignas(64) std::atomic<uint64_t> generation_atomic{ 0 };
    alignas(64) std::atomic<uint32_t> sleeping_helpers{ 0 };

    uint32_t    item_count = 0;
    ThreadJobFn job_fn     = nullptr;
    void*       job_ctx    = nullptr;

    pthread_mutex_t wake_mutex = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t  wake_cond  = PTHREAD_COND_INITIALIZER;
    pthread_mutex_t done_mutex = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t  done_cond  = PTHREAD_COND_INITIALIZER;
    std::atomic<bool> quit{ false };
};

static inline void thread_pool_drain_items(ThreadPool* pool) {
    ThreadJobFn fn    = pool->job_fn;
    void*       ctx   = pool->job_ctx;
    const uint32_t n  = pool->item_count;
    for (;;) {
        const uint32_t idx = pool->next_item.fetch_add(1u, std::memory_order_relaxed);
        if (idx >= n) break;
        fn(idx, ctx);
    }
}

static inline void* thread_pool_worker_main(void* arg) {
    ThreadPool* pool = static_cast<ThreadPool*>(arg);
    uint64_t seen_gen = 0;

    for (;;) {
        /* Fast path: spin briefly to avoid kernel condvar sleep/wake between passes */
        uint64_t gen = pool->generation_atomic.load(std::memory_order_acquire);
        if (gen == seen_gen) {
            for (uint32_t s = 0; s < RB_SPIN_ITERS; ++s) {
                rb_cpu_pause();
                gen = pool->generation_atomic.load(std::memory_order_acquire);
                if (gen != seen_gen) break;
            }
        }

        if (gen == seen_gen) {
            pthread_mutex_lock(&pool->wake_mutex);
            pool->sleeping_helpers.fetch_add(1u, std::memory_order_seq_cst);
            while (!pool->quit.load(std::memory_order_acquire) &&
                   pool->generation_atomic.load(std::memory_order_seq_cst) == seen_gen) {
                pthread_cond_wait(&pool->wake_cond, &pool->wake_mutex);
            }
            pool->sleeping_helpers.fetch_sub(1u, std::memory_order_relaxed);
            if (pool->quit.load(std::memory_order_acquire)) {
                pthread_mutex_unlock(&pool->wake_mutex);
                break;
            }
            seen_gen = pool->generation_atomic.load(std::memory_order_acquire);
            pthread_mutex_unlock(&pool->wake_mutex);
        } else {
            seen_gen = gen;
            if (pool->quit.load(std::memory_order_acquire)) break;
        }

        thread_pool_drain_items(pool);

        const uint32_t done = pool->helpers_done.fetch_add(1u, std::memory_order_acq_rel) + 1u;
        if (done == pool->helper_count) {
            pthread_mutex_lock(&pool->done_mutex);
            pthread_cond_signal(&pool->done_cond);
            pthread_mutex_unlock(&pool->done_mutex);
        }
    }
    return nullptr;
}

static inline bool thread_pool_init(ThreadPool* pool, uint32_t requested_threads) {
    if (requested_threads == 0u) requested_threads = 1u;
    if (requested_threads > RB_MAX_THREADS) requested_threads = RB_MAX_THREADS;

    pool->thread_count = requested_threads;
    pool->helper_count = requested_threads - 1u;
    pool->generation_atomic.store(0u, std::memory_order_relaxed);
    pool->sleeping_helpers.store(0u, std::memory_order_relaxed);
    pool->quit.store(false, std::memory_order_relaxed);

    for (uint32_t i = 0; i < pool->helper_count; ++i) {
        if (pthread_create(&pool->helpers[i], nullptr, thread_pool_worker_main, pool) != 0) {
            std::fprintf(stderr, "thread_pool_init: pthread_create failed at helper %u\n", i);
            return false;
        }
    }
    return true;
}

static inline void thread_pool_destroy(ThreadPool* pool) {
    if (pool->helper_count == 0u) return;

    pthread_mutex_lock(&pool->wake_mutex);
    pool->quit.store(true, std::memory_order_release);
    pool->generation_atomic.fetch_add(1u, std::memory_order_seq_cst);
    pthread_cond_broadcast(&pool->wake_cond);
    pthread_mutex_unlock(&pool->wake_mutex);

    for (uint32_t i = 0; i < pool->helper_count; ++i) {
        pthread_join(pool->helpers[i], nullptr);
    }
    pool->helper_count = 0u;
    pool->thread_count = 1u;
}

/* Executes fn(0..count-1, ctx). Strictly inline when thread_count == 1. */
static inline void thread_pool_parallel_for(
    ThreadPool* pool,
    uint32_t    count,
    ThreadJobFn fn,
    void*       ctx) {
    if (count == 0u) return;

    /* Pure single-threaded fast path: zero atomics, zero locks, zero wake cost. */
    if (pool->helper_count == 0u || count == 1u) {
        for (uint32_t i = 0; i < count; ++i) {
            fn(i, ctx);
        }
        return;
    }

    pool->job_fn     = fn;
    pool->job_ctx    = ctx;
    pool->item_count = count;
    pool->next_item.store(0u, std::memory_order_relaxed);
    pool->helpers_done.store(0u, std::memory_order_relaxed);

    pool->generation_atomic.fetch_add(1u, std::memory_order_seq_cst);

    /* Only hit the kernel mutex/condvar if at least one helper actually went to sleep */
    if (pool->sleeping_helpers.load(std::memory_order_seq_cst) != 0u) {
        pthread_mutex_lock(&pool->wake_mutex);
        pthread_cond_broadcast(&pool->wake_cond);
        pthread_mutex_unlock(&pool->wake_mutex);
    }

    /* Calling thread participates as worker #0 */
    thread_pool_drain_items(pool);

    /* Wait for helper threads to finish (brief spin before condvar wait) */
    if (pool->helpers_done.load(std::memory_order_acquire) < pool->helper_count) {
        for (uint32_t s = 0; s < RB_SPIN_ITERS; ++s) {
            rb_cpu_pause();
            if (pool->helpers_done.load(std::memory_order_acquire) >= pool->helper_count) {
                return;
            }
        }
        pthread_mutex_lock(&pool->done_mutex);
        while (pool->helpers_done.load(std::memory_order_acquire) < pool->helper_count) {
            pthread_cond_wait(&pool->done_cond, &pool->done_mutex);
        }
        pthread_mutex_unlock(&pool->done_mutex);
    }
}

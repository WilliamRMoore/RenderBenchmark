//! Persistent spin-wait thread pool mirroring `workers/cpp/src/thread_pool.h`.
//!
//! Design:
//!   - `--threads 1`: spawns ZERO threads and runs strictly inline (no atomics, no locks).
//!   - `--threads N` (`N >= 2`): spawns `N - 1` persistent OS threads with cache-line-padded
//!     atomic counters and a brief `spin_loop()` before sleeping on a `Condvar`.
//!   - Exposes a safe, zero-allocation `parallel_for(count, |idx| ...)` API so
//!     `rb-worker-rs-safe` can stay `#![forbid(unsafe_code)]`.

use std::cell::UnsafeCell;
use std::hint::spin_loop;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

pub const RB_MAX_THREADS: usize = 64;
const RB_SPIN_ITERS: u32 = 4096;

#[repr(align(64))]
struct PaddedUsize(AtomicUsize);

#[repr(align(64))]
struct PaddedU64(AtomicU64);

#[derive(Clone, Copy)]
struct JobDesc {
    trampoline: fn(*const (), usize),
    data: *const (),
    item_count: usize,
}

impl Default for JobDesc {
    fn default() -> Self {
        fn noop(_: *const (), _: usize) {}
        Self {
            trampoline: noop,
            data: core::ptr::null(),
            item_count: 0,
        }
    }
}

// Safety: JobDesc is only written by the main thread before bumping `generation` (SeqCst)
// and read by helpers only after observing that new `generation`, while the main thread
// blocks until all helpers finish.
unsafe impl Send for JobDesc {}
unsafe impl Sync for JobDesc {}

struct Shared {
    helper_count: usize,

    next_item: PaddedUsize,
    helpers_done: PaddedUsize,
    generation: PaddedU64,
    sleeping_helpers: PaddedUsize,

    job: UnsafeCell<JobDesc>,
    quit: AtomicBool,

    wake_lock: Mutex<()>,
    wake_cond: Condvar,
    done_lock: Mutex<()>,
    done_cond: Condvar,
}

unsafe impl Sync for Shared {}

fn drain_items(shared: &Shared) {
    let job = unsafe { *shared.job.get() };
    let n = job.item_count;
    loop {
        let idx = shared.next_item.0.fetch_add(1, Ordering::Relaxed);
        if idx >= n {
            break;
        }
        (job.trampoline)(job.data, idx);
    }
}

fn worker_main(shared: Arc<Shared>) {
    let mut seen_gen = 0u64;

    loop {
        // Fast path: spin briefly to avoid kernel condvar sleep/wake between passes.
        let mut gen = shared.generation.0.load(Ordering::Acquire);
        if gen == seen_gen {
            for _ in 0..RB_SPIN_ITERS {
                spin_loop();
                gen = shared.generation.0.load(Ordering::Acquire);
                if gen != seen_gen {
                    break;
                }
            }
        }

        if gen == seen_gen {
            let mut guard = shared.wake_lock.lock().unwrap();
            shared.sleeping_helpers.0.fetch_add(1, Ordering::SeqCst);
            while !shared.quit.load(Ordering::Acquire)
                && shared.generation.0.load(Ordering::SeqCst) == seen_gen
            {
                guard = shared.wake_cond.wait(guard).unwrap();
            }
            shared.sleeping_helpers.0.fetch_sub(1, Ordering::Relaxed);
            if shared.quit.load(Ordering::Acquire) {
                break;
            }
            seen_gen = shared.generation.0.load(Ordering::Acquire);
        } else {
            seen_gen = gen;
            if shared.quit.load(Ordering::Acquire) {
                break;
            }
        }

        drain_items(&shared);

        let done = shared.helpers_done.0.fetch_add(1, Ordering::AcqRel) + 1;
        if done == shared.helper_count {
            let _guard = shared.done_lock.lock().unwrap();
            shared.done_cond.notify_one();
        }
    }
}

pub struct RbThreadPool {
    pub thread_count: usize,
    pub helper_count: usize,
    shared: Arc<Shared>,
    helpers: Vec<JoinHandle<()>>,
}

impl RbThreadPool {
    /// Create a persistent pool with `requested_threads` total workers (including the caller).
    /// Passing `0` auto-detects available CPU parallelism.
    pub fn new(mut requested_threads: usize) -> Self {
        if requested_threads == 0 {
            requested_threads = thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1);
        }
        requested_threads = requested_threads.clamp(1, RB_MAX_THREADS);
        let helper_count = requested_threads - 1;

        let shared = Arc::new(Shared {
            helper_count,
            next_item: PaddedUsize(AtomicUsize::new(0)),
            helpers_done: PaddedUsize(AtomicUsize::new(0)),
            generation: PaddedU64(AtomicU64::new(0)),
            sleeping_helpers: PaddedUsize(AtomicUsize::new(0)),
            job: UnsafeCell::new(JobDesc::default()),
            quit: AtomicBool::new(false),
            wake_lock: Mutex::new(()),
            wake_cond: Condvar::new(),
            done_lock: Mutex::new(()),
            done_cond: Condvar::new(),
        });

        let mut helpers = Vec::with_capacity(helper_count);
        for i in 0..helper_count {
            let s = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("rb_worker_{}", i + 1))
                .spawn(move || worker_main(s))
                .expect("failed to spawn worker thread");
            helpers.push(handle);
        }

        Self {
            thread_count: requested_threads,
            helper_count,
            shared,
            helpers,
        }
    }

    /// Execute `job(0..count)` across the pool.
    /// Strictly inline when `thread_count == 1` or `count <= 1`.
    #[inline]
    pub fn parallel_for<F>(&self, count: usize, job: F)
    where
        F: Fn(usize) + Sync,
    {
        if count == 0 {
            return;
        }

        // Pure single-threaded fast path: zero atomics, zero locks, zero wake cost.
        if self.helper_count == 0 || count == 1 {
            for i in 0..count {
                job(i);
            }
            return;
        }

        fn call_job<F: Fn(usize) + Sync>(ptr: *const (), idx: usize) {
            let f = unsafe { &*(ptr.cast::<F>()) };
            f(idx);
        }

        let shared = &self.shared;
        unsafe {
            *shared.job.get() = JobDesc {
                trampoline: call_job::<F>,
                data: (&job as *const F).cast::<()>(),
                item_count: count,
            };
        }
        shared.next_item.0.store(0, Ordering::Relaxed);
        shared.helpers_done.0.store(0, Ordering::Relaxed);

        shared.generation.0.fetch_add(1, Ordering::SeqCst);

        // Only acquire the wake mutex if at least one helper actually went to sleep.
        if shared.sleeping_helpers.0.load(Ordering::SeqCst) != 0 {
            let _guard = shared.wake_lock.lock().unwrap();
            shared.wake_cond.notify_all();
        }

        // Calling thread participates as worker #0.
        drain_items(shared);

        if shared.helpers_done.0.load(Ordering::Acquire) < self.helper_count {
            for _ in 0..RB_SPIN_ITERS {
                spin_loop();
                if shared.helpers_done.0.load(Ordering::Acquire) >= self.helper_count {
                    return;
                }
            }
            let mut guard = shared.done_lock.lock().unwrap();
            while shared.helpers_done.0.load(Ordering::Acquire) < self.helper_count {
                guard = shared.done_cond.wait(guard).unwrap();
            }
        }
    }

    /// Execute `job(idx, &mut slice[idx])` in parallel over disjoint mutable elements.
    /// Zero `unsafe` in the caller — each thread gets exclusive `&mut T` access to distinct items.
    #[inline]
    pub fn parallel_for_slice_mut<T, F>(&self, items: &mut [T], job: F)
    where
        T: Send,
        F: Fn(usize, &mut T) + Sync,
    {
        let len = items.len();
        if len == 0 {
            return;
        }
        if self.helper_count == 0 || len == 1 {
            for (i, item) in items.iter_mut().enumerate() {
                job(i, item);
            }
            return;
        }

        struct SliceCtx<'a, T, F> {
            ptr: *mut T,
            job: &'a F,
        }
        // Safety: each index `idx` is claimed uniquely via atomic `fetch_add(1)`,
        // so no two threads ever access the same `&mut T`.
        unsafe impl<'a, T: Send, F: Sync> Sync for SliceCtx<'a, T, F> {}

        let ctx = SliceCtx {
            ptr: items.as_mut_ptr(),
            job: &job,
        };
        let ctx_ref = &ctx;
        self.parallel_for(len, |idx| {
            let elem = unsafe { &mut *ctx_ref.ptr.add(idx) };
            (ctx_ref.job)(idx, elem);
        });
    }
}

impl Drop for RbThreadPool {
    fn drop(&mut self) {
        if self.helper_count == 0 {
            return;
        }
        {
            let _guard = self.shared.wake_lock.lock().unwrap();
            self.shared.quit.store(true, Ordering::Release);
            self.shared.generation.0.fetch_add(1, Ordering::SeqCst);
            self.shared.wake_cond.notify_all();
        }
        for handle in self.helpers.drain(..) {
            let _ = handle.join();
        }
    }
}

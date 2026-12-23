package main

import (
	"runtime"
	"sync"
	"sync/atomic"
)

const rbSpinIters = 4096

// ThreadJobFn is called for each item index in [0, count).
type ThreadJobFn func(itemIdx uint32)

// ThreadPool is a persistent goroutine pool mirroring workers/cpp/src/thread_pool.h.
//   - When threadCount == 1: spawns ZERO goroutines and executes strictly inline
//     with zero atomics, mutexes, channels, or sync overhead.
//   - When threadCount >= 2: spawns (N - 1) persistent worker goroutines pulling
//     items dynamically via a cache-line-padded atomic counter.
type ThreadPool struct {
	ThreadCount uint32
	helperCount uint32

	// Cache-line separated atomic counters to prevent false sharing
	_           [64]byte
	nextItem    atomic.Uint32
	_           [60]byte
	helpersDone atomic.Uint32
	_           [60]byte
	generation  atomic.Uint64
	_           [56]byte
	sleeping    atomic.Uint32
	_           [60]byte

	itemCount uint32
	jobFn     ThreadJobFn

	wakeMu sync.Mutex
	wakeCh chan struct{}
	doneCh chan struct{}
	quit   atomic.Bool
	wg     sync.WaitGroup
}

func newThreadPool(requested uint32) *ThreadPool {
	if requested == 0 {
		requested = 1
	}
	if requested > 64 {
		requested = 64
	}
	p := &ThreadPool{
		ThreadCount: requested,
		helperCount: requested - 1,
	}
	if p.helperCount > 0 {
		runtime.GOMAXPROCS(int(requested))
		p.wakeCh = make(chan struct{})
		p.doneCh = make(chan struct{}, 1)
		p.wg.Add(int(p.helperCount))
		for i := uint32(0); i < p.helperCount; i++ {
			go p.workerLoop()
		}
	}
	return p
}

func (p *ThreadPool) drainItems() {
	fn := p.jobFn
	n := p.itemCount
	for {
		idx := p.nextItem.Add(1) - 1
		if idx >= n {
			return
		}
		fn(idx)
	}
}

func (p *ThreadPool) workerLoop() {
	defer p.wg.Done()
	// Pin helper OS thread to avoid goroutine migration jitter across cores.
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	var seenGen uint64
	for {
		gen := p.generation.Load()
		if gen == seenGen {
			for s := 0; s < rbSpinIters; s++ {
				gen = p.generation.Load()
				if gen != seenGen {
					break
				}
			}
		}

		if gen == seenGen {
			p.wakeMu.Lock()
			ch := p.wakeCh
			p.sleeping.Add(1)
			gen = p.generation.Load()
			if !p.quit.Load() && gen == seenGen {
				p.wakeMu.Unlock()
				<-ch
				p.sleeping.Add(^uint32(0)) // decrement
			} else {
				p.sleeping.Add(^uint32(0))
				p.wakeMu.Unlock()
			}
			if p.quit.Load() {
				return
			}
			seenGen = p.generation.Load()
		} else {
			seenGen = gen
			if p.quit.Load() {
				return
			}
		}

		p.drainItems()

		done := p.helpersDone.Add(1)
		if done == p.helperCount {
			select {
			case p.doneCh <- struct{}{}:
			default:
			}
		}
	}
}

func (p *ThreadPool) Close() {
	if p.helperCount == 0 {
		return
	}
	p.wakeMu.Lock()
	p.quit.Store(true)
	p.generation.Add(1)
	close(p.wakeCh)
	p.wakeMu.Unlock()
	p.wg.Wait()
	p.helperCount = 0
	p.ThreadCount = 1
}

// ParallelFor executes fn(0..count-1). Strictly inline when ThreadCount == 1.
func (p *ThreadPool) ParallelFor(count uint32, fn ThreadJobFn) {
	if count == 0 {
		return
	}
	if p.helperCount == 0 || count == 1 {
		for i := uint32(0); i < count; i++ {
			fn(i)
		}
		return
	}

	p.jobFn = fn
	p.itemCount = count
	p.nextItem.Store(0)
	p.helpersDone.Store(0)

	// Drain any stale completion token
	select {
	case <-p.doneCh:
	default:
	}

	p.generation.Add(1)

	if p.sleeping.Load() != 0 {
		p.wakeMu.Lock()
		old := p.wakeCh
		p.wakeCh = make(chan struct{})
		close(old)
		p.wakeMu.Unlock()
	}

	// Main thread participates as worker #0
	p.drainItems()

	// Spin briefly before blocking on doneCh
	if p.helpersDone.Load() < p.helperCount {
		for s := 0; s < rbSpinIters; s++ {
			if p.helpersDone.Load() >= p.helperCount {
				return
			}
		}
		for p.helpersDone.Load() < p.helperCount {
			<-p.doneCh
		}
	}
}

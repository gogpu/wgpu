//go:build !(js && wasm)

package core

import (
	"sync"

	"github.com/gogpu/wgpu/internal/hal"
)

// destroyQueueState is the device teardown state of a DestroyQueue:
// Open → Draining → Closed.
type destroyQueueState uint8

const (
	// destroyQueueOpen is normal operation: Defer, Triage and FlushAll.
	destroyQueueOpen destroyQueueState = iota
	// destroyQueueDraining is set when the device enters Closing: callbacks
	// and re-entrant defers are drained to a fixpoint while the HAL device is
	// still alive.
	destroyQueueDraining
	// destroyQueueClosed is set after the final empty check: no callback may
	// run or be appended after it.
	destroyQueueClosed
)

// DeferredDestroy represents a resource destruction that is deferred until the
// GPU completes the submission that was active when the resource was released.
type DeferredDestroy struct {
	submissionIndex uint64 // GPU submission that must complete before destroy
	destroyFn       func() // HAL destroy callback
	label           string // debug label for logging
}

// TrackedSubmission holds Clone'd ResourceRefs associated with a GPU submission.
// When the GPU completes this submission (index <= completedIndex), all refs
// are Drop()'d, decrementing their reference counts and potentially triggering
// destruction when no other owners remain.
//
// This is the Phase 2 per-command-buffer tracking mechanism: resources are
// Clone'd when used during encoding, transferred here on Submit, and Drop'd
// when the GPU finishes.
type TrackedSubmission struct {
	index uint64
	refs  []*ResourceRef
}

// DestroyQueue tracks in-flight GPU submissions and defers resource destruction
// until GPU completion. This prevents use-after-free when the application
// releases a resource while the GPU is still using it in a submitted command.
//
// Matches Rust wgpu-core's LifetimeTracker pattern where resource Drop only
// fires after triage_submissions confirms the fence has passed.
//
// Usage:
//  1. On resource Release(): call Defer(lastSubmissionIndex, destroyFn)
//  2. On Queue.Submit(): call Triage(PollCompleted()) to destroy completed resources
//  3. On Device.Release(): call FlushAll() to destroy everything
//
// Phase 2 adds TrackSubmission() for per-command-buffer resource tracking:
//
//	On Queue.Submit(): call TrackSubmission(subIdx, refs) with Clone'd refs
//	On Triage(): completed submissions' refs are Drop()'d
//
// Teardown closes the queue: SetDraining when the device enters Closing,
// FlushAll as the fixpoint, and CloseIfEmpty once no item or callback remains.
// After Closed a late Defer is a protocol violation: it is error-logged and
// its callback is never run.
//
// Thread-safe for concurrent use.
type DestroyQueue struct {
	mu      sync.Mutex
	cond    *sync.Cond
	state   destroyQueueState
	active  int
	pending []DeferredDestroy
	tracked []TrackedSubmission
}

// NewDestroyQueue creates a new DestroyQueue.
func NewDestroyQueue() *DestroyQueue {
	q := &DestroyQueue{}
	q.cond = sync.NewCond(&q.mu)
	return q
}

// Defer schedules a resource for destruction after the GPU completes the
// submission identified by index. The destroyFn callback (typically calling
// halDevice.DestroyBuffer, DestroyTexture, etc.) will be invoked by a future
// Triage() call once completedIndex >= index.
//
// During Draining a re-entrant Defer is still appended and picked up by the
// FlushAll fixpoint; after Closed it is a protocol violation: the callback is
// dropped and an error is logged, never run against a destroyed device.
//
// Parameters:
//   - index: the submission index that must complete before destruction
//   - label: debug label for the resource (for logging)
//   - fn: callback that performs the actual HAL destruction
func (q *DestroyQueue) Defer(index uint64, label string, fn func()) {
	if q == nil {
		return
	}
	q.mu.Lock()
	if q.state == destroyQueueClosed {
		q.mu.Unlock()
		hal.Logger().Error("wgpu: DestroyQueue.Defer after device close", "label", label)
		return
	}
	q.pending = append(q.pending, DeferredDestroy{
		submissionIndex: index,
		destroyFn:       fn,
		label:           label,
	})
	q.mu.Unlock()
}

// TrackSubmission associates Clone'd ResourceRefs with a GPU submission.
// When Triage() confirms the submission has completed, all refs are Drop()'d.
//
// This is the Phase 2 per-command-buffer tracking entry point. Called by
// Queue.Submit() after HAL submit succeeds.
//
// Parameters:
//   - index: the submission index from HAL Queue.Submit()
//   - refs: Clone'd ResourceRef pointers from command encoding
func (q *DestroyQueue) TrackSubmission(index uint64, refs []*ResourceRef) {
	if q == nil || len(refs) == 0 {
		return
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.state == destroyQueueClosed {
		return
	}
	q.tracked = append(q.tracked, TrackedSubmission{index: index, refs: refs})
}

// Triage checks which deferred destructions can now proceed because their
// associated GPU submissions have completed (submissionIndex <= completedIndex).
// Resources whose submissions are still in-flight are retained.
//
// Also Drop()'s ResourceRefs from completed TrackedSubmissions (Phase 2).
//
// Callbacks and ref Drop()'s are executed OUTSIDE the mutex to prevent deadlocks
// when an onZero callback re-enters the DestroyQueue (ADR-056: ref.Drop() ->
// onZero -> dq.Defer() must not deadlock with Triage holding the lock).
//
// This should be called after each Queue.Submit() with the result of
// hal.Queue.PollCompleted().
func (q *DestroyQueue) Triage(completedIndex uint64) {
	if q == nil {
		return
	}
	// Collect completed items under the lock; execute callbacks outside.
	var completedDestroys []func()
	var completedRefs []*ResourceRef

	q.mu.Lock()
	if q.state == destroyQueueClosed {
		q.mu.Unlock()
		return
	}

	// Triage deferred destroys (Phase 1).
	n := 0
	for i := range q.pending {
		if q.pending[i].submissionIndex <= completedIndex {
			completedDestroys = append(completedDestroys, q.pending[i].destroyFn)
		} else {
			q.pending[n] = q.pending[i]
			n++
		}
	}
	// Clear references in the tail to avoid retaining destroy closures.
	for i := n; i < len(q.pending); i++ {
		q.pending[i] = DeferredDestroy{}
	}
	q.pending = q.pending[:n]

	// Triage tracked submissions (Phase 2).
	tn := 0
	for i := range q.tracked {
		if q.tracked[i].index <= completedIndex {
			completedRefs = append(completedRefs, q.tracked[i].refs...)
		} else {
			q.tracked[tn] = q.tracked[i]
			tn++
		}
	}
	for i := tn; i < len(q.tracked); i++ {
		q.tracked[i] = TrackedSubmission{}
	}
	q.tracked = q.tracked[:tn]

	if len(completedDestroys) == 0 && len(completedRefs) == 0 {
		q.mu.Unlock()
		return
	}
	q.active++
	q.mu.Unlock()

	// Execute Phase 1 destroy callbacks outside the lock.
	for _, fn := range completedDestroys {
		fn()
	}

	// Drop Phase 2 refs outside the lock.
	// onZero callbacks may call q.Defer() — safe because the lock is released.
	for _, ref := range completedRefs {
		ref.Drop()
	}

	q.finishWork()
}

// FlushAll destroys all pending resources regardless of GPU completion status.
// Called during device shutdown when all GPU work is (or should be) complete.
// Also Drop()'s all tracked submission refs (Phase 2).
//
// Callbacks and ref Drop()'s are executed outside the mutex to prevent deadlocks
// when an onZero callback re-enters the DestroyQueue (ADR-056).
//
// It repeats until the queue is empty: a destroy or a dropped ref can defer
// the destruction of what it held (a bind group its views and samplers, a
// view its texture), and those must run before the device is destroyed too.
// Each resource is destroyed once, so the chain is finite.
func (q *DestroyQueue) FlushAll() {
	if q == nil {
		return
	}
	for {
		q.mu.Lock()
		if q.state == destroyQueueClosed {
			q.mu.Unlock()
			return
		}

		// Take ownership of slices and clear under the lock.
		destroys := q.pending
		tracked := q.tracked
		q.pending = nil
		q.tracked = nil
		if len(destroys) == 0 && len(tracked) == 0 {
			q.mu.Unlock()
			return
		}
		q.active++
		q.mu.Unlock()

		// Execute Phase 1 destroy callbacks outside the lock.
		for i := range destroys {
			destroys[i].destroyFn()
		}

		// Drop Phase 2 refs outside the lock.
		for i := range tracked {
			for _, ref := range tracked[i].refs {
				ref.Drop()
			}
		}

		q.finishWork()
	}
}

// finishWork ends one active callback batch and wakes a waiter for active == 0.
func (q *DestroyQueue) finishWork() {
	q.mu.Lock()
	q.active--
	if q.active == 0 && q.cond != nil {
		q.cond.Broadcast()
	}
	q.mu.Unlock()
}

// SetDraining moves the queue to Draining when the device enters Closing.
func (q *DestroyQueue) SetDraining() {
	if q == nil {
		return
	}
	q.mu.Lock()
	if q.state == destroyQueueOpen {
		q.state = destroyQueueDraining
	}
	q.mu.Unlock()
}

// CloseIfEmpty moves a Draining queue to Closed when no pending item, tracked
// submission or active callback remains. The caller holds the device registry
// lock (lock order registry.mu → q.mu) and has verified no live child or
// in-flight teardown remains. Returns true when the queue is closed.
func (q *DestroyQueue) CloseIfEmpty() bool {
	if q == nil {
		return true
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.state == destroyQueueClosed {
		return true
	}
	if q.state != destroyQueueDraining {
		return false
	}
	if len(q.pending) != 0 || len(q.tracked) != 0 || q.active != 0 {
		return false
	}
	q.state = destroyQueueClosed
	return true
}

// WaitActiveEmpty blocks until no callback batch is executing.
func (q *DestroyQueue) WaitActiveEmpty() {
	if q == nil || q.cond == nil {
		return
	}
	q.mu.Lock()
	for q.active > 0 {
		q.cond.Wait()
	}
	q.mu.Unlock()
}

// hasWork reports whether pending items, tracked submissions or active
// callbacks remain. It takes q.mu, so the caller must not hold q.mu.
func (q *DestroyQueue) hasWork() bool {
	if q == nil {
		return false
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	return len(q.pending) != 0 || len(q.tracked) != 0 || q.active != 0
}

// Len returns the number of pending deferred destructions. For testing only.
func (q *DestroyQueue) Len() int {
	if q == nil {
		return 0
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	return len(q.pending)
}

// TrackedLen returns the number of tracked submissions. For testing only.
func (q *DestroyQueue) TrackedLen() int {
	if q == nil {
		return 0
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	return len(q.tracked)
}

//go:build !rust && !(js && wasm)

package resource

import (
	"context"
	"runtime"
	"sync/atomic"
	"unsafe"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/core"
	"github.com/gogpu/wgpu/internal/hal"
)

// bufferCleanupRef holds the data needed to destroy a buffer's HAL resources
// from a runtime.AddCleanup callback. This struct must NOT reference the Buffer
// itself — runtime.AddCleanup requires the callback argument to be independent
// of the cleaned-up object to avoid preventing garbage collection.
type bufferCleanupRef struct {
	label     string
	released  *atomic.Bool
	ref       *core.ResourceRef // for Ref.Drop() in GC path
	destroyFn func()            // fallback if no ResourceRef
}

// Buffer represents a GPU buffer.
type Buffer struct {
	core    *core.Buffer
	device  core.DeviceView
	cleanup runtime.Cleanup
	// released is heap-allocated separately so that the cleanup ref can share
	// it without holding an interior pointer into the Buffer struct. An interior
	// pointer would make the Buffer reachable from the cleanup arg, preventing
	// GC collection and causing the cleanup to never fire.
	released *atomic.Bool
	// child is the device registry handle when the buffer was created through
	// the device; the zero value for unregistered buffers.
	child core.ChildHandle
}

// SetChildHandle stores the registry handle the device registered the buffer
// under.
func (b *Buffer) SetChildHandle(h core.ChildHandle) {
	if b != nil {
		b.child = h
	}
}

// ChildHandle returns the registry handle, or the zero handle for an
// unregistered buffer.
func (b *Buffer) ChildHandle() core.ChildHandle {
	if b == nil {
		return core.ChildHandle{}
	}
	return b.child
}

// SettleChild marks the buffer released and stops its GC cleanup. It is
// idempotent; the device sweep calls it before DestroyChildHAL.
func (b *Buffer) SettleChild() {
	if b == nil || b.released == nil {
		return
	}
	if !b.released.Swap(true) {
		b.cleanup.Stop()
	}
}

// DestroyChildHAL performs the buffer's actual HAL destruction and tracker
// cleanup after the registry claimed it.
func (b *Buffer) DestroyChildHAL() {
	if b == nil || b.core == nil {
		return
	}
	b.core.DestroyHAL()
}

// ReleasedFlag returns the buffer's released flag for the device registry.
func (b *Buffer) ReleasedFlag() *atomic.Bool {
	if b == nil {
		return nil
	}
	return b.released
}

// ChildDestroyer returns the core buffer state as the registry's destroyer,
// so the registry never holds the GC-cleaned wrapper.
func (b *Buffer) ChildDestroyer() core.ChildDestroyer {
	if b == nil || b.core == nil {
		return nil
	}
	return b.core
}

// Size returns the buffer size in bytes.
func (b *Buffer) Size() uint64 { return b.core.Size() }

// Usage returns the buffer's usage flags.
func (b *Buffer) Usage() gputypes.BufferUsage { return b.core.Usage() }

// Label returns the buffer's debug label.
func (b *Buffer) Label() string { return b.core.Label() }

// Release drops the application's ownership reference to the buffer.
//
// If the buffer is still referenced by in-flight GPU submissions (Clone'd
// via SetBindGroup/SetVertexBuffer/CopyBufferToBuffer), the HAL buffer
// stays alive until the GPU completes and Phase 2 Triage drops all tracked
// refs. The onZero callback (set at CreateBuffer) fires only when the last
// reference drops, HAL-destroying the buffer. This matches Rust wgpu's
// Arc<Buffer> Drop behavior — deterministic, refcount-driven destruction.
//
// If the buffer was never encoded, refcount goes 1→0 immediately and the
// HAL buffer is destroyed inline.
func (b *Buffer) Release() {
	if b.released == nil || !b.released.CompareAndSwap(false, true) {
		return
	}

	b.cleanup.Stop()

	if b.core == nil {
		return
	}

	if b.core.Ref != nil {
		b.core.Ref.Drop()
		return
	}

	// Fallback: no ResourceRef (legacy or test path) — destroy immediately.
	b.core.Destroy()
}

// MapState returns the current mapping state of the buffer.
//
// This is a synchronized snapshot — the state may change immediately
// after return if another goroutine calls Unmap or Destroy, but the
// value reflects the state at the moment of the call.
func (b *Buffer) MapState() MapState {
	if b == nil || b.core == nil {
		return MapStateUnmapped
	}
	return mapStateFromCore(b.core.CurrentMapState())
}

// Map blocks until a CPU-visible mapping is established for the given
// byte range, or until ctx is canceled.
//
// The buffer must have been created with BufferUsageMapRead or
// BufferUsageMapWrite matching mode. offset must be a multiple of 8 and
// size must be a multiple of 4 (WebGPU MAP_ALIGNMENT).
//
// After Map succeeds, call MappedRange to obtain a byte view and Unmap
// when finished. The primary usage pattern mirrors database/sql rows:
//
//	if err := buf.Map(ctx, wgpu.MapModeRead, 0, size); err != nil {
//	    return err
//	}
//	defer buf.Unmap()
//	rng, _ := buf.MappedRange(0, size)
//	data := rng.Bytes()
//
// Map drives Device.Poll internally; callers do not need to schedule
// polling themselves. If you need non-blocking behavior use MapAsync.
func (b *Buffer) Map(ctx context.Context, mode MapMode, offset, size uint64) error {
	if b == nil || b.core == nil {
		return core.ErrReleased
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return err
	}

	pending, err := b.MapAsync(mode, offset, size)
	if err != nil {
		return err
	}
	// Drain the device once synchronously — for backends that complete
	// instantly (software, noop) and for the common case where the
	// buffer has no in-flight submission this returns immediately with
	// the map already resolved.
	if b.device != nil {
		b.device.Poll(core.PollPoll)
	}
	if done, werr := pending.Status(); done {
		pending.Release()
		return werr
	}
	// Wait with the caller's context; a PollWait runs inside Device.Poll
	// concurrently with Wait so the HAL fence advances even if nobody
	// else calls Submit before the context deadline.
	if b.device != nil {
		// Kick a PollWait on a worker goroutine so Wait's select unblocks
		// as soon as the fence advances. Allocation is a single channel
		// inside MapPending.Wait; the zero-alloc path is Status-driven.
		go func() {
			b.device.Poll(core.PollWait)
		}()
	}
	werr := pending.Wait(ctx)
	pending.Release()
	return werr
}

// MapAsync initiates a buffer map without blocking the caller.
//
// Returns a *MapPending handle that resolves once the GPU submission
// that last wrote to the buffer completes. The caller must periodically
// drive Device.Poll(PollPoll) (or, more commonly, rely on the auto-poll
// at the tail of Queue.Submit) to let the mapping resolve.
//
// Validation errors surface synchronously — alignment, usage mismatch,
// range overflow, already-mapped state, etc. A returned MapPending is
// always valid; its Status() may resolve as failed later if the buffer
// is destroyed or the map is canceled.
func (b *Buffer) MapAsync(mode MapMode, offset, size uint64) (*MapPending, error) {
	if b == nil || b.core == nil {
		return nil, core.ErrReleased
	}
	cerr := b.core.BeginMap(mode.toInternal(), offset, size)
	if cerr != nil {
		return nil, coreErrToTyped(cerr)
	}
	// Register the buffer on the device's pending-map tracker so
	// Device.Poll eventually calls hal.MapBuffer. Use the latest known
	// submission index as the completion gate; if no Submit has happened
	// yet the index is 0 and a subsequent Poll resolves immediately.
	subIdx := uint64(0)
	if b.device != nil {
		subIdx = b.device.LastSubmissionIndex()
	}
	if testHookAfterBeginMap != nil {
		testHookAfterBeginMap()
	}
	if dev := b.core.Device(); dev == nil || !dev.RegisterPendingMap(subIdx, b.core) {
		// The device entered Closing/Closed before registration: the buffer
		// was or will be swept and must not be appended after the final
		// pending-map abort. MarkDestroyed wakes the waiter idempotently.
		b.core.MarkDestroyed()
	}
	return acquireMapPending(b, b.core.Waiter()), nil
}

// MappedRange returns a safe view over the mapped region [offset, offset+size).
//
// The buffer must be in the Mapped state (Map or MapAsync resolved).
// The returned range overlaps with neither the rest of the buffer nor
// any previously-returned MappedRange that has not been Unmap'd — WebGPU
// spec §5.3.4 forbids overlapping getMappedRange calls on the same
// buffer and we enforce this synchronously.
//
// The returned slice (via MappedRange.Bytes) is invalidated by Unmap.
func (b *Buffer) MappedRange(offset, size uint64) (*MappedRange, error) {
	if b == nil || b.core == nil {
		return nil, core.ErrReleased
	}
	if offset%8 != 0 || size%4 != 0 {
		return nil, ErrMapAlignment
	}
	if cerr := b.core.TryRegisterMappedRange(offset, size); cerr != nil {
		return nil, coreErrToTyped(cerr)
	}
	base, pendingOffset, _, ok := b.core.MappingInfo()
	if !ok || base == nil {
		return nil, ErrMapNotMapped
	}
	// The HAL returned a pointer at pendingOffset; shift it so m.data
	// points at the user-requested offset.
	delta := offset - pendingOffset
	var data unsafe.Pointer
	if delta == 0 {
		data = base
	} else {
		data = unsafe.Add(base, uintptr(delta))
	}
	m := acquireMappedRange()
	m.buf = b
	m.offset = offset
	m.size = size
	m.gen = b.core.Generation()
	m.data = data
	return m, nil
}

// Unmap releases the current mapping and invalidates all outstanding
// MappedRange handles for this buffer. Safe to call multiple times;
// a second call returns ErrMapNotMapped.
//
// Unmap also cancels a Pending map (the associated MapPending resolves
// with ErrMapCancelled).
func (b *Buffer) Unmap() error {
	if b == nil || b.core == nil {
		return core.ErrReleased
	}
	if b.device == nil {
		return core.ErrReleased
	}
	halDev := b.device.HALDevice()
	// We do not require halDev != nil — Unmap on a device-destroyed
	// buffer still clears the state machine; the HAL call is skipped.
	sl := b.core.Device().SnatchLock()
	if sl == nil {
		return core.ErrReleased
	}
	guard := sl.Read()
	defer guard.Release()
	if cerr := b.core.UnmapBuffer(guard, halDev); cerr != nil {
		return coreErrToTyped(cerr)
	}
	return nil
}

// NewBuffer builds a Buffer over core state and the shared device view.
//
// It is the production constructor: it allocates the released flag (heap
// allocated so the cleanup ref can share it without an interior pointer) and
// arms the GC cleanup. The device that creates a buffer is the only caller.
func NewBuffer(coreBuf *core.Buffer, device core.DeviceView) *Buffer {
	b := &Buffer{core: coreBuf, device: device, released: new(atomic.Bool)}
	b.armCleanup()
	return b
}

// NewBufferFromCore builds a Buffer over core state with no device and no GC
// cleanup. White-box validation tests and diagnostics use it to inspect the
// core state without arming a cleanup that would outlive the test.
func NewBufferFromCore(coreBuf *core.Buffer) *Buffer {
	return &Buffer{core: coreBuf, released: new(atomic.Bool)}
}

// CoreBuffer returns the core buffer state the encoder and queue record
// against.
func (b *Buffer) CoreBuffer() *core.Buffer {
	if b == nil {
		return nil
	}
	return b.core
}

// HALBuffer returns the HAL buffer, or nil when the buffer is not resident.
func (b *Buffer) HALBuffer() hal.Buffer {
	if b == nil {
		return nil
	}
	return b.halBuffer()
}

// Device returns the shared device view the buffer was created on.
func (b *Buffer) Device() core.DeviceView {
	if b == nil {
		return nil
	}
	return b.device
}

// IsReleased reports whether Release has run on the buffer.
func (b *Buffer) IsReleased() bool { return b != nil && b.released != nil && b.released.Load() }

// halBuffer returns the underlying HAL buffer.
func (b *Buffer) halBuffer() hal.Buffer {
	if b.core == nil || b.device == nil {
		return nil
	}
	if !b.core.HasHAL() {
		return nil
	}
	guard := b.device.Core().SnatchLock().Read()
	defer guard.Release()
	return b.core.Raw(guard)
}

// armCleanup registers a runtime.AddCleanup handler on the buffer.
// When GC collects the buffer without an explicit Release(), the cleanup
// schedules deferred destruction via DestroyQueue — the same path as Release().
//
// The cleanup ref struct captures only the label, the released flag, the core
// ResourceRef and the destroy function — NOT the Buffer pointer itself. This is a Go 1.24
// runtime.AddCleanup requirement: the callback argument must not reference the
// object being cleaned up.
//
// A method rather than a package-level function: the device that builds the
// buffer must be able to arm it without naming an unexported declaration of
// this file across a package boundary (ADR-070 §11 grain note); the fields it
// touches stay private to the buffer.
func (b *Buffer) armCleanup() {
	coreBuf := b.core
	if coreBuf == nil {
		// No core state (test or wrong-construction path): nothing to destroy,
		// and there is no valid cleanup ref to build.
		return
	}
	b.cleanup = runtime.AddCleanup(b, func(ref bufferCleanupRef) {
		if !ref.released.CompareAndSwap(false, true) {
			return
		}
		hal.Logger().Warn("wgpu: Buffer released by GC (missing explicit Release)", "label", ref.label)
		if ref.ref != nil {
			ref.ref.Drop()
		} else {
			ref.destroyFn()
		}
	}, bufferCleanupRef{
		label:    coreBuf.Label(),
		released: b.released,
		ref:      coreBuf.Ref,
		destroyFn: func() {
			coreBuf.Destroy()
		},
	})
}

//go:build !rust && !(js && wasm)

package resource

import (
	"sync/atomic"

	"github.com/gogpu/wgpu/internal/core"
	"github.com/gogpu/wgpu/internal/hal"
)

// QuerySet represents a set of GPU queries (occlusion, timestamp, etc.).
type QuerySet struct {
	core   *core.QuerySet
	device core.DeviceView
	// released is the CAS guard that admits exactly one destroy: concurrent
	// Release calls see CompareAndSwap succeed for one caller only. It is nil
	// only on an unguarded zero value, whose Release is a no-op.
	released *atomic.Bool
	// child is the device registry handle when the query set was created
	// through the device; the zero value for unregistered query sets.
	child core.ChildHandle
}

// SetChildHandle stores the registry handle the device registered the query
// set under.
func (qs *QuerySet) SetChildHandle(h core.ChildHandle) {
	if qs != nil {
		qs.child = h
	}
}

// ChildHandle returns the registry handle, or the zero handle for an
// unregistered query set.
func (qs *QuerySet) ChildHandle() core.ChildHandle {
	if qs == nil {
		return core.ChildHandle{}
	}
	return qs.child
}

// SettleChild marks the query set released. It is idempotent; the device
// sweep calls it before DestroyChildHAL.
func (qs *QuerySet) SettleChild() {
	if qs != nil && qs.released != nil {
		qs.released.Store(true)
	}
}

// DestroyChildHAL performs the query set's actual HAL destruction after the
// registry claimed it.
func (qs *QuerySet) DestroyChildHAL() {
	if qs == nil || qs.core == nil {
		return
	}
	qs.core.Destroy()
}

// ReleasedFlag returns the query set's released flag for the device registry.
func (qs *QuerySet) ReleasedFlag() *atomic.Bool {
	if qs == nil {
		return nil
	}
	return qs.released
}

// ChildDestroyer returns the core query set as the registry's destroyer.
func (qs *QuerySet) ChildDestroyer() core.ChildDestroyer {
	if qs == nil || qs.core == nil {
		return nil
	}
	return qs.core
}

// NewQuerySet builds a query set over core state and the shared device view.
func NewQuerySet(coreSet *core.QuerySet, device core.DeviceView) *QuerySet {
	return &QuerySet{core: coreSet, device: device, released: new(atomic.Bool)}
}

// Core returns the core query set, or nil.
func (qs *QuerySet) Core() *core.QuerySet {
	if qs == nil {
		return nil
	}
	return qs.core
}

// Device returns the shared device view the query set was created on.
func (qs *QuerySet) Device() core.DeviceView {
	if qs == nil {
		return nil
	}
	return qs.device
}

// Type returns the query set type.
func (qs *QuerySet) Type() QueryType {
	if qs == nil || qs.core == nil {
		return QueryTypeOcclusion
	}
	return QueryType(qs.core.QueryType())
}

// Count returns the number of queries in the set.
func (qs *QuerySet) Count() uint32 {
	if qs == nil || qs.core == nil {
		return 0
	}
	return qs.core.Count()
}

// HALQuerySet returns the underlying HAL query set while holding the device
// snatch lock, or nil after the query set or its device has been released.
func (qs *QuerySet) HALQuerySet() hal.QuerySet {
	if qs == nil || qs.core == nil || qs.device == nil || qs.device.Core() == nil || qs.IsReleased() {
		return nil
	}

	guard := qs.device.Core().SnatchLock().Read()
	defer guard.Release()

	return qs.core.Raw(guard)
}

// LiveCore returns the core query set, or nil when the query set is nil or
// released, so core validation rejects it. Release defers the core
// destruction, so the core object alone does not show a released set.
func (qs *QuerySet) LiveCore() *core.QuerySet {
	if qs == nil || qs.IsReleased() {
		return nil
	}
	return qs.core
}

// IsReleased reports whether the application released the query set. Release
// defers the core destruction, so the core object alone does not show it.
func (qs *QuerySet) IsReleased() bool {
	return qs != nil && qs.released != nil && qs.released.Load()
}

// Release drops the application's reference to the query set. The HAL query
// set is destroyed once no command buffer that recorded it references it any
// more and the GPU has completed those submissions: a query set released after
// its timestamp writes or a resolve were recorded stays valid for that work
// (P1-CORE-021).
func (qs *QuerySet) Release() {
	if qs == nil || qs.released == nil || !qs.released.CompareAndSwap(false, true) {
		return
	}
	if qs.core == nil {
		return
	}
	if qs.core.Ref != nil {
		qs.core.Ref.Drop()
		return
	}

	// No reference count: destroy after the submissions in flight.
	halDevice := qs.device.HALDevice()
	if halDevice == nil {
		qs.core.Destroy()
		return
	}

	dq := qs.device.DestroyQueue()
	if dq == nil {
		qs.core.Destroy()
		return
	}

	subIdx := qs.device.LastSubmissionIndex()
	coreQS := qs.core
	dq.Defer(subIdx, "QuerySet", func() {
		coreQS.Destroy()
	})
}

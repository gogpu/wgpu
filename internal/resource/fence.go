//go:build !rust && !(js && wasm)

package resource

import (
	"sync/atomic"

	"github.com/gogpu/wgpu/internal/core"
	"github.com/gogpu/wgpu/internal/hal"
)

// Fence is a GPU synchronization primitive.
// Fences allow CPU-GPU synchronization by signaling when submitted work completes.
//
// Fences are created via Device.CreateFence and should be released via Release()
// when no longer needed.
type Fence struct {
	hal    hal.Fence
	device core.DeviceView
	// released is the CAS guard that admits exactly one destroy: concurrent
	// Release calls see CompareAndSwap succeed for one caller only. It is nil
	// only on an unguarded zero value, whose Release is a no-op.
	released *atomic.Bool
	// child is the device registry handle when the fence was created through
	// the device; the zero value for unregistered fences.
	child core.ChildHandle
}

// SetChildHandle stores the registry handle the device registered the fence
// under.
func (f *Fence) SetChildHandle(h core.ChildHandle) {
	if f != nil {
		f.child = h
	}
}

// ChildHandle returns the registry handle, or the zero handle for an
// unregistered fence.
func (f *Fence) ChildHandle() core.ChildHandle {
	if f == nil {
		return core.ChildHandle{}
	}
	return f.child
}

// SettleChild marks the fence released. It is idempotent; the device sweep
// calls it before DestroyChildHAL.
func (f *Fence) SettleChild() {
	if f != nil && f.released != nil {
		f.released.Store(true)
	}
}

// DestroyChildHAL performs the fence's actual HAL destruction after the
// registry claimed it.
func (f *Fence) DestroyChildHAL() {
	if f == nil || f.device == nil {
		return
	}
	if hd := f.device.HALDevice(); hd != nil {
		hd.DestroyFence(f.hal)
	}
}

// ReleasedFlag returns the fence's released flag for the device registry.
func (f *Fence) ReleasedFlag() *atomic.Bool {
	if f == nil {
		return nil
	}
	return f.released
}

// ChildDestroyer returns the fence as the registry's destroyer. No GC cleanup
// is armed for fences, so holding the wrapper is safe.
func (f *Fence) ChildDestroyer() core.ChildDestroyer {
	if f == nil {
		return nil
	}
	return f
}

// NewFence builds a fence over a HAL object and the shared device view.
func NewFence(halFence hal.Fence, device core.DeviceView) *Fence {
	return &Fence{hal: halFence, device: device, released: new(atomic.Bool)}
}

// HAL returns the HAL fence, or nil.
func (f *Fence) HAL() hal.Fence {
	if f == nil {
		return nil
	}
	return f.hal
}

// IsReleased reports whether Release has run on the fence.
func (f *Fence) IsReleased() bool {
	return f != nil && f.released != nil && f.released.Load()
}

// Release destroys the fence.
// After this call, the fence must not be used.
func (f *Fence) Release() {
	if f.released == nil || !f.released.CompareAndSwap(false, true) {
		return
	}
	if f.device == nil {
		return
	}
	if f.child.IsValid() && f.device.Core() != nil {
		f.device.Core().DestroyChild(f.child, false, 0, "Fence")
		return
	}
	halDevice := f.device.HALDevice()
	if halDevice != nil {
		halDevice.DestroyFence(f.hal)
	}
}

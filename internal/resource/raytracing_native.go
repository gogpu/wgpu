//go:build !rust && !(js && wasm)

package resource

import (
	"runtime"
	"sync/atomic"

	"github.com/gogpu/wgpu/internal/core"
	"github.com/gogpu/wgpu/internal/hal"
)

// asCleanupRef holds what a runtime.AddCleanup callback needs to drop an
// acceleration structure's ownership reference. It must not reference the
// Blas or Tlas itself.
type asCleanupRef struct {
	kind     string
	label    string
	released *atomic.Bool
	drop     func()
}

func registerASCleanup[T any](obj *T, ref asCleanupRef) runtime.Cleanup {
	return runtime.AddCleanup(obj, func(ref asCleanupRef) {
		if !ref.released.CompareAndSwap(false, true) {
			return
		}
		hal.Logger().Warn("wgpu: "+ref.kind+" released by GC (missing explicit Release)", "label", ref.label)
		ref.drop()
	}, ref)
}

// Blas is the implementation of a bottom-level acceleration structure: the
// application's ownership reference on a core BLAS. Experimental; requires
// FeatureRayQuery.
type Blas struct {
	core     *core.Blas
	released *atomic.Bool
	cleanup  runtime.Cleanup
	// child is the device registry handle when the BLAS was created through
	// the device; the zero value for unregistered BLASes.
	child core.ChildHandle
}

// SetChildHandle stores the registry handle the device registered the BLAS
// under.
func (b *Blas) SetChildHandle(h core.ChildHandle) {
	if b != nil {
		b.child = h
	}
}

// ChildHandle returns the registry handle, or the zero handle for an
// unregistered BLAS.
func (b *Blas) ChildHandle() core.ChildHandle {
	if b == nil {
		return core.ChildHandle{}
	}
	return b.child
}

// SettleChild marks the BLAS released and stops its GC cleanup. It is
// idempotent; the device sweep calls it before DestroyChildHAL.
func (b *Blas) SettleChild() {
	if b == nil || b.released == nil {
		return
	}
	if !b.released.Swap(true) {
		b.cleanup.Stop()
	}
}

// DestroyChildHAL performs the BLAS's actual HAL destruction after the
// registry claimed it.
func (b *Blas) DestroyChildHAL() {
	if b == nil || b.core == nil {
		return
	}
	b.core.Destroy()
}

// ReleasedFlag returns the BLAS's released flag for the device registry.
func (b *Blas) ReleasedFlag() *atomic.Bool {
	if b == nil {
		return nil
	}
	return b.released
}

// ChildDestroyer returns the core BLAS as the registry's destroyer, so the
// registry never holds the GC-cleaned wrapper.
func (b *Blas) ChildDestroyer() core.ChildDestroyer {
	if b == nil || b.core == nil {
		return nil
	}
	return b.core
}

// NewBlas wraps a core BLAS the device created, taking over its creation
// reference, and arms its GC cleanup.
func NewBlas(c *core.Blas) *Blas {
	b := &Blas{core: c, released: new(atomic.Bool)}
	b.cleanup = registerASCleanup(b, asCleanupRef{
		kind: "Blas", label: c.Label(), released: b.released, drop: c.Ref.Drop,
	})
	return b
}

// Core returns the core BLAS, or nil for a zero value.
func (b *Blas) Core() *core.Blas {
	if b == nil {
		return nil
	}
	return b.core
}

// IsReleased reports whether Release has run on the BLAS (or it is a zero
// value).
func (b *Blas) IsReleased() bool {
	return b == nil || b.released == nil || b.released.Load()
}

// Release drops the application's reference to the BLAS. The acceleration
// structure is destroyed once no in-flight command buffer and no TLAS
// references it anymore.
func (b *Blas) Release() {
	if b == nil || b.released == nil || !b.released.CompareAndSwap(false, true) {
		return
	}
	b.cleanup.Stop()
	b.core.Ref.Drop()
}

// Tlas is the implementation of a top-level acceleration structure: the
// application's ownership reference on a core TLAS, and the references it
// holds on the BLASes its instance slots point at (in Rust, each TlasInstance
// holds an Arc<Blas>). Experimental; requires FeatureRayQuery.
//
// Tlas is not safe for concurrent use.
// tlasShared is the wrapper-independent state the device registry holds as a
// TLAS's destroyer and the GC cleanup shares: it never references the Tlas
// wrapper.
type tlasShared struct {
	released     atomic.Bool
	slotsDropped atomic.Bool
	slotRefs     []*core.Blas
	core         *core.Tlas
}

func (s *tlasShared) DestroyChildHAL() {
	if s == nil {
		return
	}
	if s.slotsDropped.CompareAndSwap(false, true) {
		for _, held := range s.slotRefs {
			if held != nil {
				held.Ref.Drop()
			}
		}
	}
	if s.core != nil {
		s.core.Destroy()
	}
}

type Tlas struct {
	core     *core.Tlas
	released *atomic.Bool
	cleanup  runtime.Cleanup
	// child is the device registry handle when the TLAS was created through
	// the device; the zero value for unregistered TLASes.
	child core.ChildHandle
	// shared holds the GC-cleanup-reachable state; the registry references it
	// instead of the wrapper.
	shared *tlasShared
	// slotsDropped ensures the slot references are dropped exactly once among
	// Release, the GC cleanup and the device sweep.
	slotsDropped *atomic.Bool

	// slotRefs[i] is the BLAS whose reference the TLAS holds for instance
	// slot i, taken when the public wrapper sets the slot (RetainSlot).
	slotRefs []*core.Blas
}

// NewTlas wraps a core TLAS the device created, taking over its creation
// reference, with MaxInstances empty slots, and arms its GC cleanup.
func NewTlas(c *core.Tlas) *Tlas {
	shared := &tlasShared{
		slotRefs: make([]*core.Blas, c.MaxInstances()),
		core:     c,
	}
	t := &Tlas{
		core:         c,
		released:     &shared.released,
		shared:       shared,
		slotsDropped: &shared.slotsDropped,
		slotRefs:     shared.slotRefs,
	}
	// The cleanup drops the slot refs too; it captures the shared state, not t.
	t.cleanup = registerASCleanup(t, asCleanupRef{
		kind: "Tlas", label: c.Label(), released: t.released,
		drop: func() {
			if shared.slotsDropped.CompareAndSwap(false, true) {
				for _, held := range shared.slotRefs {
					if held != nil {
						held.Ref.Drop()
					}
				}
			}
			c.Ref.Drop()
		},
	})
	return t
}

// SetChildHandle stores the registry handle the device registered the TLAS
// under.
func (t *Tlas) SetChildHandle(h core.ChildHandle) {
	if t != nil {
		t.child = h
	}
}

// ChildHandle returns the registry handle, or the zero handle for an
// unregistered TLAS.
func (t *Tlas) ChildHandle() core.ChildHandle {
	if t == nil {
		return core.ChildHandle{}
	}
	return t.child
}

// SettleChild marks the TLAS released and stops its GC cleanup. It is
// idempotent; the device sweep calls it before DestroyChildHAL.
func (t *Tlas) SettleChild() {
	if t == nil || t.released == nil {
		return
	}
	if !t.released.Swap(true) {
		t.cleanup.Stop()
	}
}

// dropSlotRefs drops the references the TLAS holds on the BLASes of its
// instance slots, exactly once among Release, the GC cleanup and the sweep.
func (t *Tlas) dropSlotRefs() {
	if t == nil {
		return
	}
	if t.slotsDropped != nil && !t.slotsDropped.CompareAndSwap(false, true) {
		return
	}
	for i, held := range t.slotRefs {
		if held != nil {
			held.Ref.Drop()
			t.slotRefs[i] = nil
		}
	}
}

// DestroyChildHAL performs the TLAS's actual HAL destruction after the
// registry claimed it, dropping the slot and build-dependency references.
func (t *Tlas) DestroyChildHAL() {
	if t == nil {
		return
	}
	if t.shared != nil {
		t.shared.DestroyChildHAL()
		return
	}
	t.dropSlotRefs()
	if t.core != nil {
		t.core.Destroy()
	}
}

// ReleasedFlag returns the TLAS's released flag for the device registry.
func (t *Tlas) ReleasedFlag() *atomic.Bool {
	if t == nil {
		return nil
	}
	return t.released
}

// ChildDestroyer returns the TLAS's wrapper-independent teardown state.
func (t *Tlas) ChildDestroyer() core.ChildDestroyer {
	if t == nil || t.shared == nil {
		return nil
	}
	return t.shared
}

// Core returns the core TLAS, or nil for a zero value.
func (t *Tlas) Core() *core.Tlas {
	if t == nil {
		return nil
	}
	return t.core
}

// HAL returns the HAL acceleration structure, or nil if it is destroyed.
func (t *Tlas) HAL() hal.AccelerationStructure {
	if t == nil {
		return nil
	}
	return t.core.HAL()
}

// IsReleased reports whether Release has run on the TLAS (or it is a zero
// value).
func (t *Tlas) IsReleased() bool {
	return t == nil || t.released == nil || t.released.Load()
}

// Release drops the application's reference to the TLAS and to the BLASes
// its instance slots hold. The acceleration structure is destroyed once no
// in-flight command buffer or bind group references it anymore.
func (t *Tlas) Release() {
	if t == nil || t.released == nil || !t.released.CompareAndSwap(false, true) {
		return
	}
	t.cleanup.Stop()
	t.dropSlotRefs()
	t.core.Ref.Drop()
}

// RetainSlot moves slot i's held BLAS reference to want (nil empties the
// slot). The public wrapper calls it whenever it sets a slot. Reports whether
// want is held: a destroyed BLAS cannot be retained, and the slot then holds
// nothing, so HoldsSlot reports the mismatch at the next build. After
// Release it takes no reference: Release has already dropped the slot
// references and stopped the cleanup, so nothing would drop a new one.
func (t *Tlas) RetainSlot(i int, want *Blas) bool {
	if t.IsReleased() {
		return false
	}
	wantCore := want.Core()
	held := t.slotRefs[i]
	if held == wantCore {
		return wantCore == nil || !wantCore.IsDestroyed()
	}
	ok := true
	if wantCore != nil {
		if wantCore.IsDestroyed() {
			wantCore, ok = nil, false
		} else {
			wantCore.Ref.Clone()
		}
	}
	if held != nil {
		held.Ref.Drop()
	}
	t.slotRefs[i] = wantCore
	return ok
}

// RetainSlots retains blasAt(i) for every slot i, as RetainSlot does for
// each, when the public wrapper sets all slots at once. A slot whose BLAS is
// destroyed holds nothing, and HoldsSlot reports it at the next build.
func (t *Tlas) RetainSlots(blasAt func(i int) *Blas) {
	if t.IsReleased() {
		return
	}
	for i := range t.slotRefs {
		t.RetainSlot(i, blasAt(i))
	}
}

// HoldsSlot reports whether slot i holds a live reference on want, as a
// build of a slot that references want requires.
func (t *Tlas) HoldsSlot(i int, want *Blas) bool {
	wantCore := want.Core()
	return wantCore != nil && t.slotRefs[i] == wantCore && !wantCore.IsDestroyed()
}

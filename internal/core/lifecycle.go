//go:build !(js && wasm)

package core

import (
	"context"
	"log/slog"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/gogpu/wgpu/internal/hal"
)

// lifecycleState is the device's lifecycle for child creation and teardown:
// Open → Closing → Closed.
type lifecycleState uint8

const (
	// lifecycleOpen accepts new child registrations and child destroy claims.
	lifecycleOpen lifecycleState = iota
	// lifecycleClosing rejects new creations and child destroy claims: the
	// sweep owns every remaining child.
	lifecycleClosing
	// lifecycleClosed is set after the sweep, the DestroyQueue close, and the
	// HAL device destroy.
	lifecycleClosed
)

// childState is one registry slot's ownership state.
type childState uint8

const (
	// childSlotFree is an unused registry slot.
	childSlotFree childState = iota
	// childAlive is a live registered child owned by the application/refs.
	childAlive
	// childDestroying is claimed by exactly one destroyer; the entry stays
	// registered until its HAL destroy completes.
	childDestroying
)

// ChildKind identifies a HAL-owning resource tracked by the device registry.
type ChildKind uint8

const (
	ChildKindBuffer ChildKind = iota + 1
	ChildKindTexture
	ChildKindTextureView
	ChildKindSampler
	ChildKindBindGroup
	ChildKindBindGroupLayout
	ChildKindPipelineLayout
	ChildKindShaderModule
	ChildKindRenderPipeline
	ChildKindComputePipeline
	ChildKindQuerySet
	ChildKindFence
	// ChildKindBlas and ChildKindTlas cover the ray-query resources added
	// after the rev-3 design (public API #452); they are HAL-owning children
	// created through the device and need the same teardown guarantees.
	ChildKindBlas
	ChildKindTlas
)

// childKindNames maps each ChildKind to its stable report/log name.
var childKindNames = [...]string{
	ChildKindBuffer:          "Buffer",
	ChildKindTexture:         "Texture",
	ChildKindTextureView:     "TextureView",
	ChildKindSampler:         "Sampler",
	ChildKindBindGroup:       "BindGroup",
	ChildKindBindGroupLayout: "BindGroupLayout",
	ChildKindPipelineLayout:  "PipelineLayout",
	ChildKindShaderModule:    "ShaderModule",
	ChildKindRenderPipeline:  "RenderPipeline",
	ChildKindComputePipeline: "ComputePipeline",
	ChildKindQuerySet:        "QuerySet",
	ChildKindFence:           "Fence",
	ChildKindBlas:            "Blas",
	ChildKindTlas:            "Tlas",
}

// String returns the kind's name. Unknown values format as
// "ChildKind(<n>)" and never panic.
func (k ChildKind) String() string {
	if int(k) > 0 && int(k) < len(childKindNames) {
		return childKindNames[k]
	}
	return "ChildKind(" + strconv.Itoa(int(k)) + ")"
}

// childSweepOrder is the D5 public-child sweep order: dependents before the
// resources they use (a bind group before its views/samplers/textures, a
// pipeline before its layout, a view before its texture).
var childSweepOrder = [...]ChildKind{
	ChildKindBindGroup,
	ChildKindTlas,
	ChildKindBlas,
	ChildKindRenderPipeline,
	ChildKindComputePipeline,
	ChildKindPipelineLayout,
	ChildKindBindGroupLayout,
	ChildKindShaderModule,
	ChildKindTextureView,
	ChildKindSampler,
	ChildKindQuerySet,
	ChildKindFence,
	ChildKindTexture,
	ChildKindBuffer,
}

// ChildHandle is the stable slot index a registered child carries while it is
// registered (stored on its wrapper). The zero value means unregistered (a
// legacy, test or FromHAL resource).
type ChildHandle struct {
	slot uint32 // registry slot index + 1; 0 is the zero value
	gen  uint32 // registration generation of the slot
}

// IsValid reports whether the handle was returned by a registration.
func (h ChildHandle) IsValid() bool { return h.slot != 0 }

// The registry stores the child's released flag and a destroyer object rather
// than closures or a wrapper reference for GC-cleaned types: a forgotten
// buffer, bind group, BLAS or TLAS still becomes unreachable and its
// runtime.AddCleanup can run. The destroyer performs the actual HAL destroy and
// child-local cleanup (tracker release, held-ref drops, map cancellation) after
// a claim, with no registry or queue lock held, and never touches the registry.

// ChildDestroyer is the non-allocating teardown contract of a registered
// child: implementations hold the HAL handles and local bookkeeping the child
// needs, and never the GC-cleaned wrapper itself.
type ChildDestroyer interface {
	DestroyChildHAL()
}

// surfaceViewDestroyer is implemented by a child destroyer whose child is
// bound to a surface (a TextureView created from SurfaceTexture.CreateView).
// The surface teardown paths use it to find the views that must die before
// the swapchain is unconfigured, reconfigured or destroyed.
type surfaceViewDestroyer interface {
	SurfaceCore() *Surface
}

// Survivor describes one live registered child the Release sweep tore down.
// It carries no pointers; Label is the string header from the descriptor.
type Survivor struct {
	Kind  ChildKind
	Label string
}

// childEntry is one registry slot. Slots are allocated from a free list and
// grown amortized; no per-entry map or list node is allocated.
type childEntry struct {
	settle    *atomic.Bool
	destroyer ChildDestroyer
	// surface is the surface this child is bound to (surface texture views),
	// or nil for ordinary children.
	surface *Surface
	label   string
	kind    ChildKind
	gen     uint32
	state   childState
}

// deviceLifecycle coordinates child creation, registration and exactly-once
// destruction with device teardown. It lives behind a pointer on Device so
// value copies of the legacy ID-based API share it; nil means a device built
// by the legacy API with no HAL lifecycle.
//
// All state transitions happen under mu. cond broadcasts every change of
// state, creationInflight, destroyInflight and sweepDone, so a closing device
// can wait without polling. Lock order when both are held: registry.mu → q.mu
// (DestroyQueue); no hook runs under either lock.
type deviceLifecycle struct {
	mu               sync.Mutex
	cond             *sync.Cond
	state            lifecycleState
	sweepDone        bool
	creationInflight int
	destroyInflight  int
	entries          []childEntry
	free             []uint32
	lastSurvivors    []Survivor
}

func newDeviceLifecycle() *deviceLifecycle {
	l := &deviceLifecycle{}
	l.cond = sync.NewCond(&l.mu)
	return l
}

// BeginChildCreation enters the device's creation barrier before a child HAL
// creation. It returns false when the device is closing or closed and never
// increments the in-flight count in that case. Every successful call must be
// paired with either CommitChildCreation or EndChildCreation.
func (d *Device) BeginChildCreation() bool {
	l := d.lifecycle
	if l == nil {
		return true
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.state != lifecycleOpen {
		return false
	}
	l.creationInflight++
	return true
}

// CommitChildCreation completes a creation whose HAL object (and wrapper, when
// registered) exists. When the device is still open and hooks is non-nil it
// registers the child Alive and returns its handle with true; with nil hooks
// it only ends the creation (an internal device-owned resource, disposed by
// the device itself) and returns the zero handle with true.
//
// When the device is closing or closed it returns zero and false and leaves
// the creation in flight: the caller must destroy the created HAL object (the
// device stays alive until it does) and then call EndChildCreation.
func (d *Device) CommitChildCreation(kind ChildKind, label string, settle *atomic.Bool, destroyer ChildDestroyer) (ChildHandle, bool) {
	l := d.lifecycle
	if l == nil {
		return ChildHandle{}, true
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.state != lifecycleOpen {
		return ChildHandle{}, false
	}
	var h ChildHandle
	if settle != nil || destroyer != nil {
		h = l.registerLocked(kind, label, settle, destroyer)
	}
	if l.creationInflight > 0 {
		l.creationInflight--
	}
	l.cond.Broadcast()
	return h, true
}

// EndChildCreation ends a creation that produced no accepted child: a HAL
// create failure, or a rejected CommitChildCreation after the caller
// destroyed the created object.
func (d *Device) EndChildCreation() {
	l := d.lifecycle
	if l == nil {
		return
	}
	l.mu.Lock()
	if l.creationInflight > 0 {
		l.creationInflight--
	}
	l.cond.Broadcast()
	l.mu.Unlock()
}

// registerLocked allocates the next slot for a child and returns its handle.
func (l *deviceLifecycle) registerLocked(kind ChildKind, label string, settle *atomic.Bool, destroyer ChildDestroyer) ChildHandle {
	var idx uint32
	if n := len(l.free); n > 0 {
		idx = l.free[n-1]
		l.free = l.free[:n-1]
	} else {
		idx = uint32(len(l.entries)) //nolint:gosec // G115: registry slot count fits uint32
		l.entries = append(l.entries, childEntry{})
	}
	e := &l.entries[idx]
	e.gen++
	if e.gen == 0 {
		e.gen = 1
	}
	e.kind = kind
	e.label = label
	e.settle = settle
	e.destroyer = destroyer
	e.surface = nil
	if sv, ok := destroyer.(surfaceViewDestroyer); ok {
		e.surface = sv.SurfaceCore()
	}
	e.state = childAlive
	return ChildHandle{slot: idx + 1, gen: e.gen}
}

// entryLocked returns the live entry a handle names, or nil when the handle is
// stale, freed, or from another generation.
func (l *deviceLifecycle) entryLocked(h ChildHandle) *childEntry {
	if h.slot == 0 {
		return nil
	}
	idx := int(h.slot - 1)
	if idx >= len(l.entries) {
		return nil
	}
	e := &l.entries[idx]
	if e.state == childSlotFree || e.gen != h.gen {
		return nil
	}
	return e
}

// DestroyChild claims a registered Alive child and runs its destruction when
// the device is Open. When deferToQueue is true and the device has a queue,
// the HAL destroy runs from a queue callback at submissionIndex; otherwise it
// runs inline. It returns true when this caller claimed the child. A child
// already Destroying or slot-free, or a device Closing/Closed, yields false:
// the sweep owns the child after Closing.
func (d *Device) DestroyChild(h ChildHandle, deferToQueue bool, submissionIndex uint64, queueLabel string) bool {
	l := d.lifecycle
	if l == nil {
		return false
	}
	l.mu.Lock()
	if l.state != lifecycleOpen {
		l.mu.Unlock()
		return false
	}
	e := l.entryLocked(h)
	if e == nil || e.state != childAlive {
		l.mu.Unlock()
		return false
	}
	e.state = childDestroying
	l.destroyInflight++
	settle, destroyer := e.settle, e.destroyer
	l.mu.Unlock()

	if settle != nil {
		settle.Store(true)
	}
	dq := d.destroyQueue
	if deferToQueue && dq != nil {
		dq.Defer(submissionIndex, queueLabel, func() {
			if destroyer != nil {
				destroyer.DestroyChildHAL()
			}
			d.finishChild(h)
		})
		// Wake a closing sweep that may be waiting for this deferred destroy
		// to reach the Draining queue.
		l.mu.Lock()
		if l.state != lifecycleOpen {
			l.cond.Broadcast()
		}
		l.mu.Unlock()
		return true
	}
	if destroyer != nil {
		destroyer.DestroyChildHAL()
	}
	d.finishChild(h)
	return true
}

// finishChild marks a Destroying entry Dead (frees its slot) and decrements
// the destroy-in-flight count.
func (d *Device) finishChild(h ChildHandle) {
	l := d.lifecycle
	if l == nil {
		return
	}
	l.mu.Lock()
	e := l.entryLocked(h)
	if e != nil && e.state == childDestroying {
		e.state = childSlotFree
		e.settle = nil
		e.destroyer = nil
		e.surface = nil
		e.label = ""
		e.kind = 0
		l.free = append(l.free, h.slot-1)
		if l.destroyInflight > 0 {
			l.destroyInflight--
		}
	}
	l.cond.Broadcast()
	l.mu.Unlock()
}

// SweepSurfaceViews destroys every registered child bound to surface before
// the caller unconfigures, reconfigures or destroys the surface's swapchain.
// The caller holds the surface view teardown lock (LockViewTeardown), so no
// view creation or Release interleaves. If the surface has bound children the
// device is made idle and deferred destroys are drained first, so a view
// already claimed Destroying from a deferred Release is destroyed before the
// swapchain too; remaining Alive views are then claimed and destroyed
// synchronously. Lock order: surface viewGate -> registry.mu; no lock is held
// while a destroyer runs.
func (d *Device) SweepSurfaceViews(surface *Surface) {
	l := d.lifecycle
	if l == nil || surface == nil {
		return
	}
	l.mu.Lock()
	has := l.hasSurfaceChildLocked(surface)
	l.mu.Unlock()
	if !has {
		return
	}
	d.drainSurfaceViewQueue()
	for {
		l.mu.Lock()
		c, ok := l.claimFirstSurfaceAliveLocked(surface)
		if !ok {
			if l.hasSurfaceChildLocked(surface) {
				l.mu.Unlock()
				d.drainSurfaceViewQueue()
				l.mu.Lock()
				if l.hasSurfaceChildLocked(surface) {
					l.cond.Wait()
				}
				l.mu.Unlock()
				continue
			}
			l.mu.Unlock()
			return
		}
		l.mu.Unlock()
		if c.settle != nil {
			c.settle.Store(true)
		}
		if c.destroyer != nil {
			c.destroyer.DestroyChildHAL()
		}
		d.finishChild(c.handle)
		if dq := d.destroyQueue; dq != nil {
			dq.FlushAll()
		}
	}
}

// drainSurfaceViewQueue makes the HAL device idle and drains deferred destroys,
// so a surface view released earlier (Destroying in the DestroyQueue) has its
// HAL view destroyed. On a failed idle wait the queue is flushed, matching
// Device.Release's policy for a lost device.
func (d *Device) drainSurfaceViewQueue() {
	waited := false
	if hd, ok := d.HalDeviceHandle(); ok && hd != nil {
		if err := hd.WaitIdle(); err != nil {
			hal.Logger().Error("wgpu: surface teardown: wait idle failed", "error", err)
		} else {
			waited = true
		}
	}
	dq := d.destroyQueue
	if dq == nil {
		return
	}
	if waited {
		dq.Triage(^uint64(0))
	}
	dq.FlushAll()
}

// hasSurfaceChildLocked reports whether any live or destroying registry entry
// is bound to surface. The caller holds l.mu.
func (l *deviceLifecycle) hasSurfaceChildLocked(surface *Surface) bool {
	for i := range l.entries {
		e := &l.entries[i]
		if e.surface == surface && (e.state == childAlive || e.state == childDestroying) {
			return true
		}
	}
	return false
}

// claimFirstSurfaceAliveLocked claims the first Alive child bound to surface
// in slot order. The caller holds l.mu.
func (l *deviceLifecycle) claimFirstSurfaceAliveLocked(surface *Surface) (claimedChild, bool) {
	for i := range l.entries {
		e := &l.entries[i]
		if e.state != childAlive || e.surface != surface {
			continue
		}
		e.state = childDestroying
		l.destroyInflight++
		return claimedChild{
			handle:    ChildHandle{slot: uint32(i + 1), gen: e.gen},
			label:     e.label,
			settle:    e.settle,
			destroyer: e.destroyer,
		}, true
	}
	return claimedChild{}, false
}

// CloseAndSweep enters Closing and tears the device down in D5 order:
// wait for in-flight creations and destroys with the Draining fixpoint, sweep
// the remaining registered public children, dispose internal device-owned
// resources, run the final fixpoint and close the DestroyQueue. It is
// idempotent: a sweep already run (or running on another goroutine) is waited
// for and returns.
func (d *Device) CloseAndSweep() {
	l := d.lifecycle
	if l == nil {
		d.disposeStencilBlit()
		if d.destroyQueue != nil {
			d.destroyQueue.FlushAll()
		}
		if d.indirectValidation != nil {
			d.indirectValidation.Dispose()
			d.indirectValidation = nil
		}
		return
	}
	dq := d.destroyQueue
	l.mu.Lock()
	if l.sweepDone {
		l.mu.Unlock()
		return
	}
	if l.state == lifecycleOpen {
		l.state = lifecycleClosing
		if d.valid != nil {
			d.valid.Store(false)
		}
		if dq != nil {
			dq.SetDraining() // lock order registry.mu -> q.mu
		}
	} else {
		// Another goroutine owns the sweep.
		for !l.sweepDone {
			l.cond.Wait()
		}
		l.mu.Unlock()
		return
	}
	l.mu.Unlock()

	defer func() {
		l.mu.Lock()
		l.sweepDone = true
		l.cond.Broadcast()
		l.mu.Unlock()
	}()

	d.waitInflightWithDraining(l, dq)
	survivors := d.sweepChildren(l, dq)
	d.abortPendingMaps()

	// D5 step 4: internal device-owned resources dispose while the queue is
	// still Draining.
	d.disposeStencilBlit()
	if d.indirectValidation != nil {
		d.indirectValidation.Dispose()
		d.indirectValidation = nil
	}

	// D5 step 5: final fixpoint, checks, queue Closed.
	d.finishDraining(l, dq)

	l.mu.Lock()
	if len(survivors) > 0 {
		l.lastSurvivors = survivors
	}
	l.mu.Unlock()
	logSurvivors(survivors)
}

// abortPendingMaps wakes every pending MapFuture with ErrBufferDestroyed and
// empties the pending-map tracker so the device retains no buffer after
// teardown. Buffers already swept marked themselves destroyed; calling
// MarkDestroyed again is idempotent.
func (d *Device) abortPendingMaps() {
	t := d.loadMapTracker()
	if t == nil {
		return
	}
	t.mu.Lock()
	var bufs []*Buffer
	for idx, bucket := range t.buckets {
		bufs = append(bufs, bucket...)
		clear(bucket)
		delete(t.buckets, idx)
	}
	for _, f := range t.free {
		clear(f[:cap(f)])
	}
	t.free = nil
	t.mu.Unlock()
	for _, buf := range bufs {
		if buf != nil {
			buf.MarkDestroyed()
		}
	}
}

// waitInflightWithDraining waits until no creation or destroy is in flight,
// running the Draining DestroyQueue fixpoint while waiting.
func (d *Device) waitInflightWithDraining(l *deviceLifecycle, dq *DestroyQueue) {
	for {
		l.mu.Lock()
		if l.creationInflight == 0 && l.destroyInflight == 0 {
			l.mu.Unlock()
			return
		}
		l.mu.Unlock()
		if dq != nil {
			dq.FlushAll()
		}
		l.mu.Lock()
		if l.creationInflight == 0 && l.destroyInflight == 0 {
			l.mu.Unlock()
			return
		}
		if dq != nil && dq.hasWork() {
			l.mu.Unlock()
			continue
		}
		l.cond.Wait()
		l.mu.Unlock()
	}
}

// claimedChild is the snapshot a sweep claim takes under the registry mutex.
type claimedChild struct {
	handle    ChildHandle
	label     string
	settle    *atomic.Bool
	destroyer ChildDestroyer
}

// claimFirstAliveLocked claims the first Alive child of kind in slot order
// and returns its hooks. The caller holds l.mu.
func (l *deviceLifecycle) claimFirstAliveLocked(kind ChildKind) (claimedChild, bool) {
	for i := range l.entries {
		e := &l.entries[i]
		if e.state != childAlive || e.kind != kind {
			continue
		}
		e.state = childDestroying
		l.destroyInflight++
		return claimedChild{
			handle:    ChildHandle{slot: uint32(i + 1), gen: e.gen},
			label:     e.label,
			settle:    e.settle,
			destroyer: e.destroyer,
		}, true
	}
	return claimedChild{}, false
}

// sweepChildren claims and destroys every remaining Alive child in D5 order,
// wiring the Draining fixpoint after each claim so a deferred callback runs
// before the next kind. It returns the survivors in destroy order.
func (d *Device) sweepChildren(l *deviceLifecycle, dq *DestroyQueue) []Survivor {
	var survivors []Survivor
	for {
		claimedAny := false
		for _, kind := range childSweepOrder {
			for {
				l.mu.Lock()
				c, ok := l.claimFirstAliveLocked(kind)
				l.mu.Unlock()
				if !ok {
					break
				}
				claimedAny = true
				survivors = append(survivors, Survivor{Kind: kind, Label: c.label})
				if c.settle != nil {
					c.settle.Store(true)
				}
				if c.destroyer != nil {
					c.destroyer.DestroyChildHAL()
				}
				d.finishChild(c.handle)
				if dq != nil {
					dq.FlushAll()
				}
			}
		}
		l.mu.Lock()
		live := l.hasLiveLocked()
		l.mu.Unlock()
		if !live || !claimedAny {
			return survivors
		}
	}
}

// finishDraining runs the final Draining fixpoint, verifies no creation or
// destroy is in flight and no live entry remains, and closes the queue in one
// registry.mu → q.mu critical section.
func (d *Device) finishDraining(l *deviceLifecycle, dq *DestroyQueue) {
	if dq != nil {
		dq.FlushAll()
	}
	for {
		l.mu.Lock()
		ready := l.creationInflight == 0 && l.destroyInflight == 0 && !l.hasLiveLocked()
		if ready {
			if dq == nil || dq.CloseIfEmpty() {
				l.mu.Unlock()
				return
			}
		}
		l.mu.Unlock()
		if dq != nil {
			dq.WaitActiveEmpty()
		}
		dq.FlushAll()
	}
}

// hasLiveLocked reports whether any entry is Alive or Destroying.
func (l *deviceLifecycle) hasLiveLocked() bool {
	for i := range l.entries {
		st := l.entries[i].state
		if st == childAlive || st == childDestroying {
			return true
		}
	}
	return false
}

// ReleaseSurvivors returns a copy of the resources the device's teardown
// sweep tore down, in destroy order (BindGroup, Tlas, Blas, RenderPipeline,
// ComputePipeline, PipelineLayout, BindGroupLayout, ShaderModule, TextureView,
// Sampler, QuerySet, Fence, Texture, Buffer; registry slot order within a
// kind). It returns nil before the device has been released and when the
// sweep found no survivors; repeated Release is a no-op and keeps the last
// report. A caller mutating the returned slice does not affect the stored
// report.
func (d *Device) ReleaseSurvivors() []Survivor {
	if d == nil || d.lifecycle == nil {
		return nil
	}
	l := d.lifecycle
	l.mu.Lock()
	defer l.mu.Unlock()
	if len(l.lastSurvivors) == 0 {
		return nil
	}
	out := make([]Survivor, len(l.lastSurvivors))
	copy(out, l.lastSurvivors)
	return out
}

// markClosed moves the lifecycle to Closed once the HAL device is gone.
func (d *Device) markClosed() {
	l := d.lifecycle
	if l == nil {
		return
	}
	l.mu.Lock()
	l.state = lifecycleClosed
	l.cond.Broadcast()
	l.mu.Unlock()
}

// logSurvivors emits one debug-level slog record when the sweep tore down
// survivors: count + kind + label, no pointers. Nothing is built or logged
// when there are none.
func logSurvivors(survivors []Survivor) {
	if len(survivors) == 0 {
		return
	}
	logger := hal.Logger()
	if !logger.Enabled(context.Background(), slog.LevelDebug) {
		return
	}
	parts := make([]string, len(survivors))
	for i, s := range survivors {
		parts[i] = s.Kind.String() + ":" + s.Label
	}
	logger.Debug("wgpu: device release: tore down surviving resources",
		"count", len(survivors),
		"survivors", strings.Join(parts, ", "),
	)
}

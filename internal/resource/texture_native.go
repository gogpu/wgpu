//go:build !rust && !(js && wasm)

package resource

import (
	"sync"
	"sync/atomic"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/core"
	"github.com/gogpu/wgpu/internal/core/track"
	"github.com/gogpu/wgpu/internal/hal"
)

// Texture represents a GPU texture.
type Texture struct {
	hal    hal.Texture
	device core.DeviceView
	format gputypes.TextureFormat
	// viewFormats is a copy of the TextureDescriptor.ViewFormats the texture
	// was created with: the formats a view may reinterpret it as
	// (CreateTextureView). It is a pointer so Texture stays a comparable type.
	viewFormats *[]gputypes.TextureFormat
	// released is the CAS guard that admits exactly one destroy: concurrent
	// Release calls see CompareAndSwap succeed for one caller only. It is nil
	// only on an unguarded zero value, whose Release is a no-op.
	released     *atomic.Bool
	surface      *core.Surface
	surfaceLease uint64

	// coreTexture holds the core.Texture for dense TrackerIndex allocation.
	// This enables submit-time barrier injection: the TrackerIndex is used
	// by populateTextureScope (via core.TextureView.Parent) to record per-
	// texture usage in the command buffer's TextureUsageScope. At submit
	// time the scope is merged into the device-level DeviceTracker which
	// produces the barrier list.
	//
	// nil for textures created without HAL (e.g., test stubs or browser).
	// Swapchain textures also get a coreTexture so barriers work for
	// surface textures used as render targets.
	//
	// Reference: Rust wgpu-core resource.rs Texture (holds TrackingData)
	coreTexture *core.Texture

	// Pub caches the public wrapper (wgpu.Texture) built over this texture.
	// TextureView.Texture() returns it, so the view hands back the same
	// wrapper the device did and the hot accessor allocates nothing
	// (ADR-070 S1 F1, the MapPending.Pub pattern). It is written once, when
	// the frontend creates the wrapper, before the texture is shared.
	Pub any
	// child is the device registry handle when the texture was created through
	// the device; the zero value for unregistered/surface textures.
	child core.ChildHandle
}

// SetChildHandle stores the registry handle the device registered the texture
// under.
func (t *Texture) SetChildHandle(h core.ChildHandle) {
	if t != nil {
		t.child = h
	}
}

// ChildHandle returns the registry handle, or the zero handle for an
// unregistered texture.
func (t *Texture) ChildHandle() core.ChildHandle {
	if t == nil {
		return core.ChildHandle{}
	}
	return t.child
}

// SettleChild marks the texture released. It is idempotent; the device sweep
// calls it before DestroyChildHAL.
func (t *Texture) SettleChild() {
	if t != nil && t.released != nil {
		t.released.Store(true)
	}
}

// DestroyChildHAL performs the texture's actual HAL and tracker destruction
// after the registry claimed it.
func (t *Texture) DestroyChildHAL() {
	if t == nil {
		return
	}
	if t.coreTexture != nil {
		t.coreTexture.DestroyHAL()
		return
	}
	if t.device != nil {
		if hd := t.device.HALDevice(); hd != nil {
			hd.DestroyTexture(t.hal)
		}
	}
}

// ReleasedFlag returns the texture's released flag for the device registry.
func (t *Texture) ReleasedFlag() *atomic.Bool {
	if t == nil {
		return nil
	}
	return t.released
}

// ChildDestroyer returns the core texture state as the registry's destroyer.
func (t *Texture) ChildDestroyer() core.ChildDestroyer {
	if t == nil || t.coreTexture == nil {
		return nil
	}
	return t.coreTexture
}

// NewTexture builds a texture over a HAL object and the shared device view.
// The device that creates a texture is the only caller.
func NewTexture(halTexture hal.Texture, device core.DeviceView, format gputypes.TextureFormat, viewFormats *[]gputypes.TextureFormat, coreTexture *core.Texture) *Texture {
	return &Texture{hal: halTexture, device: device, format: format, viewFormats: viewFormats, coreTexture: coreTexture, released: new(atomic.Bool)}
}

// NewSurfaceTexture builds a texture that borrows a surface image: it carries
// the surface and lease so the HAL handle is usable only for that acquisition.
func NewSurfaceTexture(halTexture hal.Texture, device core.DeviceView, format gputypes.TextureFormat, surface *core.Surface, surfaceLease uint64, coreTexture *core.Texture) *Texture {
	return &Texture{hal: halTexture, device: device, format: format, surface: surface, surfaceLease: surfaceLease, coreTexture: coreTexture, released: new(atomic.Bool)}
}

// NewDetachedTexture builds a texture that carries only the descriptor's
// metadata: no device and no HAL object. It backs wgpu's detached-texture
// factory; Release on it is a no-op.
func NewDetachedTexture(format gputypes.TextureFormat, viewFormats *[]gputypes.TextureFormat) *Texture {
	return &Texture{format: format, viewFormats: viewFormats, released: new(atomic.Bool)}
}

// HAL returns the HAL texture, or nil for a texture without one.
func (t *Texture) HAL() hal.Texture {
	if t == nil {
		return nil
	}
	return t.hal
}

// CoreTexture returns the core.Texture the encoder and queue track usage
// against, or nil for a texture without one.
func (t *Texture) CoreTexture() *core.Texture {
	if t == nil {
		return nil
	}
	return t.coreTexture
}

// Surface returns the surface a surface texture borrows from, or nil.
func (t *Texture) Surface() *core.Surface {
	if t == nil {
		return nil
	}
	return t.surface
}

// SurfaceLease returns the acquisition lease of a surface texture.
func (t *Texture) SurfaceLease() uint64 {
	if t == nil {
		return 0
	}
	return t.surfaceLease
}

// ResolveHAL is the single boundary from a public texture wrapper to HAL for
// new work: a released texture cannot be recorded into new commands.
// Surface textures are borrowed and are usable only for their acquisition.
// Encoder validation and HAL conversion may call this more than once during
// one operation; acquisition and presentation are serialized by the render
// loop, so the lease remains stable across those calls.
func (t *Texture) ResolveHAL() hal.Texture {
	if t == nil || t.IsReleased() {
		return nil
	}
	return t.RecordedHAL()
}

// RecordedHAL returns the HAL texture for work already recorded against t —
// a command buffer or a pending queue write being submitted — or nil when
// that work can no longer run. Release() is Rust's drop, not destroy()
// (ADR-056): recorded work holds a reference, so a released texture with a
// reference count stays alive until the work completes, as an Arc<Texture>
// held by Rust wgpu-core's trackers does, and Submit must accept it
// (P1-CORE-020). The work cannot run when the device is gone, when a surface
// texture's acquisition has ended, or when a texture without a reference
// count (wrapped from HAL) was released, since that queued its destruction.
func (t *Texture) RecordedHAL() hal.Texture {
	if t == nil || t.hal == nil || t.device == nil || t.device.IsReleased() {
		return nil
	}
	if t.surface != nil {
		if !t.surface.AcquisitionValid(t.surfaceLease) {
			return nil
		}
		return t.hal
	}
	if t.IsReleased() && t.Ref() == nil {
		return nil
	}
	return t.hal
}

// IsReleased reports whether Release has run on the texture.
func (t *Texture) IsReleased() bool {
	return t != nil && t.released != nil && t.released.Load()
}

// Format returns the texture format.
func (t *Texture) Format() gputypes.TextureFormat { return t.format }

// ViewFormatList returns the view formats the texture was created with.
func (t *Texture) ViewFormatList() []gputypes.TextureFormat {
	if t.viewFormats == nil {
		return nil
	}
	return *t.viewFormats
}

// Release drops the application's reference to the texture. The HAL texture
// is destroyed once nothing references it any more — no bind group,
// unfinished command encoder, unsubmitted command buffer or pending queue
// write — and the GPU has completed every submission that may use it.
// This prevents use-after-free on DX12/Vulkan, as Rust wgpu-core's
// Arc<Texture> does.
func (t *Texture) Release() {
	if t.released == nil || !t.released.CompareAndSwap(false, true) {
		return
	}
	// Surface textures are borrowed swapchain images. The wrapper never owns
	// their HAL lifetime, even while the acquisition is still active.
	if t.surface != nil {
		return
	}
	// A detached texture (wgputest.NewDetachedTexture) has no device and no
	// HAL object: Release only marks it released. Reaching the deferred
	// destroy would dereference the nil device view.
	if t.device == nil {
		return
	}

	if ref := t.Ref(); ref != nil {
		ref.Drop()
		return
	}
	// No reference count (a wrapped HAL texture): destroy it after the last
	// submission.
	var td *track.TrackingData
	if t.coreTexture != nil {
		td = t.coreTexture.TrackingData()
	}
	core.DestroyTextureDeferred(t.device, t.hal, td)
}

// Ref returns the texture's reference count, or nil for a texture that has
// none: a borrowed surface texture or a wrapped HAL texture.
func (t *Texture) Ref() *core.ResourceRef {
	if t == nil || t.coreTexture == nil {
		return nil
	}
	return t.coreTexture.Ref
}

// BorrowMetalTexture holds the tracked allocation across an external GPU read.
func (t *Texture) BorrowMetalTexture() (uintptr, func()) {
	ref := t.Ref()
	if ref == nil || t.surface != nil || t.coreTexture.Usage()&gputypes.TextureUsageTextureBinding == 0 {
		return 0, nil
	}
	if !ref.TryClone() {
		return 0, nil
	}
	// Recheck the wrapper after pinning: Release can win while another owner
	// still keeps the allocation alive. Never read a handle after final drop.
	raw := t.ResolveHAL()
	if raw == nil || t.device.Core().HALHandles().Kind != hal.PublicKind(hal.BackendIDMetal) {
		ref.Drop()
		return 0, nil
	}
	id := raw.NativeHandle()
	if id == 0 {
		ref.Drop()
		return 0, nil
	}
	return id, sync.OnceFunc(ref.Drop)
}

// NeedsStencilBlit reports whether an upload into aspect of t must be lowered
// to the stencil blit (core.Device.StencilUploadNeedsBlit).
func (t *Texture) NeedsStencilBlit(aspect gputypes.TextureAspect) bool {
	return t != nil && t.coreTexture != nil && t.coreTexture.Device().StencilUploadNeedsBlit(t.format, aspect)
}

// TextureView represents a view into a texture.
type TextureView struct {
	hal     hal.TextureView
	device  core.DeviceView
	texture *Texture
	// released is the CAS guard that admits exactly one destroy: concurrent
	// Release calls see CompareAndSwap succeed for one caller only. It is nil
	// only on an unguarded zero value, whose Release is a no-op.
	released     *atomic.Bool
	surface      *core.Surface
	surfaceLease uint64
	// child is the device registry handle when the view was created through
	// the device; the zero value for unregistered/surface views.
	child core.ChildHandle
	// ref counts the view's owners: the application, bind groups and command
	// encoders. nil for a view without one (surface views from
	// SurfaceTexture.CreateView, wrapped HAL views).
	ref *core.ResourceRef
	// dimension and baseMipLevel are the view descriptor's resolved dimension
	// and base mip level, copied into core.TextureView for the render pass
	// depth-slice validation. dimension is undefined for a wrapped HAL view,
	// whose descriptor is not known.
	dimension    gputypes.TextureViewDimension
	baseMipLevel uint32
	// baseArrayLayer and arrayLayerCount are the view's resolved array layer
	// range, copied into core.TextureView for the render pass attachment
	// overlap check. arrayLayerCount is 0 when the range is not known.
	baseArrayLayer  uint32
	arrayLayerCount uint32
	// mipLevelCount, format and aspect are the view's resolved mip count
	// (0 when not known), its descriptor format (Undefined: the texture's)
	// and aspect, copied into core.TextureView for the render pass
	// renderable-view and attachment format checks.
	mipLevelCount uint32
	format        gputypes.TextureFormat
	aspect        gputypes.TextureAspect
	// internalUsage is core.TextureView.InternalUsage: usages only the
	// frontend's own commands use the view with (the stencil upload blit).
	internalUsage gputypes.TextureUsage
}

// TextureViewInit is the construction value for NewTextureView. It is
// decomposed into the view's fields on entry and never stored, so a view's
// invariants stay with the view; the frontend fills exactly the fields the
// descriptor resolved (a surface view leaves the array-layer range unknown).
type TextureViewInit struct {
	HAL             hal.TextureView
	Device          core.DeviceView
	Parent          *Texture
	Surface         *core.Surface
	SurfaceLease    uint64
	Ref             *core.ResourceRef
	Dimension       gputypes.TextureViewDimension
	BaseMipLevel    uint32
	BaseArrayLayer  uint32
	ArrayLayerCount uint32
	MipLevelCount   uint32
	Format          gputypes.TextureFormat
	Aspect          gputypes.TextureAspect
}

// NewTextureView builds a texture view from a construction value.
func NewTextureView(init *TextureViewInit) *TextureView {
	return &TextureView{
		hal:             init.HAL,
		device:          init.Device,
		texture:         init.Parent,
		surface:         init.Surface,
		surfaceLease:    init.SurfaceLease,
		ref:             init.Ref,
		dimension:       init.Dimension,
		baseMipLevel:    init.BaseMipLevel,
		baseArrayLayer:  init.BaseArrayLayer,
		arrayLayerCount: init.ArrayLayerCount,
		mipLevelCount:   init.MipLevelCount,
		format:          init.Format,
		aspect:          init.Aspect,
		released:        new(atomic.Bool),
	}
}

// SetChildHandle stores the registry handle the device registered the view
// under.
func (v *TextureView) SetChildHandle(h core.ChildHandle) {
	if v != nil {
		v.child = h
	}
}

// ChildHandle returns the registry handle, or the zero handle for an
// unregistered view.
func (v *TextureView) ChildHandle() core.ChildHandle {
	if v == nil {
		return core.ChildHandle{}
	}
	return v.child
}

// SettleChild marks the view released. It is idempotent; the device sweep
// calls it before DestroyChildHAL.
func (v *TextureView) SettleChild() {
	if v != nil && v.released != nil {
		v.released.Store(true)
	}
}

// DestroyChildHAL performs the view's actual HAL destruction after the
// registry claimed it, then drops the parent texture reference the view
// cloned at creation (device views of a non-surface texture).
func (v *TextureView) DestroyChildHAL() {
	if v == nil {
		return
	}
	if v.device != nil {
		if hd := v.device.HALDevice(); hd != nil {
			hd.DestroyTextureView(v.hal)
		}
	}
	if v.surface == nil && v.texture != nil {
		if ref := v.texture.Ref(); ref != nil {
			ref.Drop()
		}
	}
}

// ReleasedFlag returns the view's released flag for the device registry.
func (v *TextureView) ReleasedFlag() *atomic.Bool {
	if v == nil {
		return nil
	}
	return v.released
}

// ChildDestroyer returns the view as the registry's destroyer. TextureView
// arms no GC cleanup, so holding the wrapper in the registry is safe.
func (v *TextureView) ChildDestroyer() core.ChildDestroyer {
	if v == nil {
		return nil
	}
	return v
}

// SurfaceCore returns the core surface a surface texture view borrows from,
// or nil for an ordinary device view. The device registry stores it so the
// surface teardown paths can sweep the views before the swapchain dies.
func (v *TextureView) SurfaceCore() *core.Surface {
	if v == nil {
		return nil
	}
	return v.surface
}

// HAL returns the HAL texture view.
func (v *TextureView) HAL() hal.TextureView {
	if v == nil {
		return nil
	}
	return v.hal
}

// Ref returns the view's reference count, or nil for a view without one.
func (v *TextureView) Ref() *core.ResourceRef {
	if v == nil {
		return nil
	}
	return v.ref
}

// Parent returns the parent Texture this view was created from, without the
// released guard: recorded command state reads the parent even after Release,
// as it did before the extraction.
func (v *TextureView) Parent() *Texture {
	if v == nil {
		return nil
	}
	return v.texture
}

// Dimension returns the view's resolved dimension.
func (v *TextureView) Dimension() gputypes.TextureViewDimension {
	if v == nil {
		return gputypes.TextureViewDimensionUndefined
	}
	return v.dimension
}

// BaseMipLevel returns the view's base mip level.
func (v *TextureView) BaseMipLevel() uint32 {
	if v == nil {
		return 0
	}
	return v.baseMipLevel
}

// BaseArrayLayer returns the view's base array layer.
func (v *TextureView) BaseArrayLayer() uint32 {
	if v == nil {
		return 0
	}
	return v.baseArrayLayer
}

// ArrayLayerCount returns the view's array layer count, 0 when not known.
func (v *TextureView) ArrayLayerCount() uint32 {
	if v == nil {
		return 0
	}
	return v.arrayLayerCount
}

// MipLevelCount returns the view's mip count, 0 when not known.
func (v *TextureView) MipLevelCount() uint32 {
	if v == nil {
		return 0
	}
	return v.mipLevelCount
}

// ViewFormat returns the view descriptor's format (Undefined: the texture's).
func (v *TextureView) ViewFormat() gputypes.TextureFormat {
	if v == nil {
		return gputypes.TextureFormatUndefined
	}
	return v.format
}

// Aspect returns the view's aspect.
func (v *TextureView) Aspect() gputypes.TextureAspect {
	if v == nil {
		return 0
	}
	return v.aspect
}

// InternalUsage returns the usages only the frontend's own commands use the
// view with.
func (v *TextureView) InternalUsage() gputypes.TextureUsage {
	if v == nil {
		return 0
	}
	return v.internalUsage
}

// SetInternalUsage records the usages only the frontend's own commands use the
// view with (the stencil upload blit), after the view is created.
func (v *TextureView) SetInternalUsage(usage gputypes.TextureUsage) {
	if v == nil {
		return
	}
	v.internalUsage = usage
}

// ResolveHAL is the single boundary from a public texture-view wrapper to HAL.
// Like Texture.ResolveHAL, callers may resolve repeatedly within one serialized
// encoder operation without extending the surface acquisition lifetime.
func (v *TextureView) ResolveHAL() hal.TextureView {
	if v == nil || v.IsReleased() || v.hal == nil || v.device == nil || v.device.IsReleased() {
		return nil
	}
	if v.surface != nil && !v.surface.AcquisitionValid(v.surfaceLease) {
		return nil
	}
	if v.surface != nil && v.texture != nil && v.texture.ResolveHAL() == nil {
		return nil
	}
	return v.hal
}

// Texture returns the parent Texture that this view was created from.
// Returns nil if the view has been released.
func (v *TextureView) Texture() *Texture {
	if v == nil || v.IsReleased() {
		return nil
	}
	return v.texture
}

// IsReleased reports whether Release has run on the texture view.
func (v *TextureView) IsReleased() bool {
	return v != nil && v.released != nil && v.released.Load()
}

// Release drops the application's reference to the texture view. The HAL
// TextureView (and its descriptor heap slots) is destroyed once no bind
// group, unfinished command encoder or unsubmitted command buffer references
// it, and the GPU has completed every submission that may use it. This
// prevents descriptor use-after-free on DX12 with maxFramesInFlight=2
// (BUG-DX12-007).
func (v *TextureView) Release() {
	if v.surface != nil {
		// Surface views serialize against surface Configure/Unconfigure/Release,
		// which sweep the surface's views before tearing the swapchain down.
		v.surface.LockViewOp()
		defer v.surface.UnlockViewOp()
	}
	if v.released == nil || !v.released.CompareAndSwap(false, true) {
		return
	}

	if v.ref != nil {
		v.ref.Drop()
		return
	}
	if v.device != nil && v.child.IsValid() && v.device.Core() != nil {
		v.device.Core().DestroyChild(v.child, true, v.device.LastSubmissionIndex(), "TextureView")
		return
	}
	if v.device != nil {
		core.DestroyTextureViewDeferred(v.device, v.hal)
	}
}

// CoreTextureViewFrom creates a core.TextureView from a TextureView, wiring
// the Parent to the texture's core texture for TrackerIndex access. The Parent
// reference lets core record the view's texture in a render pass usage scope
// and in the command buffer tracker.
//
// It is exported for the root package's render pass conversion and its stencil
// blit: both build core descriptors from views they hold, and core cannot host
// the helper (it would have to import resource, which imports core).
func CoreTextureViewFrom(v *TextureView) *core.TextureView {
	cv := &core.TextureView{HAL: v.ResolveHAL(), Dimension: v.Dimension(), BaseMipLevel: v.BaseMipLevel(),
		BaseArrayLayer: v.BaseArrayLayer(), ArrayLayerCount: v.ArrayLayerCount(),
		MipLevelCount: v.MipLevelCount(), Format: v.ViewFormat(), Aspect: v.Aspect(), InternalUsage: v.InternalUsage()}
	if v.Parent() != nil && v.Parent().CoreTexture() != nil {
		cv.Parent = v.Parent().CoreTexture()
	}
	return cv
}

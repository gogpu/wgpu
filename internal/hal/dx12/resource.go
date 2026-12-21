// Copyright 2025 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build windows && !(js && wasm)

package dx12

import (
	"fmt"
	"slices"
	"unsafe"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/hal"
	"github.com/gogpu/wgpu/internal/hal/dx12/d3d12"
)

// -----------------------------------------------------------------------------
// Buffer Implementation
// -----------------------------------------------------------------------------

// bufferMemory is where a buffer lives and how the CPU sees it.
type bufferMemory uint8

const (
	// bufferMemoryDevice is GPU-only memory (DEFAULT heap).
	bufferMemoryDevice bufferMemory = iota
	// bufferMemoryUpload is CPU-written, GPU-read memory (MAP_WRITE, mappedAtCreation).
	bufferMemoryUpload
	// bufferMemoryReadback is GPU-written, CPU-read memory (MAP_READ).
	bufferMemoryReadback
)

// Buffer implements hal.Buffer for DirectX 12.
type Buffer struct {
	raw             *d3d12.ID3D12Resource
	size            uint64
	usage           gputypes.BufferUsage
	memory          bufferMemory
	heapType        d3d12.D3D12_HEAP_TYPE
	cpuPageProperty d3d12.D3D12_CPU_PAGE_PROPERTY // for CUSTOM heap type
	gpuVA           uint64                        // GPU virtual address for binding
	device          *Device
	nativeHandle    uintptr        // key in device.handles.buffers; 0 once destroyed
	mappedPointer   unsafe.Pointer // Non-nil if buffer is currently mapped

	// currentState mirrors the queue-scheduled state for legacy diagnostics.
	// Access it only while holding stateOwner.mu; command recording keeps its
	// own state and Queue.Submit reconciles that state with stateOwner.
	currentState d3d12.D3D12_RESOURCE_STATES

	// stateOwner is the queue-scheduled state. currentState is retained for
	// compatibility with older tests and diagnostics, but command recording
	// must never mutate it: concurrent command buffers reconcile against this
	// owner only at Queue.Submit.
	stateOwner resourceStateOwner
}

// isMappable returns true if the buffer can be mapped for CPU access.
func (b *Buffer) isMappable() bool {
	return b.memory != bufferMemoryDevice
}

// isReadback returns true if the buffer is for GPU→CPU reads. The page
// property cannot tell: on a cache-coherent UMA adapter upload buffers are
// WRITE_BACK too.
func (b *Buffer) isReadback() bool {
	return b.memory == bufferMemoryReadback
}

// Destroy releases the buffer resources.
func (b *Buffer) Destroy() {
	if b.device != nil {
		b.device.handles.buffers.Remove(b.nativeHandle)
	}
	b.nativeHandle = 0
	if b.raw != nil {
		// Unmap if still mapped
		if b.mappedPointer != nil {
			b.raw.Unmap(0, nil)
			b.mappedPointer = nil
		}
		b.raw.Release()
		b.raw = nil
	}
}

// Map maps the buffer memory for CPU access.
// Only valid for buffers with MapRead or MapWrite usage.
func (b *Buffer) Map(offset, size uint64) (unsafe.Pointer, error) {
	if b.mappedPointer != nil {
		return nil, fmt.Errorf("dx12: buffer is already mapped")
	}

	if !b.isMappable() {
		return nil, fmt.Errorf("dx12: buffer is not mappable (heap type: %d, cpuPage: %d)", b.heapType, b.cpuPageProperty)
	}

	// For read-back buffers, specify the range to read
	var readRange *d3d12.D3D12_RANGE
	if b.isReadback() {
		readRange = &d3d12.D3D12_RANGE{
			Begin: uintptr(offset),
			End:   uintptr(offset + size),
		}
	} else {
		// Upload buffers: range of 0 means we won't read
		readRange = &d3d12.D3D12_RANGE{Begin: 0, End: 0}
	}

	ptr, err := b.raw.Map(0, readRange)
	if err != nil {
		return nil, fmt.Errorf("dx12: buffer Map failed: %w", err)
	}

	b.mappedPointer = ptr
	// Return pointer offset by the requested offset
	return unsafe.Pointer(uintptr(ptr) + uintptr(offset)), nil
}

// Unmap unmaps the buffer memory.
func (b *Buffer) Unmap(offset, size uint64) {
	if b.mappedPointer == nil {
		return
	}

	// For CPU-writable buffers, specify the written range
	var writtenRange *d3d12.D3D12_RANGE
	if !b.isReadback() {
		writtenRange = &d3d12.D3D12_RANGE{
			Begin: uintptr(offset),
			End:   uintptr(offset + size),
		}
	}
	// For read-back buffers, pass nil (no writes)

	b.raw.Unmap(0, writtenRange)
	b.mappedPointer = nil
}

// Raw returns the underlying D3D12 resource.
func (b *Buffer) Raw() *d3d12.ID3D12Resource {
	return b.raw
}

// NativeHandle returns this buffer's opaque per-device handle.
// DX12 bind groups need the full Go struct (GPU virtual address, size), so the
// handle is a key into the device's handle table, not a D3D12 object.
func (b *Buffer) NativeHandle() uintptr {
	return b.nativeHandle
}

// GPUVirtualAddress returns the GPU virtual address for this buffer.
func (b *Buffer) GPUVirtualAddress() uint64 {
	return b.gpuVA
}

// Size returns the buffer size in bytes.
func (b *Buffer) Size() uint64 {
	return b.size
}

// -----------------------------------------------------------------------------
// Texture Implementation
// -----------------------------------------------------------------------------

// Texture implements hal.Texture for DirectX 12.
type Texture struct {
	raw          *d3d12.ID3D12Resource
	format       gputypes.TextureFormat
	dimension    gputypes.TextureDimension
	size         hal.Extent3D
	mipLevels    uint32
	samples      uint32
	usage        gputypes.TextureUsage
	device       *Device
	isExternal   bool                        // True for swapchain images (not owned)
	currentState d3d12.D3D12_RESOURCE_STATES // Legacy diagnostic state; use stateOwner for tracking.
	stateOwner   resourceStateOwner
	pendingRefs  int32 // >0 = PendingWrites in-flight, defer Destroy (BUG-DX12-006)
	pendingDeath bool  // true = Destroy was called while pendingRefs > 0
}

// CurrentUsage returns the texture's tracked D3D12 resource state mapped to gputypes.TextureUsage.
// Used by PendingWrites to determine the correct "before" state for copy barriers.
func (t *Texture) CurrentUsage() gputypes.TextureUsage {
	return d3d12StateToTextureUsage(t.scheduledStateSnapshot(0))
}

func (b *Buffer) scheduledStateSnapshot() d3d12.D3D12_RESOURCE_STATES {
	b.stateOwner.mu.Lock()
	defer b.stateOwner.mu.Unlock()
	if b.stateOwner.bufferStateSet {
		return b.stateOwner.bufferState
	}
	return b.currentState
}

func (b *Buffer) commitScheduledState(state d3d12.D3D12_RESOURCE_STATES) {
	b.stateOwner.mu.Lock()
	b.stateOwner.bufferState = state
	b.stateOwner.bufferStateSet = true
	// Keep the legacy field useful to diagnostics and existing callers, but
	// keep it under the same owner lock as the authoritative state.
	b.currentState = state
	b.stateOwner.mu.Unlock()
}

func (t *Texture) scheduledStateSnapshot(subresource uint32) d3d12.D3D12_RESOURCE_STATES {
	t.stateOwner.mu.Lock()
	defer t.stateOwner.mu.Unlock()
	if subresource < uint32(len(t.stateOwner.textureStates)) {
		return t.stateOwner.textureStates[subresource]
	}
	return t.currentState
}

// commitScheduledStates publishes only the subresources touched by the
// submission. Fill missing entries from the original state of subresource
// zero before applying updates. Readers take the same owner lock.
func (t *Texture) commitScheduledStates(updates map[uint32]d3d12.D3D12_RESOURCE_STATES) {
	t.stateOwner.mu.Lock()
	defer t.stateOwner.mu.Unlock()
	states := t.stateOwner.textureStates
	if count := int(t.subresourceCount()); len(states) < count {
		fallback := t.currentState
		if len(states) > 0 {
			fallback = states[0]
		}
		oldLen := len(states)
		states = slices.Grow(states, count-oldLen)[:count]
		for i := oldLen; i < count; i++ {
			states[i] = fallback
		}
		t.stateOwner.textureStates = states
	}
	for index, state := range updates {
		if index < uint32(len(states)) {
			states[index] = state
		}
	}
	// Keep the diagnostic field synchronized with subresource zero.
	if len(states) > 0 {
		t.currentState = states[0]
	}
}

func (t *Texture) subresourceCount() uint32 {
	mipLevels := t.mipLevels
	if mipLevels == 0 {
		mipLevels = 1
	}
	layers := uint32(1)
	if t.dimension != gputypes.TextureDimension3D {
		layers = t.size.DepthOrArrayLayers
		if layers == 0 {
			layers = 1
		}
	}
	return mipLevels * layers * t.planeCount()
}

// planeCount returns the number of D3D12 subresource planes represented by
// this texture. D3D12 uses a separate subresource range for depth and stencil
// planes of packed depth/stencil formats; mip levels remain the fastest
// varying component within each array layer and plane.
func (t *Texture) planeCount() uint32 {
	switch t.format {
	case gputypes.TextureFormatDepth24Plus,
		gputypes.TextureFormatDepth24PlusStencil8,
		gputypes.TextureFormatDepth32FloatStencil8,
		gputypes.TextureFormatStencil8:
		// DX12 represents Depth24Plus and Stencil8 with D24S8, so retain
		// both physical planes even when WebGPU exposes only one aspect.
		return 2
	default:
		return 1
	}
}

func (t *Texture) subresourceIndexForPlane(mipLevel, arrayLayer, plane uint32) uint32 {
	mipLevels := t.mipLevels
	if mipLevels == 0 {
		mipLevels = 1
	}
	layers := uint32(1)
	if t.dimension != gputypes.TextureDimension3D {
		layers = t.size.DepthOrArrayLayers
		if layers == 0 {
			layers = 1
		}
	}
	return mipLevel + arrayLayer*mipLevels + plane*mipLevels*layers
}

func (t *Texture) subresourceIndex(mipLevel, arrayLayer uint32) uint32 {
	return t.subresourceIndexForPlane(mipLevel, arrayLayer, 0)
}

// AddPendingRef increments the pending reference count.
// Called by PendingWrites when recording CopyBufferToTexture.
func (t *Texture) AddPendingRef() {
	t.pendingRefs++
	hal.Logger().Debug("dx12: texture AddPendingRef", "refs", t.pendingRefs)
}

// DecPendingRef decrements the pending reference count.
// If Destroy was deferred (pendingDeath=true) and refcount reaches 0, releases now.
func (t *Texture) DecPendingRef() {
	t.pendingRefs--
	if t.pendingRefs <= 0 && t.pendingDeath {
		t.doDestroy()
	}
}

// Destroy releases the texture resources.
// If PendingWrites has in-flight references (pendingRefs > 0), destruction is
// deferred until all references are released. This prevents use-after-free when
// the GPU is still executing CopyBufferToTexture (BUG-DX12-006).
func (t *Texture) Destroy() {
	hal.Logger().Debug("dx12: texture Destroy", "refs", t.pendingRefs, "deferred", t.pendingDeath)
	if t.pendingRefs > 0 {
		t.pendingDeath = true
		hal.Logger().Debug("dx12: texture destroy deferred (pending refs)")
		return
	}
	t.doDestroy()
}

func (t *Texture) doDestroy() {
	if t.raw != nil && !t.isExternal {
		t.raw.Release()
		t.raw = nil
	}
}

// Raw returns the underlying D3D12 resource.
func (t *Texture) Raw() *d3d12.ID3D12Resource {
	return t.raw
}

// NativeHandle returns the raw ID3D12Resource pointer.
func (t *Texture) NativeHandle() uintptr {
	if t.raw != nil {
		return uintptr(unsafe.Pointer(t.raw))
	}
	return 0
}

// Format returns the texture format.
func (t *Texture) Format() gputypes.TextureFormat {
	return t.format
}

// Dimension returns the texture dimension.
func (t *Texture) Dimension() gputypes.TextureDimension {
	return t.dimension
}

// -----------------------------------------------------------------------------
// TextureView Implementation
// -----------------------------------------------------------------------------

// TextureView implements hal.TextureView for DirectX 12.
type TextureView struct {
	texture        *Texture
	format         gputypes.TextureFormat
	dimension      gputypes.TextureViewDimension
	aspect         gputypes.TextureAspect
	baseMip        uint32
	mipCount       uint32
	baseLayer      uint32
	layerCount     uint32
	device         *Device
	srvHandle      d3d12.D3D12_CPU_DESCRIPTOR_HANDLE    // Shader resource view (for sampling)
	uavHandle      d3d12.D3D12_CPU_DESCRIPTOR_HANDLE    // Unordered access view (for storage binding)
	rtvHandle      d3d12.D3D12_CPU_DESCRIPTOR_HANDLE    // Render target view
	dsvHandle      d3d12.D3D12_CPU_DESCRIPTOR_HANDLE    // Depth stencil view
	dsvHandles     [4]d3d12.D3D12_CPU_DESCRIPTOR_HANDLE // DSV variants keyed by D3D12_DSV_FLAGS
	hasSRV         bool
	hasUAV         bool
	hasRTV         bool
	hasDSV         bool
	hasDSVVariants [4]bool
	srvHeapIndex   uint32
	uavHeapIndex   uint32
	rtvHeapIndex   uint32
	dsvHeapIndex   [4]uint32
	nativeHandle   uintptr // key in device.handles.views; 0 once destroyed
}

// Destroy releases the texture view resources and recycles descriptor heap slots.
// For external (surface) texture views, descriptor slots are NOT freed because
// the Surface owns them and manages their lifecycle via releaseBackBuffers().
func (v *TextureView) Destroy() {
	if v.device != nil {
		v.device.handles.views.Remove(v.nativeHandle)
	}
	v.nativeHandle = 0
	if v.device != nil && (v.texture == nil || !v.texture.isExternal) {
		if v.hasSRV && v.device.stagingViewHeap != nil {
			v.device.stagingViewHeap.Free(v.srvHeapIndex, 1)
		}
		if v.hasUAV && v.device.stagingViewHeap != nil {
			v.device.stagingViewHeap.Free(v.uavHeapIndex, 1)
		}
		if v.hasRTV && v.device.rtvHeap != nil {
			v.device.rtvHeap.Free(v.rtvHeapIndex, 1)
		}
		if v.hasDSV && v.device.dsvHeap != nil {
			for i := range v.dsvHeapIndex {
				if v.hasDSVVariants[i] {
					v.device.dsvHeap.Free(v.dsvHeapIndex[i], 1)
				}
			}
		}
	}
	v.hasSRV = false
	v.hasUAV = false
	v.hasRTV = false
	v.hasDSV = false
	v.hasDSVVariants = [4]bool{}
}

// Texture returns the parent texture.
func (v *TextureView) Texture() *Texture {
	return v.texture
}

// NativeHandle returns this view's opaque per-device handle.
// DX12 bind groups need the full Go struct (SRV descriptor handle), so the
// handle is a key into the device's handle table, not a D3D12 object.
func (v *TextureView) NativeHandle() uintptr {
	return v.nativeHandle
}

// RTVHandle returns the render target view descriptor handle.
func (v *TextureView) RTVHandle() d3d12.D3D12_CPU_DESCRIPTOR_HANDLE {
	return v.rtvHandle
}

// DSVHandle returns the depth stencil view descriptor handle.
func (v *TextureView) DSVHandle() d3d12.D3D12_CPU_DESCRIPTOR_HANDLE {
	return v.dsvHandle
}

func (v *TextureView) dsvHandleForFlags(flags d3d12.D3D12_DSV_FLAGS) *d3d12.D3D12_CPU_DESCRIPTOR_HANDLE {
	index := uint32(flags) & 3
	if index < uint32(len(v.dsvHandles)) && v.hasDSVVariants[index] {
		return &v.dsvHandles[index]
	}
	return &v.dsvHandle
}

// SRVHandle returns the shader resource view descriptor handle.
func (v *TextureView) SRVHandle() d3d12.D3D12_CPU_DESCRIPTOR_HANDLE {
	return v.srvHandle
}

// HasRTV returns true if this view has a render target view.
func (v *TextureView) HasRTV() bool {
	return v.hasRTV
}

// HasDSV returns true if this view has a depth stencil view.
func (v *TextureView) HasDSV() bool {
	return v.hasDSV
}

// HasSRV returns true if this view has a shader resource view.
func (v *TextureView) HasSRV() bool {
	return v.hasSRV
}

// -----------------------------------------------------------------------------
// Sampler Implementation
// -----------------------------------------------------------------------------

// Sampler implements hal.Sampler for DirectX 12.
// Each sampler occupies a slot in both the staging heap (for CopyDescriptors source)
// and the shader-visible sampler heap (global sampler pool, referenced by index
// from sampler index buffers in bind groups).
type Sampler struct {
	handle          d3d12.D3D12_CPU_DESCRIPTOR_HANDLE // staging heap handle
	heapIndex       uint32                            // staging heap index
	samplerPoolSlot uint32                            // index in shader-visible sampler heap (global pool)
	device          *Device
	nativeHandle    uintptr // key in device.handles.samplers; 0 once destroyed
}

// Destroy releases the sampler resources and recycles descriptor heap slots.
// It may be called more than once: the slots go back to the heaps only on the
// first call (a slot freed twice would later be handed to two samplers), and
// clearing device marks the sampler destroyed, as BindGroup.Destroy does.
func (s *Sampler) Destroy() {
	if s.device != nil {
		s.device.handles.samplers.Remove(s.nativeHandle)
		s.device.stagingSamplerHeap.Free(s.heapIndex, 1)
		s.device.samplerHeap.Free(s.samplerPoolSlot, 1)
		s.device = nil
	}
	s.nativeHandle = 0
}

// Handle returns the sampler descriptor handle.
func (s *Sampler) Handle() d3d12.D3D12_CPU_DESCRIPTOR_HANDLE {
	return s.handle
}

// NativeHandle returns this sampler's opaque per-device handle.
// DX12 bind groups need the full Go struct (sampler pool slot), so the handle
// is a key into the device's handle table, not a D3D12 object.
func (s *Sampler) NativeHandle() uintptr { return s.nativeHandle }

// -----------------------------------------------------------------------------
// Compile-time interface assertions
// -----------------------------------------------------------------------------

var (
	_ hal.Buffer      = (*Buffer)(nil)
	_ hal.Texture     = (*Texture)(nil)
	_ hal.TextureView = (*TextureView)(nil)
	_ hal.Sampler     = (*Sampler)(nil)
)

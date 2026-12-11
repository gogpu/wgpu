//go:build !(js && wasm)

// Copyright 2025 The GoGPU Authors
// SPDX-License-Identifier: MIT

package vulkan

import (
	"fmt"
	"runtime"
	"sync"
	"time"
	"unsafe"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/naga/backend"
	"github.com/gogpu/naga/ir"
	"github.com/gogpu/naga/spirv"
	"github.com/gogpu/wgpu/internal/hal"
	"github.com/gogpu/wgpu/internal/hal/vulkan/memory"
	"github.com/gogpu/wgpu/internal/hal/vulkan/vk"
	"github.com/gogpu/wgpu/internal/shaderir"
)

// commandAllocator holds a recycled VkCommandPool.
// Each CreateCommandEncoder gets its own dedicated pool. The encoder manages
// its own free list of VkCommandBuffers internally (VK-CMD-001).
// After GPU completion, FreeCommandBuffer recycles the pool back for reuse.
//
// Reference: Rust wgpu-hal uses the same per-encoder pool pattern — each
// CommandEncoder owns its own VkCommandPool with internal free list.
type commandAllocator struct {
	pool vk.CommandPool
}

// encoderPool reuses CommandEncoder structs across CreateCommandEncoder calls.
// Without pooling, every frame allocates a new CommandEncoder on the heap (VK-PERF-003).
var encoderPool = sync.Pool{
	New: func() any { return &CommandEncoder{} },
}

// cmdBufferResultPool reuses CommandBuffer structs returned by EndEncoding.
// Without pooling, every EndEncoding allocates a new CommandBuffer on the heap (VK-PERF-004).
var cmdBufferResultPool = sync.Pool{
	New: func() any { return &CommandBuffer{} },
}

// computePassPool reuses ComputePassEncoder structs across BeginComputePass calls.
// Without pooling, every compute pass allocates a new encoder on the heap (VK-PERF-005).
var computePassPool = sync.Pool{
	New: func() any { return &ComputePassEncoder{} },
}

// renderPassPool reuses RenderPassEncoder structs across BeginRenderPass calls.
// Without pooling, every render pass allocates a new encoder on the heap (VK-PERF-006).
var renderPassPool = sync.Pool{
	New: func() any { return &RenderPassEncoder{} },
}

// Device implements hal.Device for Vulkan.
type Device struct {
	handle                      vk.Device
	physicalDevice              vk.PhysicalDevice
	instance                    *Instance
	graphicsFamily              uint32
	allocator                   *memory.GpuAllocator
	cmds                        *vk.Commands
	supportsMultiDrawIndirect   bool
	supportsDrawIndirectCount   bool
	maxDrawIndirectCount        uint32
	hasDrawIndirectCount        bool                 // vkCmdDrawIndirectCount loaded (cmds)
	hasDrawIndexedIndirectCount bool                 // vkCmdDrawIndexedIndirectCount loaded (cmds)
	descriptorAllocator         *DescriptorAllocator // Descriptor pool management for bind groups
	queue                       *Queue               // Primary queue (for swapchain synchronization)
	renderPassCache             *RenderPassCache     // Cache for VkRenderPass and VkFramebuffer objects
	pipelineCache               vk.PipelineCache     // Driver-compiled ISA cache (#331)
	pipelineCachePath           string               // Disk path for pipeline cache persistence
	spirvOptions                spirv.Options        // naga SPIR-V options for this device (naga_options.go)
	subgroupStages              vk.ShaderStageFlags  // VkPhysicalDeviceSubgroupProperties::supportedStages

	// depthClipControl: the device enabled VK_EXT_depth_clip_enable with
	// the core depthClamp feature (extendedFeatureSupport.depthClipControl),
	// so every pipeline clamps depth to the viewport's range and clips unless
	// unclippedDepth.
	depthClipControl bool

	// supportsIncrementalPresent is true when VK_KHR_incremental_present
	// is enabled on this device. When true, Present can chain
	// VkPresentRegionsKHR into VkPresentInfoKHR.PNext to hint the
	// compositor about which surface regions changed (damage rects).
	supportsIncrementalPresent bool

	// supports2DViewsOf3D is true when 3D images can get 2D views of their
	// depth slices (Vulkan 1.1 or VK_KHR_maintenance1): 3D render targets
	// are then created 2D_ARRAY_COMPATIBLE so a pass can render into one
	// depth slice (TextureView.depthSliceView).
	supports2DViewsOf3D bool

	// depthStencil picks the image format of Depth24Plus,
	// Depth24PlusStencil8 and Stencil8 textures among the formats the
	// device supports (depth_stencil_formats.go).
	depthStencil depthStencilFormats

	// shaderStageFlags are the create flags of every pipeline stage:
	// ALLOW_VARYING_SUBGROUP_SIZE on a device with the subgroup feature
	// (extendedFeatureSupport.allowVaryingSubgroupSize).
	shaderStageFlags vk.PipelineShaderStageCreateFlags

	// bufferDeviceAddress is true when the bufferDeviceAddress feature is
	// enabled. Memory is then allocated with VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT
	// and RT buffer usages map to SHADER_DEVICE_ADDRESS.
	bufferDeviceAddress bool

	// rayQuery is true when gputypes.FeatureRayQuery was enabled at device
	// creation (VK_KHR_acceleration_structure + VK_KHR_ray_query).
	rayQuery bool

	// scratchBufferAlignment is minAccelerationStructureScratchOffsetAlignment.
	// Vulkan has no usage bit for scratch buffers, so CreateBuffer raises the
	// memory alignment of AccelerationStructureScratch buffers to it.
	scratchBufferAlignment uint32

	// Timeline semaphore fence (VK-IMPL-001).
	// When available (Vulkan 1.2+), replaces both frame fences and transfer fence
	// with a single timeline semaphore. Falls back to binary fences on older drivers.
	timelineFence *deviceFence

	// Per-encoder command pool recycling (VK-POOL-001, VK-CMD-001).
	// Each CreateCommandEncoder gets a dedicated VkCommandPool.
	// The encoder manages its own command buffer free list internally.
	// After GPU completion, FreeCommandBuffer recycles the pool for reuse.
	freeAllocators []commandAllocator
	allocatorMu    sync.Mutex // protects freeAllocators

	// nonCoherentAtomSize is the minimum alignment for Invalidate/Flush
	// mapped memory range operations (from VkPhysicalDeviceLimits).
	// Vulkan spec requires offset and size passed to vkInvalidateMappedMemoryRanges
	// and vkFlushMappedMemoryRanges to be multiples of this value.
	// Queried during initAllocator. (BUG-VK-009 Fix 2)
	nonCoherentAtomSize uint64

	// timestampPeriod is the number of nanoseconds per timestamp query tick
	// (from VkPhysicalDeviceLimits.TimestampPeriod). Intel typically 1.0,
	// AMD/NVIDIA vary. Queried during initAllocator.
	timestampPeriod float32

	// mappedMemory tracks persistently mapped VkDeviceMemory objects.
	// Vulkan only allows one active vkMapMemory per VkDeviceMemory;
	// with suballocation multiple buffers share the same VkDeviceMemory,
	// so we map each VkDeviceMemory once from offset 0 and reuse it.
	mappedMemory   map[vk.DeviceMemory]uintptr
	mappedMemoryMu sync.Mutex // protects mappedMemory map (concurrent CreateBuffer)

	// debugNameBuf is a reusable buffer for null-terminating debug label strings
	// passed to vkSetDebugUtilsObjectNameEXT. Avoids heap allocation per
	// Vulkan object creation (PERF-VK-001). Not thread-safe — setObjectName
	// is only called during resource creation which is single-threaded per device.
	debugNameBuf []byte

	// configuredSurfaces contains surfaces whose live swapchains belong to this
	// device. Device teardown retires them before destroying VkDevice.
	surfaceMu          sync.Mutex
	configuredSurfaces map[*Surface]struct{}
	destroying         bool
}

func (d *Device) registerConfiguredSurface(surface *Surface) error {
	if d == nil || surface == nil {
		return fmt.Errorf("vulkan: cannot register a nil configured surface")
	}
	d.surfaceMu.Lock()
	defer d.surfaceMu.Unlock()
	if d.destroying || d.handle == 0 {
		return hal.ErrDeviceLost
	}
	if d.configuredSurfaces == nil {
		d.configuredSurfaces = make(map[*Surface]struct{})
	}
	d.configuredSurfaces[surface] = struct{}{}
	return nil
}

func (d *Device) unregisterConfiguredSurface(surface *Surface) {
	if d == nil || surface == nil {
		return
	}
	d.surfaceMu.Lock()
	delete(d.configuredSurfaces, surface)
	d.surfaceMu.Unlock()
}

func (d *Device) beginDestroy() ([]*Surface, bool) {
	if d == nil {
		return nil, false
	}
	d.surfaceMu.Lock()
	defer d.surfaceMu.Unlock()
	if d.destroying || d.handle == 0 {
		return nil, false
	}
	d.destroying = true
	surfaces := make([]*Surface, 0, len(d.configuredSurfaces))
	for surface := range d.configuredSurfaces {
		surfaces = append(surfaces, surface)
	}
	clear(d.configuredSurfaces)
	return surfaces, true
}

// initAllocator initializes the memory allocator for this device.
func (d *Device) initAllocator() error {
	// Get physical device memory properties
	var vkProps vk.PhysicalDeviceMemoryProperties
	d.instance.cmds.GetPhysicalDeviceMemoryProperties(d.physicalDevice, &vkProps)

	// Convert to our format
	props := memory.DeviceMemoryProperties{
		MemoryTypes: make([]memory.MemoryType, vkProps.MemoryTypeCount),
		MemoryHeaps: make([]memory.MemoryHeap, vkProps.MemoryHeapCount),
	}

	for i := uint32(0); i < vkProps.MemoryTypeCount; i++ {
		props.MemoryTypes[i] = memory.MemoryType{
			PropertyFlags: vkProps.MemoryTypes[i].PropertyFlags,
			HeapIndex:     vkProps.MemoryTypes[i].HeapIndex,
		}
	}

	for i := uint32(0); i < vkProps.MemoryHeapCount; i++ {
		props.MemoryHeaps[i] = memory.MemoryHeap{
			Size:  uint64(vkProps.MemoryHeaps[i].Size),
			Flags: vkProps.MemoryHeaps[i].Flags,
		}
	}

	// Query maxMemoryAllocationSize (Vulkan 1.1 core, BUG-VK-001).
	// This prevents SIGSEGV from vkAllocateMemory silently failing
	// when the requested size exceeds what the driver supports.
	maxAllocSize := d.queryMaxMemoryAllocationSize()

	// Query nonCoherentAtomSize from physical device limits (BUG-VK-009 Fix 2).
	// This is the minimum alignment for Invalidate/Flush mapped memory ranges.
	// Rust wgpu-hal stores this as non_coherent_map_mask = atomSize - 1 (adapter.rs:1921).
	d.queryNonCoherentAtomSize()

	// Create allocator with default config. Ray tracing needs device-address
	// memory for AS storage, scratch and build-input buffers.
	config := memory.DefaultConfig()
	config.BufferDeviceAddress = d.bufferDeviceAddress
	allocator, err := memory.NewGpuAllocator(d.handle, d.cmds, props, maxAllocSize, config)
	if err != nil {
		return fmt.Errorf("failed to create memory allocator: %w", err)
	}

	// Register callback to clear stale entries from mappedMemory cache
	// when VkDeviceMemory is freed. Prevents use-after-free when the driver
	// recycles a handle. (BUG-VK-009 Fix 4)
	allocator.SetOnFreeCallback(func(mem vk.DeviceMemory) {
		d.mappedMemoryMu.Lock()
		delete(d.mappedMemory, mem)
		d.mappedMemoryMu.Unlock()
	})

	d.allocator = allocator

	return nil
}

// queryMaxMemoryAllocationSize queries VkPhysicalDeviceMaintenance3Properties
// to determine the maximum single VkDeviceMemory allocation size.
// Returns 0 if the query is not available (pre-Vulkan 1.1), in which case
// the allocator uses a safe fallback.
func (d *Device) queryMaxMemoryAllocationSize() uint64 {
	// vkGetPhysicalDeviceProperties2 is Vulkan 1.1 core.
	// GetPhysicalDeviceProperties2 has an internal nil-check on its function pointer
	// and returns silently if unavailable (pre-1.1 drivers).
	// We rely on the SType being properly initialized for the pNext chain.

	// Chain PhysicalDeviceMaintenance3Properties into PhysicalDeviceProperties2.
	var maint3Props vk.PhysicalDeviceMaintenance3Properties
	maint3Props.SType = vk.StructureTypePhysicalDeviceMaintenance3Properties

	props2 := vk.PhysicalDeviceProperties2{
		SType: vk.StructureTypePhysicalDeviceProperties2,
		PNext: (*uintptr)(unsafe.Pointer(&maint3Props)),
	}

	d.instance.cmds.GetPhysicalDeviceProperties2(d.physicalDevice, &props2)

	maxSize := uint64(maint3Props.MaxMemoryAllocationSize)
	if maxSize > 0 {
		hal.Logger().Info("vulkan: maxMemoryAllocationSize queried",
			"maxSize", maxSize,
			"maxSizeMB", maxSize/(1<<20),
		)
	}

	return maxSize
}

// queryNonCoherentAtomSize reads VkPhysicalDeviceLimits.NonCoherentAtomSize
// from the physical device properties. This value is the minimum alignment
// required by the Vulkan spec for vkInvalidateMappedMemoryRanges and
// vkFlushMappedMemoryRanges offset/size parameters.
//
// Guaranteed to be a power of two. Falls back to 256 (safe for all GPUs) if
// the query returns 0. Intel Iris Xe reports 1 (always aligned).
// Rust wgpu-hal stores atomSize - 1 as non_coherent_map_mask (adapter.rs:1921).
func (d *Device) queryNonCoherentAtomSize() {
	var props vk.PhysicalDeviceProperties
	d.instance.cmds.GetPhysicalDeviceProperties(d.physicalDevice, &props)

	atomSize := uint64(props.Limits.NonCoherentAtomSize)
	if atomSize == 0 {
		atomSize = 256 // safe fallback
	}
	d.nonCoherentAtomSize = atomSize

	d.timestampPeriod = props.Limits.TimestampPeriod
	if d.timestampPeriod <= 0 {
		d.timestampPeriod = 1.0
	}

	hal.Logger().Debug("vulkan: device limits queried",
		"nonCoherentAtomSize", atomSize,
		"timestampPeriod", d.timestampPeriod,
	)
}

// alignedMappedRange aligns offset down and size up to nonCoherentAtomSize
// for Invalidate/Flush mapped memory range operations. The Vulkan spec requires
// these parameters to be multiples of nonCoherentAtomSize. Matches Rust wgpu-hal
// make_memory_ranges (device.rs:233-246). (BUG-VK-009 Fix 2)
func (d *Device) alignedMappedRange(blockOffset, blockSize uint64) (offset, size vk.DeviceSize) {
	mask := d.nonCoherentAtomSize - 1 // atomSize is power of 2
	alignedOffset := blockOffset & ^mask
	alignedEnd := (blockOffset + blockSize + mask) & ^mask
	return vk.DeviceSize(alignedOffset), vk.DeviceSize(alignedEnd - alignedOffset)
}

// RobustBufferAccess2 reports whether the device was created with
// robustBufferAccess2, so the driver bounds-checks shader buffer accesses
// (out-of-bounds reads return zero, writes are discarded) and shaders are
// compiled without naga's buffer checks. Otherwise naga's Restrict policy
// clamps every buffer index to the binding.
func (d *Device) RobustBufferAccess2() bool {
	return d.spirvOptions.BoundsCheckPolicies.Buffer == backend.BoundsCheckUnchecked
}

// MaxStagingBufferSize returns the maximum safe staging buffer allocation size.
// This is min(64MB, maxMemoryAllocationSize) from the Vulkan allocator.
// Used by the staging belt to cap individual staging buffers, preventing
// vkAllocateMemory from silently failing on oversized requests (BUG-VK-001).
// Implements hal.MaxStagingBufferSizer.
func (d *Device) MaxStagingBufferSize() uint64 {
	if d.allocator == nil {
		return 0
	}
	maxAlloc := d.allocator.MaxAllocationSize()
	const defaultMax = 64 << 20 // 64 MB, matching Rust wgpu's 1 << 26
	if maxAlloc > 0 && maxAlloc < defaultMax {
		return maxAlloc
	}
	return defaultMax
}

// CreateBuffer creates a GPU buffer.
func (d *Device) CreateBuffer(desc *hal.BufferDescriptor) (hal.Buffer, error) {
	if desc == nil {
		return nil, fmt.Errorf("BUG: buffer descriptor is nil in Vulkan.CreateBuffer — core validation gap")
	}

	// Convert usage flags
	vkUsage := bufferUsageToVk(desc.Usage)

	// Create VkBuffer (without memory)
	createInfo := vk.BufferCreateInfo{
		SType:       vk.StructureTypeBufferCreateInfo,
		Size:        vk.DeviceSize(desc.Size),
		Usage:       vkUsage,
		SharingMode: vk.SharingModeExclusive,
	}

	var buffer vk.Buffer
	result := d.cmds.CreateBuffer(d.handle, &createInfo, nil, &buffer)
	if result != vk.Success {
		return nil, fmt.Errorf("vulkan: vkCreateBuffer failed: %d", result)
	}

	// Get memory requirements
	var memReqs vk.MemoryRequirements
	d.cmds.GetBufferMemoryRequirements(d.handle, buffer, &memReqs)

	// Determine usage flags for memory allocation.
	// Only MAP_READ/MAP_WRITE buffers (and MappedAtCreation) need host-visible memory.
	// CopyDst buffers stay DEVICE_LOCAL — writes go through the staging belt
	// (CopySrc staging buffer + GPU CopyBufferToBuffer). Matches Rust wgpu-hal
	// device.rs:971-988. (BUG-VK-009 Fix 1)
	memUsage := memory.UsageFastDeviceAccess
	if desc.Usage&(gputypes.BufferUsageMapRead|gputypes.BufferUsageMapWrite) != 0 || desc.MappedAtCreation {
		memUsage = memory.UsageHostAccess
		if desc.Usage&gputypes.BufferUsageMapWrite != 0 || desc.MappedAtCreation {
			memUsage |= memory.UsageUpload
		}
		if desc.Usage&gputypes.BufferUsageMapRead != 0 {
			memUsage |= memory.UsageDownload
		}
	}

	// There is no way to specify the scratch usage to Vulkan, so make sure the
	// alignment is large enough. Matches Rust wgpu-hal device.rs create_buffer.
	alignment := uint64(memReqs.Alignment)
	if desc.Usage&gputypes.BufferUsageAccelerationStructureScratch != 0 {
		alignment = max(alignment, uint64(d.scratchBufferAlignment))
	}

	// Allocate memory
	memBlock, err := d.allocator.Alloc(memory.AllocationRequest{
		Size:           uint64(memReqs.Size),
		Alignment:      alignment,
		Usage:          memUsage,
		MemoryTypeBits: memReqs.MemoryTypeBits,
	})
	if err != nil {
		d.cmds.DestroyBuffer(d.handle, buffer, nil)
		return nil, fmt.Errorf("vulkan: failed to allocate buffer memory: %w", err)
	}

	// Bind memory to buffer
	result = d.cmds.BindBufferMemory(d.handle, buffer, memBlock.Memory, vk.DeviceSize(memBlock.Offset))
	if result != vk.Success {
		_ = d.allocator.Free(memBlock)
		d.cmds.DestroyBuffer(d.handle, buffer, nil)
		return nil, fmt.Errorf("vulkan: vkBindBufferMemory failed: %d", result)
	}

	// Map memory for host-visible buffers so WriteBuffer can write directly.
	if memUsage&memory.UsageHostAccess != 0 {
		if err := d.ensureMemoryMapped(memBlock); err != nil {
			_ = d.allocator.Free(memBlock)
			d.cmds.DestroyBuffer(d.handle, buffer, nil)
			return nil, err
		}
	}

	b := &Buffer{
		handle: buffer,
		memory: memBlock,
		size:   desc.Size,
		usage:  desc.Usage,
		device: d,
	}
	if desc.Label != "" {
		d.setObjectName(vk.ObjectTypeBuffer, uint64(buffer), desc.Label)
	} else {
		d.setObjectName(vk.ObjectTypeBuffer, uint64(buffer), "Buffer")
	}
	return b, nil
}

// ensureMemoryMapped maps the VkDeviceMemory backing block if not already mapped.
// Vulkan only allows one active vkMapMemory per VkDeviceMemory.
// With suballocation, multiple buffers share the same VkDeviceMemory,
// so we map from offset 0 once and compute per-buffer pointers.
func (d *Device) ensureMemoryMapped(block *memory.MemoryBlock) error {
	d.mappedMemoryMu.Lock()
	defer d.mappedMemoryMu.Unlock()

	if d.mappedMemory == nil {
		d.mappedMemory = make(map[vk.DeviceMemory]uintptr)
	}
	basePtr, alreadyMapped := d.mappedMemory[block.Memory]
	if !alreadyMapped {
		// ppData is a uintptr, which the GC and the stack copier do not see:
		// if mappedPtr stayed on the stack and the stack moved during the
		// call path, the driver would write the pointer into the old stack
		// and we would read 0 and map again (P1-VK-012). Pinning moves it to
		// the heap and keeps it in place until Unpin.
		var mappedPtr uintptr
		var pinner runtime.Pinner
		pinner.Pin(&mappedPtr)
		result := d.cmds.MapMemory(d.handle, block.Memory, 0,
			vk.DeviceSize(vk.WholeSize), 0, uintptr(unsafe.Pointer(&mappedPtr)))
		pinner.Unpin()
		if result != vk.Success {
			return fmt.Errorf("vulkan: vkMapMemory failed: %d", result)
		}
		if mappedPtr == 0 {
			return fmt.Errorf("vulkan: vkMapMemory returned null pointer (BUG-VK-001)")
		}
		d.mappedMemory[block.Memory] = mappedPtr
		basePtr = mappedPtr
	}
	block.MappedPtr = basePtr + uintptr(block.Offset)
	block.MappedSize = block.Size // Valid mapped region = allocated block size (BUG-VK-001)
	return nil
}

// MapBuffer establishes a CPU-visible mapping for the given byte range.
//
// Vulkan maps each VkDeviceMemory block persistently at allocation time
// (ensureMemoryMapped in CreateBuffer). MapBuffer therefore just returns
// the cached pointer offset by the requested offset -- no additional
// vkMapMemory call, no syscall overhead.
//
// Coherency is reported accurately from the memory type's HOST_COHERENT bit.
// Non-coherent memory requires Invalidate before CPU reads (MAP_READ) and
// Flush after CPU writes (MAP_WRITE). Matches Rust wgpu-hal map_buffer
// which reads is_coherent from block.props() (device.rs:1072-1075).
func (d *Device) MapBuffer(buffer hal.Buffer, offset, size uint64) (hal.BufferMapping, error) {
	buf, ok := buffer.(*Buffer)
	if !ok || buf == nil || buf.memory == nil {
		return hal.BufferMapping{}, hal.ErrInvalidMapRange
	}
	if offset+size > buf.size {
		return hal.BufferMapping{}, hal.ErrInvalidMapRange
	}
	if buf.memory.MappedPtr == 0 {
		return hal.BufferMapping{}, hal.ErrInvalidMapRange
	}

	// Diagnostic logging for debugging mapped pointer issues (BUG-VK-009 Fix 6).
	hal.Logger().Debug("vulkan: MapBuffer",
		"basePtr", fmt.Sprintf("%#x", buf.memory.MappedPtr),
		"offset", offset,
		"size", size,
		"blockOffset", buf.memory.Offset,
		"blockSize", buf.memory.Size,
		"isCoherent", buf.memory.IsCoherent,
	)

	// Invalidate host caches so CPU reads see GPU writes. Only needed for
	// non-coherent memory on MAP_READ. Coherent memory is automatically
	// visible. Matches Rust wgpu-hal which only calls invalidate when
	// !is_coherent. (BUG-VK-009 Fix 5)
	if !buf.memory.IsCoherent {
		alignedOffset, alignedSize := d.alignedMappedRange(buf.memory.Offset, buf.memory.Size)
		memRange := vk.MappedMemoryRange{
			SType:  vk.StructureTypeMappedMemoryRange,
			Memory: buf.memory.Memory,
			Offset: alignedOffset,
			Size:   alignedSize,
		}
		// Check return value instead of silently ignoring (BUG-VK-009 Fix 3).
		if result := d.cmds.InvalidateMappedMemoryRanges(d.handle, 1, &memRange); result != vk.Success {
			return hal.BufferMapping{}, fmt.Errorf("vulkan: vkInvalidateMappedMemoryRanges failed: %d", result)
		}
	}

	// Go vet flags direct uintptr->Pointer conversion as "possible misuse"
	// because the verifier cannot prove that the address refers to Go-
	// managed memory. In our case the address comes from vkMapMemory and
	// therefore points at host-visible GPU memory -- converting via
	// unsafe.Add from a named base pointer keeps vet happy while
	// producing identical machine code.
	basePtr := ptrFromUintptr(buf.memory.MappedPtr)
	return hal.BufferMapping{
		Ptr:        unsafe.Add(unsafe.Pointer(basePtr), offset),
		IsCoherent: buf.memory.IsCoherent,
	}, nil
}

// UnmapBuffer is a no-op for Vulkan because VkDeviceMemory is persistently
// mapped at allocation time. However, for non-coherent memory we flush CPU
// writes back to GPU visibility so that subsequent GPU reads see the data.
// Coherent memory requires no flush. (BUG-VK-009 Fix 2/5)
func (d *Device) UnmapBuffer(buffer hal.Buffer) error {
	buf, ok := buffer.(*Buffer)
	if !ok || buf == nil || buf.memory == nil {
		return nil
	}
	// Flush CPU writes back to GPU visibility, but only for non-coherent memory.
	// Coherent memory is automatically visible. (BUG-VK-009 Fix 5)
	if !buf.memory.IsCoherent {
		alignedOffset, alignedSize := d.alignedMappedRange(buf.memory.Offset, buf.memory.Size)
		memRange := vk.MappedMemoryRange{
			SType:  vk.StructureTypeMappedMemoryRange,
			Memory: buf.memory.Memory,
			Offset: alignedOffset,
			Size:   alignedSize,
		}
		if result := d.cmds.FlushMappedMemoryRanges(d.handle, 1, &memRange); result != vk.Success {
			return fmt.Errorf("vulkan: vkFlushMappedMemoryRanges failed: %d", result)
		}
	}
	return nil
}

// DestroyBuffer destroys a GPU buffer.
func (d *Device) DestroyBuffer(buffer hal.Buffer) {
	vkBuffer, ok := buffer.(*Buffer)
	if !ok || vkBuffer == nil {
		return
	}

	if vkBuffer.handle != 0 {
		d.cmds.DestroyBuffer(d.handle, vkBuffer.handle, nil)
		vkBuffer.handle = 0
	}

	if vkBuffer.memory != nil {
		// Don't unmap individually — the VkDeviceMemory mapping is shared
		// by all buffers suballocated from the same block. The mapping is
		// cleaned up when the allocator destroys the block or the device is destroyed.
		vkBuffer.memory.MappedPtr = 0
		_ = d.allocator.Free(vkBuffer.memory)
		vkBuffer.memory = nil
	}

	vkBuffer.device = nil
}

// CreateTexture creates a GPU texture.
func (d *Device) CreateTexture(desc *hal.TextureDescriptor) (hal.Texture, error) {
	if desc == nil {
		return nil, fmt.Errorf("BUG: texture descriptor is nil in Vulkan.CreateTexture — core validation gap")
	}

	// Convert parameters
	vkFormat := d.depthStencil.textureFormatToVk(desc.Format)
	vkUsage := textureUsageToVk(desc.Usage)
	imageType := textureDimensionToVkImageType(desc.Dimension)

	// For depth/stencil formats, replace COLOR_ATTACHMENT with DEPTH_STENCIL_ATTACHMENT.
	// textureUsageToVk maps RenderAttachment → COLOR_ATTACHMENT generically,
	// but depth/stencil textures must use DEPTH_STENCIL_ATTACHMENT instead.
	if isDepthStencilFormat(desc.Format) &&
		vkUsage&vk.ImageUsageFlags(vk.ImageUsageColorAttachmentBit) != 0 {
		vkUsage &^= vk.ImageUsageFlags(vk.ImageUsageColorAttachmentBit)
		vkUsage |= vk.ImageUsageFlags(vk.ImageUsageDepthStencilAttachmentBit)
	}

	// DepthOrArrayLayers is the depth of a 3D image and the layer count of a
	// 1D or 2D one, whose extent.depth must be 1 (VUID-VkImageCreateInfo-
	// imageType-00957; Rust wgpu-hal vulkan/device.rs create_texture). Using
	// it as both the depth and the layer count failed every 2D array and cube
	// texture.
	depth := uint32(1)
	if desc.Dimension == gputypes.TextureDimension3D && desc.Size.DepthOrArrayLayers != 0 {
		depth = desc.Size.DepthOrArrayLayers
	}
	mipLevels := desc.MipLevelCount
	if mipLevels == 0 {
		mipLevels = 1
	}
	samples := desc.SampleCount
	if samples == 0 {
		samples = 1
	}

	// Determine array layer count
	// For 3D textures, DepthOrArrayLayers is the depth; for 1D/2D, it's the array layer count
	arrayLayers := uint32(1)
	if desc.Dimension != gputypes.TextureDimension3D {
		arrayLayers = desc.Size.DepthOrArrayLayers
		if arrayLayers == 0 {
			arrayLayers = 1
		}
	}

	// Determine image creation flags
	var imageFlags vk.ImageCreateFlags
	// Enable cube compatibility for 2D textures with 6+ layers (potential cubemaps)
	if desc.Dimension == gputypes.TextureDimension2D && arrayLayers >= 6 {
		imageFlags |= vk.ImageCreateFlags(vk.ImageCreateCubeCompatibleBit)
	}
	// A 3D render target gets 2D views of its depth slices for render passes
	// (GPURenderPassColorAttachment.depthSlice), as in Rust wgpu-hal
	// (vulkan/device.rs create_texture).
	if desc.Dimension == gputypes.TextureDimension3D && d.supports2DViewsOf3D &&
		desc.Usage&gputypes.TextureUsageRenderAttachment != 0 {
		imageFlags |= vk.ImageCreateFlags(vk.ImageCreate2dArrayCompatibleBit)
	}
	// Enable mutable format if view formats are specified
	if len(desc.ViewFormats) > 0 {
		imageFlags |= vk.ImageCreateFlags(vk.ImageCreateMutableFormatBit)
	}

	// Create VkImage (without memory)
	createInfo := vk.ImageCreateInfo{
		SType:     vk.StructureTypeImageCreateInfo,
		Flags:     imageFlags,
		ImageType: imageType,
		Format:    vkFormat,
		Extent: vk.Extent3D{
			Width:  desc.Size.Width,
			Height: desc.Size.Height,
			Depth:  depth,
		},
		MipLevels:     mipLevels,
		ArrayLayers:   arrayLayers,
		Samples:       vk.SampleCountFlagBits(samples),
		Tiling:        vk.ImageTilingOptimal,
		Usage:         vkUsage,
		SharingMode:   vk.SharingModeExclusive,
		InitialLayout: vk.ImageLayoutUndefined,
	}

	var image vk.Image
	result := d.cmds.CreateImage(d.handle, &createInfo, nil, &image)
	if result != vk.Success {
		return nil, fmt.Errorf("vulkan: vkCreateImage failed: %d", result)
	}

	// Get memory requirements
	var memReqs vk.MemoryRequirements
	d.cmds.GetImageMemoryRequirements(d.handle, image, &memReqs)

	// Allocate memory (textures always use device-local)
	memBlock, err := d.allocator.Alloc(memory.AllocationRequest{
		Size:           uint64(memReqs.Size),
		Alignment:      uint64(memReqs.Alignment),
		Usage:          memory.UsageFastDeviceAccess,
		MemoryTypeBits: memReqs.MemoryTypeBits,
	})
	if err != nil {
		d.cmds.DestroyImage(d.handle, image, nil)
		return nil, fmt.Errorf("vulkan: failed to allocate texture memory: %w", err)
	}

	// Bind memory to image
	result = d.cmds.BindImageMemory(d.handle, image, memBlock.Memory, vk.DeviceSize(memBlock.Offset))
	if result != vk.Success {
		_ = d.allocator.Free(memBlock)
		d.cmds.DestroyImage(d.handle, image, nil)
		return nil, fmt.Errorf("vulkan: vkBindImageMemory failed: %d", result)
	}

	t := &Texture{
		handle:      image,
		memory:      memBlock,
		size:        Extent3D{Width: desc.Size.Width, Height: desc.Size.Height, Depth: depth},
		format:      desc.Format,
		usage:       desc.Usage,
		mipLevels:   mipLevels,
		arrayLayers: arrayLayers,
		samples:     samples,
		dimension:   desc.Dimension,
		device:      d,
	}
	if desc.Label != "" {
		d.setObjectName(vk.ObjectTypeImage, uint64(image), desc.Label)
	} else {
		d.setObjectName(vk.ObjectTypeImage, uint64(image), "Texture")
	}
	return t, nil
}

// DestroyTexture destroys a GPU texture.
func (d *Device) DestroyTexture(texture hal.Texture) {
	vkTexture, ok := texture.(*Texture)
	if !ok || vkTexture == nil {
		return
	}

	if vkTexture.handle != 0 && !vkTexture.isExternal {
		d.cmds.DestroyImage(d.handle, vkTexture.handle, nil)
		vkTexture.handle = 0
	}

	if vkTexture.memory != nil {
		_ = d.allocator.Free(vkTexture.memory)
		vkTexture.memory = nil
	}

	vkTexture.device = nil
}

// CreateTextureView creates a view into a texture.
func (d *Device) CreateTextureView(texture hal.Texture, desc *hal.TextureViewDescriptor) (hal.TextureView, error) {
	// Extract image handle and metadata based on texture type.
	// We support both regular Texture and SwapchainTexture.
	var (
		imageHandle   vk.Image
		textureFormat gputypes.TextureFormat
		dimension     gputypes.TextureDimension
		mipLevels     uint32
		arrayLayers   uint32
		textureSize   Extent3D
	)

	switch t := texture.(type) {
	case *Texture:
		if t == nil {
			return nil, fmt.Errorf("vulkan: nil texture")
		}
		imageHandle = t.handle
		textureFormat = t.format
		dimension = t.dimension
		mipLevels = t.mipLevels
		arrayLayers = t.arrayLayers
		textureSize = t.size
	case *SwapchainTexture:
		if t == nil {
			return nil, fmt.Errorf("vulkan: nil swapchain texture")
		}
		// For swapchain textures, reuse the pre-created view from the swapchain.
		// Creating new views for swapchain images can cause rendering issues.
		tv := &TextureView{
			handle:      t.view,
			texture:     nil,
			device:      d,
			size:        t.size,
			image:       t.handle,
			isSwapchain: true,
			swapchain:   t.swapchain,
			vkFormat:    textureFormatToVk(t.format),
		}
		d.setObjectName(vk.ObjectTypeImageView, uint64(t.view),
			fmt.Sprintf("SwapchainView(%d)", t.index))
		return tv, nil
	default:
		return nil, fmt.Errorf("vulkan: invalid texture type %T", texture)
	}

	// Handle nil descriptor - use defaults from texture
	if desc == nil {
		desc = &hal.TextureViewDescriptor{}
	}

	// Determine format - use texture format if not specified
	format := desc.Format
	if format == gputypes.TextureFormatUndefined {
		format = textureFormat
	}

	// Determine view type - derive from texture dimension if not specified
	var viewType vk.ImageViewType
	if desc.Dimension == gputypes.TextureViewDimensionUndefined {
		viewType = textureDimensionToViewType(dimension)
	} else {
		viewType = textureViewDimensionToVk(desc.Dimension)
	}

	// Determine mip level count
	mipLevelCount := desc.MipLevelCount
	if mipLevelCount == 0 {
		mipLevelCount = mipLevels - desc.BaseMipLevel
	}

	// Determine array layer count
	arrayLayerCount := desc.ArrayLayerCount
	if arrayLayerCount == 0 {
		// Use all remaining layers from base layer
		if arrayLayers > desc.BaseArrayLayer {
			arrayLayerCount = arrayLayers - desc.BaseArrayLayer
		} else {
			arrayLayerCount = 1
		}
		// For cube views, ensure we use exactly 6 layers
		if viewType == vk.ImageViewTypeCube && arrayLayerCount > 6 {
			arrayLayerCount = 6
		}
	}

	createInfo := vk.ImageViewCreateInfo{
		SType:    vk.StructureTypeImageViewCreateInfo,
		Image:    imageHandle,
		ViewType: viewType,
		Format:   d.depthStencil.textureFormatToVk(format),
		Components: vk.ComponentMapping{
			R: vk.ComponentSwizzleIdentity,
			G: vk.ComponentSwizzleIdentity,
			B: vk.ComponentSwizzleIdentity,
			A: vk.ComponentSwizzleIdentity,
		},
		SubresourceRange: vk.ImageSubresourceRange{
			AspectMask:     textureAspectToVk(desc.Aspect, format),
			BaseMipLevel:   desc.BaseMipLevel,
			LevelCount:     mipLevelCount,
			BaseArrayLayer: desc.BaseArrayLayer,
			LayerCount:     arrayLayerCount,
		},
	}

	// An image whose usages are only transfers cannot have a VkImageView
	// (VUID-VkImageViewCreateInfo-image-04441). WebGPU still lets such a
	// texture have a view, and every use of one is rejected before it reaches
	// the HAL: a binding needs TextureBinding or StorageBinding, an attachment
	// RenderAttachment. The view keeps its metadata and a null handle, which
	// DestroyTextureView skips.
	if t, ok := texture.(*Texture); ok && t.usage&viewCapableUsages == 0 {
		return &TextureView{texture: t, device: d, size: mipLevelExtent(textureSize, desc.BaseMipLevel), image: imageHandle}, nil
	}

	var imageView vk.ImageView
	result := vkCreateImageView(d.cmds, d.handle, &createInfo, nil, &imageView)
	if result != vk.Success {
		return nil, fmt.Errorf("vulkan: vkCreateImageView failed: %d", result)
	}

	// Store texture reference and track if this is a swapchain image.
	var texRef *Texture
	var isSwapchain bool
	switch t := texture.(type) {
	case *Texture:
		texRef = t
	case *SwapchainTexture:
		isSwapchain = true
	}

	tv := &TextureView{
		handle:      imageView,
		texture:     texRef,
		device:      d,
		size:        mipLevelExtent(textureSize, desc.BaseMipLevel),
		image:       imageHandle,
		isSwapchain: isSwapchain,
		vkFormat:    createInfo.Format,
	}
	if viewType == vk.ImageViewType3d {
		tv.depthSlices = &depthSliceViews{
			format:  createInfo.Format,
			aspect:  createInfo.SubresourceRange.AspectMask,
			baseMip: desc.BaseMipLevel,
		}
	}
	if desc.Label != "" {
		d.setObjectName(vk.ObjectTypeImageView, uint64(imageView), desc.Label)
	} else {
		d.setObjectName(vk.ObjectTypeImageView, uint64(imageView), "TextureView")
	}
	return tv, nil
}

// viewCapableUsages are the texture usages a VkImageView can serve: every
// other usage is a transfer.
const viewCapableUsages = gputypes.TextureUsageTextureBinding | gputypes.TextureUsageStorageBinding |
	gputypes.TextureUsageRenderAttachment

// mipLevelExtent returns the extent of mip level mip of a texture of the
// given mip-0 size: each dimension halves per level, down to 1. A view's
// framebuffer and render area use the extent of its base mip level
// (VUID-VkFramebufferCreateInfo-flags-04533/04534).
func mipLevelExtent(size Extent3D, mip uint32) Extent3D {
	return Extent3D{
		Width:  max(size.Width>>mip, 1),
		Height: max(size.Height>>mip, 1),
		Depth:  max(size.Depth>>mip, 1),
	}
}

// DestroyTextureView destroys a texture view.
func (d *Device) DestroyTextureView(view hal.TextureView) {
	vkView, ok := view.(*TextureView)
	if !ok || vkView == nil {
		return
	}

	// Don't destroy swapchain views - they're owned by the swapchain
	if vkView.isSwapchain {
		vkView.device = nil
		return
	}

	d.destroyDepthSliceViews(vkView)
	if vkView.handle != 0 {
		// Invalidate cached framebuffers that reference this view before
		// destroying it, otherwise Vulkan validation reports the image view
		// as "in use" by the (now stale) framebuffer.
		if d.renderPassCache != nil {
			d.renderPassCache.InvalidateFramebuffer(vkView.handle)
		}
		vkDestroyImageView(d.cmds, d.handle, vkView.handle, nil)
		vkView.handle = 0
	}

	vkView.device = nil
}

// CreateSampler creates a texture sampler.
func (d *Device) CreateSampler(desc *hal.SamplerDescriptor) (hal.Sampler, error) {
	if desc == nil {
		return nil, fmt.Errorf("BUG: sampler descriptor is nil in Vulkan.CreateSampler — core validation gap")
	}

	// Determine if comparison is enabled
	compareEnable := vk.Bool32(vk.False)
	compareOp := vk.CompareOpNever
	if desc.Compare != gputypes.CompareFunctionUndefined {
		compareEnable = vk.Bool32(vk.True)
		compareOp = compareFunctionToVk(desc.Compare)
	}

	// Determine if anisotropy is enabled
	anisotropyEnable := vk.Bool32(vk.False)
	maxAnisotropy := float32(1.0)
	if desc.Anisotropy > 1 {
		anisotropyEnable = vk.Bool32(vk.True)
		maxAnisotropy = float32(desc.Anisotropy)
	}

	createInfo := vk.SamplerCreateInfo{
		SType:                   vk.StructureTypeSamplerCreateInfo,
		MagFilter:               filterModeToVk(desc.MagFilter),
		MinFilter:               filterModeToVk(desc.MinFilter),
		MipmapMode:              mipmapFilterModeToVk(desc.MipmapFilter),
		AddressModeU:            addressModeToVk(desc.AddressModeU),
		AddressModeV:            addressModeToVk(desc.AddressModeV),
		AddressModeW:            addressModeToVk(desc.AddressModeW),
		MipLodBias:              0.0,
		AnisotropyEnable:        anisotropyEnable,
		MaxAnisotropy:           maxAnisotropy,
		CompareEnable:           compareEnable,
		CompareOp:               compareOp,
		MinLod:                  desc.LodMinClamp, // Literal, as in Rust wgpu-hal: the
		MaxLod:                  desc.LodMaxClamp, // root resolves a zero LodMaxClamp to 32.
		BorderColor:             vk.BorderColorFloatTransparentBlack,
		UnnormalizedCoordinates: vk.Bool32(vk.False),
	}

	var sampler vk.Sampler
	result := vkCreateSampler(d.cmds, d.handle, &createInfo, nil, &sampler)
	if result != vk.Success {
		return nil, fmt.Errorf("vulkan: vkCreateSampler failed: %d", result)
	}

	s := &Sampler{
		handle: sampler,
		device: d,
	}
	if desc.Label != "" {
		d.setObjectName(vk.ObjectTypeSampler, uint64(sampler), desc.Label)
	} else {
		d.setObjectName(vk.ObjectTypeSampler, uint64(sampler), "Sampler")
	}
	return s, nil
}

// DestroySampler destroys a sampler.
func (d *Device) DestroySampler(sampler hal.Sampler) {
	vkSampler, ok := sampler.(*Sampler)
	if !ok || vkSampler == nil {
		return
	}

	if vkSampler.handle != 0 {
		vkDestroySampler(d.cmds, d.handle, vkSampler.handle, nil)
		vkSampler.handle = 0
	}

	vkSampler.device = nil
}

// CreateBindGroupLayout creates a bind group layout.
func (d *Device) CreateBindGroupLayout(desc *hal.BindGroupLayoutDescriptor) (hal.BindGroupLayout, error) {
	if desc == nil {
		return nil, fmt.Errorf("BUG: bind group layout descriptor is nil in Vulkan.CreateBindGroupLayout — core validation gap")
	}

	// Convert entries to Vulkan descriptor set layout bindings and track counts
	bindings := make([]vk.DescriptorSetLayoutBinding, 0, len(desc.Entries))
	bindingTypes := make(map[uint32]vk.DescriptorType, len(desc.Entries))
	var counts DescriptorCounts

	for _, entry := range desc.Entries {
		binding := vk.DescriptorSetLayoutBinding{
			Binding:         entry.Binding,
			DescriptorCount: 1,
			StageFlags:      shaderStagesToVk(entry.Visibility),
		}

		// Determine descriptor type based on which binding is set.
		// For buffers, pass HasDynamicOffset so Vulkan gets the correct
		// dynamic descriptor type (VK_DESCRIPTOR_TYPE_*_BUFFER_DYNAMIC).
		switch {
		case entry.Buffer != nil:
			binding.DescriptorType = bufferBindingTypeToVk(entry.Buffer.Type, entry.Buffer.HasDynamicOffset)
			if entry.Buffer.HasDynamicOffset {
				if entry.Buffer.Type == gputypes.BufferBindingTypeUniform {
					counts.UniformBuffersDynamic++
				} else {
					counts.StorageBuffersDynamic++
				}
			} else {
				if entry.Buffer.Type == gputypes.BufferBindingTypeUniform {
					counts.UniformBuffers++
				} else {
					counts.StorageBuffers++
				}
			}
		case entry.Sampler != nil:
			binding.DescriptorType = vk.DescriptorTypeSampler
			counts.Samplers++
		case entry.Texture != nil:
			binding.DescriptorType = vk.DescriptorTypeSampledImage
			counts.SampledImages++
		case entry.StorageTexture != nil:
			binding.DescriptorType = vk.DescriptorTypeStorageImage
			counts.StorageImages++
		case entry.AccelerationStructure != nil:
			if !d.rayQuery {
				return nil, fmt.Errorf("vulkan: acceleration structure binding %d requires FeatureRayQuery", entry.Binding)
			}
			binding.DescriptorType = vk.DescriptorTypeAccelerationStructureKhr
			counts.AccelerationStructures++
		}

		bindingTypes[entry.Binding] = binding.DescriptorType
		bindings = append(bindings, binding)
	}

	createInfo := vk.DescriptorSetLayoutCreateInfo{
		SType:        vk.StructureTypeDescriptorSetLayoutCreateInfo,
		BindingCount: uint32(len(bindings)),
	}

	if len(bindings) > 0 {
		createInfo.PBindings = &bindings[0]
	}

	var layout vk.DescriptorSetLayout
	result := vkCreateDescriptorSetLayout(d.cmds, d.handle, &createInfo, nil, &layout)
	if result != vk.Success {
		return nil, fmt.Errorf("vulkan: vkCreateDescriptorSetLayout failed: %d", result)
	}

	bgl := &BindGroupLayout{
		handle:       layout,
		counts:       counts,
		bindingTypes: bindingTypes,
		device:       d,
	}
	if desc.Label != "" {
		d.setObjectName(vk.ObjectTypeDescriptorSetLayout, uint64(layout), desc.Label)
	} else {
		d.setObjectName(vk.ObjectTypeDescriptorSetLayout, uint64(layout), "BindGroupLayout")
	}
	return bgl, nil
}

// DestroyBindGroupLayout destroys a bind group layout.
func (d *Device) DestroyBindGroupLayout(layout hal.BindGroupLayout) {
	vkLayout, ok := layout.(*BindGroupLayout)
	if !ok || vkLayout == nil {
		return
	}

	if vkLayout.handle != 0 {
		vkDestroyDescriptorSetLayout(d.cmds, d.handle, vkLayout.handle, nil)
		vkLayout.handle = 0
	}

	vkLayout.device = nil
}

// CreateBindGroup creates a bind group.
func (d *Device) CreateBindGroup(desc *hal.BindGroupDescriptor) (hal.BindGroup, error) {
	if desc == nil {
		return nil, fmt.Errorf("BUG: bind group descriptor is nil in Vulkan.CreateBindGroup — core validation gap")
	}

	// Get the layout
	vkLayout, ok := desc.Layout.(*BindGroupLayout)
	if !ok || vkLayout == nil {
		return nil, fmt.Errorf("vulkan: invalid bind group layout")
	}

	// Initialize descriptor allocator if needed
	if d.descriptorAllocator == nil {
		d.descriptorAllocator = NewDescriptorAllocator(d.handle, d.cmds, DefaultDescriptorAllocatorConfig())
	}

	// Allocate descriptor set
	set, pool, err := d.descriptorAllocator.Allocate(vkLayout.handle, vkLayout.counts)
	if err != nil {
		return nil, fmt.Errorf("vulkan: failed to allocate descriptor set: %w", err)
	}

	// Update descriptor set with bindings
	if err := d.updateDescriptorSet(set, desc.Entries, vkLayout.bindingTypes); err != nil {
		// Free the set on error
		_ = d.descriptorAllocator.Free(pool, set)
		return nil, fmt.Errorf("vulkan: failed to update descriptor set: %w", err)
	}

	return &BindGroup{
		handle: set,
		pool:   pool,
		device: d,
	}, nil
}

// updateDescriptorSet writes resource bindings to a descriptor set.
func (d *Device) updateDescriptorSet(set vk.DescriptorSet, entries []gputypes.BindGroupEntry, bindingTypes map[uint32]vk.DescriptorType) error {
	if len(entries) == 0 {
		return nil
	}
	batch, err := descriptorWrites(set, entries, bindingTypes)
	if err != nil {
		return err
	}
	if len(batch.writes) > 0 {
		vkUpdateDescriptorSets(d.cmds, d.handle, uint32(len(batch.writes)), &batch.writes[0], 0, nil)
	}
	// The writes point into the batch's info arrays; keep them reachable until
	// vkUpdateDescriptorSets has returned.
	runtime.KeepAlive(&batch)
	return nil
}

// descriptorWriteBatch holds the VkWriteDescriptorSets for one bind group and
// the arrays their pointers refer to.
type descriptorWriteBatch struct {
	writes      []vk.WriteDescriptorSet
	bufferInfos []vk.DescriptorBufferInfo
	imageInfos  []vk.DescriptorImageInfo
	// asHandles and asWrites back acceleration structure bindings: each write
	// chains a VkWriteDescriptorSetAccelerationStructureKHR through pNext.
	asHandles []vk.AccelerationStructureKHR
	asWrites  []vk.WriteDescriptorSetAccelerationStructureKHR
}

// descriptorWrites builds one VkWriteDescriptorSet per entry. Each write points
// at its info struct inside the returned batch's arrays. Every array is
// allocated with room for every entry up front, so append never moves them
// and every pointer refers to the final array (#356).
func descriptorWrites(set vk.DescriptorSet, entries []gputypes.BindGroupEntry, bindingTypes map[uint32]vk.DescriptorType) (descriptorWriteBatch, error) {
	writes := make([]vk.WriteDescriptorSet, 0, len(entries))
	bufferInfos := make([]vk.DescriptorBufferInfo, 0, len(entries))
	imageInfos := make([]vk.DescriptorImageInfo, 0, len(entries))
	var asHandles []vk.AccelerationStructureKHR
	var asWrites []vk.WriteDescriptorSetAccelerationStructureKHR

	for _, entry := range entries {
		write := vk.WriteDescriptorSet{
			SType:           vk.StructureTypeWriteDescriptorSet,
			DstSet:          set,
			DstBinding:      entry.Binding,
			DstArrayElement: 0,
			DescriptorCount: 1,
		}

		switch res := entry.Resource.(type) {
		case gputypes.BufferBinding:
			bufferInfo := vk.DescriptorBufferInfo{
				Buffer: vk.Buffer(res.Buffer),
				Offset: vk.DeviceSize(res.Offset),
				Range:  vk.DeviceSize(res.Size),
			}
			if res.Size == 0 {
				bufferInfo.Range = vk.DeviceSize(vk.WholeSize)
			}
			bufferInfos = append(bufferInfos, bufferInfo)
			// Use the actual descriptor type from the layout
			if dt, ok := bindingTypes[entry.Binding]; ok {
				write.DescriptorType = dt
			} else {
				write.DescriptorType = vk.DescriptorTypeUniformBuffer
			}
			write.PBufferInfo = &bufferInfos[len(bufferInfos)-1]

		case gputypes.SamplerBinding:
			imageInfo := vk.DescriptorImageInfo{
				Sampler: vk.Sampler(res.Sampler),
			}
			imageInfos = append(imageInfos, imageInfo)
			write.DescriptorType = vk.DescriptorTypeSampler
			write.PImageInfo = &imageInfos[len(imageInfos)-1]

		case gputypes.TextureViewBinding:
			// The descriptor type comes from the layout entry, as Rust
			// wgpu-hal create_bind_group does: a storage texture is a
			// STORAGE_IMAGE in GENERAL, the layout the barriers give storage
			// usage (textureUsageToAccessStageLayout; Rust
			// conv::derive_image_layout).
			imageInfo := vk.DescriptorImageInfo{
				ImageView:   vk.ImageView(res.TextureView),
				ImageLayout: vk.ImageLayoutShaderReadOnlyOptimal,
			}
			write.DescriptorType = vk.DescriptorTypeSampledImage
			if bindingTypes[entry.Binding] == vk.DescriptorTypeStorageImage {
				imageInfo.ImageLayout = vk.ImageLayoutGeneral
				write.DescriptorType = vk.DescriptorTypeStorageImage
			}
			imageInfos = append(imageInfos, imageInfo)
			write.PImageInfo = &imageInfos[len(imageInfos)-1]

		case gputypes.AccelerationStructureBinding:
			// The AS handle goes in a VkWriteDescriptorSetAccelerationStructureKHR
			// chained through pNext; descriptorCount must still match.
			// Reference: Rust wgpu-hal device.rs create_bind_group.
			if bindingTypes[entry.Binding] != vk.DescriptorTypeAccelerationStructureKhr {
				return descriptorWriteBatch{}, fmt.Errorf("binding %d: acceleration structure bound to a non-acceleration-structure layout entry", entry.Binding)
			}
			if asHandles == nil {
				asHandles = make([]vk.AccelerationStructureKHR, 0, len(entries))
				asWrites = make([]vk.WriteDescriptorSetAccelerationStructureKHR, 0, len(entries))
			}
			asHandles = append(asHandles, vk.AccelerationStructureKHR(res.AccelerationStructure))
			asWrites = append(asWrites, vk.WriteDescriptorSetAccelerationStructureKHR{
				SType:                      vk.StructureTypeWriteDescriptorSetAccelerationStructureKhr,
				AccelerationStructureCount: 1,
				PAccelerationStructures:    &asHandles[len(asHandles)-1],
			})
			write.DescriptorType = vk.DescriptorTypeAccelerationStructureKhr
			write.PNext = (*uintptr)(unsafe.Pointer(&asWrites[len(asWrites)-1]))

		default:
			return descriptorWriteBatch{}, fmt.Errorf("unsupported binding resource type: %T", entry.Resource)
		}

		writes = append(writes, write)
	}
	return descriptorWriteBatch{
		writes:      writes,
		bufferInfos: bufferInfos,
		imageInfos:  imageInfos,
		asHandles:   asHandles,
		asWrites:    asWrites,
	}, nil
}

// DestroyBindGroup destroys a bind group.
func (d *Device) DestroyBindGroup(group hal.BindGroup) {
	vkGroup, ok := group.(*BindGroup)
	if !ok || vkGroup == nil {
		return
	}

	if vkGroup.handle != 0 && vkGroup.pool != nil && d.descriptorAllocator != nil {
		_ = d.descriptorAllocator.Free(vkGroup.pool, vkGroup.handle)
		vkGroup.handle = 0
		vkGroup.pool = nil
	}

	vkGroup.device = nil
}

// CreatePipelineLayout creates a pipeline layout.
func (d *Device) CreatePipelineLayout(desc *hal.PipelineLayoutDescriptor) (hal.PipelineLayout, error) {
	if desc == nil {
		return nil, fmt.Errorf("BUG: pipeline layout descriptor is nil in Vulkan.CreatePipelineLayout — core validation gap")
	}

	// Convert bind group layouts to descriptor set layouts
	setLayouts := make([]vk.DescriptorSetLayout, 0, len(desc.BindGroupLayouts))
	for _, layout := range desc.BindGroupLayouts {
		vkLayout, ok := layout.(*BindGroupLayout)
		if !ok || vkLayout == nil {
			return nil, fmt.Errorf("vulkan: invalid bind group layout")
		}
		setLayouts = append(setLayouts, vkLayout.handle)
	}

	// Convert push constant ranges
	pushConstantRanges := make([]vk.PushConstantRange, 0, len(desc.PushConstantRanges))
	for _, pcr := range desc.PushConstantRanges {
		pushConstantRanges = append(pushConstantRanges, vk.PushConstantRange{
			StageFlags: shaderStagesToVk(pcr.Stages),
			Offset:     pcr.Range.Start,
			Size:       pcr.Range.End - pcr.Range.Start,
		})
	}

	createInfo := vk.PipelineLayoutCreateInfo{
		SType:          vk.StructureTypePipelineLayoutCreateInfo,
		SetLayoutCount: uint32(len(setLayouts)),
	}

	if len(setLayouts) > 0 {
		createInfo.PSetLayouts = &setLayouts[0]
	}

	if len(pushConstantRanges) > 0 {
		createInfo.PushConstantRangeCount = uint32(len(pushConstantRanges))
		createInfo.PPushConstantRanges = &pushConstantRanges[0]
	}

	var layout vk.PipelineLayout
	result := vkCreatePipelineLayout(d.cmds, d.handle, &createInfo, nil, &layout)
	if result != vk.Success {
		return nil, fmt.Errorf("vulkan: vkCreatePipelineLayout failed: %d", result)
	}

	pl := &PipelineLayout{
		handle: layout,
		device: d,
	}
	if desc.Label != "" {
		d.setObjectName(vk.ObjectTypePipelineLayout, uint64(layout), desc.Label)
	} else {
		d.setObjectName(vk.ObjectTypePipelineLayout, uint64(layout), "PipelineLayout")
	}
	return pl, nil
}

// DestroyPipelineLayout destroys a pipeline layout.
func (d *Device) DestroyPipelineLayout(layout hal.PipelineLayout) {
	vkLayout, ok := layout.(*PipelineLayout)
	if !ok || vkLayout == nil {
		return
	}

	if vkLayout.handle != 0 {
		vkDestroyPipelineLayout(d.cmds, d.handle, vkLayout.handle, nil)
		vkLayout.handle = 0
	}

	vkLayout.device = nil
}

// CreateShaderModule creates a shader module.
func (d *Device) CreateShaderModule(desc *hal.ShaderModuleDescriptor) (hal.ShaderModule, error) {
	if desc == nil {
		return nil, fmt.Errorf("BUG: shader module descriptor is nil in Vulkan.CreateShaderModule — core validation gap")
	}

	sm := &ShaderModule{label: desc.Label, device: d}
	var words []uint32
	sourceType := "SPIR-V"

	// Compile shader source to SPIR-V.
	// WGSL compilation via naga is required for Intel Iris Xe compatibility -
	// hardcoded SPIR-V from external tools can fail silently on Intel drivers.
	switch {
	case desc.Source.WGSL != "":
		sourceType = "WGSL"
		lowered, err := shaderir.LowerDescriptor(desc)
		if err != nil {
			return nil, fmt.Errorf("vulkan: naga WGSL compilation failed: %w", err)
		}
		sm.irModule = &lowered
		if shaderir.PerStage(lowered.IR, nil) {
			// Overrides: compiled per pipeline stage (compileStage).
			hal.Logger().Debug("vulkan: shader module with overrides, compiled per pipeline stage",
				"overrides", len(lowered.IR.Overrides))
			return sm, nil
		}
		words, err = shaderir.SPIRV(lowered.IR, d.spirvOptions)
		if err != nil {
			return nil, fmt.Errorf("vulkan: naga WGSL compilation failed: %w", err)
		}
		if d.subgroupsOutsideSupportedStages(words, lowered.IR) {
			// One VkShaderModule holding every entry point would declare the
			// subgroup capabilities for a stage the device does not run
			// subgroup operations in (VUID-RuntimeSpirv-None-06343), though
			// only another stage's entry point uses them. Compile each
			// stage's entry point by itself, as Rust wgpu-hal always does.
			hal.Logger().Debug("vulkan: shader module with subgroup operations, compiled per pipeline stage")
			return sm, nil
		}
	case len(desc.Source.SPIRV) > 0:
		words = desc.Source.SPIRV
	default:
		return nil, fmt.Errorf("vulkan: shader module requires WGSL or SPIR-V source")
	}

	module, err := d.createVkShaderModule(words, desc.Label, "ShaderModule("+sourceType+")")
	if err != nil {
		return nil, err
	}
	hal.Logger().Debug("vulkan: shader module compiled",
		"source", sourceType,
		"spirvWords", len(words),
	)
	sm.handle = module
	return sm, nil
}

// subgroupsOutsideSupportedStages reports whether words, the SPIR-V of every
// entry point of module, declares a subgroup capability while module has an
// entry point of a stage outside the device's subgroup supportedStages.
func (d *Device) subgroupsOutsideSupportedStages(words []uint32, module *ir.Module) bool {
	if !declaresSubgroupCapability(words) {
		return false
	}
	for i := range module.EntryPoints {
		var bit vk.ShaderStageFlagBits
		switch module.EntryPoints[i].Stage {
		case ir.StageVertex:
			bit = vk.ShaderStageVertexBit
		case ir.StageFragment:
			bit = vk.ShaderStageFragmentBit
		case ir.StageCompute:
			bit = vk.ShaderStageComputeBit
		default:
			continue
		}
		if d.subgroupStages&vk.ShaderStageFlags(bit) == 0 {
			return true
		}
	}
	return false
}

// declaresSubgroupCapability reports whether a SPIR-V module declares one of
// the GroupNonUniform capabilities (61 to 68). OpCapability instructions
// come first in a module, after the five-word header.
func declaresSubgroupCapability(words []uint32) bool {
	const (
		opCapability          = 17
		capGroupNonUniform    = 61
		capGroupNonUniformEnd = 68
	)
	for i := 5; i+1 < len(words) && words[i]&0xffff == opCapability; i += int(words[i] >> 16) {
		if c := words[i+1]; c >= capGroupNonUniform && c <= capGroupNonUniformEnd {
			return true
		}
		if words[i]>>16 == 0 {
			break
		}
	}
	return false
}

// createVkShaderModule creates a VkShaderModule from SPIR-V words and names it
// label, or fallbackName if label is empty.
func (d *Device) createVkShaderModule(words []uint32, label, fallbackName string) (vk.ShaderModule, error) {
	if len(words) == 0 {
		return 0, fmt.Errorf("vulkan: empty SPIR-V")
	}
	createInfo := vk.ShaderModuleCreateInfo{
		SType:    vk.StructureTypeShaderModuleCreateInfo,
		CodeSize: uintptr(len(words) * 4), // Size in bytes (uint32 = 4 bytes)
		PCode:    &words[0],
	}

	var module vk.ShaderModule
	result := vkCreateShaderModule(d.cmds, d.handle, &createInfo, nil, &module)
	runtime.KeepAlive(words)
	if result != vk.Success {
		return 0, fmt.Errorf("vulkan: vkCreateShaderModule failed: %d", result)
	}
	if label == "" {
		label = fallbackName
	}
	d.setObjectName(vk.ObjectTypeShaderModule, uint64(module), label)
	return module, nil
}

// compileStage returns the VkShaderModule for one pipeline stage. For a
// module with overrides, when the stage gives pipeline constants, or when it
// turns workgroup zeroing off (zeroInit false), it compiles the module's IR
// for the stage and creates a temporary VkShaderModule, which the caller
// destroys after the pipeline is created (temp is true). Otherwise it
// returns the module's own handle.
//
// Reference: Rust wgpu-hal vulkan/device.rs, compile_stage (temp options for
// zero_initialize_workgroup_memory, process_overrides, temp_raw_module).
func (d *Device) compileStage(sm *ShaderModule, stage ir.ShaderStage, entryPoint string, constants map[string]float64, zeroInit bool) (handle vk.ShaderModule, temp bool, err error) {
	if sm.irModule == nil {
		if len(constants) > 0 {
			return 0, false, fmt.Errorf("vulkan: pipeline constants need a WGSL shader module (SPIR-V input cannot be specialized)")
		}
		return sm.handle, false, nil
	}
	// A module without a handle was left to this function by
	// CreateShaderModule (overrides, or subgroup operations).
	perStage := shaderir.PerStage(sm.irModule.IR, constants) || sm.handle == 0
	if !perStage && zeroInit {
		return sm.handle, false, nil
	}

	module := *sm.irModule
	if perStage {
		module, err = shaderir.Specialize(*sm.irModule, stage, entryPoint, constants)
		if err != nil {
			return 0, false, fmt.Errorf("vulkan: %w", err)
		}
	}
	words, err := shaderir.SPIRV(module.IR, stageSPIRVOptions(d.spirvOptions, zeroInit))
	if err != nil {
		return 0, false, fmt.Errorf("vulkan: SPIR-V for %s entry point %q: %w", shaderir.StageName(stage), entryPoint, err)
	}
	handle, err = d.createVkShaderModule(words, sm.label, "ShaderModule(WGSL, "+entryPoint+")")
	if err != nil {
		return 0, false, err
	}
	return handle, true, nil
}

// destroyTempShaderModules destroys the temporary VkShaderModules that
// compileStage created for one pipeline.
func (d *Device) destroyTempShaderModules(modules []vk.ShaderModule) {
	for _, m := range modules {
		if m != 0 {
			vkDestroyShaderModule(d.cmds, d.handle, m, nil)
		}
	}
}

// DestroyShaderModule destroys a shader module.
func (d *Device) DestroyShaderModule(module hal.ShaderModule) {
	vkModule, ok := module.(*ShaderModule)
	if !ok || vkModule == nil {
		return
	}

	if vkModule.handle != 0 {
		vkDestroyShaderModule(d.cmds, d.handle, vkModule.handle, nil)
		vkModule.handle = 0
	}

	vkModule.device = nil
}

// acquireAllocator returns a command allocator (pool) for a new encoder.
// If the free list has a recycled pool, it pops one. Otherwise, it creates
// a new VkCommandPool with TRANSIENT_BIT (VK-POOL-001, VK-CMD-001).
//
// Command buffer allocation is deferred to BeginEncoding — the encoder's
// internal free list batch-allocates via vkAllocateCommandBuffers on demand.
func (d *Device) acquireAllocator() (commandAllocator, error) {
	d.allocatorMu.Lock()
	if n := len(d.freeAllocators); n > 0 {
		alloc := d.freeAllocators[n-1]
		d.freeAllocators = d.freeAllocators[:n-1]
		d.allocatorMu.Unlock()
		return alloc, nil
	}
	d.allocatorMu.Unlock()

	// Create a new dedicated pool with TRANSIENT_BIT (short-lived buffers).
	// No RESET_COMMAND_BUFFER_BIT — we use vkResetCommandPool for batch reset
	// instead of individual vkResetCommandBuffer. Mesa explicitly warns against
	// RESET_COMMAND_BUFFER_BIT: it prevents single large allocator optimization.
	createInfo := vk.CommandPoolCreateInfo{
		SType:            vk.StructureTypeCommandPoolCreateInfo,
		Flags:            vk.CommandPoolCreateFlags(vk.CommandPoolCreateTransientBit),
		QueueFamilyIndex: d.graphicsFamily,
	}

	var pool vk.CommandPool
	result := vkCreateCommandPool(d.cmds, d.handle, &createInfo, nil, &pool)
	if result != vk.Success {
		return commandAllocator{}, fmt.Errorf("vulkan: vkCreateCommandPool failed: %d", result)
	}

	d.setObjectName(vk.ObjectTypeCommandPool, uint64(pool), "CommandPool")

	return commandAllocator{pool: pool}, nil
}

// recyclePool resets a command pool and returns it to the free list for reuse.
// vkResetCommandPool returns all allocated command buffers to the "initial" state,
// allowing them to be re-allocated by the next encoder that acquires this pool.
// Without this reset, vkAllocateCommandBuffers may return CBs still in
// "executable" state, causing VUID-vkBeginCommandBuffer-commandBuffer-00049.
func (d *Device) recyclePool(pool vk.CommandPool) {
	if pool == 0 {
		return
	}
	d.cmds.ResetCommandPool(d.handle, pool, 0)
	d.allocatorMu.Lock()
	d.freeAllocators = append(d.freeAllocators, commandAllocator{pool: pool})
	d.allocatorMu.Unlock()
}

// CreateCommandEncoder creates a command encoder with its own dedicated
// VkCommandPool. Command buffers are allocated on demand from the pool's
// internal free list (VK-CMD-001). This per-encoder pool design matches
// Rust wgpu-hal and eliminates races between pool reset and buffer freeing
// that caused "Couldn't find VkCommandBuffer Object" crashes (VK-POOL-001).
// Uses sync.Pool for CommandEncoder struct reuse (VK-PERF-003).
func (d *Device) CreateCommandEncoder(desc *hal.CommandEncoderDescriptor) (hal.CommandEncoder, error) {
	alloc, err := d.acquireAllocator()
	if err != nil {
		return nil, err
	}

	// Reuse CommandEncoder from pool (VK-PERF-003).
	e := encoderPool.Get().(*CommandEncoder)
	e.device = d
	e.pool = alloc.pool
	e.active = 0
	e.label = desc.Label
	// free and discarded slices may retain capacity from previous use — clear length.
	e.free = e.free[:0]
	e.discarded = e.discarded[:0]
	return e, nil
}

// WaitIdle waits for all GPU operations to complete.
func (d *Device) WaitIdle() error {
	result := d.cmds.DeviceWaitIdle(d.handle)
	if result != vk.Success {
		return mapVulkanResult("vkDeviceWaitIdle", result)
	}
	return nil
}

// ResetCommandPool resets all recycled command pools.
// Call this after ensuring all submitted command buffers have completed (e.g., after WaitIdle).
func (d *Device) ResetCommandPool() error {
	d.allocatorMu.Lock()
	defer d.allocatorMu.Unlock()

	for _, alloc := range d.freeAllocators {
		result := d.cmds.ResetCommandPool(d.handle, alloc.pool, 0)
		if result != vk.Success {
			return fmt.Errorf("vulkan: vkResetCommandPool failed: %d", result)
		}
	}
	return nil
}

// FreeCommandBuffer recycles a command buffer's pool for reuse.
// Only call this AFTER the GPU has finished using the command buffer (after fence wait).
// The pool is returned to the free list and reset on next acquireAllocator.
// This is only called for standalone-mode encoders where the CommandBuffer
// carries pool ownership. Pool-managed encoders use ResetAll instead.
func (d *Device) FreeCommandBuffer(cmdBuffer hal.CommandBuffer) {
	vkCmdBuf, ok := cmdBuffer.(*CommandBuffer)
	if !ok || vkCmdBuf.handle == 0 || vkCmdBuf.pool == 0 {
		return
	}

	// Recycle the pool back to the free list.
	// The pool contains all command buffers (active + free + discarded from
	// the encoder). Destroying the pool frees them all; resetting the pool
	// puts them all back to initial state.
	d.recyclePool(vkCmdBuf.pool)

	vkCmdBuf.handle = 0
	vkCmdBuf.pool = 0
	cmdBufferResultPool.Put(vkCmdBuf)
}

// destroyAllocators destroys all recycled command pools in the free list.
// Called during device shutdown after all GPU work is complete.
func (d *Device) destroyAllocators() {
	d.allocatorMu.Lock()
	defer d.allocatorMu.Unlock()

	for _, alloc := range d.freeAllocators {
		// Destroying a pool implicitly frees all command buffers allocated from it.
		vkDestroyCommandPool(d.cmds, d.handle, alloc.pool, nil)
	}
	d.freeAllocators = d.freeAllocators[:0]
}

// CreateFence creates a synchronization fence.
func (d *Device) CreateFence() (hal.Fence, error) {
	createInfo := vk.FenceCreateInfo{
		SType: vk.StructureTypeFenceCreateInfo,
		Flags: 0, // Not signaled initially
	}

	var fence vk.Fence
	result := vkCreateFence(d.cmds, d.handle, &createInfo, nil, &fence)
	if result != vk.Success {
		return nil, fmt.Errorf("vulkan: vkCreateFence failed: %d", result)
	}

	f := &Fence{
		handle: fence,
		device: d,
	}
	d.setObjectName(vk.ObjectTypeFence, uint64(fence), "Fence")
	return f, nil
}

// DestroyFence destroys a fence.
func (d *Device) DestroyFence(fence hal.Fence) {
	vkFence, ok := fence.(*Fence)
	if !ok || vkFence == nil {
		return
	}

	if vkFence.handle != 0 {
		vkDestroyFence(d.cmds, d.handle, vkFence.handle, nil)
		vkFence.handle = 0
	}

	vkFence.device = nil
}

// Wait waits for a fence to reach the specified value.
// Note: Standard Vulkan fences don't support timeline values, so value is ignored.
// For timeline semantics, use VK_KHR_timeline_semaphore extension.
func (d *Device) Wait(fence hal.Fence, _ uint64, timeout time.Duration) (bool, error) {
	vkFence, ok := fence.(*Fence)
	if !ok || vkFence == nil {
		return false, fmt.Errorf("vulkan: invalid fence")
	}

	// Convert timeout to nanoseconds
	timeoutNs := uint64(timeout.Nanoseconds())
	if timeout < 0 {
		timeoutNs = ^uint64(0) // UINT64_MAX for infinite wait
	}

	result := vkWaitForFences(d.cmds, d.handle, 1, &vkFence.handle, vk.Bool32(vk.True), timeoutNs)
	switch result {
	case vk.Success:
		return true, nil
	case vk.Timeout:
		return false, nil
	case vk.ErrorDeviceLost:
		return false, hal.ErrDeviceLost
	default:
		return false, fmt.Errorf("vulkan: vkWaitForFences failed: %d", result)
	}
}

// ResetFence resets a fence to the unsignaled state.
func (d *Device) ResetFence(fence hal.Fence) error {
	vkFence, ok := fence.(*Fence)
	if !ok || vkFence == nil {
		return fmt.Errorf("vulkan: invalid fence")
	}

	result := vkResetFences(d.cmds, d.handle, 1, &vkFence.handle)
	if result != vk.Success {
		return fmt.Errorf("vulkan: vkResetFences failed: %d", result)
	}
	return nil
}

// GetFenceStatus returns true if the fence is signaled (non-blocking).
// Uses vkGetFenceStatus for efficient polling without blocking.
func (d *Device) GetFenceStatus(fence hal.Fence) (bool, error) {
	vkFence, ok := fence.(*Fence)
	if !ok || vkFence == nil {
		return false, fmt.Errorf("vulkan: invalid fence")
	}

	result := d.cmds.GetFenceStatus(d.handle, vkFence.handle)
	switch result {
	case vk.Success:
		return true, nil // Fence is signaled
	case vk.NotReady:
		return false, nil // Fence is not signaled yet
	case vk.ErrorDeviceLost:
		return false, hal.ErrDeviceLost
	default:
		return false, fmt.Errorf("vulkan: vkGetFenceStatus failed: %d", result)
	}
}

// Destroy releases the device.
func (d *Device) Destroy() {
	surfaces, ok := d.beginDestroy()
	if !ok {
		return
	}

	// One device-wide drain covers every configured swapchain. On device loss,
	// abandon child handles and let vkDestroyDevice reclaim native storage.
	drained := vkDeviceWaitIdle(d) == vk.Success
	for _, surface := range surfaces {
		surface.releaseConfiguredDevice(d, drained)
	}

	// Destroy unified fence (timeline semaphore or fencePool).
	if d.timelineFence != nil {
		d.timelineFence.destroy(d.cmds, d.handle)
		d.timelineFence = nil
	}

	// VK-SYNC-001: Destroy relay semaphores used for submission ordering.
	if d.queue != nil && d.queue.relay != nil {
		d.queue.relay.destroy(d.cmds, d.handle)
		d.queue.relay = nil
	}

	// Destroy all recycled command pools (VK-POOL-001).
	d.destroyAllocators()

	if d.descriptorAllocator != nil {
		d.descriptorAllocator.Destroy()
		d.descriptorAllocator = nil
	}

	if d.renderPassCache != nil {
		d.renderPassCache.Destroy()
		d.renderPassCache = nil
	}

	d.destroyPipelineCache()

	if d.allocator != nil {
		d.allocator.Destroy()
		d.allocator = nil
	}

	if d.handle != 0 {
		vkDestroyDevice(d.handle, nil)
		d.handle = 0
	}
}

// GetRenderPassCache returns the render pass cache, creating it if needed.
func (d *Device) GetRenderPassCache() *RenderPassCache {
	if d.renderPassCache == nil {
		d.renderPassCache = NewRenderPassCache(d.handle, d.cmds)
	}
	return d.renderPassCache
}

// Vulkan function wrappers using Commands methods

func vkCreateCommandPool(cmds *vk.Commands, device vk.Device, createInfo *vk.CommandPoolCreateInfo, allocator *vk.AllocationCallbacks, pool *vk.CommandPool) vk.Result {
	return cmds.CreateCommandPool(device, createInfo, allocator, pool)
}

//nolint:unparam // Vulkan API wrapper — signature mirrors vkDestroyCommandPool spec
func vkDestroyCommandPool(cmds *vk.Commands, device vk.Device, pool vk.CommandPool, allocator *vk.AllocationCallbacks) {
	cmds.DestroyCommandPool(device, pool, allocator)
}

func vkCreateSampler(cmds *vk.Commands, device vk.Device, createInfo *vk.SamplerCreateInfo, allocator *vk.AllocationCallbacks, sampler *vk.Sampler) vk.Result {
	return cmds.CreateSampler(device, createInfo, allocator, sampler)
}

func vkDestroySampler(cmds *vk.Commands, device vk.Device, sampler vk.Sampler, allocator *vk.AllocationCallbacks) {
	cmds.DestroySampler(device, sampler, allocator)
}

func vkCreateShaderModule(cmds *vk.Commands, device vk.Device, createInfo *vk.ShaderModuleCreateInfo, allocator *vk.AllocationCallbacks, module *vk.ShaderModule) vk.Result {
	return cmds.CreateShaderModule(device, createInfo, allocator, module)
}

func vkDestroyShaderModule(cmds *vk.Commands, device vk.Device, module vk.ShaderModule, allocator *vk.AllocationCallbacks) {
	cmds.DestroyShaderModule(device, module, allocator)
}

func vkCreatePipelineLayout(cmds *vk.Commands, device vk.Device, createInfo *vk.PipelineLayoutCreateInfo, allocator *vk.AllocationCallbacks, layout *vk.PipelineLayout) vk.Result {
	return cmds.CreatePipelineLayout(device, createInfo, allocator, layout)
}

func vkDestroyPipelineLayout(cmds *vk.Commands, device vk.Device, layout vk.PipelineLayout, allocator *vk.AllocationCallbacks) {
	cmds.DestroyPipelineLayout(device, layout, allocator)
}

func vkCreateDescriptorSetLayout(cmds *vk.Commands, device vk.Device, createInfo *vk.DescriptorSetLayoutCreateInfo, allocator *vk.AllocationCallbacks, layout *vk.DescriptorSetLayout) vk.Result {
	return cmds.CreateDescriptorSetLayout(device, createInfo, allocator, layout)
}

func vkDestroyDescriptorSetLayout(cmds *vk.Commands, device vk.Device, layout vk.DescriptorSetLayout, allocator *vk.AllocationCallbacks) {
	cmds.DestroyDescriptorSetLayout(device, layout, allocator)
}

func vkCreateImageView(cmds *vk.Commands, device vk.Device, createInfo *vk.ImageViewCreateInfo, allocator *vk.AllocationCallbacks, view *vk.ImageView) vk.Result {
	return cmds.CreateImageView(device, createInfo, allocator, view)
}

func vkDestroyImageView(cmds *vk.Commands, device vk.Device, view vk.ImageView, allocator *vk.AllocationCallbacks) {
	cmds.DestroyImageView(device, view, allocator)
}

func vkCreateFence(cmds *vk.Commands, device vk.Device, createInfo *vk.FenceCreateInfo, allocator *vk.AllocationCallbacks, fence *vk.Fence) vk.Result {
	return cmds.CreateFence(device, createInfo, allocator, fence)
}

func vkDestroyFence(cmds *vk.Commands, device vk.Device, fence vk.Fence, allocator *vk.AllocationCallbacks) {
	cmds.DestroyFence(device, fence, allocator)
}

func vkWaitForFences(cmds *vk.Commands, device vk.Device, fenceCount uint32, fences *vk.Fence, waitAll vk.Bool32, timeout uint64) vk.Result {
	return cmds.WaitForFences(device, fenceCount, fences, waitAll, timeout)
}

func vkResetFences(cmds *vk.Commands, device vk.Device, fenceCount uint32, fences *vk.Fence) vk.Result {
	return cmds.ResetFences(device, fenceCount, fences)
}

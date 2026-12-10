//go:build !(js && wasm)

// Copyright 2025 The GoGPU Authors
// SPDX-License-Identifier: MIT

package vulkan

import (
	"encoding/binary"
	"fmt"
	"runtime"
	"strings"
	"unsafe"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/hal"
	"github.com/gogpu/wgpu/internal/hal/vulkan/vk"
)

const (
	extensionWaylandSurface = "VK_KHR_wayland_surface\x00"
	extensionXlibSurface    = "VK_KHR_xlib_surface\x00"
)

// Backend implements hal.Backend for Vulkan.
type Backend struct{}

// NewBackend returns a Vulkan backend instance.
func NewBackend() Backend { return Backend{} }

// Variant returns the backend type identifier.
func (Backend) Variant() gputypes.Backend {
	return gputypes.BackendVulkan
}

// CreateInstance creates a new Vulkan instance.
func (Backend) CreateInstance(desc *hal.InstanceDescriptor) (hal.Instance, error) {
	platform, err := newPlatformInstanceState(desc)
	if err != nil {
		return nil, err
	}

	// Initialize Vulkan library
	if err := vk.Init(); err != nil {
		return nil, fmt.Errorf("vulkan: failed to initialize: %w", err)
	}

	// Create Commands and load global Vulkan functions
	cmds := vk.NewCommands()
	if err := cmds.LoadGlobal(); err != nil {
		return nil, fmt.Errorf("vulkan: failed to load global commands: %w", err)
	}

	// Prepare application info
	// Go memory that the create infos reference through uintptr fields is
	// pinned until vkCreateInstance returns: a uintptr does not keep a stack
	// object in place when the goroutine stack moves (P1-VK-012).
	var pinner runtime.Pinner
	defer pinner.Unpin()

	appName := []byte("gogpu\x00")
	engineName := []byte("gogpu/wgpu\x00")
	pinner.Pin(&appName[0])
	pinner.Pin(&engineName[0])

	appInfo := vk.ApplicationInfo{
		SType:              vk.StructureTypeApplicationInfo,
		PApplicationName:   uintptr(unsafe.Pointer(&appName[0])),
		ApplicationVersion: vkMakeVersion(1, 0, 0),
		PEngineName:        uintptr(unsafe.Pointer(&engineName[0])),
		EngineVersion:      vkMakeVersion(0, 1, 0),
		ApiVersion:         instanceAPIVersion,
	}

	// Required extensions
	extensions := []string{
		"VK_KHR_surface\x00",
	}

	// Enable every platform WSI extension that this loader exposes. Linux can
	// legitimately use Xlib and Wayland in the same process (for example
	// XWayland), so ambient session variables must not select the instance ABI.
	availableExtensions, err := enumerateInstanceExtensions(cmds)
	if err != nil {
		return nil, fmt.Errorf("vulkan: enumerate instance extensions: %w", err)
	}
	extensions = append(extensions, selectAvailableExtensions(platformSurfaceExtensions(), availableExtensions)...)

	// Optional: validation layers for debug (only if available)
	var layers []string
	var validationEnabled bool
	if desc != nil && desc.Flags&gputypes.InstanceFlagsDebug != 0 {
		if isLayerAvailable(cmds, "VK_LAYER_KHRONOS_validation") {
			layers = append(layers, "VK_LAYER_KHRONOS_validation\x00")
			extensions = append(extensions, "VK_EXT_debug_utils\x00")
			validationEnabled = true
		}
		// Silently skip if validation layers not installed (Vulkan SDK not present)
	}

	// Convert to C strings
	extensionPtrs := make([]uintptr, len(extensions))
	for i, ext := range extensions {
		pinner.Pin(unsafe.StringData(ext))
		extensionPtrs[i] = uintptr(unsafe.Pointer(unsafe.StringData(ext)))
	}

	layerPtrs := make([]uintptr, len(layers))
	for i, layer := range layers {
		pinner.Pin(unsafe.StringData(layer))
		layerPtrs[i] = uintptr(unsafe.Pointer(unsafe.StringData(layer)))
	}

	// Create instance
	createInfo := vk.InstanceCreateInfo{
		SType:                 vk.StructureTypeInstanceCreateInfo,
		PApplicationInfo:      &appInfo,
		EnabledExtensionCount: uint32(len(extensions)),
		EnabledLayerCount:     uint32(len(layers)),
	}

	if len(extensionPtrs) > 0 {
		pinner.Pin(&extensionPtrs[0])
		createInfo.PpEnabledExtensionNames = uintptr(unsafe.Pointer(&extensionPtrs[0]))
	}
	if len(layerPtrs) > 0 {
		pinner.Pin(&layerPtrs[0])
		createInfo.PpEnabledLayerNames = uintptr(unsafe.Pointer(&layerPtrs[0]))
	}

	var instance vk.Instance
	result := cmds.CreateInstance(&createInfo, nil, &instance)
	if result != vk.Success {
		return nil, fmt.Errorf("vulkan: vkCreateInstance failed: %d", result)
	}

	// Load instance-level commands
	if err := cmds.LoadInstance(instance); err != nil {
		cmds.DestroyInstance(instance, nil)
		return nil, fmt.Errorf("vulkan: failed to load instance commands: %w", err)
	}
	if !cmds.HasWSIQueries() {
		cmds.DestroyInstance(instance, nil)
		return nil, fmt.Errorf("vulkan: failed to load WSI query functions (VK_KHR_surface)")
	}

	// Set vkGetDeviceProcAddr for device function loading.
	// Some drivers (e.g., Intel) don't support loading it with instance=0.
	vk.SetDeviceProcAddr(instance)

	// Keep references alive
	runtime.KeepAlive(appName)
	runtime.KeepAlive(engineName)
	runtime.KeepAlive(extensions)
	runtime.KeepAlive(layers)
	runtime.KeepAlive(extensionPtrs)
	runtime.KeepAlive(layerPtrs)

	inst := &Instance{
		handle:       instance,
		cmds:         *cmds,
		debugEnabled: validationEnabled,
		platform:     platform,
	}

	// Create debug messenger when validation layers are active.
	// This captures validation errors and logs them via Go's log package.
	if validationEnabled {
		inst.debugMessenger = createDebugMessenger(inst)
	}

	hal.Logger().Info("vulkan: instance created",
		"apiVersion", fmt.Sprintf("%d.%d.%d", vkVersionMajor(appInfo.ApiVersion), vkVersionMinor(appInfo.ApiVersion), vkVersionPatch(appInfo.ApiVersion)),
		"validation", validationEnabled,
	)

	return inst, nil
}

// Instance implements hal.Instance for Vulkan.
type Instance struct {
	handle         vk.Instance
	cmds           vk.Commands
	debugMessenger vk.DebugUtilsMessengerEXT
	debugEnabled   bool
	platform       platformInstanceState
}

// EnumerateAdapters returns available Vulkan adapters (physical devices).
func (i *Instance) EnumerateAdapters(surfaceHint hal.Surface) []hal.ExposedAdapter {
	// Get physical device count
	var count uint32
	i.cmds.EnumeratePhysicalDevices(i.handle, &count, nil)
	if count == 0 {
		return nil
	}

	// Get physical devices
	devices := make([]vk.PhysicalDevice, count)
	i.cmds.EnumeratePhysicalDevices(i.handle, &count, &devices[0])

	adapters := make([]hal.ExposedAdapter, 0, count)
	hal.Logger().Debug("vulkan: enumerating adapters", "count", count)
	for _, device := range devices {
		// Get device properties
		var props vk.PhysicalDeviceProperties
		i.cmds.GetPhysicalDeviceProperties(device, &props)

		// Get device features
		var features vk.PhysicalDeviceFeatures
		i.cmds.GetPhysicalDeviceFeatures(device, &features)

		// Convert device type
		deviceType := gputypes.DeviceTypeOther
		switch props.DeviceType {
		case vk.PhysicalDeviceTypeDiscreteGpu:
			deviceType = gputypes.DeviceTypeDiscreteGPU
		case vk.PhysicalDeviceTypeIntegratedGpu:
			deviceType = gputypes.DeviceTypeIntegratedGPU
		case vk.PhysicalDeviceTypeVirtualGpu:
			deviceType = gputypes.DeviceTypeVirtualGPU
		case vk.PhysicalDeviceTypeCpu:
			deviceType = gputypes.DeviceTypeCPU
		}

		// Extract device name
		deviceName := cStringToGo(props.DeviceName[:])

		adapter := &Adapter{
			instance:       i,
			physicalDevice: device,
			properties:     props,
			features:       features,
			ext:            i.queryExtendedFeatures(device, &props, &features),
			depthStencil:   queryDepthStencilFormats(&i.cmds, device),
		}
		if !adapter.ext.has2DViewsOf3D() {
			// Every pass flips Y with a negative viewport height, and
			// rendering into a depth slice needs a 2D view of a 3D image:
			// both are valid only with Vulkan 1.1 or VK_KHR_maintenance1.
			// Rust wgpu-hal hides such adapters too (vulkan/adapter.rs).
			hal.Logger().Info("vulkan: hiding adapter without Vulkan 1.1 or VK_KHR_maintenance1",
				"name", deviceName,
				"apiVersion", fmt.Sprintf("%d.%d.%d", vkVersionMajor(props.ApiVersion), vkVersionMinor(props.ApiVersion), vkVersionPatch(props.ApiVersion)))
			continue
		}

		limits := limitsFromProps(&props)
		adapter.ext.applyRayQueryLimits(&limits)
		alignments := hal.Alignments{
			BufferCopyOffset: 4,
			BufferCopyPitch:  256,
		}
		adapter.ext.applyRayQueryAlignments(&alignments)

		adapterForExpose := hal.Adapter(adapter)
		var queueFamily *uint32
		if surfaceHint != nil {
			qualified, err := adapter.QualifySurface(surfaceHint)
			if err != nil {
				hal.Logger().Debug("vulkan: adapter rejected surface hint", "name", deviceName, "error", err)
				continue
			}
			adapterForExpose = qualified
			if q, ok := qualified.(*qualifiedAdapter); ok {
				queueFamily = &q.queueFamily
			}
		}

		hal.Logger().Info("vulkan: adapter found",
			"name", deviceName,
			"type", deviceType,
			"vendor", vendorIDToName(props.VendorID),
			"apiVersion", fmt.Sprintf("%d.%d.%d", vkVersionMajor(props.ApiVersion), vkVersionMinor(props.ApiVersion), vkVersionPatch(props.ApiVersion)),
		)

		adapters = append(adapters, hal.ExposedAdapter{
			Adapter: adapterForExpose,
			Info: gputypes.AdapterInfo{
				Name:       deviceName,
				Vendor:     vendorIDToName(props.VendorID),
				VendorID:   props.VendorID,
				DeviceID:   props.DeviceID,
				DeviceType: deviceType,
				Driver:     "Vulkan",
				DriverInfo: fmt.Sprintf("Vulkan %d.%d.%d",
					vkVersionMajor(props.ApiVersion),
					vkVersionMinor(props.ApiVersion),
					vkVersionPatch(props.ApiVersion)),
				Backend: gputypes.BackendVulkan,
			},
			Identity: i.adapterIdentity(device, adapter.ext),
			Features: featuresFromPhysicalDevice(&features, props.ApiVersion) | adapter.extendedWebGPUFeatures(queueFamily),
			Capabilities: hal.Capabilities{
				// Vulkan records pipeline barriers in the command buffer.
				RecordsTransitions:    true,
				Limits:                limits,
				AlignmentsMask:        alignments,
				DownlevelCapabilities: downlevelCapabilitiesFromFeatures(&features),
			},
		})
	}

	return adapters
}

// Extension gates for the adapter identity query (ADR-084 §2.3).
const (
	// extPCIBusInfo provides vk.PhysicalDevicePCIBusInfoPropertiesEXT. It is a
	// device extension, never core, so the PCI locator is zero without it.
	extPCIBusInfo = "VK_EXT_pci_bus_info"
)

// adapterIdentity returns the hardware identity the physical device can report
// (ADR-084 §2.3): the device UUID and LUID from VkPhysicalDeviceIDProperties
// and the PCI slot locator from VK_EXT_pci_bus_info, chained into one
// vkGetPhysicalDeviceProperties2 call. Every field the device cannot report
// stays zero; an absent extension or a zero UUID is a normal answer, never an
// error.
func (i *Instance) adapterIdentity(device vk.PhysicalDevice, s *extendedFeatureSupport) gputypes.AdapterIdentity {
	// s.apiVersion is min(device, instance). The instance is always created at
	// Vulkan 1.2 (instanceAPIVersion, naga_options.go), so
	// vkGetPhysicalDeviceProperties2 is always available and the check reduces
	// to the device supporting Vulkan 1.1, which is where
	// VkPhysicalDeviceIDProperties is core (VK_KHR_external_memory_capabilities
	// is an INSTANCE extension and cannot be looked up in the device list).
	// A Vulkan 1.0 device reports zeros, as documented.
	hasID := s.apiVersion >= vkMakeVersion(1, 1, 0)
	hasPCI := s.extensions[extPCIBusInfo]
	if !hasID && !hasPCI {
		return gputypes.AdapterIdentity{}
	}

	var idProps vk.PhysicalDeviceIDProperties
	var pciProps vk.PhysicalDevicePCIBusInfoPropertiesEXT
	props2 := vk.PhysicalDeviceProperties2{SType: vk.StructureTypePhysicalDeviceProperties2}
	if hasID {
		idProps.SType = vk.StructureTypePhysicalDeviceIdProperties
		props2.PNext = (*uintptr)(unsafe.Pointer(&idProps))
	}
	if hasPCI {
		pciProps.SType = vk.StructureTypePhysicalDevicePciBusInfoPropertiesExt
		if hasID {
			idProps.PNext = (*uintptr)(unsafe.Pointer(&pciProps))
		} else {
			props2.PNext = (*uintptr)(unsafe.Pointer(&pciProps))
		}
	}
	i.cmds.GetPhysicalDeviceProperties2(device, &props2)

	var id *vk.PhysicalDeviceIDProperties
	if hasID {
		id = &idProps
	}
	var pci *vk.PhysicalDevicePCIBusInfoPropertiesEXT
	if hasPCI {
		pci = &pciProps
	}
	return identityFromProperties(id, pci)
}

// identityFromProperties assembles the identity from the queried Vulkan
// property structs; a nil struct means the device cannot report it.
func identityFromProperties(id *vk.PhysicalDeviceIDProperties, pci *vk.PhysicalDevicePCIBusInfoPropertiesEXT) gputypes.AdapterIdentity {
	var identity gputypes.AdapterIdentity
	if id != nil {
		identity.DeviceUUID = gputypes.DeviceUUID(id.DeviceUUID)
		// The Vulkan spec says deviceLUID's bytes "can be cast to an LUID
		// object", and a Windows LUID is little-endian. The bytes are
		// unspecified unless deviceLUIDValid is set.
		if id.DeviceLUIDValid != 0 {
			identity.AdapterLUID = binary.LittleEndian.Uint64(id.DeviceLUID[:])
		}
	}
	if pci != nil {
		identity.PCIBusID = gputypes.PCIBusID{
			Domain:   pci.PciDomain,
			Bus:      pci.PciBus,
			Device:   pci.PciDevice,
			Function: pci.PciFunction,
		}
	}
	return identity
}

// Destroy releases the Vulkan instance.
func (i *Instance) Destroy() {
	if i.handle != 0 {
		// Destroy debug messenger before the instance (required by Vulkan spec).
		if i.debugMessenger != 0 {
			destroyDebugMessenger(i, i.debugMessenger)
			i.debugMessenger = 0
		}
		i.cmds.DestroyInstance(i.handle, nil)
		i.handle = 0
	}
}

// Surface implements hal.Surface for Vulkan.
type Surface struct {
	handle    vk.SurfaceKHR
	instance  *Instance
	swapchain *Swapchain
	device    *Device
}

// Configure configures the surface for presentation.
//
// Returns hal.ErrZeroArea if width or height is zero.
// This commonly happens when the window is minimized or not yet fully visible.
// Wait until the window has valid dimensions before calling Configure again.
//
// Returns hal.ErrSurfaceDeviceMismatch if the device's queue family cannot
// present to the surface.
func (s *Surface) Configure(device hal.Device, config *hal.SurfaceConfiguration) error {
	if s == nil {
		return fmt.Errorf("vulkan: surface is nil")
	}
	if config == nil {
		return fmt.Errorf("vulkan: surface configuration is nil")
	}
	// Validate dimensions first (before any side effects).
	// This matches wgpu-core behavior which returns ConfigureSurfaceError::ZeroArea.
	if config.Width == 0 || config.Height == 0 {
		return hal.ErrZeroArea
	}

	vkDevice, ok := device.(*Device)
	if !ok {
		return fmt.Errorf("vulkan: device is not a Vulkan device")
	}
	hal.Logger().Info("vulkan: surface configuring",
		"width", config.Width,
		"height", config.Height,
		"format", config.Format,
		"presentMode", config.PresentMode,
	)
	return s.createSwapchain(vkDevice, config)
}

// ActualExtent returns the dimensions selected for the swapchain. A defined
// Vulkan CurrentExtent is compositor-owned; otherwise the requested extent is
// clamped to the supported range. Returns (0, 0) if no swapchain is configured.
func (s *Surface) ActualExtent() (width, height uint32) {
	if s.swapchain == nil {
		return 0, 0
	}
	return s.swapchain.extent.Width, s.swapchain.extent.Height
}

func (s *Surface) detachSwapchainFromQueue(swapchain *Swapchain) {
	if s.device == nil || s.device.queue == nil {
		return
	}
	queue := s.device.queue
	queue.mu.Lock()
	defer queue.mu.Unlock()
	queue.deactivateSwapchain(swapchain)
}

// Unconfigure removes surface configuration.
func (s *Surface) Unconfigure(_ hal.Device) {
	if s == nil {
		return
	}
	if s.swapchain != nil {
		swapchain := s.swapchain
		if err := swapchain.destroyWithError(); err != nil {
			hal.Logger().Error("vulkan: failed to destroy swapchain during unconfigure", "error", err)
		}
		s.detachSwapchainFromQueue(swapchain)
		s.swapchain = nil
	}
	if s.device != nil {
		s.device.unregisterConfiguredSurface(s)
	}
	s.device = nil
}

// AcquireTexture acquires the next surface texture for rendering.
// Returns hal.ErrNotReady if no image is available (non-blocking mode).
func (s *Surface) AcquireTexture(_ hal.Fence) (*hal.AcquiredSurfaceTexture, error) {
	if s == nil {
		return nil, fmt.Errorf("vulkan: surface is nil")
	}
	if s.swapchain == nil {
		return nil, fmt.Errorf("vulkan: surface not configured")
	}

	texture, suboptimal, err := s.swapchain.acquireNextImage()
	if err != nil {
		return nil, err
	}

	// No image available right now - skip this frame
	if texture == nil {
		return nil, hal.ErrNotReady
	}

	// Register swapchain with queue for proper synchronization in Submit.
	// This ensures the queue waits for image acquisition before rendering
	// and signals completion before present.
	if s.device != nil && s.device.queue != nil {
		s.device.queue.mu.Lock()
		s.device.queue.activateSwapchain(s.swapchain)
		s.device.queue.mu.Unlock()
	}

	return &hal.AcquiredSurfaceTexture{
		Texture:    texture,
		Suboptimal: suboptimal,
	}, nil
}

// DiscardTexture discards a surface texture without presenting it.
func (s *Surface) DiscardTexture(_ hal.SurfaceTexture) {
	if s == nil {
		return
	}
	if s.swapchain != nil && s.swapchain.imageAcquired {
		// Discarding an acquired texture is a normal lifecycle operation during
		// resize or minimization. Match Rust wgpu-hal: release the acquisition
		// without poisoning the swapchain and let the next frame continue.
		s.swapchain.imageAcquired = false
		s.detachSwapchainFromQueue(s.swapchain)
	}
}

// Destroy releases the surface.
func (s *Surface) Destroy() {
	if s == nil {
		return
	}
	if s.swapchain != nil {
		swapchain := s.swapchain
		if err := swapchain.destroyWithError(); err != nil {
			hal.Logger().Error("vulkan: failed to destroy swapchain", "error", err)
		}
		s.detachSwapchainFromQueue(swapchain)
		s.swapchain = nil
	}
	if s.device != nil {
		s.device.unregisterConfiguredSurface(s)
		s.device = nil
	}
	if s.handle != 0 && s.instance != nil {
		s.instance.cmds.DestroySurfaceKHR(s.instance.handle, s.handle, nil)
		s.handle = 0
	}
}

// releaseConfiguredDevice detaches the swapchain while VkDevice is still
// alive. Device.Destroy calls this after one device-wide idle operation.
func (s *Surface) releaseConfiguredDevice(device *Device, drained bool) {
	if s == nil || s.device != device {
		return
	}
	if s.swapchain != nil {
		if drained {
			s.swapchain.destroyAfterIdle()
		} else {
			s.swapchain.abandonDeviceResources()
		}
		s.swapchain = nil
	}
	s.device = nil
}

// Helper functions

// vkMakeVersion packs Vulkan version components (major.minor.patch).
//
//nolint:unparam,nolintlint // patch exercised in tests; unparam fires on Linux only (cross-GOOS).
func vkMakeVersion(major, minor, patch uint32) uint32 {
	return (major << 22) | (minor << 12) | patch
}

func vkVersionMajor(version uint32) uint32 {
	return version >> 22
}

func vkVersionMinor(version uint32) uint32 {
	return (version >> 12) & 0x3FF
}

func vkVersionPatch(version uint32) uint32 {
	return version & 0xFFF
}

func cStringToGo(b []byte) string {
	for i, c := range b {
		if c == 0 {
			return string(b[:i])
		}
	}
	return string(b)
}

// GPU vendor names used in vendorIDToName and adapter info.
const (
	vendorAMD      = "AMD"
	vendorNVIDIA   = "NVIDIA"
	vendorIntel    = "Intel"
	vendorARM      = "ARM"
	vendorQualcomm = "Qualcomm"
	vendorImgTec   = "ImgTec"
)

func vendorIDToName(id uint32) string {
	switch id {
	case 0x1002:
		return vendorAMD
	case 0x10DE:
		return vendorNVIDIA
	case 0x8086:
		return vendorIntel
	case 0x13B5:
		return vendorARM
	case 0x5143:
		return vendorQualcomm
	case 0x1010:
		return vendorImgTec
	default:
		return fmt.Sprintf("0x%04X", id)
	}
}

// featuresFromPhysicalDevice maps Vulkan physical device features to WebGPU features.
// Reference: wgpu-hal/src/vulkan/adapter.rs:584-829
func featuresFromPhysicalDevice(features *vk.PhysicalDeviceFeatures, apiVersion uint32) gputypes.Features {
	var result gputypes.Features

	// Texture compression features
	if features.TextureCompressionBC != 0 {
		result |= gputypes.Features(gputypes.FeatureTextureCompressionBC)
	}
	if features.TextureCompressionETC2 != 0 {
		result |= gputypes.Features(gputypes.FeatureTextureCompressionETC2)
	}
	if features.TextureCompressionASTC_LDR != 0 {
		result |= gputypes.Features(gputypes.FeatureTextureCompressionASTC)
	}

	// Draw features
	if features.DrawIndirectFirstInstance != 0 {
		result |= gputypes.Features(gputypes.FeatureIndirectFirstInstance)
	}
	if features.MultiDrawIndirect != 0 {
		result |= gputypes.Features(gputypes.FeatureMultiDrawIndirect)
	}

	// DrawIndirectCount is core in Vulkan 1.2+ (FeatureMultiDrawIndirectCount).
	if supportsDrawIndirectCountFeature(apiVersion) {
		result |= gputypes.Features(gputypes.FeatureMultiDrawIndirectCount)
	}

	// Depth/clipping features
	if features.DepthClamp != 0 {
		result |= gputypes.Features(gputypes.FeatureDepthClipControl)
	}

	// Shader features
	if features.ShaderFloat64 != 0 {
		result |= gputypes.Features(gputypes.FeatureShaderFloat64)
	}

	// Query features
	if features.PipelineStatisticsQuery != 0 {
		result |= gputypes.Features(gputypes.FeaturePipelineStatisticsQuery)
	}

	// Depth32FloatStencil8 is always available in Vulkan 1.0+
	result |= gputypes.Features(gputypes.FeatureDepth32FloatStencil8)

	return result
}

// downlevelCapabilitiesFromFeatures builds DownlevelCapabilities by querying
// VkPhysicalDeviceFeatures instead of assuming all flags.
// Reference: wgpu-hal/src/vulkan/adapter.rs:662-719 (PhysicalDeviceFeatures::to_wgpu)
//
// Vulkan unconditionally supports 17 downlevel flags (compute, base vertex,
// depth copies, etc.). Eight flags depend on actual physical device features
// and are set conditionally from VkPhysicalDeviceFeatures fields.
//
// Note: SURFACE_VIEW_FORMATS depends on VK_KHR_swapchain_mutable_format
// extension support. We currently don't enumerate device extensions at adapter
// discovery time (only during Device creation in Open). Since all Vulkan
// implementations that lack the extension still support swapchains, and wgpu
// Rust sets the flag to true when the swapchain extension is absent, we default
// to true here. This matches Rust: the flag is only false when the driver has
// VK_KHR_swapchain but NOT VK_KHR_swapchain_mutable_format, which is rare.
func downlevelCapabilitiesFromFeatures(features *vk.PhysicalDeviceFeatures) gputypes.DownlevelCapabilities {
	// Start with the 17 unconditional flags (Rust adapter.rs:684-700).
	flags := gputypes.DownlevelFlagsComputeShaders |
		gputypes.DownlevelFlagsBaseVertex |
		gputypes.DownlevelFlagsReadOnlyDepthStencil |
		gputypes.DownlevelFlagsNonPowerOfTwoMipmappedTextures |
		gputypes.DownlevelFlagsComparisonSamplers |
		gputypes.DownlevelFlagsVertexStorage |
		gputypes.DownlevelFlagsFragmentStorage |
		gputypes.DownlevelFlagsDepthTextureAndBufferCopies |
		gputypes.DownlevelFlagsBufferBindingsNot16ByteAligned |
		gputypes.DownlevelFlagsUnrestrictedIndexBuffer |
		gputypes.DownlevelFlagsIndirectExecution |
		gputypes.DownlevelFlagsViewFormats |
		gputypes.DownlevelFlagsUnrestrictedExternalTextureCopies |
		gputypes.DownlevelFlagsNonblockingQueryResolve |
		gputypes.DownlevelFlagsShaderF16InF32 |
		gputypes.DownlevelFlagsMSL21 |
		gputypes.DownlevelFlagsLinearInterpolation

	// SURFACE_VIEW_FORMATS: true unless driver has VK_KHR_swapchain but not
	// VK_KHR_swapchain_mutable_format. We default to true (see comment above).
	flags |= gputypes.DownlevelFlagsSurfaceViewFormats

	// 8 conditional flags from VkPhysicalDeviceFeatures (Rust adapter.rs:702-719).
	if features.ImageCubeArray != 0 {
		flags |= gputypes.DownlevelFlagsCubeArrayTextures
	}
	if features.SamplerAnisotropy != 0 {
		flags |= gputypes.DownlevelFlagsAnisotropicFiltering
	}
	if features.FragmentStoresAndAtomics != 0 {
		flags |= gputypes.DownlevelFlagsFragmentWritableStorage
	}
	if features.SampleRateShading != 0 {
		flags |= gputypes.DownlevelFlagsMultisampledShading
	}
	if features.IndependentBlend != 0 {
		flags |= gputypes.DownlevelFlagsIndependentBlend
	}
	if features.FullDrawIndexUint32 != 0 {
		flags |= gputypes.DownlevelFlagsFullDrawIndexUint32
	}
	if features.DepthBiasClamp != 0 {
		flags |= gputypes.DownlevelFlagsDepthBiasClamp
	}
	// TEXTURE_COMPRESSION: BC || (ETC2 && ASTC) per W3C WebGPU spec.
	if features.TextureCompressionBC != 0 ||
		(features.TextureCompressionETC2 != 0 && features.TextureCompressionASTC_LDR != 0) {
		flags |= gputypes.DownlevelFlagsTextureCompression
	}

	return gputypes.DownlevelCapabilities{
		Flags:       flags,
		Limits:      gputypes.DownlevelLimits{},
		ShaderModel: gputypes.ShaderModelSm5,
	}
}

// limitsFromProps maps Vulkan physical device limits to WebGPU limits.
// Reference: wgpu-hal/src/vulkan/adapter.rs:1254-1392
func limitsFromProps(props *vk.PhysicalDeviceProperties) gputypes.Limits {
	vkLimits := props.Limits

	// Start with default limits and override with actual hardware values
	limits := gputypes.DefaultLimits()

	// Texture dimensions
	limits.MaxTextureDimension1D = vkLimits.MaxImageDimension1D
	limits.MaxTextureDimension2D = vkLimits.MaxImageDimension2D
	limits.MaxTextureDimension3D = vkLimits.MaxImageDimension3D
	limits.MaxTextureArrayLayers = vkLimits.MaxImageArrayLayers

	// Descriptor/binding limits
	limits.MaxBindGroups = min(vkLimits.MaxBoundDescriptorSets, 8) // WebGPU max is 8
	limits.MaxSampledTexturesPerShaderStage = vkLimits.MaxPerStageDescriptorSampledImages
	limits.MaxSamplersPerShaderStage = vkLimits.MaxPerStageDescriptorSamplers
	limits.MaxStorageBuffersPerShaderStage = vkLimits.MaxPerStageDescriptorStorageBuffers
	limits.MaxStorageTexturesPerShaderStage = vkLimits.MaxPerStageDescriptorStorageImages
	limits.MaxUniformBuffersPerShaderStage = vkLimits.MaxPerStageDescriptorUniformBuffers

	// Buffer limits
	limits.MaxUniformBufferBindingSize = uint64(vkLimits.MaxUniformBufferRange)
	limits.MaxStorageBufferBindingSize = uint64(vkLimits.MaxStorageBufferRange)
	limits.MinUniformBufferOffsetAlignment = uint32(vkLimits.MinUniformBufferOffsetAlignment)
	limits.MinStorageBufferOffsetAlignment = uint32(vkLimits.MinStorageBufferOffsetAlignment)

	// Vertex limits
	limits.MaxVertexAttributes = min(vkLimits.MaxVertexInputAttributes, 32) // WebGPU max is 32
	limits.MaxVertexBufferArrayStride = min(vkLimits.MaxVertexInputBindingStride, 2048)

	// Color attachment limits
	limits.MaxColorAttachments = min(vkLimits.MaxColorAttachments, 8) // WebGPU max is 8

	// Compute limits
	limits.MaxComputeWorkgroupStorageSize = vkLimits.MaxComputeSharedMemorySize
	limits.MaxComputeInvocationsPerWorkgroup = vkLimits.MaxComputeWorkGroupInvocations
	limits.MaxComputeWorkgroupSizeX = vkLimits.MaxComputeWorkGroupSize[0]
	limits.MaxComputeWorkgroupSizeY = vkLimits.MaxComputeWorkGroupSize[1]
	limits.MaxComputeWorkgroupSizeZ = vkLimits.MaxComputeWorkGroupSize[2]
	// WebGPU has one limit for all three dispatch dimensions; Vulkan has one
	// per dimension, and drivers commonly report 2^31-1 for X but 65535 for
	// Y and Z (NVIDIA, Intel ANV). Taking X alone let a dispatch through
	// validation that vkCmdDispatch rejects in Y or Z
	// (VUID-vkCmdDispatch-groupCountY-00387). Rust wgpu-hal takes the min too.
	limits.MaxComputeWorkgroupsPerDimension = min(vkLimits.MaxComputeWorkGroupCount[0],
		vkLimits.MaxComputeWorkGroupCount[1], vkLimits.MaxComputeWorkGroupCount[2])

	// Push constants
	limits.MaxPushConstantSize = vkLimits.MaxPushConstantsSize

	return limits
}

// isLayerAvailable checks if a Vulkan instance layer is available.
// Used to gracefully skip validation layers when Vulkan SDK is not installed.
func isLayerAvailable(cmds *vk.Commands, layerName string) bool {
	// Get layer count
	var count uint32
	cmds.EnumerateInstanceLayerProperties(&count, nil)
	if count == 0 {
		return false
	}

	// Get layer properties
	layers := make([]vk.LayerProperties, count)
	cmds.EnumerateInstanceLayerProperties(&count, &layers[0])

	// Check if requested layer is available
	for i := range layers {
		name := cStringToGo(layers[i].LayerName[:])
		if name == layerName {
			return true
		}
	}
	return false
}

func enumerateInstanceExtensions(cmds *vk.Commands) (map[string]struct{}, error) {
	for range 3 {
		var count uint32
		result := cmds.EnumerateInstanceExtensionProperties(0, &count, nil)
		if result != vk.Success && result != vk.Incomplete {
			return nil, fmt.Errorf("vkEnumerateInstanceExtensionProperties(count) failed: %d", result)
		}
		if count == 0 {
			return map[string]struct{}{}, nil
		}

		properties := make([]vk.ExtensionProperties, count)
		result = cmds.EnumerateInstanceExtensionProperties(0, &count, &properties[0])
		if result == vk.Incomplete {
			continue
		}
		if result != vk.Success {
			return nil, fmt.Errorf("vkEnumerateInstanceExtensionProperties(list) failed: %d", result)
		}
		available := make(map[string]struct{}, count)
		for index := range count {
			available[cStringToGo(properties[index].ExtensionName[:])] = struct{}{}
		}
		return available, nil
	}
	return nil, fmt.Errorf("vkEnumerateInstanceExtensionProperties remained incomplete")
}

func selectAvailableExtensions(candidates []string, available map[string]struct{}) []string {
	selected := make([]string, 0, len(candidates))
	for _, candidate := range candidates {
		name := strings.TrimSuffix(candidate, "\x00")
		if _, ok := available[name]; ok {
			selected = append(selected, candidate)
		}
	}
	return selected
}

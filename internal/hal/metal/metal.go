// Copyright 2025 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build darwin && !(js && wasm)

package metal

import (
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/go-webgpu/goffi/ffi"
	"github.com/go-webgpu/goffi/types"
	"github.com/gogpu/wgpu/internal/hal"
)

var (
	metalLib unsafe.Pointer

	// Metal framework functions
	symMTLCreateSystemDefaultDevice unsafe.Pointer
	symMTLCopyAllDevices            unsafe.Pointer

	cifCreateDefaultDevice types.CallInterface
	cifCopyAllDevices      types.CallInterface

	initOnce sync.Once
	errInit  error

	// objcOnce guards the Objective-C runtime symbols separately from the full
	// Metal framework init, because the symbol accessors (GetClass/Sel) may be
	// reached before an explicit Init. See ensureObjCRuntime.
	objcOnce sync.Once
	errObjC  error
)

// Init initializes the Metal framework.
// Must be called before using any other Metal functions.
func Init() error {
	initOnce.Do(func() {
		errInit = doInit()
	})
	return errInit
}

// ensureObjCRuntime loads libobjc and resolves its symbols, idempotently.
//
// GetClass and RegisterSelector may run before an explicit Init: a library
// path or a test can touch an encoder first. With the symbols still nil, goffi
// returns zeros silently (the FFI contract), and RegisterSelector would then
// cache a zero selector for the whole process — every later message using that
// selector goes out with a nil SEL, which is how the #429 CI SIGABRT happened
// ("source must not be nil" inside newLibraryWithSource: an NSString allocation
// had used a zero-cached "alloc"). The accessors call this first, so the
// runtime is resolved whenever a symbol is used; an explicit Init calls it too
// and then continues with the framework.
func ensureObjCRuntime() error {
	objcOnce.Do(func() {
		errObjC = initObjCRuntime()
	})
	return errObjC
}

func doInit() error {
	// Initialize Objective-C runtime first
	if err := ensureObjCRuntime(); err != nil {
		return err
	}

	var err error

	// Load Metal.framework
	metalLib, err = ffi.LoadLibrary("/System/Library/Frameworks/Metal.framework/Metal")
	if err != nil {
		return fmt.Errorf("metal: failed to load Metal.framework: %w", err)
	}

	// Load QuartzCore.framework for CAMetalLayer
	if _, err := ffi.LoadLibrary("/System/Library/Frameworks/QuartzCore.framework/QuartzCore"); err != nil {
		return fmt.Errorf("metal: failed to load QuartzCore.framework: %w", err)
	}

	// Load Metal functions
	if symMTLCreateSystemDefaultDevice, err = ffi.GetSymbol(metalLib, "MTLCreateSystemDefaultDevice"); err != nil {
		return fmt.Errorf("metal: MTLCreateSystemDefaultDevice not found: %w", err)
	}
	symMTLCopyAllDevices, _ = ffi.GetSymbol(metalLib, "MTLCopyAllDevices") // Optional

	// Prepare CallInterfaces
	if err := prepareMetalCallInterfaces(); err != nil {
		return err
	}

	// Pre-register common selectors for performance
	preRegisterSelectors()

	// Initialize ObjC block support for event-driven GPU synchronization
	initBlockSupport()

	hal.Logger().Info("metal: framework initialized")
	return nil
}

func prepareMetalCallInterfaces() error {
	var err error

	// id<MTLDevice> MTLCreateSystemDefaultDevice(void)
	err = ffi.PrepareCallInterface(&cifCreateDefaultDevice, types.DefaultCall,
		types.PointerTypeDescriptor, []*types.TypeDescriptor{})
	if err != nil {
		return fmt.Errorf("metal: failed to prepare MTLCreateSystemDefaultDevice: %w", err)
	}

	// NSArray<id<MTLDevice>>* MTLCopyAllDevices(void)
	if symMTLCopyAllDevices != nil {
		err = ffi.PrepareCallInterface(&cifCopyAllDevices, types.DefaultCall,
			types.PointerTypeDescriptor, []*types.TypeDescriptor{})
		if err != nil {
			return fmt.Errorf("metal: failed to prepare MTLCopyAllDevices: %w", err)
		}
	}

	return nil
}

// preRegisterSelectors pre-registers commonly used selectors.
func preRegisterSelectors() {
	// Common selectors used throughout
	commonSelectors := []string{
		"alloc", "init", "new", "retain", "release", "autorelease",
		"name", "setLabel:", "label",
		"contents", "length", "count",
		"localizedDescription", // NSError
		// MTLDevice
		"newBufferWithLength:options:",
		"newTextureWithDescriptor:",
		"newSamplerStateWithDescriptor:",
		"newCommandQueue",
		"newRenderPipelineStateWithDescriptor:error:",
		"setSupportIndirectCommandBuffers:",
		"newLibraryWithSource:options:error:",
		"newFunctionWithName:",
		"supportsFamily:",
		// MTLCommandQueue
		"commandBuffer",
		"commandBufferWithUnretainedReferences",
		// MTLCommandBuffer
		"renderCommandEncoderWithDescriptor:",
		"blitCommandEncoder",
		"computeCommandEncoder",
		"commit",
		"waitUntilCompleted",
		"waitUntilScheduled",
		"addCompletedHandler:",
		"presentDrawable:",
		// CAMetalDrawable
		"present",
		// MTLRenderCommandEncoder
		"setRenderPipelineState:",
		"setVertexBuffer:offset:atIndex:",
		"setFragmentBuffer:offset:atIndex:",
		"setVertexTexture:atIndex:",
		"setFragmentTexture:atIndex:",
		"setViewport:",
		"setScissorRect:",
		"drawPrimitives:vertexStart:vertexCount:",
		"drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:",
		"endEncoding",
		// MTLComputeCommandEncoder
		"setBytes:length:atIndex:",
		// CAMetalLayer
		"setDevice:",
		"setPixelFormat:",
		"setFramebufferOnly:",
		"setDrawableSize:",
		"setPresentsWithTransaction:",
		"setMaximumDrawableCount:",
		"setDisplaySyncEnabled:",
		"nextDrawable",
		// MTLSharedEvent / MTLSharedEventListener
		"newSharedEvent",
		"signaledValue",
		"setSignaledValue:",
		"encodeSignalEvent:value:",
		"notifyListener:atValue:block:",
		// MTLTexture
		"width", "height", "depth",
		"pixelFormat", "textureType",
		"replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:",
		"newTextureViewWithPixelFormat:",
		// Descriptors
		"setWidth:", "setHeight:", "setDepth:", "setArrayLength:",
		"setPixelFormat:", "setTextureType:", "setUsage:",
		"setStorageMode:", "setMipmapLevelCount:", "setSampleCount:",
		// MTLRenderPipelineDescriptor
		"setVertexFunction:", "setFragmentFunction:",
		"colorAttachments", "objectAtIndexedSubscript:",
		"setWriteMask:", "setBlendingEnabled:",
		"setSourceRGBBlendFactor:", "setDestinationRGBBlendFactor:", "setRgbBlendOperation:",
		"setSourceAlphaBlendFactor:", "setDestinationAlphaBlendFactor:", "setAlphaBlendOperation:",
	}
	for _, sel := range commonSelectors {
		RegisterSelector(sel)
	}
}

// CreateSystemDefaultDevice returns the default Metal device.
func CreateSystemDefaultDevice() ID {
	var result ID
	_, _ = ffi.CallFunction(&cifCreateDefaultDevice, symMTLCreateSystemDefaultDevice, unsafe.Pointer(&result), nil)
	return result
}

// CopyAllDevices returns all available Metal devices.
// Returns nil if the function is not available (iOS).
func CopyAllDevices() []ID {
	if symMTLCopyAllDevices == nil {
		// On iOS, only default device is available
		device := CreateSystemDefaultDevice()
		if device == 0 {
			return nil
		}
		return []ID{device}
	}

	var nsArray ID
	_, _ = ffi.CallFunction(&cifCopyAllDevices, symMTLCopyAllDevices, unsafe.Pointer(&nsArray), nil)
	if nsArray == 0 {
		return nil
	}

	count := MsgSendUint(nsArray, Sel("count"))
	if count == 0 {
		Release(nsArray)
		return nil
	}

	devices := make([]ID, count)
	for i := uint(0); i < count; i++ {
		devices[i] = MsgSend(nsArray, Sel("objectAtIndex:"), uintptr(i))
		Retain(devices[i]) // Retain since we will release the array
	}

	Release(nsArray)
	return devices
}

// DeviceName returns the name of a Metal device.
func DeviceName(device ID) string {
	if device == 0 {
		return ""
	}
	name := MsgSend(device, Sel("name"))
	return GoString(name)
}

// DeviceSupportsFamily checks if a device supports a GPU family.
func DeviceSupportsFamily(device ID, family MTLGPUFamily) bool {
	if device == 0 {
		return false
	}
	return MsgSendBool(device, Sel("supportsFamily:"), uintptr(family))
}

// DeviceRegistryID returns the IORegistry ID of the device.
func DeviceRegistryID(device ID) uint64 {
	if device == 0 {
		return 0
	}
	return uint64(MsgSend(device, Sel("registryID")))
}

// DeviceIsLowPower returns true if the device is low-power.
func DeviceIsLowPower(device ID) bool {
	if device == 0 {
		return false
	}
	return MsgSendBool(device, Sel("isLowPower"))
}

// DeviceIsHeadless returns true if the device is headless (no display).
func DeviceIsHeadless(device ID) bool {
	if device == 0 {
		return false
	}
	return MsgSendBool(device, Sel("isHeadless"))
}

// DeviceIsRemovable returns true if the device is removable (eGPU).
func DeviceIsRemovable(device ID) bool {
	if device == 0 {
		return false
	}
	return MsgSendBool(device, Sel("isRemovable"))
}

// DeviceMaxBufferLength returns the maximum buffer length for the device.
func DeviceMaxBufferLength(device ID) uint64 {
	if device == 0 {
		return 0
	}
	return uint64(MsgSend(device, Sel("maxBufferLength")))
}

// DeviceRecommendedMaxWorkingSetSize returns the recommended max working set size.
func DeviceRecommendedMaxWorkingSetSize(device ID) uint64 {
	if device == 0 {
		return 0
	}
	return uint64(MsgSend(device, Sel("recommendedMaxWorkingSetSize")))
}

// DeviceSupportsRayTracing reports whether the device supports ray tracing:
// the OS provides the selectors (macOS 15+ or iOS 18+) and the device answers
// YES to both supportsRaytracing and supportsRaytracingFromRender.
//
// Matches Rust wgpu-hal metal/adapter.rs:1212-1224: a device on an older OS
// or one without ray-tracing hardware (for example Apple Paravirtual) would
// abort in the driver on the acceleration-structure path rather than return an
// error, so the capability has to be known before any RT object is created.
// Both selectors are read as ObjC BOOL through MsgSendBool.
func DeviceSupportsRayTracing(device ID) bool {
	if device == 0 {
		return false
	}
	minMajor := 15
	if runtime.GOOS == "ios" {
		minMajor = 18
	}
	if operatingSystemVersion().Major < minMajor {
		return false
	}
	for _, name := range []string{"supportsRaytracing", "supportsRaytracingFromRender"} {
		sel := Sel(name)
		if sel == 0 || !MsgSendBool(device, Sel("respondsToSelector:"), uintptr(sel)) {
			return false
		}
		if !MsgSendBool(device, sel) {
			return false
		}
	}
	return true
}

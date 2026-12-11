//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package vk

import (
	"bytes"
	"os"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"unsafe"

	"github.com/go-webgpu/goffi/ffi"
	"github.com/gogpu/naga"
)

const drawFixtureWGSL = `
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
	let x = f32(i32(i) - 1);
	let y = f32(i32(i & 1u) * 2 - 1);
	return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
	return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
`

// drawFixture is a device with a command buffer recording inside a render
// pass, with a graphics pipeline and a descriptor set bound: every hot-path
// command can be recorded validly against it.
type drawFixture struct {
	c        *Commands
	device   Device
	queue    Queue
	cmdPool  CommandPool
	cmd      CommandBuffer
	rpBegin  RenderPassBeginInfo
	layout   PipelineLayout
	set      DescriptorSet
	pipeline Pipeline
}

const drawFixtureSize = 4

func newDrawFixture(tb testing.TB) *drawFixture {
	tb.Helper()
	c, instance := newTestInstance(tb)
	pd, device, family := newTestDevice(tb, c, instance)
	f := &drawFixture{c: c, device: device}

	check := func(what string, r Result) {
		tb.Helper()
		if r != Success {
			tb.Fatalf("%s: %d", what, r)
		}
	}

	// Color target.
	imageInfo := ImageCreateInfo{
		SType:         StructureTypeImageCreateInfo,
		ImageType:     ImageType2d,
		Format:        FormatR8g8b8a8Unorm,
		Extent:        Extent3D{Width: drawFixtureSize, Height: drawFixtureSize, Depth: 1},
		MipLevels:     1,
		ArrayLayers:   1,
		Samples:       SampleCount1Bit,
		Tiling:        ImageTilingOptimal,
		Usage:         ImageUsageFlags(ImageUsageColorAttachmentBit),
		InitialLayout: ImageLayoutUndefined,
	}
	var image Image
	check("vkCreateImage", c.CreateImage(device, &imageInfo, nil, &image))
	tb.Cleanup(func() { c.DestroyImage(device, image, nil) })
	var req MemoryRequirements
	c.GetImageMemoryRequirements(device, image, &req)
	var memProps PhysicalDeviceMemoryProperties
	c.GetPhysicalDeviceMemoryProperties(pd, &memProps)
	memoryType := memProps.MemoryTypeCount
	for i := range memProps.MemoryTypeCount {
		if req.MemoryTypeBits&(1<<i) != 0 {
			memoryType = i
			break
		}
	}
	if memoryType == memProps.MemoryTypeCount {
		skipWithoutVulkanf(tb, "no memory type for a color attachment")
	}
	allocInfo := MemoryAllocateInfo{SType: StructureTypeMemoryAllocateInfo, AllocationSize: req.Size, MemoryTypeIndex: memoryType}
	var memory DeviceMemory
	check("vkAllocateMemory", c.AllocateMemory(device, &allocInfo, nil, &memory))
	tb.Cleanup(func() { c.FreeMemory(device, memory, nil) })
	check("vkBindImageMemory", c.BindImageMemory(device, image, memory, 0))
	viewInfo := ImageViewCreateInfo{
		SType:            StructureTypeImageViewCreateInfo,
		Image:            image,
		ViewType:         ImageViewType2d,
		Format:           FormatR8g8b8a8Unorm,
		SubresourceRange: ImageSubresourceRange{AspectMask: ImageAspectFlags(ImageAspectColorBit), LevelCount: 1, LayerCount: 1},
	}
	var view ImageView
	check("vkCreateImageView", c.CreateImageView(device, &viewInfo, nil, &view))
	tb.Cleanup(func() { c.DestroyImageView(device, view, nil) })

	// Render pass and framebuffer.
	attachment := AttachmentDescription{
		Format:         FormatR8g8b8a8Unorm,
		Samples:        SampleCount1Bit,
		LoadOp:         AttachmentLoadOpClear,
		StoreOp:        AttachmentStoreOpStore,
		StencilLoadOp:  AttachmentLoadOpDontCare,
		StencilStoreOp: AttachmentStoreOpDontCare,
		InitialLayout:  ImageLayoutUndefined,
		FinalLayout:    ImageLayoutColorAttachmentOptimal,
	}
	colorRef := AttachmentReference{Attachment: 0, Layout: ImageLayoutColorAttachmentOptimal}
	subpass := SubpassDescription{PipelineBindPoint: PipelineBindPointGraphics, ColorAttachmentCount: 1, PColorAttachments: &colorRef}
	rpInfo := RenderPassCreateInfo{
		SType:           StructureTypeRenderPassCreateInfo,
		AttachmentCount: 1,
		PAttachments:    &attachment,
		SubpassCount:    1,
		PSubpasses:      &subpass,
	}
	var renderPass RenderPass
	check("vkCreateRenderPass", c.CreateRenderPass(device, &rpInfo, nil, &renderPass))
	tb.Cleanup(func() { c.DestroyRenderPass(device, renderPass, nil) })
	fbInfo := FramebufferCreateInfo{
		SType:           StructureTypeFramebufferCreateInfo,
		RenderPass:      renderPass,
		AttachmentCount: 1,
		PAttachments:    &view,
		Width:           drawFixtureSize,
		Height:          drawFixtureSize,
		Layers:          1,
	}
	var framebuffer Framebuffer
	check("vkCreateFramebuffer", c.CreateFramebuffer(device, &fbInfo, nil, &framebuffer))
	tb.Cleanup(func() { c.DestroyFramebuffer(device, framebuffer, nil) })

	// Pipeline layout with one (unused) uniform-buffer set and a push
	// constant range, and the descriptor set to bind.
	binding := DescriptorSetLayoutBinding{
		DescriptorType:  DescriptorTypeUniformBuffer,
		DescriptorCount: 1,
		StageFlags:      ShaderStageFlags(ShaderStageVertexBit),
	}
	setLayoutInfo := DescriptorSetLayoutCreateInfo{SType: StructureTypeDescriptorSetLayoutCreateInfo, BindingCount: 1, PBindings: &binding}
	var setLayout DescriptorSetLayout
	check("vkCreateDescriptorSetLayout", c.CreateDescriptorSetLayout(device, &setLayoutInfo, nil, &setLayout))
	tb.Cleanup(func() { c.DestroyDescriptorSetLayout(device, setLayout, nil) })
	pushRange := PushConstantRange{StageFlags: ShaderStageFlags(ShaderStageVertexBit), Size: 16}
	layoutInfo := PipelineLayoutCreateInfo{
		SType:                  StructureTypePipelineLayoutCreateInfo,
		SetLayoutCount:         1,
		PSetLayouts:            &setLayout,
		PushConstantRangeCount: 1,
		PPushConstantRanges:    &pushRange,
	}
	check("vkCreatePipelineLayout", c.CreatePipelineLayout(device, &layoutInfo, nil, &f.layout))
	tb.Cleanup(func() { c.DestroyPipelineLayout(device, f.layout, nil) })
	poolSize := DescriptorPoolSize{Type: DescriptorTypeUniformBuffer, DescriptorCount: 1}
	descPoolInfo := DescriptorPoolCreateInfo{SType: StructureTypeDescriptorPoolCreateInfo, MaxSets: 1, PoolSizeCount: 1, PPoolSizes: &poolSize}
	var descPool DescriptorPool
	check("vkCreateDescriptorPool", c.CreateDescriptorPool(device, &descPoolInfo, nil, &descPool))
	tb.Cleanup(func() { c.DestroyDescriptorPool(device, descPool, nil) })
	setInfo := DescriptorSetAllocateInfo{SType: StructureTypeDescriptorSetAllocateInfo, DescriptorPool: descPool, DescriptorSetCount: 1, PSetLayouts: &setLayout}
	check("vkAllocateDescriptorSets", c.AllocateDescriptorSets(device, &setInfo, &f.set))

	// Graphics pipeline with dynamic viewport and scissor.
	spirv, err := naga.Compile(drawFixtureWGSL)
	if err != nil {
		tb.Fatalf("compile shader: %v", err)
	}
	moduleInfo := ShaderModuleCreateInfo{
		SType:    StructureTypeShaderModuleCreateInfo,
		CodeSize: uintptr(len(spirv)),
		PCode:    (*uint32)(unsafe.Pointer(&spirv[0])),
	}
	var module ShaderModule
	check("vkCreateShaderModule", c.CreateShaderModule(device, &moduleInfo, nil, &module))
	defer c.DestroyShaderModule(device, module, nil)
	vsName, fsName := []byte("vs_main\x00"), []byte("fs_main\x00")
	stages := [2]PipelineShaderStageCreateInfo{
		{SType: StructureTypePipelineShaderStageCreateInfo, Stage: ShaderStageVertexBit, Module: module, PName: uintptr(unsafe.Pointer(&vsName[0]))},
		{SType: StructureTypePipelineShaderStageCreateInfo, Stage: ShaderStageFragmentBit, Module: module, PName: uintptr(unsafe.Pointer(&fsName[0]))},
	}
	vertexInput := PipelineVertexInputStateCreateInfo{SType: StructureTypePipelineVertexInputStateCreateInfo}
	inputAssembly := PipelineInputAssemblyStateCreateInfo{SType: StructureTypePipelineInputAssemblyStateCreateInfo, Topology: PrimitiveTopologyTriangleList}
	viewportState := PipelineViewportStateCreateInfo{SType: StructureTypePipelineViewportStateCreateInfo, ViewportCount: 1, ScissorCount: 1}
	raster := PipelineRasterizationStateCreateInfo{
		SType:       StructureTypePipelineRasterizationStateCreateInfo,
		PolygonMode: PolygonModeFill,
		CullMode:    CullModeFlags(CullModeNone),
		FrontFace:   FrontFaceCounterClockwise,
		LineWidth:   1,
	}
	multisample := PipelineMultisampleStateCreateInfo{SType: StructureTypePipelineMultisampleStateCreateInfo, RasterizationSamples: SampleCount1Bit}
	blendAttachment := PipelineColorBlendAttachmentState{ColorWriteMask: ColorComponentFlags(ColorComponentRBit | ColorComponentGBit | ColorComponentBBit | ColorComponentABit)}
	blend := PipelineColorBlendStateCreateInfo{SType: StructureTypePipelineColorBlendStateCreateInfo, AttachmentCount: 1, PAttachments: &blendAttachment}
	dynamicStates := [2]DynamicState{DynamicStateViewport, DynamicStateScissor}
	dynamic := PipelineDynamicStateCreateInfo{SType: StructureTypePipelineDynamicStateCreateInfo, DynamicStateCount: 2, PDynamicStates: &dynamicStates[0]}
	pipelineInfo := GraphicsPipelineCreateInfo{
		SType:               StructureTypeGraphicsPipelineCreateInfo,
		StageCount:          2,
		PStages:             &stages[0],
		PVertexInputState:   &vertexInput,
		PInputAssemblyState: &inputAssembly,
		PViewportState:      &viewportState,
		PRasterizationState: &raster,
		PMultisampleState:   &multisample,
		PColorBlendState:    &blend,
		PDynamicState:       &dynamic,
		Layout:              f.layout,
		RenderPass:          renderPass,
	}
	check("vkCreateGraphicsPipelines", c.CreateGraphicsPipelines(device, 0, 1, &pipelineInfo, nil, &f.pipeline))
	tb.Cleanup(func() { c.DestroyPipeline(device, f.pipeline, nil) })

	// Command buffer, recording inside the render pass.
	cmdPoolInfo := CommandPoolCreateInfo{SType: StructureTypeCommandPoolCreateInfo, QueueFamilyIndex: family}
	check("vkCreateCommandPool", c.CreateCommandPool(device, &cmdPoolInfo, nil, &f.cmdPool))
	tb.Cleanup(func() {
		c.DeviceWaitIdle(device)
		c.DestroyCommandPool(device, f.cmdPool, nil)
	})
	cmdInfo := CommandBufferAllocateInfo{SType: StructureTypeCommandBufferAllocateInfo, CommandPool: f.cmdPool, Level: CommandBufferLevelPrimary, CommandBufferCount: 1}
	check("vkAllocateCommandBuffers", c.AllocateCommandBuffers(device, &cmdInfo, &f.cmd))
	f.rpBegin = RenderPassBeginInfo{
		SType:           StructureTypeRenderPassBeginInfo,
		RenderPass:      renderPass,
		Framebuffer:     framebuffer,
		RenderArea:      Rect2D{Extent: Extent2D{Width: drawFixtureSize, Height: drawFixtureSize}},
		ClearValueCount: 1,
		PClearValues:    new(ClearValue),
	}
	c.GetDeviceQueue(device, family, 0, &f.queue)
	f.begin(tb)
	return f
}

// begin starts recording the command buffer and the render pass, and binds
// the pipeline state a draw needs.
func (f *drawFixture) begin(tb testing.TB) {
	tb.Helper()
	beginInfo := CommandBufferBeginInfo{SType: StructureTypeCommandBufferBeginInfo}
	if r := f.c.BeginCommandBuffer(f.cmd, &beginInfo); r != Success {
		tb.Fatalf("vkBeginCommandBuffer: %d", r)
	}
	f.c.CmdBeginRenderPass(f.cmd, &f.rpBegin, SubpassContentsInline)
	f.c.CmdBindPipeline(f.cmd, PipelineBindPointGraphics, f.pipeline)
	viewport := Viewport{Width: drawFixtureSize, Height: drawFixtureSize, MaxDepth: 1}
	f.c.CmdSetViewport(f.cmd, 0, 1, &viewport)
	scissor := Rect2D{Extent: Extent2D{Width: drawFixtureSize, Height: drawFixtureSize}}
	f.c.CmdSetScissor(f.cmd, 0, 1, &scissor)
	f.c.CmdBindDescriptorSets(f.cmd, PipelineBindPointGraphics, f.layout, 0, 1, &f.set, 0, nil)
}

// restart runs what was recorded and starts recording again, so a
// benchmark does not grow one command buffer without bound.
func (f *drawFixture) restart(tb testing.TB) {
	tb.Helper()
	f.finish(tb)
	if r := f.c.ResetCommandPool(f.device, f.cmdPool, 0); r != Success {
		tb.Fatalf("vkResetCommandPool: %d", r)
	}
	f.begin(tb)
}

// finish ends the render pass and the command buffer and runs it, so a
// driver that rejects what was recorded fails the test.
func (f *drawFixture) finish(tb testing.TB) {
	tb.Helper()
	f.c.CmdEndRenderPass(f.cmd)
	if r := f.c.EndCommandBuffer(f.cmd); r != Success {
		tb.Fatalf("vkEndCommandBuffer: %d", r)
	}
	submit := SubmitInfo{SType: StructureTypeSubmitInfo, CommandBufferCount: 1, PCommandBuffers: &f.cmd}
	if r := f.c.QueueSubmit(f.queue, 1, &submit, 0); r != Success {
		tb.Fatalf("vkQueueSubmit: %d", r)
	}
	if r := f.c.QueueWaitIdle(f.queue); r != Success {
		tb.Fatalf("vkQueueWaitIdle: %d", r)
	}
}

// goffiAllocsPerCall is how many heap allocations goffi v0.6.8 itself makes
// per call with slots argument words, on this platform. The wrappers add none
// (ffi_call.go); what goffi allocates below them depends on the platform:
//
//   - amd64 outside Windows: none. goffi keeps the argument words in a fixed
//     array.
//   - windows/amd64: one from five argument words up, where the words for
//     syscall.SyscallN go to the heap. Fixed in goffi main by
//     go-webgpu/goffi#126, not yet in a release.
//   - arm64, any OS: one per call, the argument layout (go-webgpu/goffi#124,
//     fix open in go-webgpu/goffi#125).
//
// ok is false on a platform goffi does not support. Drop the per-platform
// cases once the pinned goffi release carries both fixes.
func goffiAllocsPerCall(slots int) (allocs float64, ok bool) {
	switch {
	case runtime.GOARCH == "amd64" && runtime.GOOS == "windows":
		if slots >= 5 {
			return 1, true
		}
		return 0, true
	case runtime.GOARCH == "amd64":
		return 0, true
	case runtime.GOARCH == "arm64":
		return 1, true
	}
	return 0, false
}

// TestGeneratedWrappersDoNotAllocate records real hot-path commands on a real
// device and checks that the generated wrappers make no Go heap allocation
// per call of their own (see ffi_call.go): the count is goffi's alone, which
// is zero on amd64 outside Windows (goffiAllocsPerCall).
func TestGeneratedWrappersDoNotAllocate(t *testing.T) {
	if _, ok := goffiAllocsPerCall(0); !ok {
		t.Skipf("goffi has no call path on %s/%s", runtime.GOOS, runtime.GOARCH)
	}
	f := newDrawFixture(t)
	c, cmd := f.c, f.cmd
	viewport := Viewport{Width: drawFixtureSize, Height: drawFixtureSize, MaxDepth: 1}
	scissor := Rect2D{Extent: Extent2D{Width: drawFixtureSize, Height: drawFixtureSize}}
	var push [16]byte
	pushPtr := (*uintptr)(unsafe.Pointer(&push[0]))

	cases := []struct {
		name  string
		slots int // argument words of the C call
		fn    func()
	}{
		{"CmdBindPipeline", 3, func() { c.CmdBindPipeline(cmd, PipelineBindPointGraphics, f.pipeline) }},
		{"CmdSetViewport", 4, func() { c.CmdSetViewport(cmd, 0, 1, &viewport) }},
		{"CmdSetScissor", 4, func() { c.CmdSetScissor(cmd, 0, 1, &scissor) }},
		{"CmdBindDescriptorSets", 8, func() { c.CmdBindDescriptorSets(cmd, PipelineBindPointGraphics, f.layout, 0, 1, &f.set, 0, nil) }},
		{"CmdPushConstants", 6, func() { c.CmdPushConstants(cmd, f.layout, ShaderStageFlags(ShaderStageVertexBit), 0, 16, pushPtr) }},
		{"CmdDraw", 5, func() { c.CmdDraw(cmd, 3, 1, 0, 0) }},
	}
	for _, tc := range cases {
		want, _ := goffiAllocsPerCall(tc.slots)
		if got := testing.AllocsPerRun(100, tc.fn); got != want {
			t.Errorf("%s: %v allocations per call, want %v (goffi's own on %s/%s)", tc.name, got, want, runtime.GOOS, runtime.GOARCH)
		}
	}
	f.finish(t)
}

// stackMoveDepth is how deep growStack recurses: far past the stack a fresh
// goroutine starts with, so the callback below moves the goroutine stack.
const stackMoveDepth = 256

//go:noinline
func growStack(depth int) byte {
	var pad [1024]byte
	pad[depth%len(pad)] = byte(depth)
	if depth == 0 {
		return pad[0]
	}
	return growStack(depth-1) + pad[depth%len(pad)]
}

// stackMoveCallbacks counts debug messages since the test started, and the
// first one grows the stack. Both are atomic: the loader calls the messenger
// on the thread that made the Vulkan call, but nothing in the API promises
// that, and a layer may report from a thread of its own.
var (
	stackMoveCallbacks atomic.Int32
	stackMoveSink      atomic.Uint32
)

func stackMoveCallback(_, _, _, _ uintptr) uintptr {
	if stackMoveCallbacks.Add(1) == 1 {
		stackMoveSink.Store(uint32(growStack(stackMoveDepth)))
	}
	return False
}

// stackMoveCallbackPtr is made once: goffi has a fixed number of callback
// slots, and the test may run many times in one process (-count).
var stackMoveCallbackPtr = sync.OnceValue(func() uintptr { return ffi.NewCallback(stackMoveCallback) })

const validationLayer = "VK_LAYER_KHRONOS_validation"

// hasInstanceLayer reports whether the loader can enable the named layer.
func hasInstanceLayer(c *Commands, name string) bool {
	var n uint32
	if c.EnumerateInstanceLayerProperties(&n, nil) != Success || n == 0 {
		return false
	}
	props := make([]LayerProperties, n)
	if c.EnumerateInstanceLayerProperties(&n, &props[0]) != Success {
		return false
	}
	for i := range props[:n] {
		if string(bytes.TrimRight(props[i].LayerName[:], "\x00")) == name {
			return true
		}
	}
	return false
}

// TestFFICallSurvivesStackMoveDuringCall moves the calling goroutine's stack
// while a generated wrapper is inside the C call. The call is vkCreateInstance
// with a debug messenger chained into its create info: the loader, and the
// validation layer when the test can enable it, report to that messenger
// during the call, and the Go callback grows the stack. The wrapper's argument
// block and result live on that stack (ffiCall keeps them there). The instance
// handle the driver writes is reached through a pointer argument that starts
// at zero, so a write lost to a moved stack leaves it zero, and the result
// must still be VK_SUCCESS.
func TestFFICallSurvivesStackMoveDuringCall(t *testing.T) {
	// A plain instance first: without a driver vkCreateInstance fails, which
	// skips here (or fails under WGPU_REQUIRE=vulkan) instead of below.
	c, _ := newTestInstance(t)
	var layers []string
	switch {
	case hasInstanceLayer(c, validationLayer):
		layers = []string{validationLayer}
	case requireSwitch("vvl"):
		t.Fatalf("%s is not installed, but WGPU_REQUIRE=%q requires vvl", validationLayer, os.Getenv("WGPU_REQUIRE"))
	default:
		t.Logf("%s is not installed: relying on the loader's own messages", validationLayer)
	}
	layerNames, layerPtrs := testCStrings(layers)
	extNames, extPtrs := testCStrings([]string{"VK_EXT_debug_utils"})

	stackMoveCallbacks.Store(0)
	messenger := DebugUtilsMessengerCreateInfoEXT{
		SType: StructureTypeDebugUtilsMessengerCreateInfoExt,
		MessageSeverity: DebugUtilsMessageSeverityFlagsEXT(DebugUtilsMessageSeverityVerboseBitExt |
			DebugUtilsMessageSeverityInfoBitExt | DebugUtilsMessageSeverityWarningBitExt | DebugUtilsMessageSeverityErrorBitExt),
		MessageType: DebugUtilsMessageTypeFlagsEXT(DebugUtilsMessageTypeGeneralBitExt |
			DebugUtilsMessageTypeValidationBitExt | DebugUtilsMessageTypePerformanceBitExt),
		PfnUserCallback: stackMoveCallbackPtr(),
	}
	app := ApplicationInfo{SType: StructureTypeApplicationInfo, ApiVersion: 1<<22 | 1<<12}
	info := InstanceCreateInfo{
		SType:                   StructureTypeInstanceCreateInfo,
		PNext:                   (*uintptr)(unsafe.Pointer(&messenger)),
		PApplicationInfo:        &app,
		EnabledExtensionCount:   uint32(len(extPtrs)),
		PpEnabledExtensionNames: uintptr(unsafe.Pointer(&extPtrs[0])),
		EnabledLayerCount:       uint32(len(layerPtrs)),
	}
	if len(layerPtrs) > 0 {
		info.PpEnabledLayerNames = uintptr(unsafe.Pointer(&layerPtrs[0]))
	}

	type outcome struct {
		result      Result
		instance    Instance
		stackBefore uintptr
		stackAfter  uintptr
	}
	done := make(chan outcome)
	go func() { // a fresh goroutine starts on a small stack
		var o outcome
		var marker byte
		o.stackBefore = uintptr(unsafe.Pointer(&marker))
		o.result = c.CreateInstance(&info, nil, &o.instance)
		o.stackAfter = uintptr(unsafe.Pointer(&marker))
		done <- o
	}()
	o := <-done
	runtime.KeepAlive(layerNames)
	runtime.KeepAlive(layerPtrs)
	runtime.KeepAlive(extNames)
	runtime.KeepAlive(extPtrs)
	if o.instance != 0 {
		defer c.DestroyInstance(o.instance, nil)
	}

	n := stackMoveCallbacks.Load()
	if n == 0 {
		skipWithoutVulkanf(t, "no debug message arrived during vkCreateInstance (result %d), so the stack did not move during the call", o.result)
	}
	if o.stackBefore == o.stackAfter {
		t.Fatalf("%d messages arrived but the goroutine stack did not move; raise stackMoveDepth", n)
	}
	if o.result != Success || o.instance == 0 {
		t.Fatalf("after a stack move during the call: result %d, instance %#x; want %d and a non-zero handle", o.result, o.instance, Success)
	}
	t.Logf("%d debug messages during vkCreateInstance (layers %v); the stack moved", n, layers)
}

// benchRecordLimit bounds how many commands a benchmark records into one
// command buffer before it runs it and starts over.
const benchRecordLimit = 1 << 14

func benchmarkRecording(b *testing.B, record func(f *drawFixture)) {
	f := newDrawFixture(b)
	b.ReportAllocs()
	n := 0
	for b.Loop() {
		record(f)
		n++
		if n == benchRecordLimit {
			b.StopTimer()
			f.restart(b)
			n = 0
			b.StartTimer()
		}
	}
	b.StopTimer()
	f.finish(b)
}

func BenchmarkCmdDraw(b *testing.B) {
	benchmarkRecording(b, func(f *drawFixture) { f.c.CmdDraw(f.cmd, 3, 1, 0, 0) })
}

func BenchmarkCmdBindDescriptorSets(b *testing.B) {
	benchmarkRecording(b, func(f *drawFixture) {
		f.c.CmdBindDescriptorSets(f.cmd, PipelineBindPointGraphics, f.layout, 0, 1, &f.set, 0, nil)
	})
}

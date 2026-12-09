//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package vk

import (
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
		tb.Skip("no memory type for a color attachment")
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

// TestGeneratedWrappersDoNotAllocate records real hot-path commands on a real
// device and checks that the generated wrappers make no Go heap allocation
// per call (see ffi_call.go).
func TestGeneratedWrappersDoNotAllocate(t *testing.T) {
	f := newDrawFixture(t)
	c, cmd := f.c, f.cmd
	viewport := Viewport{Width: drawFixtureSize, Height: drawFixtureSize, MaxDepth: 1}
	scissor := Rect2D{Extent: Extent2D{Width: drawFixtureSize, Height: drawFixtureSize}}
	var push [16]byte
	pushPtr := (*uintptr)(unsafe.Pointer(&push[0]))

	cases := []struct {
		name string
		fn   func()
	}{
		{"CmdBindPipeline", func() { c.CmdBindPipeline(cmd, PipelineBindPointGraphics, f.pipeline) }},
		{"CmdSetViewport", func() { c.CmdSetViewport(cmd, 0, 1, &viewport) }},
		{"CmdSetScissor", func() { c.CmdSetScissor(cmd, 0, 1, &scissor) }},
		{"CmdBindDescriptorSets", func() { c.CmdBindDescriptorSets(cmd, PipelineBindPointGraphics, f.layout, 0, 1, &f.set, 0, nil) }},
		{"CmdPushConstants", func() { c.CmdPushConstants(cmd, f.layout, ShaderStageFlags(ShaderStageVertexBit), 0, 16, pushPtr) }},
		{"CmdDraw", func() { c.CmdDraw(cmd, 3, 1, 0, 0) }},
	}
	for _, tc := range cases {
		if got := testing.AllocsPerRun(100, tc.fn); got != 0 {
			t.Errorf("%s: %v allocations per call, want 0", tc.name, got)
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

var (
	stackMoveCallbacks int
	stackMoveSink      byte
)

func stackMoveCallback(_, _, _, _ uintptr) uintptr {
	if stackMoveCallbacks == 0 {
		stackMoveSink = growStack(stackMoveDepth)
	}
	stackMoveCallbacks++
	return False
}

// TestFFICallSurvivesStackMoveDuringCall moves the calling goroutine's stack
// while a generated wrapper is inside the C call: the loader reports to a
// debug messenger during vkEnumeratePhysicalDevices, and the Go callback
// grows the stack. The wrapper's argument block and result live on that
// stack (ffiCall keeps them there), and the count the driver writes is
// reached through a pointer argument, so both must come out right.
func TestFFICallSurvivesStackMoveDuringCall(t *testing.T) {
	c, instance := newTestInstance(t, "VK_EXT_debug_utils")

	var want uint32
	if r := c.EnumeratePhysicalDevices(instance, &want, nil); r != Success || want == 0 {
		t.Skipf("vkEnumeratePhysicalDevices: result %d, %d devices", r, want)
	}

	info := DebugUtilsMessengerCreateInfoEXT{
		SType: StructureTypeDebugUtilsMessengerCreateInfoExt,
		MessageSeverity: DebugUtilsMessageSeverityFlagsEXT(DebugUtilsMessageSeverityVerboseBitExt |
			DebugUtilsMessageSeverityInfoBitExt | DebugUtilsMessageSeverityWarningBitExt | DebugUtilsMessageSeverityErrorBitExt),
		MessageType: DebugUtilsMessageTypeFlagsEXT(DebugUtilsMessageTypeGeneralBitExt |
			DebugUtilsMessageTypeValidationBitExt | DebugUtilsMessageTypePerformanceBitExt),
		PfnUserCallback: ffi.NewCallback(stackMoveCallback),
	}
	var messenger DebugUtilsMessengerEXT
	if r := c.CreateDebugUtilsMessengerEXT(instance, &info, nil, &messenger); r != Success {
		t.Skipf("vkCreateDebugUtilsMessengerEXT: %d", r)
	}
	defer c.DestroyDebugUtilsMessengerEXT(instance, messenger, nil)

	type outcome struct {
		result      Result
		count       uint32
		stackBefore uintptr
		stackAfter  uintptr
	}
	done := make(chan outcome)
	go func() { // a fresh goroutine starts on a small stack
		var o outcome
		var marker byte
		o.stackBefore = uintptr(unsafe.Pointer(&marker))
		o.result = c.EnumeratePhysicalDevices(instance, &o.count, nil)
		o.stackAfter = uintptr(unsafe.Pointer(&marker))
		done <- o
	}()
	o := <-done

	if stackMoveCallbacks == 0 {
		t.Skip("the loader sent no message to the debug messenger; the stack did not move during the call")
	}
	if o.stackBefore == o.stackAfter {
		t.Fatalf("%d callbacks ran but the goroutine stack did not move; raise stackMoveDepth", stackMoveCallbacks)
	}
	if o.result != Success || o.count != want {
		t.Fatalf("after a stack move during the call: result %d, %d devices; want %d, %d", o.result, o.count, Success, want)
	}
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

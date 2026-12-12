//go:build !rust && !(js && wasm)

package wgpu_test

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
	"github.com/gogpu/wgpu/wgputest"
)

// The benchmarks below measure the render pass recording path on the noop
// backend: the CPU cost of validating, tracking and forwarding draw state,
// which is what a frame pays per draw regardless of the GPU. They are
// hermetic (no GPU, driver or window) and report allocations, the stable
// signal when the machine is shared.

const renderBenchShader = `
struct Camera { m: mat4x4<f32> }
struct Model { m: mat4x4<f32> }
@group(0) @binding(0) var<uniform> camera: Camera;
@group(1) @binding(0) var<uniform> model: Model;

@vertex
fn vs(@location(0) pos: vec4<f32>) -> @builtin(position) vec4<f32> {
	return camera.m * model.m * pos;
}

@fragment
fn fs() -> @location(0) vec4<f32> {
	return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
`

// renderBenchScene is the state a frame of the benchmarks draws with: a
// pipeline using two bind groups, a vertex and an index buffer, and a color
// target.
type renderBenchScene struct {
	device   *wgpu.Device
	pipeline *wgpu.RenderPipeline
	groups   [2]*wgpu.BindGroup
	vertex   *wgpu.Buffer
	index    *wgpu.Buffer
	view     *wgpu.TextureView
}

func newRenderBenchScene(b *testing.B) *renderBenchScene {
	return newRenderBenchSceneLayouts(b, false)
}

// newRenderBenchSceneLayouts builds the scene; with separateLayouts the
// pipeline layout is made of bind group layouts created apart from, but
// equal to, the ones the groups were made with, so every compatibility
// check compares the layouts entry by entry (as with a pipeline whose
// layout was derived from its shader).
func newRenderBenchSceneLayouts(b *testing.B, separateLayouts bool) *renderBenchScene {
	b.Helper()
	device, _, cleanup, err := wgputest.NewNoopDevice()
	if err != nil {
		b.Fatalf("wgputest.NewNoopDevice: %v", err)
	}
	b.Cleanup(cleanup)

	s := &renderBenchScene{device: device}
	check := func(what string, err error) {
		b.Helper()
		if err != nil {
			b.Fatalf("%s: %v", what, err)
		}
	}
	layoutDesc := &wgpu.BindGroupLayoutDescriptor{
		Entries: []gputypes.BindGroupLayoutEntry{{
			Binding:    0,
			Visibility: gputypes.ShaderStageVertex,
			Buffer:     &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeUniform, MinBindingSize: 64},
		}},
	}
	var layouts, pipelineLayouts [2]*wgpu.BindGroupLayout
	for i := range layouts {
		layouts[i], err = device.CreateBindGroupLayout(layoutDesc)
		check("CreateBindGroupLayout", err)
		pipelineLayouts[i] = layouts[i]
		if separateLayouts {
			pipelineLayouts[i], err = device.CreateBindGroupLayout(layoutDesc)
			check("CreateBindGroupLayout", err)
		}
		uniform, err := device.CreateBuffer(&wgpu.BufferDescriptor{Size: 256, Usage: wgpu.BufferUsageUniform})
		check("CreateBuffer(uniform)", err)
		s.groups[i], err = device.CreateBindGroup(&wgpu.BindGroupDescriptor{
			Layout:  layouts[i],
			Entries: []wgpu.BindGroupEntry{{Binding: 0, Buffer: uniform, Size: 64}},
		})
		check("CreateBindGroup", err)
	}
	pipelineLayout, err := device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{
		BindGroupLayouts: pipelineLayouts[:],
	})
	check("CreatePipelineLayout", err)
	shader, err := device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{WGSL: renderBenchShader})
	check("CreateShaderModule", err)
	s.pipeline, err = device.CreateRenderPipeline(&wgpu.RenderPipelineDescriptor{
		Layout: pipelineLayout,
		Vertex: wgpu.VertexState{
			Module:     shader,
			EntryPoint: "vs",
			Buffers: []gputypes.VertexBufferLayout{{
				ArrayStride: 16,
				StepMode:    gputypes.VertexStepModeVertex,
				Attributes: []gputypes.VertexAttribute{{
					Format: gputypes.VertexFormatFloat32x4, ShaderLocation: 0,
				}},
			}},
		},
		Fragment: &wgpu.FragmentState{
			Module:     shader,
			EntryPoint: "fs",
			Targets: []gputypes.ColorTargetState{{
				Format: gputypes.TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll,
			}},
		},
		Primitive:   gputypes.PrimitiveState{Topology: gputypes.PrimitiveTopologyTriangleList},
		Multisample: gputypes.MultisampleState{Count: 1, Mask: 0xFFFFFFFF},
	})
	check("CreateRenderPipeline", err)
	s.vertex, err = device.CreateBuffer(&wgpu.BufferDescriptor{Size: 4096, Usage: wgpu.BufferUsageVertex})
	check("CreateBuffer(vertex)", err)
	s.index, err = device.CreateBuffer(&wgpu.BufferDescriptor{Size: 4096, Usage: wgpu.BufferUsageIndex})
	check("CreateBuffer(index)", err)
	target, err := device.CreateTexture(&wgpu.TextureDescriptor{
		Size:          wgpu.Extent3D{Width: 64, Height: 64, DepthOrArrayLayers: 1},
		MipLevelCount: 1,
		SampleCount:   1,
		Dimension:     gputypes.TextureDimension2D,
		Format:        gputypes.TextureFormatRGBA8Unorm,
		Usage:         wgpu.TextureUsageRenderAttachment,
	})
	check("CreateTexture", err)
	s.view, err = device.CreateTextureView(target, nil)
	check("CreateTextureView", err)
	return s
}

func (s *renderBenchScene) passDescriptor() *wgpu.RenderPassDescriptor {
	return &wgpu.RenderPassDescriptor{
		ColorAttachments: []wgpu.RenderPassColorAttachment{{
			View:    s.view,
			LoadOp:  gputypes.LoadOpClear,
			StoreOp: gputypes.StoreOpStore,
		}},
	}
}

// finish ends the frame's encoder and releases the command buffer, so the
// references it holds are dropped as a discarded frame's would be.
func finishBench(b *testing.B, enc *wgpu.CommandEncoder) {
	cmd, err := enc.Finish()
	if err != nil {
		b.Fatalf("Finish: %v", err)
	}
	cmd.Release()
}

const renderBenchDraws = 100

// BenchmarkRenderPassRedundantState records one frame of 100 indexed draws
// where every draw sets the same pipeline, bind groups and buffers again, as
// a renderer that does not cache pass state does.
func BenchmarkRenderPassRedundantState(b *testing.B) {
	s := newRenderBenchScene(b)
	desc := s.passDescriptor()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		enc, err := s.device.CreateCommandEncoder(nil)
		if err != nil {
			b.Fatalf("CreateCommandEncoder: %v", err)
		}
		pass, err := enc.BeginRenderPass(desc)
		if err != nil {
			b.Fatalf("BeginRenderPass: %v", err)
		}
		for d := 0; d < renderBenchDraws; d++ {
			pass.SetPipeline(s.pipeline)
			pass.SetBindGroup(0, s.groups[0], nil)
			pass.SetBindGroup(1, s.groups[1], nil)
			pass.SetVertexBuffer(0, s.vertex, 0)
			pass.SetIndexBuffer(s.index, gputypes.IndexFormatUint16, 0)
			pass.DrawIndexed(gputypes.DrawIndexedArgs{IndexCount: 6, InstanceCount: 1})
		}
		if err := pass.End(); err != nil {
			b.Fatalf("End: %v", err)
		}
		finishBench(b, enc)
	}
}

// BenchmarkRenderPassChangingState records one frame of 100 indexed draws
// that set the pipeline, the camera group and the buffers once and change
// only the per-draw model group, as a renderer that caches pass state does.
// It measures the draw path without redundant calls.
func BenchmarkRenderPassChangingState(b *testing.B) {
	s := newRenderBenchScene(b)
	desc := s.passDescriptor()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		enc, err := s.device.CreateCommandEncoder(nil)
		if err != nil {
			b.Fatalf("CreateCommandEncoder: %v", err)
		}
		pass, err := enc.BeginRenderPass(desc)
		if err != nil {
			b.Fatalf("BeginRenderPass: %v", err)
		}
		pass.SetPipeline(s.pipeline)
		pass.SetBindGroup(0, s.groups[0], nil)
		pass.SetVertexBuffer(0, s.vertex, 0)
		pass.SetIndexBuffer(s.index, gputypes.IndexFormatUint16, 0)
		for d := 0; d < renderBenchDraws; d++ {
			pass.SetBindGroup(1, s.groups[d&1], nil)
			pass.DrawIndexed(gputypes.DrawIndexedArgs{IndexCount: 6, InstanceCount: 1})
		}
		if err := pass.End(); err != nil {
			b.Fatalf("End: %v", err)
		}
		finishBench(b, enc)
	}
}

// BenchmarkRenderPassDrawsOnly records one frame that sets the pipeline, the
// groups and the buffers once and then draws 100 times: the per-draw cost of
// the draw-time validation alone. The pipeline layout's bind group layouts
// are equal to, but not the same objects as, the groups' layouts.
func BenchmarkRenderPassDrawsOnly(b *testing.B) {
	s := newRenderBenchSceneLayouts(b, true)
	desc := s.passDescriptor()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		enc, err := s.device.CreateCommandEncoder(nil)
		if err != nil {
			b.Fatalf("CreateCommandEncoder: %v", err)
		}
		pass, err := enc.BeginRenderPass(desc)
		if err != nil {
			b.Fatalf("BeginRenderPass: %v", err)
		}
		pass.SetPipeline(s.pipeline)
		pass.SetBindGroup(0, s.groups[0], nil)
		pass.SetBindGroup(1, s.groups[1], nil)
		pass.SetVertexBuffer(0, s.vertex, 0)
		pass.SetIndexBuffer(s.index, gputypes.IndexFormatUint16, 0)
		for d := 0; d < renderBenchDraws; d++ {
			pass.DrawIndexed(gputypes.DrawIndexedArgs{IndexCount: 6, InstanceCount: 1, FirstIndex: uint32(d) * 6})
		}
		if err := pass.End(); err != nil {
			b.Fatalf("End: %v", err)
		}
		finishBench(b, enc)
	}
}

// BenchmarkRenderPassBegin records 20 empty render passes on one encoder:
// the per-pass cost of BeginRenderPass and End (descriptor conversion,
// attachment validation, the pass usage scope and its barriers).
func BenchmarkRenderPassBegin(b *testing.B) {
	s := newRenderBenchScene(b)
	desc := s.passDescriptor()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		enc, err := s.device.CreateCommandEncoder(nil)
		if err != nil {
			b.Fatalf("CreateCommandEncoder: %v", err)
		}
		for p := 0; p < 20; p++ {
			pass, err := enc.BeginRenderPass(desc)
			if err != nil {
				b.Fatalf("BeginRenderPass: %v", err)
			}
			if err := pass.End(); err != nil {
				b.Fatalf("End: %v", err)
			}
		}
		finishBench(b, enc)
	}
}

// BenchmarkRenderPassSetViewport sets the viewport 100 times in one pass.
func BenchmarkRenderPassSetViewport(b *testing.B) {
	s := newRenderBenchScene(b)
	desc := s.passDescriptor()
	enc, err := s.device.CreateCommandEncoder(nil)
	if err != nil {
		b.Fatalf("CreateCommandEncoder: %v", err)
	}
	pass, err := enc.BeginRenderPass(desc)
	if err != nil {
		b.Fatalf("BeginRenderPass: %v", err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		for v := 0; v < 100; v++ {
			pass.SetViewport(gputypes.Viewport{X: 0, Y: 0, Width: 64, Height: 64, MinDepth: 0, MaxDepth: 1})
		}
	}
	b.StopTimer()
	_ = pass.End()
	finishBench(b, enc)
}

// BenchmarkRenderBundleFinish records and finishes a render bundle of 100
// indexed draws that change the model group per draw.
func BenchmarkRenderBundleFinish(b *testing.B) {
	s := newRenderBenchScene(b)
	desc := &wgpu.RenderBundleEncoderDescriptor{
		ColorFormats: []gputypes.TextureFormat{gputypes.TextureFormatRGBA8Unorm},
		SampleCount:  1,
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		be, err := s.device.CreateRenderBundleEncoder(desc)
		if err != nil {
			b.Fatalf("CreateRenderBundleEncoder: %v", err)
		}
		be.SetPipeline(s.pipeline)
		be.SetBindGroup(0, s.groups[0], nil)
		be.SetVertexBuffer(0, s.vertex, 0)
		be.SetIndexBuffer(s.index, gputypes.IndexFormatUint16, 0)
		for d := 0; d < renderBenchDraws; d++ {
			be.SetBindGroup(1, s.groups[d&1], nil)
			be.DrawIndexed(gputypes.DrawIndexedArgs{IndexCount: 6, InstanceCount: 1})
		}
		bundle, err := be.Finish(nil)
		if err != nil {
			b.Fatalf("Finish: %v", err)
		}
		bundle.Release()
	}
}

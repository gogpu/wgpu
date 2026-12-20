//go:build !rust && !(js && wasm)

package wgpu

import (
	"errors"
	"testing"

	"github.com/gogpu/gputypes"

	"github.com/gogpu/wgpu/internal/core"
)

const tlasUseWGSL = `
@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
	return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}
@fragment fn fs_main() -> @location(0) vec4<f32> {
	return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
@compute @workgroup_size(1) fn cs_main() {}
`

// tlasUseFixture holds the pipelines of the TLAS-use tests. Their layout has
// an acceleration structure binding at group 0 that the shaders do not use.
type tlasUseFixture struct {
	device   *Device
	tri      *rtTriangle
	layout   *BindGroupLayout
	compute  *ComputePipeline
	render   *RenderPipeline
	view     *TextureView
	indirect *Buffer
}

func newTLASUseFixture(t *testing.T) *tlasUseFixture {
	t.Helper()
	device := newRayTracingTestDevice(t, true)
	f := &tlasUseFixture{device: device, tri: newRTTriangle(t, device, BufferUsageBlasInput)}

	layout, err := device.CreateBindGroupLayout(&BindGroupLayoutDescriptor{
		Entries: []gputypes.BindGroupLayoutEntry{{
			Binding:               0,
			Visibility:            gputypes.ShaderStageCompute | gputypes.ShaderStageFragment,
			AccelerationStructure: &gputypes.AccelerationStructureBindingLayout{},
		}},
	})
	if err != nil {
		t.Fatalf("CreateBindGroupLayout: %v", err)
	}
	t.Cleanup(layout.Release)
	f.layout = layout

	shader, err := device.CreateShaderModule(&ShaderModuleDescriptor{Label: "tlas-use", WGSL: tlasUseWGSL})
	if err != nil {
		t.Fatalf("CreateShaderModule: %v", err)
	}
	t.Cleanup(shader.Release)
	pipelineLayout, err := device.CreatePipelineLayout(&PipelineLayoutDescriptor{BindGroupLayouts: []*BindGroupLayout{layout}})
	if err != nil {
		t.Fatalf("CreatePipelineLayout: %v", err)
	}
	t.Cleanup(pipelineLayout.Release)

	f.compute, err = device.CreateComputePipeline(&ComputePipelineDescriptor{
		Layout: pipelineLayout, Module: shader, EntryPoint: "cs_main",
	})
	if err != nil {
		t.Fatalf("CreateComputePipeline: %v", err)
	}
	t.Cleanup(f.compute.Release)
	f.render, err = device.CreateRenderPipeline(&RenderPipelineDescriptor{
		Layout:      pipelineLayout,
		Vertex:      VertexState{Module: shader, EntryPoint: "vs_main"},
		Primitive:   gputypes.PrimitiveState{Topology: gputypes.PrimitiveTopologyPointList},
		Multisample: gputypes.DefaultMultisampleState(),
		Fragment: &FragmentState{
			Module:     shader,
			EntryPoint: "fs_main",
			Targets:    []gputypes.ColorTargetState{{Format: TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll}},
		},
	})
	if err != nil {
		t.Fatalf("CreateRenderPipeline: %v", err)
	}
	t.Cleanup(f.render.Release)

	target, err := device.CreateTexture(&TextureDescriptor{
		Size:          Extent3D{Width: 4, Height: 4, DepthOrArrayLayers: 1},
		MipLevelCount: 1,
		SampleCount:   1,
		Dimension:     TextureDimension2D,
		Format:        TextureFormatRGBA8Unorm,
		Usage:         TextureUsageRenderAttachment,
	})
	if err != nil {
		t.Fatalf("CreateTexture: %v", err)
	}
	t.Cleanup(target.Release)
	f.view, err = device.CreateTextureView(target, nil)
	if err != nil {
		t.Fatalf("CreateTextureView: %v", err)
	}
	t.Cleanup(f.view.Release)

	// Room for both indirect argument layouts: draw (4 x u32) and dispatch
	// (3 x u32). One vertex, one instance, one workgroup.
	f.indirect = newRTBuffer(t, device, "indirect", 16, BufferUsageIndirect)
	if err := device.Queue().WriteBuffer(f.indirect, 0, []byte{1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}); err != nil {
		t.Fatalf("WriteBuffer: %v", err)
	}
	return f
}

// group returns a bind group binding a new, unbuilt TLAS, and the TLAS.
func (f *tlasUseFixture) group(t *testing.T) (*BindGroup, *Tlas) {
	t.Helper()
	tlas := newRTTlas(t, f.device, 1)
	tlas.SetInstance(0, NewTlasInstance(f.tri.blas, identity3x4, 0, 0xff))
	group, err := f.device.CreateBindGroup(&BindGroupDescriptor{
		Layout:  f.layout,
		Entries: []BindGroupEntry{{Binding: 0, AccelerationStructure: tlas}},
	})
	if err != nil {
		t.Fatalf("CreateBindGroup: %v", err)
	}
	t.Cleanup(group.Release)
	return group, tlas
}

// renderPass begins a render pass on the fixture's target.
func (f *tlasUseFixture) renderPass(t *testing.T, enc *CommandEncoder) *RenderPassEncoder {
	t.Helper()
	pass, err := enc.BeginRenderPass(&RenderPassDescriptor{
		ColorAttachments: []RenderPassColorAttachment{{
			View: f.view, LoadOp: gputypes.LoadOpClear, StoreOp: gputypes.StoreOpStore,
		}},
	})
	if err != nil {
		t.Fatalf("BeginRenderPass: %v", err)
	}
	return pass
}

// submit finishes enc and submits it.
func (f *tlasUseFixture) submit(t *testing.T, enc *CommandEncoder) error {
	t.Helper()
	cmd, err := enc.Finish()
	if err != nil {
		return err
	}
	if _, err := f.device.Queue().Submit(cmd); err != nil {
		cmd.Release()
		return err
	}
	return nil
}

func wantUsedUnbuiltTlas(t *testing.T, err error) {
	t.Helper()
	var asErr *core.ValidateAsActionsError
	if !errors.As(err, &asErr) || asErr.Kind != core.ValidateAsActionsErrorUsedUnbuiltTlas {
		t.Fatalf("got %v, want ValidateAsActionsErrorUsedUnbuiltTlas", err)
	}
}

func newTestEncoder(t *testing.T, device *Device) *CommandEncoder {
	t.Helper()
	enc, err := device.CreateCommandEncoder(nil)
	if err != nil {
		t.Fatalf("CreateCommandEncoder: %v", err)
	}
	return enc
}

// TestTlasUse_RecordedAtEachUsePath pins that every draw and dispatch path
// records the TLAS uses of the groups it binds: an unbuilt TLAS fails Submit.
func TestTlasUse_RecordedAtEachUsePath(t *testing.T) {
	f := newTLASUseFixture(t)

	t.Run("DispatchIndirect", func(t *testing.T) {
		group, _ := f.group(t)
		enc := newTestEncoder(t, f.device)
		pass, err := enc.BeginComputePass(nil)
		if err != nil {
			t.Fatalf("BeginComputePass: %v", err)
		}
		pass.SetPipeline(f.compute)
		pass.SetBindGroup(0, group, nil)
		pass.DispatchIndirect(f.indirect, 0)
		if err := pass.End(); err != nil {
			t.Fatalf("End: %v", err)
		}
		wantUsedUnbuiltTlas(t, f.submit(t, enc))
	})
	t.Run("Draw", func(t *testing.T) {
		group, _ := f.group(t)
		enc := newTestEncoder(t, f.device)
		pass := f.renderPass(t, enc)
		pass.SetPipeline(f.render)
		pass.SetBindGroup(0, group, nil)
		pass.Draw(gputypes.DrawArgs{VertexCount: 1, InstanceCount: 1})
		if err := pass.End(); err != nil {
			t.Fatalf("End: %v", err)
		}
		wantUsedUnbuiltTlas(t, f.submit(t, enc))
	})
	t.Run("DrawIndirect", func(t *testing.T) {
		group, _ := f.group(t)
		enc := newTestEncoder(t, f.device)
		pass := f.renderPass(t, enc)
		pass.SetPipeline(f.render)
		pass.SetBindGroup(0, group, nil)
		pass.DrawIndirect(f.indirect, 0)
		if err := pass.End(); err != nil {
			t.Fatalf("End: %v", err)
		}
		wantUsedUnbuiltTlas(t, f.submit(t, enc))
	})
	t.Run("ExecuteBundles", func(t *testing.T) {
		group, _ := f.group(t)
		bundleEnc, err := f.device.CreateRenderBundleEncoder(&RenderBundleEncoderDescriptor{
			ColorFormats: []gputypes.TextureFormat{TextureFormatRGBA8Unorm},
			SampleCount:  1,
		})
		if err != nil {
			t.Fatalf("CreateRenderBundleEncoder: %v", err)
		}
		bundleEnc.SetPipeline(f.render)
		bundleEnc.SetBindGroup(0, group, nil)
		bundleEnc.Draw(gputypes.DrawArgs{VertexCount: 1, InstanceCount: 1})
		bundle, err := bundleEnc.Finish(nil)
		if err != nil {
			t.Fatalf("Finish bundle: %v", err)
		}
		t.Cleanup(bundle.Release)
		enc := newTestEncoder(t, f.device)
		pass := f.renderPass(t, enc)
		pass.ExecuteBundles(bundle)
		if err := pass.End(); err != nil {
			t.Fatalf("End: %v", err)
		}
		wantUsedUnbuiltTlas(t, f.submit(t, enc))
	})
	t.Run("render pass set without draw, then build", func(t *testing.T) {
		group, tlas := f.group(t)
		enc := newTestEncoder(t, f.device)
		pass := f.renderPass(t, enc)
		pass.SetPipeline(f.render)
		pass.SetBindGroup(0, group, nil)
		if err := pass.End(); err != nil {
			t.Fatalf("End: %v", err)
		}
		enc.BuildAccelerationStructures([]BlasBuildEntry{f.tri.buildEntry()}, []*Tlas{tlas})
		if err := f.submit(t, enc); err != nil {
			t.Fatalf("set without draw, then build: %v", err)
		}
	})
}

// TestTlasUse_RecordedOncePerBinding pins that a group that stays bound
// across draws records its TLAS uses once, when a draw first binds it, not
// at every draw: the recorded uses do not grow with the draw count.
func TestTlasUse_RecordedOncePerBinding(t *testing.T) {
	f := newTLASUseFixture(t)
	group, _ := f.group(t)

	t.Run("compute", func(t *testing.T) {
		enc := newTestEncoder(t, f.device)
		defer enc.DiscardEncoding()
		pass, err := enc.BeginComputePass(nil)
		if err != nil {
			t.Fatalf("BeginComputePass: %v", err)
		}
		pass.SetPipeline(f.compute)
		pass.SetBindGroup(0, group, nil)
		for range 100 {
			pass.Dispatch(1, 1, 1)
		}
		if got := enc.impl.Core().TlasUseCount(); got != 1 {
			t.Errorf("after 100 dispatches: %d TLAS uses, want 1", got)
		}
		// Setting the group again rebinds it at the next dispatch.
		pass.SetBindGroup(0, group, nil)
		pass.Dispatch(1, 1, 1)
		pass.Dispatch(1, 1, 1)
		if got := enc.impl.Core().TlasUseCount(); got != 2 {
			t.Errorf("after rebinding: %d TLAS uses, want 2", got)
		}
		if err := pass.End(); err != nil {
			t.Fatalf("End: %v", err)
		}
	})
	t.Run("render", func(t *testing.T) {
		enc := newTestEncoder(t, f.device)
		defer enc.DiscardEncoding()
		pass := f.renderPass(t, enc)
		pass.SetPipeline(f.render)
		pass.SetBindGroup(0, group, nil)
		for range 100 {
			pass.Draw(gputypes.DrawArgs{VertexCount: 1, InstanceCount: 1})
		}
		if got := enc.impl.Core().TlasUseCount(); got != 1 {
			t.Errorf("after 100 draws: %d TLAS uses, want 1", got)
		}
		if err := pass.End(); err != nil {
			t.Fatalf("End: %v", err)
		}
	})
}

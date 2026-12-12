//go:build !rust && !(js && wasm)

package wgpu

import (
	"slices"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/hal/noop"
)

const redundantStateShader = `
struct U { v: vec4<f32> }
@group(0) @binding(0) var<uniform> a: U;
@group(1) @binding(0) var<uniform> b: U;

@vertex
fn vs(@location(0) pos: vec4<f32>) -> @builtin(position) vec4<f32> {
	return pos + a.v + b.v;
}

@fragment
fn fs() -> @location(0) vec4<f32> {
	return vec4<f32>(1.0);
}
`

// redundantStateScene is a pipeline using two bind groups, the groups, a
// vertex and an index buffer, on a device whose render pass records the
// backend calls.
type redundantStateScene struct {
	device   *Device
	pass     *captureRenderPass
	pipeline *RenderPipeline
	groups   [2]*BindGroup
	vertex   *Buffer
	index    *Buffer
}

func newRedundantStateScene(t *testing.T) *redundantStateScene {
	t.Helper()
	pass := &captureRenderPass{RenderPassEncoder: &noop.RenderPassEncoder{}}
	command := &captureCommandEncoder{CommandEncoder: &noop.CommandEncoder{}, renderPass: pass}
	device := newCaptureDevice(&captureDevice{Device: &noop.Device{}, commandEncoder: command})
	s := &redundantStateScene{device: device, pass: pass}
	must := func(what string, err error) {
		t.Helper()
		if err != nil {
			t.Fatalf("%s: %v", what, err)
		}
	}
	var layouts [2]*BindGroupLayout
	for i := range layouts {
		var err error
		layouts[i], err = device.CreateBindGroupLayout(&BindGroupLayoutDescriptor{
			Entries: []gputypes.BindGroupLayoutEntry{{
				Binding:    0,
				Visibility: gputypes.ShaderStageVertex,
				Buffer:     &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeUniform, MinBindingSize: 16},
			}},
		})
		must("CreateBindGroupLayout", err)
		uniform, err := device.CreateBuffer(&BufferDescriptor{Size: 16, Usage: BufferUsageUniform})
		must("CreateBuffer(uniform)", err)
		s.groups[i], err = device.CreateBindGroup(&BindGroupDescriptor{
			Layout:  layouts[i],
			Entries: []BindGroupEntry{{Binding: 0, Buffer: uniform, Size: 16}},
		})
		must("CreateBindGroup", err)
	}
	layout, err := device.CreatePipelineLayout(&PipelineLayoutDescriptor{BindGroupLayouts: layouts[:]})
	must("CreatePipelineLayout", err)
	shader, err := device.CreateShaderModule(&ShaderModuleDescriptor{WGSL: redundantStateShader})
	must("CreateShaderModule", err)
	s.pipeline, err = device.CreateRenderPipeline(&RenderPipelineDescriptor{
		Layout: layout,
		Vertex: VertexState{
			Module:     shader,
			EntryPoint: "vs",
			Buffers: []gputypes.VertexBufferLayout{{
				ArrayStride: 16,
				StepMode:    gputypes.VertexStepModeVertex,
				Attributes:  []gputypes.VertexAttribute{{Format: gputypes.VertexFormatFloat32x4}},
			}},
		},
		Fragment: &FragmentState{
			Module:     shader,
			EntryPoint: "fs",
			Targets: []gputypes.ColorTargetState{{
				Format: gputypes.TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll,
			}},
		},
		Primitive:   gputypes.PrimitiveState{Topology: gputypes.PrimitiveTopologyTriangleList},
		Multisample: gputypes.MultisampleState{Count: 1, Mask: 0xFFFFFFFF},
	})
	must("CreateRenderPipeline", err)
	s.vertex, err = device.CreateBuffer(&BufferDescriptor{Size: 256, Usage: BufferUsageVertex})
	must("CreateBuffer(vertex)", err)
	s.index, err = device.CreateBuffer(&BufferDescriptor{Size: 256, Usage: BufferUsageIndex})
	must("CreateBuffer(index)", err)
	return s
}

// setAll sets the pipeline, both groups and both buffers, as a renderer that
// does not cache pass state does before every draw.
func (s *redundantStateScene) setAll(pass *RenderPassEncoder, indexOffset uint64) {
	pass.SetPipeline(s.pipeline)
	pass.SetBindGroup(0, s.groups[0], nil)
	pass.SetBindGroup(1, s.groups[1], nil)
	pass.SetVertexBuffer(0, s.vertex, 0)
	pass.SetIndexBuffer(s.index, gputypes.IndexFormatUint16, indexOffset)
}

// TestRenderPassSkipsRedundantState checks that setting the pipeline, a bind
// group or the index buffer the pass already has reaches the backend once,
// that a changed index buffer offset is recorded, and that ExecuteBundles
// makes the next set of the same state reach the backend again: a bundle
// leaves the backend with its own state (Rust wgpu-core skips redundant
// pipelines and bind groups the same way and resets the memory after
// execute_bundles).
func TestRenderPassSkipsRedundantState(t *testing.T) {
	s := newRedundantStateScene(t)
	encoder, err := s.device.CreateCommandEncoder(nil)
	if err != nil {
		t.Fatalf("CreateCommandEncoder: %v", err)
	}
	pass, err := encoder.BeginRenderPass(&RenderPassDescriptor{})
	if err != nil {
		t.Fatalf("BeginRenderPass: %v", err)
	}
	draw := gputypes.DrawIndexedArgs{IndexCount: 3, InstanceCount: 1}

	s.setAll(pass, 0)
	pass.DrawIndexed(draw)
	s.setAll(pass, 0)
	pass.DrawIndexed(draw)
	s.setAll(pass, 4)
	pass.DrawIndexed(draw)
	pass.ExecuteBundles(newEmptyBundle(s.device))
	s.setAll(pass, 4)
	pass.DrawIndexed(draw)
	if err := pass.End(); err != nil {
		t.Fatalf("End: %v", err)
	}
	cmd, err := encoder.Finish()
	if err != nil {
		t.Fatalf("Finish: %v", err)
	}
	defer cmd.Release()

	want := []string{
		"SetPipeline", "SetVertexBuffer(0, 0)", "SetIndexBuffer(Uint16, 0)",
		"SetBindGroup(0, [])", "SetBindGroup(1, [])", "DrawIndexed(3)",
		// Second draw: only the vertex buffer is set again.
		"SetVertexBuffer(0, 0)", "DrawIndexed(3)",
		// Third draw: the index buffer offset changed.
		"SetVertexBuffer(0, 0)", "SetIndexBuffer(Uint16, 4)", "DrawIndexed(3)",
		// After ExecuteBundles everything is set again.
		"SetPipeline", "SetVertexBuffer(0, 0)", "SetIndexBuffer(Uint16, 4)",
		"SetBindGroup(0, [])", "SetBindGroup(1, [])", "DrawIndexed(3)",
	}
	if !slices.Equal(s.pass.calls, want) {
		t.Errorf("backend calls:\n got %q\nwant %q", s.pass.calls, want)
	}
}

// TestRenderPassTracksEachResourceOnce checks that a bind group or buffer set
// many times in an encoder takes one reference: the command
// buffer holds the resource alive once, as Rust wgpu-core's trackers hold one
// Arc per resource.
func TestRenderPassTracksEachResourceOnce(t *testing.T) {
	s := newRedundantStateScene(t)
	encoder, err := s.device.CreateCommandEncoder(nil)
	if err != nil {
		t.Fatalf("CreateCommandEncoder: %v", err)
	}
	draw := gputypes.DrawIndexedArgs{IndexCount: 3, InstanceCount: 1}
	for p := 0; p < 2; p++ {
		pass, err := encoder.BeginRenderPass(&RenderPassDescriptor{})
		if err != nil {
			t.Fatalf("BeginRenderPass: %v", err)
		}
		for d := 0; d < 3; d++ {
			s.setAll(pass, 0)
			// Alternate the groups so each set is a change.
			pass.SetBindGroup(0, s.groups[d&1], nil)
			pass.DrawIndexed(draw)
		}
		if err := pass.End(); err != nil {
			t.Fatalf("End: %v", err)
		}
	}
	// Leave out the pipeline: setting another pipeline and back takes a new
	// reference. Every other resource is referenced once: two groups, their
	// two uniform buffers, the vertex and the index buffer.
	pipelineRef := s.pipeline.impl.Ref()
	seen := make(map[any]int)
	for _, ref := range encoder.impl.TrackedRefs() {
		if ref != pipelineRef {
			seen[ref]++
		}
	}
	for ref, n := range seen {
		if n > 1 {
			t.Errorf("reference %v tracked %d times, want once", ref, n)
		}
	}
	if got, want := len(seen), 2+2+2; got != want {
		t.Errorf("tracked %d resources, want %d", got, want)
	}
	cmd, err := encoder.Finish()
	if err != nil {
		t.Fatalf("Finish: %v", err)
	}
	cmd.Release()
}

// TestRenderPassIndexBufferChanges checks that SetIndexBuffer skips only an
// exact repeat: another format, another offset or another buffer each reach
// the backend, and repeating the new binding is skipped again.
func TestRenderPassIndexBufferChanges(t *testing.T) {
	s := newRedundantStateScene(t)
	other, err := s.device.CreateBuffer(&BufferDescriptor{Size: 256, Usage: BufferUsageIndex})
	if err != nil {
		t.Fatalf("CreateBuffer: %v", err)
	}
	encoder, err := s.device.CreateCommandEncoder(nil)
	if err != nil {
		t.Fatalf("CreateCommandEncoder: %v", err)
	}
	pass, err := encoder.BeginRenderPass(&RenderPassDescriptor{})
	if err != nil {
		t.Fatalf("BeginRenderPass: %v", err)
	}
	pass.SetIndexBuffer(s.index, gputypes.IndexFormatUint16, 0)
	pass.SetIndexBuffer(s.index, gputypes.IndexFormatUint16, 0) // repeat
	pass.SetIndexBuffer(s.index, gputypes.IndexFormatUint32, 0) // format
	pass.SetIndexBuffer(s.index, gputypes.IndexFormatUint32, 0) // repeat
	pass.SetIndexBuffer(s.index, gputypes.IndexFormatUint32, 8) // offset
	pass.SetIndexBuffer(other, gputypes.IndexFormatUint32, 8)   // buffer
	pass.SetIndexBuffer(other, gputypes.IndexFormatUint32, 8)   // repeat
	if err := pass.End(); err != nil {
		t.Fatalf("End: %v", err)
	}
	// Both buffers are tracked for the command buffer.
	used := encoder.impl.UsedBuffers()
	if _, ok := used[s.index.impl]; !ok {
		t.Error("first index buffer is not tracked")
	}
	if _, ok := used[other.impl]; !ok {
		t.Error("second index buffer is not tracked")
	}
	cmd, err := encoder.Finish()
	if err != nil {
		t.Fatalf("Finish: %v", err)
	}
	defer cmd.Release()

	want := []string{
		"SetIndexBuffer(Uint16, 0)",
		"SetIndexBuffer(Uint32, 0)",
		"SetIndexBuffer(Uint32, 8)",
		"SetIndexBuffer(Uint32, 8)",
	}
	if !slices.Equal(s.pass.calls, want) {
		t.Errorf("backend calls:\n got %q\nwant %q", s.pass.calls, want)
	}
}

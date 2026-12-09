// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !android && !(js && wasm) && !rust

package allbackends_test

import (
	"encoding/binary"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
)

// fragmentOnlyStorageShader reads a runtime-sized storage array in the
// fragment entry point only. The vertex entry point of the same module does
// not touch it.
const fragmentOnlyStorageShader = `
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(i) / 2) * 4.0 - 1.0;
    let y = f32(i32(i) % 2) * 4.0 - 1.0;
    return vec4<f32>(x, y, 0.5, 1.0);
}

@group(0) @binding(0) var<storage, read> palette: array<u32>;

@fragment
fn fs() -> @location(0) vec4<f32> {
    return vec4<f32>(f32(palette[0]), f32(palette[1]), f32(arrayLength(&palette)), 255.0) / 255.0;
}
`

// TestFragmentOnlyRuntimeArray draws with a read-only storage buffer holding
// a runtime-sized array that is visible to the fragment stage only, and reads
// back palette[0], palette[1] and arrayLength(&palette) from the target.
//
// The vertex entry point shares the module but cannot see the binding. On
// Metal its stage reserves no buffer-sizes slot, while naga reports that the
// module needs a sizes buffer; pipeline creation refused the pairing with "shader
// requires a buffer sizes argument but no runtime-sized array binding was
// found" although the vertex function takes no sizes argument (#472).
func TestFragmentOnlyRuntimeArray(t *testing.T) {
	forEachBackendAdapter(t, gputypes.DownlevelFlagsFragmentStorage, func(t *testing.T, _ overrideBackend, device *wgpu.Device) {
		bgl, err := device.CreateBindGroupLayout(&wgpu.BindGroupLayoutDescriptor{
			Label: "fragment-only-storage",
			Entries: []gputypes.BindGroupLayoutEntry{{
				Binding:    0,
				Visibility: gputypes.ShaderStageFragment,
				Buffer:     &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeReadOnlyStorage},
			}},
		})
		if err != nil {
			t.Fatalf("CreateBindGroupLayout: %v", err)
		}
		t.Cleanup(bgl.Release)
		layout, err := device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{
			Label:            "fragment-only-storage",
			BindGroupLayouts: []*wgpu.BindGroupLayout{bgl},
		})
		if err != nil {
			t.Fatalf("CreatePipelineLayout: %v", err)
		}
		t.Cleanup(layout.Release)
		shader, err := device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{
			Label: "fragment-only-storage",
			WGSL:  fragmentOnlyStorageShader,
		})
		if err != nil {
			t.Fatalf("CreateShaderModule: %v", err)
		}
		t.Cleanup(shader.Release)
		pipeline, err := device.CreateRenderPipeline(&wgpu.RenderPipelineDescriptor{
			Label:  "fragment-only-storage",
			Layout: layout,
			Vertex: wgpu.VertexState{Module: shader, EntryPoint: "vs"},
			Fragment: &wgpu.FragmentState{
				Module:     shader,
				EntryPoint: "fs",
				Targets: []gputypes.ColorTargetState{
					{Format: gputypes.TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll},
				},
			},
			Primitive:   gputypes.PrimitiveState{Topology: gputypes.PrimitiveTopologyTriangleList, CullMode: gputypes.CullModeNone},
			Multisample: gputypes.MultisampleState{Count: 1, Mask: 0xFFFFFFFF},
		})
		if err != nil {
			t.Fatalf("CreateRenderPipeline: %v", err)
		}
		t.Cleanup(pipeline.Release)

		// Three elements, so arrayLength is 3.
		palette := []uint32{10, 20, 30}
		data := make([]byte, 4*len(palette))
		for i, v := range palette {
			binary.LittleEndian.PutUint32(data[4*i:], v)
		}
		storage := newPublicBuffer(t, device, uint64(len(data)), wgpu.BufferUsageStorage|wgpu.BufferUsageCopyDst)
		if err := device.Queue().WriteBuffer(storage, 0, data); err != nil {
			t.Fatalf("WriteBuffer: %v", err)
		}
		group, err := device.CreateBindGroup(&wgpu.BindGroupDescriptor{
			Label:   "fragment-only-storage",
			Layout:  bgl,
			Entries: []wgpu.BindGroupEntry{{Binding: 0, Buffer: storage, Size: uint64(len(data))}},
		})
		if err != nil {
			t.Fatalf("CreateBindGroup: %v", err)
		}
		t.Cleanup(group.Release)

		pixels := renderDynamicTarget(t, device, func(pass *wgpu.RenderPassEncoder) {
			pass.SetPipeline(pipeline)
			pass.SetBindGroup(0, group, nil)
			pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
		})
		want := [4]uint32{10, 20, 3, 255}
		for _, i := range []int{0, len(pixels) / 2, len(pixels) - 1} {
			got := [4]uint32{pixels[i] & 0xff, pixels[i] >> 8 & 0xff, pixels[i] >> 16 & 0xff, pixels[i] >> 24}
			if got != want {
				t.Errorf("pixel %d: got %v, want %v (palette[0], palette[1], arrayLength, 255)", i, got, want)
			}
		}
	})
}

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !android && !(js && wasm) && !rust

package allbackends_test

import (
	"encoding/binary"
	"fmt"
	"math"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/naga/spirv"
	"github.com/gogpu/wgpu"
	"github.com/gogpu/wgpu/internal/shaderir"
)

// These tests create shader modules from SPIR-V that naga writes from WGSL
// and run them on every backend. Vulkan and the software backend run the
// words; Metal, GLES and DX12 compile from IR, so they parse the words with
// naga's SPIR-V frontend first, as Rust wgpu-core parses a SPIR-V source for
// every backend.

// spirvRenderShader draws a triangle over the top left of the target, NDC y
// pointing up: row 0 is inside it and the bottom row is not. Its color comes
// from a uniform through a varying, so only the vertex stage reads it.
const spirvRenderShader = `
@group(0) @binding(0) var<uniform> color: vec4<f32>;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) tint: vec4<f32>,
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VertexOutput {
    var p = array<vec2<f32>, 3>(vec2(-1.0, 1.0), vec2(1.0, 1.0), vec2(-1.0, 0.0));
    return VertexOutput(vec4<f32>(p[i], 0.0, 1.0), color);
}

@fragment
fn fs(in: VertexOutput) -> @location(0) vec4<f32> {
    return in.tint;
}
`

// spirvComputeShader writes id*mul+add at every invocation id: two of them
// differ only in mul and add, so a module that ran the other's code fails.
func spirvComputeShader(mul, add uint32) string {
	return fmt.Sprintf(`
@group(0) @binding(0) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    out[id.x] = id.x * %du + %du;
}
`, mul, add)
}

func spirvWords(t *testing.T, wgsl string) []uint32 {
	t.Helper()
	m, err := shaderir.Lower(wgsl)
	if err != nil {
		t.Fatalf("Lower: %v", err)
	}
	words, err := shaderir.SPIRV(m.IR, spirv.Options{})
	if err != nil {
		t.Fatalf("SPIRV: %v", err)
	}
	return words
}

func newSPIRVModule(t *testing.T, device *wgpu.Device, wgsl string) *wgpu.ShaderModule {
	t.Helper()
	module, err := device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{Label: "spirv", SPIRV: spirvWords(t, wgsl)})
	if err != nil {
		t.Fatalf("CreateShaderModule: %v", err)
	}
	t.Cleanup(module.Release)
	return module
}

// TestSPIRVModuleRender draws with the uniform visible to both stages, as a
// WebGL program's uniforms are, and to the vertex stage alone. The SPIR-V
// frontend puts every global in every function, so in the second case the
// fragment entry point must not take the uniform its stage has no binding for.
func TestSPIRVModuleRender(t *testing.T) {
	forEachOverrideBackend(t, 0, func(t *testing.T, device *wgpu.Device) {
		module := newSPIRVModule(t, device, spirvRenderShader)
		for _, c := range []struct {
			name       string
			visibility gputypes.ShaderStages
		}{
			{"both stages", wgpu.ShaderStageVertex | wgpu.ShaderStageFragment},
			{"vertex only", wgpu.ShaderStageVertex},
		} {
			t.Run(c.name, func(t *testing.T) { drawSPIRVTriangle(t, device, module, c.visibility) })
		}
	})
}

func drawSPIRVTriangle(t *testing.T, device *wgpu.Device, module *wgpu.ShaderModule, visibility gputypes.ShaderStages) {
	bgl, err := device.CreateBindGroupLayout(&wgpu.BindGroupLayoutDescriptor{Label: "spirv-bgl", Entries: []gputypes.BindGroupLayoutEntry{{
		Binding:    0,
		Visibility: visibility,
		Buffer:     &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeUniform},
	}}})
	if err != nil {
		t.Fatalf("CreateBindGroupLayout: %v", err)
	}
	t.Cleanup(bgl.Release)
	layout, err := device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{Label: "spirv-pl", BindGroupLayouts: []*wgpu.BindGroupLayout{bgl}})
	if err != nil {
		t.Fatalf("CreatePipelineLayout: %v", err)
	}
	t.Cleanup(layout.Release)
	pipeline, err := device.CreateRenderPipeline(&wgpu.RenderPipelineDescriptor{
		Label:  "spirv-render",
		Layout: layout,
		Vertex: wgpu.VertexState{Module: module, EntryPoint: "vs"},
		Fragment: &wgpu.FragmentState{
			Module:     module,
			EntryPoint: "fs",
			Targets:    []gputypes.ColorTargetState{{Format: gputypes.TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll}},
		},
		Primitive:   gputypes.PrimitiveState{Topology: gputypes.PrimitiveTopologyTriangleList, CullMode: gputypes.CullModeNone},
		Multisample: gputypes.MultisampleState{Count: 1, Mask: 0xFFFFFFFF},
	})
	if err != nil {
		t.Fatalf("CreateRenderPipeline: %v", err)
	}
	t.Cleanup(pipeline.Release)

	uniform := newPublicBuffer(t, device, 16, wgpu.BufferUsageUniform|wgpu.BufferUsageCopyDst)
	data := make([]byte, 16)
	for i, c := range []float32{0.2, 0.4, 0.6, 1} {
		binary.LittleEndian.PutUint32(data[4*i:], math.Float32bits(c))
	}
	if err := device.Queue().WriteBuffer(uniform, 0, data); err != nil {
		t.Fatalf("WriteBuffer: %v", err)
	}
	bg, err := device.CreateBindGroup(&wgpu.BindGroupDescriptor{Label: "spirv-bg", Layout: bgl,
		Entries: []wgpu.BindGroupEntry{{Binding: 0, Buffer: uniform, Size: 16}}})
	if err != nil {
		t.Fatalf("CreateBindGroup: %v", err)
	}
	t.Cleanup(bg.Release)

	target, err := device.CreateTexture(&wgpu.TextureDescriptor{
		Label:         "spirv-target",
		Size:          wgpu.Extent3D{Width: overrideTargetWidth, Height: overrideTargetHeight, DepthOrArrayLayers: 1},
		MipLevelCount: 1,
		SampleCount:   1,
		Dimension:     gputypes.TextureDimension2D,
		Format:        gputypes.TextureFormatRGBA8Unorm,
		Usage:         wgpu.TextureUsageRenderAttachment | wgpu.TextureUsageCopySrc,
	})
	if err != nil {
		t.Fatalf("CreateTexture: %v", err)
	}
	t.Cleanup(target.Release)
	view, err := device.CreateTextureView(target, nil)
	if err != nil {
		t.Fatalf("CreateTextureView: %v", err)
	}
	t.Cleanup(view.Release)
	const words = overrideTargetWidth * overrideTargetHeight
	staging := newPublicBuffer(t, device, words*4, wgpu.BufferUsageMapRead|wgpu.BufferUsageCopyDst)

	enc, err := device.CreateCommandEncoder(nil)
	if err != nil {
		t.Fatalf("CreateCommandEncoder: %v", err)
	}
	pass, err := enc.BeginRenderPass(&wgpu.RenderPassDescriptor{
		ColorAttachments: []wgpu.RenderPassColorAttachment{{
			View:       view,
			LoadOp:     gputypes.LoadOpClear,
			StoreOp:    gputypes.StoreOpStore,
			ClearValue: gputypes.Color{R: 1, G: 0, B: 0, A: 1},
		}},
	})
	if err != nil {
		t.Fatalf("BeginRenderPass: %v", err)
	}
	pass.SetPipeline(pipeline)
	pass.SetBindGroup(0, bg, nil)
	pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
	if err := pass.End(); err != nil {
		t.Fatalf("End: %v", err)
	}
	enc.CopyTextureToBuffer(target, staging, []wgpu.BufferTextureCopy{{
		BufferLayout: wgpu.ImageDataLayout{BytesPerRow: overrideTargetWidth * 4, RowsPerImage: overrideTargetHeight},
		TextureBase:  wgpu.ImageCopyTexture{Texture: target},
		Size:         wgpu.Extent3D{Width: overrideTargetWidth, Height: overrideTargetHeight, DepthOrArrayLayers: 1},
	}})
	cmd, err := enc.Finish()
	if err != nil {
		t.Fatalf("Finish: %v", err)
	}
	if _, err := device.Queue().Submit(cmd); err != nil {
		t.Fatalf("Submit: %v", err)
	}

	out := readPublicBuffer(t, staging, words)
	var top, bottom [4]byte
	binary.LittleEndian.PutUint32(top[:], out[0])
	binary.LittleEndian.PutUint32(bottom[:], out[(overrideTargetHeight-1)*overrideTargetWidth])
	if want := [4]byte{51, 102, 153, 255}; top != want {
		t.Errorf("top-left pixel = %v, want the uniform's color %v", top, want)
	}
	if want := [4]byte{255, 0, 0, 255}; bottom != want {
		t.Errorf("bottom-left pixel = %v, want the clear color %v", bottom, want)
	}
}

func TestSPIRVModuleCompute(t *testing.T) {
	forEachOverrideBackend(t, gputypes.DownlevelFlagsComputeShaders, func(t *testing.T, device *wgpu.Device) {
		for _, c := range []struct{ mul, add uint32 }{{3, 1}, {5, 2}} {
			module := newSPIRVModule(t, device, spirvComputeShader(c.mul, c.add))
			bgl, err := device.CreateBindGroupLayout(&wgpu.BindGroupLayoutDescriptor{Label: "spirv-bgl", Entries: []gputypes.BindGroupLayoutEntry{{
				Binding:    0,
				Visibility: wgpu.ShaderStageCompute,
				Buffer:     &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeStorage},
			}}})
			if err != nil {
				t.Fatalf("CreateBindGroupLayout: %v", err)
			}
			t.Cleanup(bgl.Release)
			layout, err := device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{Label: "spirv-pl", BindGroupLayouts: []*wgpu.BindGroupLayout{bgl}})
			if err != nil {
				t.Fatalf("CreatePipelineLayout: %v", err)
			}
			t.Cleanup(layout.Release)
			pipeline, err := device.CreateComputePipeline(&wgpu.ComputePipelineDescriptor{Label: "spirv-compute", Layout: layout, Module: module, EntryPoint: "main"})
			if err != nil {
				t.Fatalf("CreateComputePipeline: %v", err)
			}
			t.Cleanup(pipeline.Release)

			const n = 8
			storage := newPublicBuffer(t, device, n*4, wgpu.BufferUsageStorage|wgpu.BufferUsageCopySrc)
			staging := newPublicBuffer(t, device, n*4, wgpu.BufferUsageCopyDst|wgpu.BufferUsageMapRead)
			bg, err := device.CreateBindGroup(&wgpu.BindGroupDescriptor{Label: "spirv-bg", Layout: bgl,
				Entries: []wgpu.BindGroupEntry{{Binding: 0, Buffer: storage, Size: n * 4}}})
			if err != nil {
				t.Fatalf("CreateBindGroup: %v", err)
			}
			t.Cleanup(bg.Release)
			enc, err := device.CreateCommandEncoder(nil)
			if err != nil {
				t.Fatalf("CreateCommandEncoder: %v", err)
			}
			pass, err := enc.BeginComputePass(nil)
			if err != nil {
				t.Fatalf("BeginComputePass: %v", err)
			}
			pass.SetPipeline(pipeline)
			pass.SetBindGroup(0, bg, nil)
			pass.Dispatch(n/4, 1, 1)
			if err := pass.End(); err != nil {
				t.Fatalf("End: %v", err)
			}
			enc.CopyBufferToBuffer(storage, 0, staging, 0, n*4)
			cmd, err := enc.Finish()
			if err != nil {
				t.Fatalf("Finish: %v", err)
			}
			if _, err := device.Queue().Submit(cmd); err != nil {
				t.Fatalf("Submit: %v", err)
			}
			for i, v := range readPublicBuffer(t, staging, n) {
				if want := uint32(i)*c.mul + c.add; v != want {
					t.Errorf("id*%d+%d: out[%d] = %d, want %d", c.mul, c.add, i, v, want)
				}
			}
		}
	})
}

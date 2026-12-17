//go:build !rust && !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package wgpu_test

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
	"github.com/gogpu/wgpu/wgputest"
)

func newBenchNoopDevice(b *testing.B) *wgpu.Device {
	b.Helper()
	device, _, cleanup, err := wgputest.NewNoopDevice()
	if err != nil {
		b.Fatalf("wgputest.NewNoopDevice: %v", err)
	}
	b.Cleanup(cleanup)
	return device
}

// BenchmarkDeviceCreateBufferLabeled measures CreateBuffer and Release of a
// labeled buffer on the noop backend.
func BenchmarkDeviceCreateBufferLabeled(b *testing.B) {
	device := newBenchNoopDevice(b)
	desc := &wgpu.BufferDescriptor{Label: "bench-buffer", Size: 256, Usage: wgpu.BufferUsageUniform | wgpu.BufferUsageCopyDst}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		buf, err := device.CreateBuffer(desc)
		if err != nil {
			b.Fatalf("CreateBuffer: %v", err)
		}
		buf.Release()
	}
}

// BenchmarkDeviceCreateBindGroup12Buffers measures CreateBindGroup and
// Release of a group of twelve uniform buffer bindings, a third of them
// sized by the shader (MinBindingSize 0) and a third dynamic.
func BenchmarkDeviceCreateBindGroup12Buffers(b *testing.B) {
	device := newBenchNoopDevice(b)
	const n = 12
	layoutEntries := make([]gputypes.BindGroupLayoutEntry, n)
	entries := make([]wgpu.BindGroupEntry, n)
	for i := range layoutEntries {
		layoutEntries[i] = gputypes.BindGroupLayoutEntry{
			Binding:    uint32(i),
			Visibility: gputypes.ShaderStageVertex | gputypes.ShaderStageFragment,
			Buffer: &gputypes.BufferBindingLayout{
				Type:             gputypes.BufferBindingTypeUniform,
				HasDynamicOffset: i%3 == 1,
				MinBindingSize:   uint64(i%3) * 64,
			},
		}
		buf, err := device.CreateBuffer(&wgpu.BufferDescriptor{Size: 1024, Usage: wgpu.BufferUsageUniform})
		if err != nil {
			b.Fatalf("CreateBuffer: %v", err)
		}
		b.Cleanup(buf.Release)
		entries[i] = wgpu.BindGroupEntry{Binding: uint32(i), Buffer: buf, Size: 256}
	}
	layout, err := device.CreateBindGroupLayout(&wgpu.BindGroupLayoutDescriptor{Label: "bench", Entries: layoutEntries})
	if err != nil {
		b.Fatalf("CreateBindGroupLayout: %v", err)
	}
	b.Cleanup(layout.Release)
	desc := &wgpu.BindGroupDescriptor{Label: "bench", Layout: layout, Entries: entries}
	benchCreateBindGroup(b, device, desc)
}

// BenchmarkDeviceCreateBindGroup4Entries measures CreateBindGroup and
// Release of a typical material group: a uniform buffer, a storage buffer, a
// sampled texture and a filtering sampler.
func BenchmarkDeviceCreateBindGroup4Entries(b *testing.B) {
	device := newBenchNoopDevice(b)
	uniform, err := device.CreateBuffer(&wgpu.BufferDescriptor{Size: 256, Usage: wgpu.BufferUsageUniform})
	if err != nil {
		b.Fatalf("CreateBuffer: %v", err)
	}
	b.Cleanup(uniform.Release)
	storage, err := device.CreateBuffer(&wgpu.BufferDescriptor{Size: 1024, Usage: wgpu.BufferUsageStorage})
	if err != nil {
		b.Fatalf("CreateBuffer: %v", err)
	}
	b.Cleanup(storage.Release)
	tex, err := device.CreateTexture(&wgpu.TextureDescriptor{
		Size:          wgpu.Extent3D{Width: 16, Height: 16, DepthOrArrayLayers: 1},
		MipLevelCount: 1,
		SampleCount:   1,
		Dimension:     wgpu.TextureDimension2D,
		Format:        gputypes.TextureFormatRGBA8Unorm,
		Usage:         wgpu.TextureUsageTextureBinding,
	})
	if err != nil {
		b.Fatalf("CreateTexture: %v", err)
	}
	b.Cleanup(tex.Release)
	view, err := device.CreateTextureView(tex, nil)
	if err != nil {
		b.Fatalf("CreateTextureView: %v", err)
	}
	b.Cleanup(view.Release)
	sampler, err := device.CreateSampler(&wgpu.SamplerDescriptor{
		MagFilter: gputypes.FilterModeLinear,
		MinFilter: gputypes.FilterModeLinear,
	})
	if err != nil {
		b.Fatalf("CreateSampler: %v", err)
	}
	b.Cleanup(sampler.Release)
	stages := gputypes.ShaderStageVertex | gputypes.ShaderStageFragment
	layout, err := device.CreateBindGroupLayout(&wgpu.BindGroupLayoutDescriptor{Label: "bench", Entries: []gputypes.BindGroupLayoutEntry{
		{Binding: 0, Visibility: stages, Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeUniform}},
		{Binding: 1, Visibility: stages, Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeReadOnlyStorage}},
		{Binding: 2, Visibility: stages, Texture: &gputypes.TextureBindingLayout{
			SampleType: gputypes.TextureSampleTypeFloat, ViewDimension: gputypes.TextureViewDimension2D,
		}},
		{Binding: 3, Visibility: stages, Sampler: &gputypes.SamplerBindingLayout{Type: gputypes.SamplerBindingTypeFiltering}},
	}})
	if err != nil {
		b.Fatalf("CreateBindGroupLayout: %v", err)
	}
	b.Cleanup(layout.Release)
	desc := &wgpu.BindGroupDescriptor{Label: "bench", Layout: layout, Entries: []wgpu.BindGroupEntry{
		{Binding: 0, Buffer: uniform},
		{Binding: 1, Buffer: storage},
		{Binding: 2, TextureView: view},
		{Binding: 3, Sampler: sampler},
	}}
	benchCreateBindGroup(b, device, desc)
}

func benchCreateBindGroup(b *testing.B, device *wgpu.Device, desc *wgpu.BindGroupDescriptor) {
	b.Helper()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		bg, err := device.CreateBindGroup(desc)
		if err != nil {
			b.Fatalf("CreateBindGroup: %v", err)
		}
		bg.Release()
	}
}

const benchPipelineShader = `
struct Camera { viewProj: mat4x4<f32>, eye: vec4<f32> }
struct Material { color: vec4<f32>, params: vec4<f32> }
@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<uniform> material: Material;
@group(0) @binding(2) var tex: texture_2d<f32>;
@group(0) @binding(3) var samp: sampler;

struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> }

@vertex
fn vs(@location(0) p: vec3<f32>, @location(1) uv: vec2<f32>) -> VOut {
    var out: VOut;
    out.pos = camera.viewProj * vec4<f32>(p, 1.0);
    out.uv = uv;
    return out;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    return textureSample(tex, samp, in.uv) * material.color + vec4<f32>(camera.eye.xyz * material.params.x, 0.0);
}
`

// BenchmarkDeviceCreateShaderModule measures CreateShaderModule and Release
// of a small WGSL module, parsed and validated on every call.
func BenchmarkDeviceCreateShaderModule(b *testing.B) {
	device := newBenchNoopDevice(b)
	desc := &wgpu.ShaderModuleDescriptor{Label: "bench", WGSL: benchPipelineShader}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		m, err := device.CreateShaderModule(desc)
		if err != nil {
			b.Fatalf("CreateShaderModule: %v", err)
		}
		m.Release()
	}
}

// BenchmarkDeviceCreateRenderPipeline measures CreateRenderPipeline and
// Release from an existing shader module and layout: the per-pipeline work
// (entry point checks, binding sizes, late-sized buffer groups).
func BenchmarkDeviceCreateRenderPipeline(b *testing.B) {
	device := newBenchNoopDevice(b)
	shader, err := device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{Label: "bench", WGSL: benchPipelineShader})
	if err != nil {
		b.Fatalf("CreateShaderModule: %v", err)
	}
	b.Cleanup(shader.Release)
	stages := gputypes.ShaderStageVertex | gputypes.ShaderStageFragment
	bgl, err := device.CreateBindGroupLayout(&wgpu.BindGroupLayoutDescriptor{Label: "bench", Entries: []gputypes.BindGroupLayoutEntry{
		{Binding: 0, Visibility: stages, Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeUniform}},
		{Binding: 1, Visibility: stages, Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeUniform}},
		{Binding: 2, Visibility: stages, Texture: &gputypes.TextureBindingLayout{
			SampleType: gputypes.TextureSampleTypeFloat, ViewDimension: gputypes.TextureViewDimension2D,
		}},
		{Binding: 3, Visibility: stages, Sampler: &gputypes.SamplerBindingLayout{Type: gputypes.SamplerBindingTypeFiltering}},
	}})
	if err != nil {
		b.Fatalf("CreateBindGroupLayout: %v", err)
	}
	b.Cleanup(bgl.Release)
	layout, err := device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{Label: "bench", BindGroupLayouts: []*wgpu.BindGroupLayout{bgl}})
	if err != nil {
		b.Fatalf("CreatePipelineLayout: %v", err)
	}
	b.Cleanup(layout.Release)
	desc := &wgpu.RenderPipelineDescriptor{
		Label:  "bench",
		Layout: layout,
		Vertex: wgpu.VertexState{
			Module:     shader,
			EntryPoint: "vs",
			Buffers: []gputypes.VertexBufferLayout{{
				ArrayStride: 20,
				StepMode:    gputypes.VertexStepModeVertex,
				Attributes: []gputypes.VertexAttribute{
					{Format: gputypes.VertexFormatFloat32x3, Offset: 0, ShaderLocation: 0},
					{Format: gputypes.VertexFormatFloat32x2, Offset: 12, ShaderLocation: 1},
				},
			}},
		},
		Fragment: &wgpu.FragmentState{
			Module:     shader,
			EntryPoint: "fs",
			Targets:    []gputypes.ColorTargetState{{Format: gputypes.TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll}},
		},
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		p, err := device.CreateRenderPipeline(desc)
		if err != nil {
			b.Fatalf("CreateRenderPipeline: %v", err)
		}
		p.Release()
	}
}

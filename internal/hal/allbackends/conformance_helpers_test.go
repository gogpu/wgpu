// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !android && !(js && wasm) && !rust

package allbackends_test

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
)

// Helpers of the conformance_*_test.go tests: small RGBA8 scenes read back as bytes.

const confSize = 64 // 64 RGBA8 texels are 256 bytes, the copy row alignment

// confShader: vs_full covers the target at z = 0.5; vs_left and vs_right
// cover the left and the right half.
const confShader = `
@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(p[i], 0.5, 1.0);
}
@vertex
fn vs_left(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(0.0, -1.0), vec2<f32>(-1.0, 1.0),
                                vec2<f32>(-1.0, 1.0), vec2<f32>(0.0, -1.0), vec2<f32>(0.0, 1.0));
    return vec4<f32>(p[i], 0.5, 1.0);
}
@fragment fn fs_white() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 1.0, 1.0, 1.0); }
@fragment fn fs_green() -> @location(0) vec4<f32> { return vec4<f32>(0.0, 1.0, 0.0, 1.0); }
@fragment fn fs_half() -> @location(0) vec4<f32> { return vec4<f32>(0.5, 0.5, 0.5, 0.5); }
struct Two { @location(0) a: vec4<f32>, @location(1) b: vec4<f32> }
@fragment fn fs_two() -> Two { return Two(vec4<f32>(1.0, 1.0, 1.0, 1.0), vec4<f32>(1.0, 1.0, 1.0, 1.0)); }
`

type confTexDesc struct {
	format  gputypes.TextureFormat
	w, h    uint32
	mips    uint32
	layers  uint32
	samples uint32
	usage   gputypes.TextureUsage
}

func confTexture(t *testing.T, device *wgpu.Device, d confTexDesc) *wgpu.Texture {
	t.Helper()
	if d.format == 0 {
		d.format = gputypes.TextureFormatRGBA8Unorm
	}
	if d.w == 0 {
		d.w, d.h = confSize, confSize
	}
	if d.usage == 0 {
		d.usage = wgpu.TextureUsageRenderAttachment | wgpu.TextureUsageCopySrc | wgpu.TextureUsageCopyDst | wgpu.TextureUsageTextureBinding
	}
	tex, err := device.CreateTexture(&wgpu.TextureDescriptor{
		Label: "conformance", Size: wgpu.Extent3D{Width: d.w, Height: d.h, DepthOrArrayLayers: max(d.layers, 1)},
		MipLevelCount: max(d.mips, 1), SampleCount: max(d.samples, 1),
		Dimension: gputypes.TextureDimension2D, Format: d.format, Usage: d.usage,
	})
	if err != nil {
		t.Fatalf("CreateTexture: %v", err)
	}
	t.Cleanup(tex.Release)
	return tex
}

func confView(t *testing.T, device *wgpu.Device, tex *wgpu.Texture, desc *wgpu.TextureViewDescriptor) *wgpu.TextureView {
	t.Helper()
	view, err := device.CreateTextureView(tex, desc)
	if err != nil {
		t.Fatalf("CreateTextureView: %v", err)
	}
	t.Cleanup(view.Release)
	return view
}

// confPipeline builds a pipeline of wgsl with RGBA8Unorm targets; mod edits
// the descriptor before creation.
func confPipeline(t *testing.T, device *wgpu.Device, wgsl, vs, fs string, targets int, mod func(d *wgpu.RenderPipelineDescriptor)) *wgpu.RenderPipeline {
	t.Helper()
	shader, err := device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{Label: "conformance", WGSL: wgsl})
	if err != nil {
		t.Fatalf("CreateShaderModule: %v", err)
	}
	t.Cleanup(shader.Release)
	desc := &wgpu.RenderPipelineDescriptor{
		Label:       "conformance",
		Vertex:      wgpu.VertexState{Module: shader, EntryPoint: vs},
		Primitive:   gputypes.PrimitiveState{Topology: gputypes.PrimitiveTopologyTriangleList},
		Multisample: gputypes.MultisampleState{Count: 1, Mask: 0xFFFFFFFF},
	}
	if fs != "" {
		desc.Fragment = &wgpu.FragmentState{Module: shader, EntryPoint: fs}
		for range targets {
			desc.Fragment.Targets = append(desc.Fragment.Targets,
				gputypes.ColorTargetState{Format: gputypes.TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll})
		}
	}
	if mod != nil {
		mod(desc)
	}
	if desc.Layout == nil {
		layout, err := device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{Label: "conformance"})
		if err != nil {
			t.Fatalf("CreatePipelineLayout: %v", err)
		}
		t.Cleanup(layout.Release)
		desc.Layout = layout
	}
	p, err := device.CreateRenderPipeline(desc)
	if err != nil {
		t.Fatalf("CreateRenderPipeline: %v", err)
	}
	t.Cleanup(p.Release)
	return p
}

// confPass records one render pass.
func confPass(t *testing.T, enc *wgpu.CommandEncoder, desc *wgpu.RenderPassDescriptor, fn func(pass *wgpu.RenderPassEncoder)) {
	t.Helper()
	pass, err := enc.BeginRenderPass(desc)
	if err != nil {
		t.Fatalf("BeginRenderPass: %v", err)
	}
	fn(pass)
	if err := pass.End(); err != nil {
		t.Fatalf("End: %v", err)
	}
}

func confColor(view *wgpu.TextureView, load gputypes.LoadOp, clearValue gputypes.Color) wgpu.RenderPassColorAttachment {
	return wgpu.RenderPassColorAttachment{View: view, LoadOp: load, StoreOp: gputypes.StoreOpStore, ClearValue: clearValue}
}

// confRead reads a w x h RGBA8 (or other 4-byte texel) subresource back,
// tightly packed.
func confRead(t *testing.T, device *wgpu.Device, tex *wgpu.Texture, mip, layer, w, h uint32) []byte {
	t.Helper()
	return confReadAspect(t, device, tex, mip, layer, w, h, 4, gputypes.TextureAspectAll)
}

func confReadAspect(t *testing.T, device *wgpu.Device, tex *wgpu.Texture, mip, layer, w, h, bpp uint32, aspect gputypes.TextureAspect) []byte {
	t.Helper()
	pitch := (w*bpp + 255) &^ 255
	staging := newPublicBuffer(t, device, uint64(pitch*h), wgpu.BufferUsageMapRead|wgpu.BufferUsageCopyDst)
	enc := newEncoder(t, device)
	enc.CopyTextureToBuffer(tex, staging, []wgpu.BufferTextureCopy{{
		BufferLayout: wgpu.ImageDataLayout{BytesPerRow: pitch, RowsPerImage: h},
		TextureBase:  wgpu.ImageCopyTexture{Texture: tex, MipLevel: mip, Origin: wgpu.Origin3D{Z: layer}, Aspect: aspect},
		Size:         wgpu.Extent3D{Width: w, Height: h, DepthOrArrayLayers: 1},
	}})
	submit(t, device, enc)
	raw := mapStaging(t, staging, uint64(pitch*h))
	out := make([]byte, 0, w*h*bpp)
	for y := range h {
		out = append(out, raw[y*pitch:y*pitch+w*bpp]...)
	}
	return out
}

func confPx(img []byte, w uint32, x, y int) [4]byte {
	i := (y*int(w) + x) * 4
	return [4]byte{img[i], img[i+1], img[i+2], img[i+3]}
}

func confNear(got, want [4]byte, tol int) bool {
	for i := range 4 {
		d := int(got[i]) - int(want[i])
		if d < -tol || d > tol {
			return false
		}
	}
	return true
}

func confExpect(t *testing.T, what string, img []byte, w uint32, x, y int, want [4]byte) {
	t.Helper()
	if got := confPx(img, w, x, y); !confNear(got, want, 2) {
		t.Errorf("%s pixel (%d, %d) = %v, want %v", what, x, y, got, want)
	}
}

// confBuffer creates a buffer of the given usage holding data, padded to a
// multiple of four bytes.
func confBuffer(t *testing.T, device *wgpu.Device, data []byte, usage gputypes.BufferUsage) *wgpu.Buffer {
	t.Helper()
	size := uint64((len(data) + 3) &^ 3)
	b := newPublicBuffer(t, device, size, usage|wgpu.BufferUsageCopyDst)
	padded := make([]byte, size)
	copy(padded, data)
	if err := device.Queue().WriteBuffer(b, 0, padded); err != nil {
		t.Fatalf("WriteBuffer: %v", err)
	}
	return b
}

// confF32 is the little-endian bytes of vals.
func confF32(vals ...float32) []byte {
	out := make([]byte, 0, len(vals)*4)
	for _, v := range vals {
		out = binary.LittleEndian.AppendUint32(out, math.Float32bits(v))
	}
	return out
}

// confExpectAll checks every texel of target 0 of a raster rig image.
func confExpectAll(t *testing.T, img rigImage, want [4]float64, tol float64) {
	t.Helper()
	for y := range img.size {
		for x := range img.size {
			checkTexel(t, "target 0", x, y, img.at(0, x, y), want, tol)
		}
	}
}

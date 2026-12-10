// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !android && !(js && wasm) && !rust

package allbackends_test

import (
	"strings"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
)

const confMSAAShader = confShader + `
@fragment fn fs_alpha0() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 1.0, 1.0, 0.0); }
`

// confSkipSoftware skips a case the software backend does not implement yet.
// The gap is the software backend's own; these tests cover the GL fix.
func confSkipSoftware(t *testing.T, gap string) {
	t.Helper()
	if strings.Contains(t.Name(), "/software") {
		t.Skip("the software backend " + gap)
	}
}

// confSkipMetal skips a case the Metal backend does not implement yet. The
// Metal gaps are found by these tests on the macOS runner and are not part
// of the GL change that added them.
func confSkipMetal(t *testing.T, gap string) {
	t.Helper()
	if strings.Contains(t.Name(), "/metal") {
		t.Skip("the Metal backend " + gap)
	}
}

func confSkipSoftwareMSAA(t *testing.T) {
	if strings.Contains(t.Name(), "/software") {
		t.Skip("the software backend has no MSAA")
	}
}

func confMSAA(mask uint32, a2c bool) func(d *wgpu.RenderPipelineDescriptor) {
	return func(d *wgpu.RenderPipelineDescriptor) {
		d.Multisample = gputypes.MultisampleState{Count: 4, Mask: uint64(mask), AlphaToCoverageEnabled: a2c}
	}
}

var confGrey = gputypes.Color{R: 0.2, G: 0.2, B: 0.2, A: 1}

// TestConformanceMSAAResolveSecondTarget: every color attachment with a
// resolveTarget is resolved at the end of the pass.
func TestConformanceMSAAResolveSecondTarget(t *testing.T) {
	forEachOverrideBackend(t, 0, func(t *testing.T, device *wgpu.Device) {
		confSkipSoftwareMSAA(t)
		ms := confTexDesc{samples: 4, usage: wgpu.TextureUsageRenderAttachment}
		m0, m1 := confTexture(t, device, ms), confTexture(t, device, ms)
		r0, r1 := confTexture(t, device, confTexDesc{}), confTexture(t, device, confTexDesc{})
		// Give the resolve targets known contents.
		for _, r := range []*wgpu.Texture{r0, r1} {
			confUpload(t, device, r, 0, 0, confSize, confSize, confPattern(confSize, confSize, 9))
		}
		p := confPipeline(t, device, confShader, "vs_full", "fs_two", 2, confMSAA(0xFFFFFFFF, false))
		a0 := confColor(confView(t, device, m0, nil), gputypes.LoadOpClear, confGrey)
		a0.ResolveTarget = confView(t, device, r0, nil)
		a1 := confColor(confView(t, device, m1, nil), gputypes.LoadOpClear, confGrey)
		a1.ResolveTarget = confView(t, device, r1, nil)
		enc := newEncoder(t, device)
		confPass(t, enc, &wgpu.RenderPassDescriptor{ColorAttachments: []wgpu.RenderPassColorAttachment{a0, a1}},
			func(pass *wgpu.RenderPassEncoder) {
				pass.SetPipeline(p)
				pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
			})
		submit(t, device, enc)
		confExpect(t, "resolve target 0", confRead(t, device, r0, 0, 0, confSize, confSize), confSize, 20, 20, confWhite)
		confExpect(t, "resolve target 1", confRead(t, device, r1, 0, 0, confSize, confSize), confSize, 20, 20, confWhite)
	})
}

// TestConformanceMSAAResolveIntoMip: the resolveTarget view selects the mip level
// and array layer the resolve writes.
func TestConformanceMSAAResolveIntoMip(t *testing.T) {
	forEachOverrideBackend(t, 0, func(t *testing.T, device *wgpu.Device) {
		confSkipSoftwareMSAA(t)
		resolveInto := func(t *testing.T, resolve *wgpu.Texture, view *wgpu.TextureView, size uint32) {
			msaa := confTexture(t, device, confTexDesc{w: size, h: size, samples: 4, usage: wgpu.TextureUsageRenderAttachment})
			p := confPipeline(t, device, confShader, "vs_full", "fs_white", 1, confMSAA(0xFFFFFFFF, false))
			a := confColor(confView(t, device, msaa, nil), gputypes.LoadOpClear, confGrey)
			a.ResolveTarget = view
			enc := newEncoder(t, device)
			confPass(t, enc, &wgpu.RenderPassDescriptor{ColorAttachments: []wgpu.RenderPassColorAttachment{a}},
				func(pass *wgpu.RenderPassEncoder) {
					pass.SetPipeline(p)
					pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
				})
			submit(t, device, enc)
		}
		t.Run("mip1", func(t *testing.T) {
			resolve := confTexture(t, device, confTexDesc{mips: 2})
			confUpload(t, device, resolve, 0, 0, 64, 64, confPattern(64, 64, 9))
			confUpload(t, device, resolve, 1, 0, 32, 32, confPattern(32, 32, 9))
			resolveInto(t, resolve, confView(t, device, resolve, &wgpu.TextureViewDescriptor{
				Dimension: gputypes.TextureViewDimension2D, BaseMipLevel: 1, MipLevelCount: 1, ArrayLayerCount: 1}), 32)
			confExpect(t, "mip 1 (resolved)", confRead(t, device, resolve, 1, 0, 32, 32), 32, 20, 20, confWhite)
			confExpect(t, "mip 0 (untouched)", confRead(t, device, resolve, 0, 0, 64, 64), 64, 20, 20, [4]byte{20, 20, 9, 255})
		})
		t.Run("layer1", func(t *testing.T) {
			resolve := confTexture(t, device, confTexDesc{layers: 2})
			confUpload(t, device, resolve, 0, 0, 64, 64, confPattern(64, 64, 9))
			confUpload(t, device, resolve, 0, 1, 64, 64, confPattern(64, 64, 9))
			resolveInto(t, resolve, confView(t, device, resolve, &wgpu.TextureViewDescriptor{
				Dimension: gputypes.TextureViewDimension2D, BaseArrayLayer: 1, MipLevelCount: 1, ArrayLayerCount: 1}), 64)
			confExpect(t, "layer 1 (resolved)", confRead(t, device, resolve, 0, 1, 64, 64), 64, 20, 20, confWhite)
			confExpect(t, "layer 0 (untouched)", confRead(t, device, resolve, 0, 0, 64, 64), 64, 20, 20, [4]byte{20, 20, 9, 255})
		})
		t.Run("mip0-after-rendering-mip1", func(t *testing.T) {
			// The resolve texture is first a plain render target at mip 1,
			// then the resolve target at mip 0 of a 64x64 pass.
			resolve := confTexture(t, device, confTexDesc{mips: 2})
			confUpload(t, device, resolve, 0, 0, 64, 64, confPattern(64, 64, 9))
			mip1 := confView(t, device, resolve, &wgpu.TextureViewDescriptor{
				Dimension: gputypes.TextureViewDimension2D, BaseMipLevel: 1, MipLevelCount: 1, ArrayLayerCount: 1})
			enc := newEncoder(t, device)
			confPass(t, enc, &wgpu.RenderPassDescriptor{ColorAttachments: []wgpu.RenderPassColorAttachment{
				confColor(mip1, gputypes.LoadOpClear, gputypes.Color{R: 1, A: 1})}}, func(*wgpu.RenderPassEncoder) {})
			submit(t, device, enc)
			resolveInto(t, resolve, confView(t, device, resolve, &wgpu.TextureViewDescriptor{
				Dimension: gputypes.TextureViewDimension2D, BaseMipLevel: 0, MipLevelCount: 1, ArrayLayerCount: 1}), 64)
			confExpect(t, "mip 0 (resolved)", confRead(t, device, resolve, 0, 0, 64, 64), 64, 20, 20, confWhite)
			confExpect(t, "mip 1 (red clear)", confRead(t, device, resolve, 1, 0, 32, 32), 32, 10, 10, [4]byte{255, 0, 0, 255})
		})
	})
}

// confMSAADraw draws a white full-screen triangle over a grey clear with
// 4 samples and returns the resolved center pixel.
func confMSAADraw(t *testing.T, device *wgpu.Device, fs string, mask uint32, a2c bool) [4]byte {
	t.Helper()
	msaa := confTexture(t, device, confTexDesc{samples: 4, usage: wgpu.TextureUsageRenderAttachment})
	resolve := confTexture(t, device, confTexDesc{})
	p := confPipeline(t, device, confMSAAShader, "vs_full", fs, 1, confMSAA(mask, a2c))
	a := confColor(confView(t, device, msaa, nil), gputypes.LoadOpClear, gputypes.Color{A: 1})
	a.ResolveTarget = confView(t, device, resolve, nil)
	enc := newEncoder(t, device)
	confPass(t, enc, &wgpu.RenderPassDescriptor{ColorAttachments: []wgpu.RenderPassColorAttachment{a}},
		func(pass *wgpu.RenderPassEncoder) {
			pass.SetPipeline(p)
			pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
		})
	submit(t, device, enc)
	return confPx(confRead(t, device, resolve, 0, 0, confSize, confSize), confSize, 20, 20)
}

// TestConformanceSampleMask: GPUMultisampleState.mask selects the samples a
// fragment writes: with one of four samples the resolve is a quarter white.
func TestConformanceSampleMask(t *testing.T) {
	forEachOverrideBackend(t, 0, func(t *testing.T, device *wgpu.Device) {
		confSkipSoftwareMSAA(t)
		confSkipMetal(t, "does not apply the pipeline's sample mask")
		for _, tc := range []struct {
			mask uint32
			want byte
		}{{0xFFFFFFFF, 255}, {0x1, 64}, {0x3, 128}, {0x8, 64}} {
			got := confMSAADraw(t, device, "fs_white", tc.mask, false)
			if !confNear(got, [4]byte{tc.want, tc.want, tc.want, 255}, 3) {
				t.Errorf("mask %#x: resolved %v, want %d in RGB", tc.mask, got, tc.want)
			}
		}
	})
}

// TestConformanceAlphaToCoverage: with alphaToCoverageEnabled a fragment of alpha 0
// covers no sample, so the target keeps its clear value.
func TestConformanceAlphaToCoverage(t *testing.T) {
	forEachOverrideBackend(t, 0, func(t *testing.T, device *wgpu.Device) {
		confSkipSoftwareMSAA(t)
		confSkipMetal(t, "does not enable alpha to coverage")
		if got := confMSAADraw(t, device, "fs_alpha0", 0xFFFFFFFF, false); !confNear(got, [4]byte{255, 255, 255, 0}, 2) {
			t.Errorf("without alpha to coverage: %v, want [255 255 255 0]", got)
		}
		if got := confMSAADraw(t, device, "fs_alpha0", 0xFFFFFFFF, true); !confNear(got, [4]byte{0, 0, 0, 255}, 2) {
			t.Errorf("alpha to coverage, alpha 0: %v, want the clear value [0 0 0 255]", got)
		}
	})
}

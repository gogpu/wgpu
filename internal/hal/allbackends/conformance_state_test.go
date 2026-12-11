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

var (
	confBlack = gputypes.Color{A: 1}
	confWhite = [4]byte{255, 255, 255, 255}
)

// TestConformanceDepthBias: WebGPU GPUDepthStencilState.depthBias adds
// depthBias * r to the depth of every triangle fragment (r = 2^-16 for
// depth16unorm). A triangle at z = 0.5 with depthBias 16384 must write 0.75.
func TestConformanceDepthBias(t *testing.T) {
	forEachOverrideBackend(t, 0, func(t *testing.T, device *wgpu.Device) {
		for _, tc := range []struct {
			name  string
			bias  int32
			slope float32
			want  float64
		}{
			{"none", 0, 0, 0.5},
			{"constant", 16384, 0, 0.75},
			{"negative", -16384, 0, 0.25},
		} {
			t.Run(tc.name, func(t *testing.T) {
				depth := confTexture(t, device, confTexDesc{format: gputypes.TextureFormatDepth16Unorm,
					usage: wgpu.TextureUsageRenderAttachment | wgpu.TextureUsageCopySrc})
				view := confView(t, device, depth, nil)
				p := confPipeline(t, device, confShader, "vs_full", "", 0, func(d *wgpu.RenderPipelineDescriptor) {
					d.DepthStencil = &wgpu.DepthStencilState{
						Format: gputypes.TextureFormatDepth16Unorm, DepthWriteEnabled: true,
						DepthCompare: gputypes.CompareFunctionAlways,
						StencilFront: wgpu.StencilFaceState{Compare: gputypes.CompareFunctionAlways},
						StencilBack:  wgpu.StencilFaceState{Compare: gputypes.CompareFunctionAlways},
						DepthBias:    tc.bias, DepthBiasSlopeScale: tc.slope,
					}
				})
				enc := newEncoder(t, device)
				confPass(t, enc, &wgpu.RenderPassDescriptor{
					DepthStencilAttachment: &wgpu.RenderPassDepthStencilAttachment{
						View: view, DepthLoadOp: gputypes.LoadOpClear, DepthStoreOp: gputypes.StoreOpStore, DepthClearValue: 1,
					},
				}, func(pass *wgpu.RenderPassEncoder) {
					pass.SetPipeline(p)
					pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
				})
				submit(t, device, enc)
				raw := confReadAspect(t, device, depth, 0, 0, confSize, confSize, 2, gputypes.TextureAspectDepthOnly)
				got := float64(binary.LittleEndian.Uint16(raw[(32*confSize+32)*2:])) / 65535
				if math.Abs(got-tc.want) > 0.01 {
					t.Errorf("depth = %.4f, want %.4f", got, tc.want)
				}
			})
		}
	})
}

// TestConformanceDepthBiasClamp draws at depth 0.5 with a constant bias worth
// 0.25 and a clamp of 0.1: the depth written is 0.6. The pipeline needs
// DownlevelFlagsDepthBiasClamp, so an adapter without it is skipped.
func TestConformanceDepthBiasClamp(t *testing.T) {
	forEachOverrideBackend(t, gputypes.DownlevelFlagsDepthBiasClamp, func(t *testing.T, device *wgpu.Device) {
		for _, tc := range []struct {
			name  string
			bias  int32
			clamp float32
			want  float64
		}{
			{"positive", 16384, 0.1, 0.6},
			{"negative", -16384, -0.1, 0.4},
			{"clamp above the bias", 16384, 0.4, 0.75},
		} {
			t.Run(tc.name, func(t *testing.T) {
				depth := confTexture(t, device, confTexDesc{format: gputypes.TextureFormatDepth16Unorm,
					usage: wgpu.TextureUsageRenderAttachment | wgpu.TextureUsageCopySrc})
				view := confView(t, device, depth, nil)
				p := confPipeline(t, device, confShader, "vs_full", "", 0, func(d *wgpu.RenderPipelineDescriptor) {
					d.DepthStencil = &wgpu.DepthStencilState{
						Format: gputypes.TextureFormatDepth16Unorm, DepthWriteEnabled: true,
						DepthCompare: gputypes.CompareFunctionAlways,
						StencilFront: wgpu.StencilFaceState{Compare: gputypes.CompareFunctionAlways},
						StencilBack:  wgpu.StencilFaceState{Compare: gputypes.CompareFunctionAlways},
						DepthBias:    tc.bias, DepthBiasClamp: tc.clamp,
					}
				})
				enc := newEncoder(t, device)
				confPass(t, enc, &wgpu.RenderPassDescriptor{
					DepthStencilAttachment: &wgpu.RenderPassDepthStencilAttachment{
						View: view, DepthLoadOp: gputypes.LoadOpClear, DepthStoreOp: gputypes.StoreOpStore, DepthClearValue: 1,
					},
				}, func(pass *wgpu.RenderPassEncoder) {
					pass.SetPipeline(p)
					pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
				})
				submit(t, device, enc)
				raw := confReadAspect(t, device, depth, 0, 0, confSize, confSize, 2, gputypes.TextureAspectDepthOnly)
				got := float64(binary.LittleEndian.Uint16(raw[(32*confSize+32)*2:])) / 65535
				if math.Abs(got-tc.want) > 0.01 {
					t.Errorf("depth = %.4f, want %.4f", got, tc.want)
				}
			})
		}
	})
}

// restartShader places vertices 0..2 in the top-left corner and 3..5 in the
// bottom-right corner; any other vertex index (the restart value read as a
// vertex) lands on the top-right corner, so a strip that does not restart
// covers the center of the target.
const restartShader = `
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, 1.0), vec2<f32>(-0.5, 1.0), vec2<f32>(-1.0, 0.5),
        vec2<f32>(1.0, -1.0), vec2<f32>(0.5, -1.0), vec2<f32>(1.0, -0.5));
    if (i < 6u) { return vec4<f32>(p[i], 0.5, 1.0); }
    return vec4<f32>(1.0, 1.0, 0.5, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 1.0, 1.0, 1.0); }
`

// TestConformancePrimitiveRestart: WebGPU: with a strip topology the index value
// 0xFFFF (uint16) or 0xFFFFFFFF (uint32) restarts the primitive.
func TestConformancePrimitiveRestart(t *testing.T) {
	forEachOverrideBackend(t, 0, func(t *testing.T, device *wgpu.Device) {
		for _, format := range []gputypes.IndexFormat{gputypes.IndexFormatUint16, gputypes.IndexFormatUint32} {
			name := "uint16"
			if format == gputypes.IndexFormatUint32 {
				name = "uint32"
			}
			t.Run(name, func(t *testing.T) {
				var data []byte
				if format == gputypes.IndexFormatUint16 {
					for _, i := range []uint16{0, 1, 2, 0xFFFF, 3, 4, 5, 0} {
						data = binary.LittleEndian.AppendUint16(data, i)
					}
				} else {
					for _, i := range []uint32{0, 1, 2, 0xFFFFFFFF, 3, 4, 5, 0} {
						data = binary.LittleEndian.AppendUint32(data, i)
					}
				}
				ib := newPublicBuffer(t, device, uint64(len(data)), wgpu.BufferUsageIndex|wgpu.BufferUsageCopyDst)
				if err := device.Queue().WriteBuffer(ib, 0, data); err != nil {
					t.Fatal(err)
				}
				target := confTexture(t, device, confTexDesc{})
				view := confView(t, device, target, nil)
				f := format
				p := confPipeline(t, device, restartShader, "vs", "fs", 1, func(d *wgpu.RenderPipelineDescriptor) {
					d.Primitive = gputypes.PrimitiveState{Topology: gputypes.PrimitiveTopologyTriangleStrip, StripIndexFormat: &f}
				})
				enc := newEncoder(t, device)
				confPass(t, enc, &wgpu.RenderPassDescriptor{
					ColorAttachments: []wgpu.RenderPassColorAttachment{confColor(view, gputypes.LoadOpClear, confBlack)},
				}, func(pass *wgpu.RenderPassEncoder) {
					pass.SetPipeline(p)
					pass.SetIndexBuffer(ib, format, 0)
					pass.DrawIndexed(gputypes.DrawIndexedArgs{IndexCount: 7, InstanceCount: 1})
				})
				submit(t, device, enc)
				img := confRead(t, device, target, 0, 0, confSize, confSize)
				confExpect(t, "first triangle", img, confSize, 3, 3, confWhite)
				confExpect(t, "second triangle", img, confSize, 60, 60, confWhite)
				confExpect(t, "center (no triangle)", img, confSize, 32, 32, [4]byte{0, 0, 0, 255})
				confExpect(t, "between (no triangle)", img, confSize, 48, 30, [4]byte{0, 0, 0, 255})
			})
		}
	})
}

// TestConformanceMRTPerTargetState: WebGPU GPUColorTargetState.writeMask and blend
// are per target.
func TestConformanceMRTPerTargetState(t *testing.T) {
	forEachOverrideBackend(t, 0, func(t *testing.T, device *wgpu.Device) {
		run := func(t *testing.T, mod func(d *wgpu.RenderPipelineDescriptor)) (a, b []byte) {
			ta, tb := confTexture(t, device, confTexDesc{}), confTexture(t, device, confTexDesc{})
			va, vb := confView(t, device, ta, nil), confView(t, device, tb, nil)
			p := confPipeline(t, device, confShader, "vs_full", "fs_two", 2, mod)
			enc := newEncoder(t, device)
			grey := gputypes.Color{R: 0.2, G: 0.2, B: 0.2, A: 1}
			confPass(t, enc, &wgpu.RenderPassDescriptor{
				ColorAttachments: []wgpu.RenderPassColorAttachment{
					confColor(va, gputypes.LoadOpClear, grey), confColor(vb, gputypes.LoadOpClear, grey)},
			}, func(pass *wgpu.RenderPassEncoder) {
				pass.SetPipeline(p)
				pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
			})
			submit(t, device, enc)
			return confRead(t, device, ta, 0, 0, confSize, confSize), confRead(t, device, tb, 0, 0, confSize, confSize)
		}
		t.Run("writeMask", func(t *testing.T) {
			a, b := run(t, func(d *wgpu.RenderPipelineDescriptor) {
				d.Fragment.Targets[1].WriteMask = gputypes.ColorWriteMaskRed
			})
			confExpect(t, "target 0 (mask all)", a, confSize, 10, 10, confWhite)
			confExpect(t, "target 1 (mask red)", b, confSize, 10, 10, [4]byte{255, 51, 51, 255})
		})
		t.Run("writeMask-first", func(t *testing.T) {
			a, b := run(t, func(d *wgpu.RenderPipelineDescriptor) {
				d.Fragment.Targets[0].WriteMask = gputypes.ColorWriteMaskRed
			})
			confExpect(t, "target 0 (mask red)", a, confSize, 10, 10, [4]byte{255, 51, 51, 255})
			confExpect(t, "target 1 (mask all)", b, confSize, 10, 10, confWhite)
		})
		t.Run("blend", func(t *testing.T) {
			a, b := run(t, func(d *wgpu.RenderPipelineDescriptor) {
				// target 1: dst only (src*0 + dst*1) keeps the clear value.
				keep := gputypes.BlendComponent{SrcFactor: gputypes.BlendFactorZero, DstFactor: gputypes.BlendFactorOne, Operation: gputypes.BlendOperationAdd}
				d.Fragment.Targets[1].Blend = &gputypes.BlendState{Color: keep, Alpha: keep}
			})
			confExpect(t, "target 0 (no blend)", a, confSize, 10, 10, confWhite)
			confExpect(t, "target 1 (keep dst)", b, confSize, 10, 10, [4]byte{51, 51, 51, 255})
		})
	})
}

// TestConformanceScissorResetBetweenPasses: WebGPU: every render pass starts with
// the scissor rect covering the whole attachment. Pass 1 clears and sets a
// small scissor; pass 2 loads and draws without setting one.
func TestConformanceScissorResetBetweenPasses(t *testing.T) {
	forEachOverrideBackend(t, 0, func(t *testing.T, device *wgpu.Device) {
		target := confTexture(t, device, confTexDesc{})
		view := confView(t, device, target, nil)
		p := confPipeline(t, device, confShader, "vs_full", "fs_white", 1, nil)
		enc := newEncoder(t, device)
		confPass(t, enc, &wgpu.RenderPassDescriptor{
			ColorAttachments: []wgpu.RenderPassColorAttachment{confColor(view, gputypes.LoadOpClear, confBlack)},
		}, func(pass *wgpu.RenderPassEncoder) {
			pass.SetPipeline(p)
			pass.SetScissorRect(gputypes.ScissorRect{X: 0, Y: 0, Width: 8, Height: 8})
			pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
		})
		confPass(t, enc, &wgpu.RenderPassDescriptor{
			ColorAttachments: []wgpu.RenderPassColorAttachment{confColor(view, gputypes.LoadOpLoad, confBlack)},
		}, func(pass *wgpu.RenderPassEncoder) {
			pass.SetPipeline(p)
			pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
		})
		submit(t, device, enc)
		img := confRead(t, device, target, 0, 0, confSize, confSize)
		confExpect(t, "inside old scissor", img, confSize, 4, 4, confWhite)
		confExpect(t, "outside old scissor", img, confSize, 40, 40, confWhite)
	})
}

// TestConformanceDepthBiasViewportRange draws at depth 0.5 of a viewport
// whose depth range is 0.2..0.8, with a constant bias worth 0.2 or 0.4.
// WebGPU clamps the fragment depth to the viewport's depth range, so a bias
// that takes it past an end writes that end (the CTS's depth_clamp_and_clip:
// "Depth written to the depth attachment should always be in the range of
// the viewport depth"). Vulkan without depthClampEnable wrote 0.9 and 0.1.
//
// GL and Metal write them too. GL clamps to the depth range only under
// GL_DEPTH_CLAMP, and Metal only under MTLDepthClipModeClamp; both also turn
// depth clipping off, and neither can keep one without the other. Those
// backends are skipped.
func TestConformanceDepthBiasViewportRange(t *testing.T) {
	forEachDynamicOffsetDevice(t, 0, func(t *testing.T, b overrideBackend, device *wgpu.Device) {
		switch b.backend {
		case gputypes.BackendGL:
			t.Skip("GL clamps depth to the depth range only with GL_DEPTH_CLAMP, which disables clipping")
		case gputypes.BackendMetal:
			t.Skip("Metal clamps depth only with MTLDepthClipModeClamp, which disables clipping")
		}
		for _, tc := range []struct {
			name string
			bias int32
			want float64
		}{
			{"inside the range", 13107, 0.7},
			{"past the far end", 26214, 0.8},
			{"past the near end", -26214, 0.2},
		} {
			t.Run(tc.name, func(t *testing.T) {
				depth := confTexture(t, device, confTexDesc{format: gputypes.TextureFormatDepth16Unorm,
					usage: wgpu.TextureUsageRenderAttachment | wgpu.TextureUsageCopySrc})
				view := confView(t, device, depth, nil)
				p := confPipeline(t, device, confShader, "vs_full", "", 0, func(d *wgpu.RenderPipelineDescriptor) {
					d.DepthStencil = &wgpu.DepthStencilState{
						Format: gputypes.TextureFormatDepth16Unorm, DepthWriteEnabled: true,
						DepthCompare: gputypes.CompareFunctionAlways,
						StencilFront: wgpu.StencilFaceState{Compare: gputypes.CompareFunctionAlways},
						StencilBack:  wgpu.StencilFaceState{Compare: gputypes.CompareFunctionAlways},
						DepthBias:    tc.bias,
					}
				})
				enc := newEncoder(t, device)
				confPass(t, enc, &wgpu.RenderPassDescriptor{
					DepthStencilAttachment: &wgpu.RenderPassDepthStencilAttachment{
						View: view, DepthLoadOp: gputypes.LoadOpClear, DepthStoreOp: gputypes.StoreOpStore, DepthClearValue: 1,
					},
				}, func(pass *wgpu.RenderPassEncoder) {
					pass.SetViewport(gputypes.Viewport{Width: confSize, Height: confSize, MinDepth: 0.2, MaxDepth: 0.8})
					pass.SetPipeline(p)
					pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
				})
				submit(t, device, enc)
				raw := confReadAspect(t, device, depth, 0, 0, confSize, confSize, 2, gputypes.TextureAspectDepthOnly)
				got := float64(binary.LittleEndian.Uint16(raw[(32*confSize+32)*2:])) / 65535
				if math.Abs(got-tc.want) > 0.01 {
					t.Errorf("depth = %.4f, want %.4f", got, tc.want)
				}
			})
		}
	})
}

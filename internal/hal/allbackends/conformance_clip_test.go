// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !android && !(js && wasm) && !rust

package allbackends_test

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
)

const confFarShader = `
@vertex
fn vs_far(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(p[i], 2.0, 1.0); // beyond the far plane
}
@fragment fn fs_white() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 1.0, 1.0, 1.0); }
`

// TestConformanceUnclippedDepth: with the depth-clip-control feature and
// primitive.unclippedDepth, a primitive beyond the far plane is not clipped
// (its depth is clamped to the viewport depth range). Without it, it is.
func TestConformanceUnclippedDepth(t *testing.T) {
	forEachOverrideBackendFeatures(t, 0, gputypes.Features(gputypes.FeatureDepthClipControl), func(t *testing.T, device *wgpu.Device) {
		confSkipMetal(t, "offers depth-clip-control and does not set the depth clip mode")
		draw := func(unclipped bool) [4]byte {
			target := confTexture(t, device, confTexDesc{})
			view := confView(t, device, target, nil)
			p := confPipeline(t, device, confFarShader, "vs_far", "fs_white", 1, func(d *wgpu.RenderPipelineDescriptor) {
				d.Primitive.UnclippedDepth = unclipped
			})
			enc := newEncoder(t, device)
			confPass(t, enc, &wgpu.RenderPassDescriptor{
				ColorAttachments: []wgpu.RenderPassColorAttachment{confColor(view, gputypes.LoadOpClear, confBlack)},
			}, func(pass *wgpu.RenderPassEncoder) {
				pass.SetPipeline(p)
				pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
			})
			submit(t, device, enc)
			return confPx(confRead(t, device, target, 0, 0, confSize, confSize), confSize, 20, 20)
		}
		if got := draw(false); !confNear(got, [4]byte{0, 0, 0, 255}, 2) {
			t.Errorf("clipped depth: %v, want the clear value", got)
		}
		if !device.Features().Contains(gputypes.FeatureDepthClipControl) {
			t.Skip("no depth-clip-control")
		}
		if got := draw(true); !confNear(got, confWhite, 2) {
			t.Errorf("unclippedDepth with depth-clip-control enabled: %v, want %v", got, confWhite)
		}
	})
}

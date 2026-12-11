// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !(js && wasm)

package software

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/hal"
)

// A pipeline with a vertex module whose vertex stage cannot run draws
// nothing. It used to fall through to the paths for a pipeline without a
// vertex module: with a texture bound, a fullscreen blit of it; with vertex
// buffer 0 bound, its bytes read as positions.
func TestAVertexStageThatCannotRunDrawsNothing(t *testing.T) {
	const wgsl = `
@vertex fn vs_main(@location(0) p: vec2f) -> @builtin(position) vec4f { return vec4f(p, 0.0, 1.0); }
@fragment fn fs_main() -> @location(0) vec4f { return vec4f(1.0, 0.0, 0.0, 1.0); }
`
	for _, bind := range []string{"texture", "vertex buffer"} {
		t.Run(bind, func(t *testing.T) {
			dev, _, cleanup := createSoftwareDevice(t)
			defer cleanup()

			module, err := dev.CreateShaderModule(&hal.ShaderModuleDescriptor{Source: hal.ShaderSource{WGSL: wgsl}})
			if err != nil {
				t.Fatalf("CreateShaderModule: %v", err)
			}
			// The entry point does not exist, so the vertex stage cannot
			// run although the module parsed.
			pipeline, err := dev.CreateRenderPipeline(&hal.RenderPipelineDescriptor{
				Vertex: hal.VertexState{Module: module, EntryPoint: "missing", Buffers: []gputypes.VertexBufferLayout{{
					ArrayStride: 8,
					Attributes:  []gputypes.VertexAttribute{{Format: gputypes.VertexFormatFloat32x2, ShaderLocation: 0}},
				}}},
				Primitive: gputypes.PrimitiveState{Topology: gputypes.PrimitiveTopologyTriangleList},
				Fragment: &hal.FragmentState{Module: module, EntryPoint: "fs_main", Targets: []gputypes.ColorTargetState{
					{Format: gputypes.TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll},
				}},
			})
			if err != nil {
				t.Fatalf("CreateRenderPipeline: %v", err)
			}
			defer dev.DestroyRenderPipeline(pipeline)

			dstTex, _ := dev.CreateTexture(&hal.TextureDescriptor{
				Size:   hal.Extent3D{Width: 2, Height: 2, DepthOrArrayLayers: 1},
				Format: gputypes.TextureFormatRGBA8Unorm, Usage: gputypes.TextureUsageRenderAttachment,
			})
			defer dev.DestroyTexture(dstTex)
			dstView, _ := dev.CreateTextureView(dstTex, &hal.TextureViewDescriptor{})
			defer dev.DestroyTextureView(dstView)

			enc, _ := dev.CreateCommandEncoder(&hal.CommandEncoderDescriptor{})
			pass := enc.BeginRenderPass(&hal.RenderPassDescriptor{
				ColorAttachments: []hal.RenderPassColorAttachment{{
					View: dstView, LoadOp: gputypes.LoadOpClear, ClearValue: gputypes.Color{B: 1, A: 1},
				}},
			})
			pass.SetPipeline(pipeline)
			switch bind {
			case "texture":
				srcTex, _ := dev.CreateTexture(&hal.TextureDescriptor{
					Size:   hal.Extent3D{Width: 2, Height: 2, DepthOrArrayLayers: 1},
					Format: gputypes.TextureFormatRGBA8Unorm,
				})
				defer dev.DestroyTexture(srcTex)
				srcTex.(*Texture).Clear(gputypes.Color{G: 1, A: 1})
				srcView, _ := dev.CreateTextureView(srcTex, &hal.TextureViewDescriptor{})
				defer dev.DestroyTextureView(srcView)
				bg, _ := dev.CreateBindGroup(&hal.BindGroupDescriptor{Entries: []gputypes.BindGroupEntry{
					{Binding: 0, Resource: gputypes.TextureViewBinding{TextureView: srcView.NativeHandle()}},
				}})
				defer dev.DestroyBindGroup(bg)
				pass.SetBindGroup(0, bg, nil)
			case "vertex buffer":
				// A triangle that covers the whole target.
				corners := []float32{-1, -1, 3, -1, -1, 3}
				data := make([]byte, 4*len(corners))
				for i, v := range corners {
					binary.LittleEndian.PutUint32(data[4*i:], math.Float32bits(v))
				}
				vb, err := dev.CreateBuffer(&hal.BufferDescriptor{Size: uint64(len(data)), Usage: gputypes.BufferUsageVertex})
				if err != nil {
					t.Fatalf("CreateBuffer: %v", err)
				}
				defer dev.DestroyBuffer(vb)
				copy(vb.(*Buffer).data, data)
				pass.SetVertexBuffer(0, vb, 0)
			}
			pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
			pass.End()
			submit(t, enc)

			data := dstTex.(*Texture).GetData()
			for i := 0; i < len(data); i += 4 {
				if data[i] != 0 || data[i+1] != 0 || data[i+2] != 255 || data[i+3] != 255 {
					t.Fatalf("pixel %d = %v, want the clear color (0,0,255,255)", i/4, data[i:i+4])
				}
			}
		})
	}
}

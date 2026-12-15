//go:build integration && darwin && !rust

package metal_test

import (
	"context"
	"testing"
	"time"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
)

// The point lies on the center of pixel (8, 8) of a 16×16 target.
const metalPointShader = `
@vertex fn vs() -> @builtin(position) vec4<f32> {
    return vec4<f32>(0.0625, -0.0625, 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0, 1.0, 0.0, 1.0);
}
`

// TestMetalPointListDrawsOnePixel draws one point: WebGPU points are one
// pixel, and Metal leaves their size undefined unless the vertex function
// writes it.
func TestMetalPointListDrawsOnePixel(t *testing.T) {
	const size, bytesPerRow = 16, 256
	instance, err := wgpu.CreateInstance(&wgpu.InstanceDescriptor{Backends: wgpu.BackendsMetal})
	requirePointOperation(t, err)
	defer instance.Release()
	adapter, err := instance.RequestAdapter(nil)
	if err != nil {
		t.Skipf("Metal adapter unavailable: %v", err)
	}
	defer adapter.Release()
	if info := adapter.Info(); info.Backend != gputypes.BackendMetal {
		t.Skipf("native Metal adapter unavailable: %+v", info)
	}
	device, err := adapter.RequestDevice(nil)
	requirePointOperation(t, err)
	defer device.Release()

	extent := wgpu.Extent3D{Width: size, Height: size, DepthOrArrayLayers: 1}
	target, err := device.CreateTexture(&wgpu.TextureDescriptor{
		Size: extent, MipLevelCount: 1, SampleCount: 1,
		Dimension: gputypes.TextureDimension2D, Format: gputypes.TextureFormatRGBA8Unorm,
		Usage: gputypes.TextureUsageRenderAttachment | gputypes.TextureUsageCopySrc,
	})
	requirePointOperation(t, err)
	defer target.Release()
	view, err := device.CreateTextureView(target, nil)
	requirePointOperation(t, err)
	defer view.Release()
	staging, err := device.CreateBuffer(&wgpu.BufferDescriptor{
		Size: bytesPerRow * size, Usage: wgpu.BufferUsageCopyDst | wgpu.BufferUsageMapRead,
	})
	requirePointOperation(t, err)
	defer staging.Release()
	module, err := device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{WGSL: metalPointShader})
	requirePointOperation(t, err)
	defer module.Release()
	layout, err := device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{})
	requirePointOperation(t, err)
	defer layout.Release()
	pipeline, err := device.CreateRenderPipeline(&wgpu.RenderPipelineDescriptor{
		Layout:    layout,
		Vertex:    wgpu.VertexState{Module: module, EntryPoint: "vs"},
		Primitive: gputypes.PrimitiveState{Topology: gputypes.PrimitiveTopologyPointList},
		Fragment: &wgpu.FragmentState{
			Module: module, EntryPoint: "fs",
			Targets: []gputypes.ColorTargetState{{
				Format: gputypes.TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll,
			}},
		},
	})
	requirePointOperation(t, err)
	defer pipeline.Release()

	encoder, err := device.CreateCommandEncoder(&wgpu.CommandEncoderDescriptor{})
	requirePointOperation(t, err)
	pass, err := encoder.BeginRenderPass(&wgpu.RenderPassDescriptor{
		ColorAttachments: []wgpu.RenderPassColorAttachment{{
			View: view, LoadOp: gputypes.LoadOpClear, StoreOp: gputypes.StoreOpStore,
		}},
	})
	requirePointOperation(t, err)
	pass.SetPipeline(pipeline)
	pass.Draw(gputypes.DrawArgs{VertexCount: 1, InstanceCount: 1})
	requirePointOperation(t, pass.End())
	encoder.CopyTextureToBuffer(target, staging, []wgpu.BufferTextureCopy{{
		BufferLayout: wgpu.ImageDataLayout{BytesPerRow: bytesPerRow, RowsPerImage: size},
		TextureBase:  wgpu.ImageCopyTexture{Texture: target},
		Size:         extent,
	}})
	commands, err := encoder.Finish()
	requirePointOperation(t, err)
	defer commands.Release()
	_, err = device.Queue().Submit(commands)
	requirePointOperation(t, err)

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	requirePointOperation(t, staging.Map(ctx, wgpu.MapModeRead, 0, bytesPerRow*size))
	mapped, err := staging.MappedRange(0, bytesPerRow*size)
	requirePointOperation(t, err)
	pixels := mapped.Bytes()
	var lit [][2]int
	for y := range size {
		for x := range size {
			if pixels[y*bytesPerRow+x*4+1] > 200 {
				lit = append(lit, [2]int{x, y})
			}
		}
	}
	requirePointOperation(t, staging.Unmap())
	if len(lit) != 1 || lit[0] != [2]int{8, 8} {
		t.Fatalf("lit pixels %v, want only (8, 8)", lit)
	}
}

func requirePointOperation(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

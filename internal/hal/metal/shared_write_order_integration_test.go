//go:build integration && darwin && !rust

package metal_test

import (
	"bytes"
	"context"
	"testing"
	"time"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
)

// TestMetalWriteTextureAfterClear clears a texture in a render pass, writes
// it through the queue right after the submit, and reads it back: the write
// must land after the clear, as WebGPU orders queue operations.
func TestMetalWriteTextureAfterClear(t *testing.T) {
	const size, bytesPerRow = 64, 256
	instance, err := wgpu.CreateInstance(&wgpu.InstanceDescriptor{Backends: wgpu.BackendsMetal})
	requireWriteOrder(t, err)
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
	requireWriteOrder(t, err)
	defer device.Release()

	extent := wgpu.Extent3D{Width: size, Height: size, DepthOrArrayLayers: 1}
	tex, err := device.CreateTexture(&wgpu.TextureDescriptor{
		Size: extent, MipLevelCount: 1, SampleCount: 1,
		Dimension: gputypes.TextureDimension2D, Format: gputypes.TextureFormatRGBA8Unorm,
		Usage: gputypes.TextureUsageRenderAttachment | gputypes.TextureUsageCopySrc |
			gputypes.TextureUsageCopyDst | gputypes.TextureUsageTextureBinding,
	})
	requireWriteOrder(t, err)
	defer tex.Release()
	view, err := device.CreateTextureView(tex, nil)
	requireWriteOrder(t, err)
	defer view.Release()

	encoder, err := device.CreateCommandEncoder(&wgpu.CommandEncoderDescriptor{})
	requireWriteOrder(t, err)
	pass, err := encoder.BeginRenderPass(&wgpu.RenderPassDescriptor{
		ColorAttachments: []wgpu.RenderPassColorAttachment{{
			View: view, LoadOp: gputypes.LoadOpClear, StoreOp: gputypes.StoreOpStore,
		}},
	})
	requireWriteOrder(t, err)
	requireWriteOrder(t, pass.End())
	commands, err := encoder.Finish()
	requireWriteOrder(t, err)
	defer commands.Release()
	_, err = device.Queue().Submit(commands)
	requireWriteOrder(t, err)

	want := make([]byte, bytesPerRow*size)
	for i := range want {
		want[i] = byte(i%251 + 1)
	}
	requireWriteOrder(t, device.Queue().WriteTexture(&wgpu.ImageCopyTexture{Texture: tex}, want,
		&wgpu.ImageDataLayout{BytesPerRow: bytesPerRow, RowsPerImage: size}, &extent))

	staging, err := device.CreateBuffer(&wgpu.BufferDescriptor{
		Size: bytesPerRow * size, Usage: wgpu.BufferUsageCopyDst | wgpu.BufferUsageMapRead,
	})
	requireWriteOrder(t, err)
	defer staging.Release()
	encoder, err = device.CreateCommandEncoder(&wgpu.CommandEncoderDescriptor{})
	requireWriteOrder(t, err)
	encoder.CopyTextureToBuffer(tex, staging, []wgpu.BufferTextureCopy{{
		BufferLayout: wgpu.ImageDataLayout{BytesPerRow: bytesPerRow, RowsPerImage: size},
		TextureBase:  wgpu.ImageCopyTexture{Texture: tex},
		Size:         extent,
	}})
	readback, err := encoder.Finish()
	requireWriteOrder(t, err)
	defer readback.Release()
	_, err = device.Queue().Submit(readback)
	requireWriteOrder(t, err)

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	requireWriteOrder(t, staging.Map(ctx, wgpu.MapModeRead, 0, bytesPerRow*size))
	mapped, err := staging.MappedRange(0, bytesPerRow*size)
	requireWriteOrder(t, err)
	got := bytes.Clone(mapped.Bytes())
	requireWriteOrder(t, staging.Unmap())
	if !bytes.Equal(got, want) {
		t.Fatalf("read back %v..., want %v...", got[:8], want[:8])
	}
}
func requireWriteOrder(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

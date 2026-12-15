// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build integration && linux && !(js && wasm) && wgpu_gles_force_es

package gles

import (
	"testing"
	"unsafe"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/hal"
)

// TestESTextureCopyReachesGLBuffer copies a texture into a buffer that is not
// mappable and that buffer on into a mappable one. CopyTextureToBuffer wrote
// only the destination's CPU shadow, so the buffer-to-buffer copy, which reads
// the GL buffer, copied zeros.
func TestESTextureCopyReachesGLBuffer(t *testing.T) {
	_, dev, queue := openForcedESDevice(t)

	tex, err := dev.CreateTexture(&hal.TextureDescriptor{
		Label: "src", Size: hal.Extent3D{Width: 2, Height: 2, DepthOrArrayLayers: 1},
		MipLevelCount: 1, SampleCount: 1, Dimension: gputypes.TextureDimension2D,
		Format: gputypes.TextureFormatRGBA8Unorm,
		Usage:  gputypes.TextureUsageCopySrc | gputypes.TextureUsageCopyDst,
	})
	if err != nil {
		t.Fatalf("CreateTexture: %v", err)
	}
	t.Cleanup(func() { dev.DestroyTexture(tex) })
	texels := []byte{10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160}
	if err := queue.WriteTexture(&hal.ImageCopyTexture{Texture: tex, Aspect: gputypes.TextureAspectAll}, texels,
		&hal.ImageDataLayout{BytesPerRow: 8, RowsPerImage: 2}, &hal.Extent3D{Width: 2, Height: 2, DepthOrArrayLayers: 1}); err != nil {
		t.Fatalf("WriteTexture: %v", err)
	}
	mid, err := dev.CreateBuffer(&hal.BufferDescriptor{Label: "mid", Size: 512, Usage: gputypes.BufferUsageCopySrc | gputypes.BufferUsageCopyDst})
	if err != nil {
		t.Fatalf("CreateBuffer: %v", err)
	}
	t.Cleanup(func() { dev.DestroyBuffer(mid) })
	staging, err := dev.CreateBuffer(&hal.BufferDescriptor{Label: "staging", Size: 512, Usage: gputypes.BufferUsageCopyDst | gputypes.BufferUsageMapRead})
	if err != nil {
		t.Fatalf("CreateBuffer: %v", err)
	}
	t.Cleanup(func() { dev.DestroyBuffer(staging) })

	enc, err := dev.CreateCommandEncoder(&hal.CommandEncoderDescriptor{Label: "copy"})
	if err != nil {
		t.Fatalf("CreateCommandEncoder: %v", err)
	}
	if err := enc.BeginEncoding("copy"); err != nil {
		t.Fatalf("BeginEncoding: %v", err)
	}
	enc.CopyTextureToBuffer(tex, mid, []hal.BufferTextureCopy{{
		TextureBase:  hal.ImageCopyTexture{Texture: tex, Aspect: gputypes.TextureAspectAll},
		BufferLayout: hal.ImageDataLayout{BytesPerRow: 256, RowsPerImage: 2},
		Size:         hal.Extent3D{Width: 2, Height: 2, DepthOrArrayLayers: 1},
	}})
	enc.CopyBufferToBuffer(mid, staging, []hal.BufferCopy{{Size: 512}})
	cmd, err := enc.EndEncoding()
	if err != nil {
		t.Fatalf("EndEncoding: %v", err)
	}
	if _, err := queue.Submit([]hal.CommandBuffer{cmd}); err != nil {
		t.Fatalf("Submit: %v", err)
	}
	if err := dev.WaitIdle(); err != nil {
		t.Fatalf("WaitIdle: %v", err)
	}
	m, err := dev.MapBuffer(staging, 0, 512)
	if err != nil {
		t.Fatalf("MapBuffer: %v", err)
	}
	out := make([]byte, 512)
	copy(out, unsafe.Slice((*byte)(m.Ptr), len(out)))
	if err := dev.UnmapBuffer(staging); err != nil {
		t.Fatalf("UnmapBuffer: %v", err)
	}
	if got := string(out[:8]) + string(out[256:264]); got != string(texels) {
		t.Fatalf("rows % x / % x, want % x", out[:8], out[256:264], texels)
	}
}

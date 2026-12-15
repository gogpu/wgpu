// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build integration && linux && !(js && wasm) && wgpu_gles_force_es

package gles

import (
	"bytes"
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
	c := newTextureCopy(t)
	out := c.copy(t, nil)
	if got := string(out[:8]) + string(out[256:264]); got != string(c.texels) {
		t.Fatalf("rows % x / % x, want % x", out[:8], out[256:264], c.texels)
	}
}

// TestESTextureCopyKeepsRowPadding writes the padding after the first row of
// a texture copied into a buffer, then copies the texture again. The copy
// writes the texel blocks only (WebGPU's copyTextureToBuffer), so the padding
// keeps what was written into it.
func TestESTextureCopyKeepsRowPadding(t *testing.T) {
	c := newTextureCopy(t)
	c.copy(t, nil)
	pad := []byte{0xaa, 0xbb, 0xcc, 0xdd}
	out := c.copy(t, func() {
		if err := c.queue.WriteBuffer(c.mid, 8, pad); err != nil {
			t.Fatalf("WriteBuffer: %v", err)
		}
	})
	if got := string(out[:8]) + string(out[256:264]); got != string(c.texels) {
		t.Fatalf("rows % x / % x, want % x", out[:8], out[256:264], c.texels)
	}
	if !bytes.Equal(out[8:12], pad) {
		t.Fatalf("padding % x, want % x", out[8:12], pad)
	}
}

// A textureCopy is a 2×2 RGBA8 texture, a 512-byte buffer it is copied into
// with rows 256 bytes apart, and a mappable buffer that buffer is copied into.
type textureCopy struct {
	dev          hal.Device
	queue        hal.Queue
	tex          hal.Texture
	mid, staging hal.Buffer
	texels       []byte
}

func newTextureCopy(t *testing.T) *textureCopy {
	_, dev, queue := openForcedESDevice(t)
	c := &textureCopy{dev: dev, queue: queue, texels: []byte{10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160}}
	var err error
	c.tex, err = dev.CreateTexture(&hal.TextureDescriptor{
		Label: "src", Size: hal.Extent3D{Width: 2, Height: 2, DepthOrArrayLayers: 1},
		MipLevelCount: 1, SampleCount: 1, Dimension: gputypes.TextureDimension2D,
		Format: gputypes.TextureFormatRGBA8Unorm,
		Usage:  gputypes.TextureUsageCopySrc | gputypes.TextureUsageCopyDst,
	})
	if err != nil {
		t.Fatalf("CreateTexture: %v", err)
	}
	t.Cleanup(func() { dev.DestroyTexture(c.tex) })
	if err := queue.WriteTexture(&hal.ImageCopyTexture{Texture: c.tex, Aspect: gputypes.TextureAspectAll}, c.texels,
		&hal.ImageDataLayout{BytesPerRow: 8, RowsPerImage: 2}, &hal.Extent3D{Width: 2, Height: 2, DepthOrArrayLayers: 1}); err != nil {
		t.Fatalf("WriteTexture: %v", err)
	}
	c.mid, err = dev.CreateBuffer(&hal.BufferDescriptor{Label: "mid", Size: 512, Usage: gputypes.BufferUsageCopySrc | gputypes.BufferUsageCopyDst})
	if err != nil {
		t.Fatalf("CreateBuffer: %v", err)
	}
	t.Cleanup(func() { dev.DestroyBuffer(c.mid) })
	c.staging, err = dev.CreateBuffer(&hal.BufferDescriptor{Label: "staging", Size: 512, Usage: gputypes.BufferUsageCopyDst | gputypes.BufferUsageMapRead})
	if err != nil {
		t.Fatalf("CreateBuffer: %v", err)
	}
	t.Cleanup(func() { dev.DestroyBuffer(c.staging) })
	return c
}

// copy runs before, if not nil, then copies the texture into mid and mid into
// staging, and gives staging's bytes.
func (c *textureCopy) copy(t *testing.T, before func()) []byte {
	if before != nil {
		before()
	}
	enc, err := c.dev.CreateCommandEncoder(&hal.CommandEncoderDescriptor{Label: "copy"})
	if err != nil {
		t.Fatalf("CreateCommandEncoder: %v", err)
	}
	if err := enc.BeginEncoding("copy"); err != nil {
		t.Fatalf("BeginEncoding: %v", err)
	}
	enc.CopyTextureToBuffer(c.tex, c.mid, []hal.BufferTextureCopy{{
		TextureBase:  hal.ImageCopyTexture{Texture: c.tex, Aspect: gputypes.TextureAspectAll},
		BufferLayout: hal.ImageDataLayout{BytesPerRow: 256, RowsPerImage: 2},
		Size:         hal.Extent3D{Width: 2, Height: 2, DepthOrArrayLayers: 1},
	}})
	enc.CopyBufferToBuffer(c.mid, c.staging, []hal.BufferCopy{{Size: 512}})
	cmd, err := enc.EndEncoding()
	if err != nil {
		t.Fatalf("EndEncoding: %v", err)
	}
	if _, err := c.queue.Submit([]hal.CommandBuffer{cmd}); err != nil {
		t.Fatalf("Submit: %v", err)
	}
	if err := c.dev.WaitIdle(); err != nil {
		t.Fatalf("WaitIdle: %v", err)
	}
	m, err := c.dev.MapBuffer(c.staging, 0, 512)
	if err != nil {
		t.Fatalf("MapBuffer: %v", err)
	}
	out := make([]byte, 512)
	copy(out, unsafe.Slice((*byte)(m.Ptr), len(out)))
	if err := c.dev.UnmapBuffer(c.staging); err != nil {
		t.Fatalf("UnmapBuffer: %v", err)
	}
	return out
}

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

// copyBenchRig is the noop device and the resources the encoder copy
// benchmarks record against: one staging buffer, four destination buffers and
// four destination textures.
type copyBenchRig struct {
	device   *wgpu.Device
	queue    *wgpu.Queue
	staging  *wgpu.Buffer
	buffers  [4]*wgpu.Buffer
	textures [4]*wgpu.Texture
}

func newCopyBenchRig(b *testing.B) *copyBenchRig {
	b.Helper()
	device, queue, cleanup, err := wgputest.NewNoopDevice()
	if err != nil {
		b.Fatalf("wgputest.NewNoopDevice: %v", err)
	}
	b.Cleanup(cleanup)
	rig := &copyBenchRig{device: device, queue: queue}
	newBuffer := func(usage gputypes.BufferUsage) *wgpu.Buffer {
		buf, err := device.CreateBuffer(&wgpu.BufferDescriptor{Label: "bench", Size: 4096, Usage: usage})
		if err != nil {
			b.Fatalf("CreateBuffer: %v", err)
		}
		b.Cleanup(buf.Release)
		return buf
	}
	rig.staging = newBuffer(wgpu.BufferUsageCopySrc)
	for i := range rig.buffers {
		rig.buffers[i] = newBuffer(wgpu.BufferUsageCopyDst | wgpu.BufferUsageVertex)
	}
	for i := range rig.textures {
		tex, err := device.CreateTexture(&wgpu.TextureDescriptor{
			Label:         "bench",
			Size:          wgpu.Extent3D{Width: 16, Height: 16, DepthOrArrayLayers: 1},
			MipLevelCount: 1,
			SampleCount:   1,
			Dimension:     wgpu.TextureDimension2D,
			Format:        gputypes.TextureFormatRGBA8Unorm,
			Usage:         wgpu.TextureUsageCopyDst | wgpu.TextureUsageTextureBinding,
		})
		if err != nil {
			b.Fatalf("CreateTexture: %v", err)
		}
		b.Cleanup(tex.Release)
		rig.textures[i] = tex
	}
	return rig
}

// frame encodes one command buffer with record and submits it.
func (r *copyBenchRig) frame(b *testing.B, record func(enc *wgpu.CommandEncoder)) {
	enc, err := r.device.CreateCommandEncoder(nil)
	if err != nil {
		b.Fatalf("CreateCommandEncoder: %v", err)
	}
	record(enc)
	cmd, err := enc.Finish()
	if err != nil {
		b.Fatalf("Finish: %v", err)
	}
	if _, err := r.queue.Submit(cmd); err != nil {
		b.Fatalf("Submit: %v", err)
	}
}

// BenchmarkEncoderCopyBufferToBuffer measures a frame of 50 buffer-to-buffer
// copies from one staging buffer into four destinations: encoder creation,
// the copies, Finish and Submit on the noop backend.
func BenchmarkEncoderCopyBufferToBuffer(b *testing.B) {
	rig := newCopyBenchRig(b)
	record := func(enc *wgpu.CommandEncoder) {
		for i := 0; i < 50; i++ {
			enc.CopyBufferToBuffer(rig.staging, uint64(i%16)*64, rig.buffers[i%4], uint64(i%16)*64, 64)
		}
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		rig.frame(b, record)
	}
}

// BenchmarkEncoderCopyAndClearBuffer measures a frame of 20 buffer-to-buffer
// copies interleaved with 20 buffer clears.
func BenchmarkEncoderCopyAndClearBuffer(b *testing.B) {
	rig := newCopyBenchRig(b)
	record := func(enc *wgpu.CommandEncoder) {
		for i := 0; i < 20; i++ {
			enc.ClearBuffer(rig.buffers[i%4], 0, 256)
			enc.CopyBufferToBuffer(rig.staging, 0, rig.buffers[(i+1)%4], 256, 256)
		}
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		rig.frame(b, record)
	}
}

// BenchmarkEncoderCopyBufferToTexture measures a frame of 20 buffer-to-texture
// uploads of one region each into four textures.
func BenchmarkEncoderCopyBufferToTexture(b *testing.B) {
	rig := newCopyBenchRig(b)
	regions := make([][]wgpu.BufferTextureCopy, len(rig.textures))
	for i, tex := range rig.textures {
		regions[i] = []wgpu.BufferTextureCopy{{
			BufferLayout: wgpu.ImageDataLayout{BytesPerRow: 256, RowsPerImage: 4},
			TextureBase:  wgpu.ImageCopyTexture{Texture: tex, Aspect: gputypes.TextureAspectAll},
			Size:         wgpu.Extent3D{Width: 16, Height: 4, DepthOrArrayLayers: 1},
		}}
	}
	record := func(enc *wgpu.CommandEncoder) {
		for i := 0; i < 20; i++ {
			enc.CopyBufferToTexture(rig.staging, rig.textures[i%4], regions[i%4])
		}
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		rig.frame(b, record)
	}
}

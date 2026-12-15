// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !android && !(js && wasm) && !rust

package allbackends_test

import (
	"bytes"
	"testing"

	"github.com/gogpu/wgpu"
)

// TestConformanceClearBuffer: WebGPU GPUCommandEncoder.clearBuffer sets the bytes of
// the range to 0.
func TestConformanceClearBuffer(t *testing.T) {
	forEachOverrideBackend(t, 0, func(t *testing.T, device *wgpu.Device) {
		buf := newPublicBuffer(t, device, 32, wgpu.BufferUsageCopySrc|wgpu.BufferUsageCopyDst)
		staging := newPublicBuffer(t, device, 32, wgpu.BufferUsageMapRead|wgpu.BufferUsageCopyDst)
		if err := device.Queue().WriteBuffer(buf, 0, bytes.Repeat([]byte{0xAB}, 32)); err != nil {
			t.Fatal(err)
		}
		enc := newEncoder(t, device)
		enc.ClearBuffer(buf, 8, 16)
		enc.CopyBufferToBuffer(buf, 0, staging, 0, 32)
		submit(t, device, enc)
		got := mapStaging(t, staging, 32)
		want := bytes.Repeat([]byte{0xAB}, 32)
		for i := 8; i < 24; i++ {
			want[i] = 0
		}
		if !bytes.Equal(got, want) {
			t.Errorf("after ClearBuffer(8, 16):\n got  %x\n want %x", got, want)
		}
	})
}

// confPattern is a w x h RGBA8 image whose texels differ by position and seed.
func confPattern(w, h uint32, seed byte) []byte {
	out := make([]byte, 0, w*h*4)
	for y := range h {
		for x := range w {
			out = append(out, byte(x), byte(y), seed, 255)
		}
	}
	return out
}

func confUpload(t *testing.T, device *wgpu.Device, tex *wgpu.Texture, mip, layer, w, h uint32, data []byte) {
	t.Helper()
	size := wgpu.Extent3D{Width: w, Height: h, DepthOrArrayLayers: 1}
	if err := device.Queue().WriteTexture(&wgpu.ImageCopyTexture{Texture: tex, MipLevel: mip, Origin: wgpu.Origin3D{Z: layer}},
		data, &wgpu.ImageDataLayout{BytesPerRow: w * 4, RowsPerImage: h}, &size); err != nil {
		t.Fatalf("WriteTexture: %v", err)
	}
}

// TestConformanceTextureToTextureLayers: copyTextureToTexture copies the layers
// origin.z .. origin.z+depthOrArrayLayers of a 2D array texture.
func TestConformanceTextureToTextureLayers(t *testing.T) {
	forEachOverrideBackend(t, 0, func(t *testing.T, device *wgpu.Device) {
		const w, h = 64, 4
		src := confTexture(t, device, confTexDesc{w: w, h: h, layers: 3})
		dst := confTexture(t, device, confTexDesc{w: w, h: h, layers: 3})
		for l := range uint32(3) {
			confUpload(t, device, src, 0, l, w, h, confPattern(w, h, byte(10+l)))
			confUpload(t, device, dst, 0, l, w, h, confPattern(w, h, byte(200+l)))
		}
		enc := newEncoder(t, device)
		enc.CopyTextureToTexture(src, dst, []wgpu.TextureCopy{{
			Source:      wgpu.ImageCopyTexture{Texture: src, Origin: wgpu.Origin3D{Z: 1}},
			Destination: wgpu.ImageCopyTexture{Texture: dst, Origin: wgpu.Origin3D{Z: 0}},
			Size:        wgpu.Extent3D{Width: w, Height: h, DepthOrArrayLayers: 2},
		}})
		submit(t, device, enc)
		for l, seed := range []byte{11, 12, 202} {
			got := confRead(t, device, dst, 0, uint32(l), w, h)
			if want := confPattern(w, h, seed); !bytes.Equal(got, want) {
				t.Errorf("dst layer %d: first texel %v, want %v", l, got[:4], want[:4])
			}
		}
	})
}

// TestConformanceTextureToTextureMipAndOffset copies a sub-rectangle between mip
// levels of plain 2D textures.
func TestConformanceTextureToTextureMipAndOffset(t *testing.T) {
	forEachOverrideBackend(t, 0, func(t *testing.T, device *wgpu.Device) {
		src := confTexture(t, device, confTexDesc{w: 64, h: 64, mips: 2})
		dst := confTexture(t, device, confTexDesc{w: 128, h: 128, mips: 2})
		confUpload(t, device, src, 1, 0, 32, 32, confPattern(32, 32, 7))
		confUpload(t, device, dst, 1, 0, 64, 64, confPattern(64, 64, 99))
		enc := newEncoder(t, device)
		enc.CopyTextureToTexture(src, dst, []wgpu.TextureCopy{{
			Source:      wgpu.ImageCopyTexture{Texture: src, MipLevel: 1, Origin: wgpu.Origin3D{X: 4, Y: 8}},
			Destination: wgpu.ImageCopyTexture{Texture: dst, MipLevel: 1, Origin: wgpu.Origin3D{X: 16, Y: 20}},
			Size:        wgpu.Extent3D{Width: 8, Height: 4, DepthOrArrayLayers: 1},
		}})
		submit(t, device, enc)
		got := confRead(t, device, dst, 1, 0, 64, 64)
		confExpect(t, "copied first", got, 64, 16, 20, [4]byte{4, 8, 7, 255})
		confExpect(t, "copied last", got, 64, 23, 23, [4]byte{11, 11, 7, 255})
		confExpect(t, "untouched", got, 64, 24, 24, [4]byte{24, 24, 99, 255})
		confExpect(t, "untouched", got, 64, 15, 20, [4]byte{15, 20, 99, 255})
	})
}

// TestConformanceTextureToBufferThenGPUUse: a buffer written by copyTextureToBuffer
// holds the texels for every later use, not only for mapping.
func TestConformanceTextureToBufferThenGPUUse(t *testing.T) {
	forEachOverrideBackend(t, 0, func(t *testing.T, device *wgpu.Device) {
		const w, h = 64, 4
		src := confTexture(t, device, confTexDesc{w: w, h: h})
		want := confPattern(w, h, 42)
		confUpload(t, device, src, 0, 0, w, h, want)
		region := func(tex *wgpu.Texture) []wgpu.BufferTextureCopy {
			return []wgpu.BufferTextureCopy{{
				BufferLayout: wgpu.ImageDataLayout{BytesPerRow: w * 4, RowsPerImage: h},
				TextureBase:  wgpu.ImageCopyTexture{Texture: tex},
				Size:         wgpu.Extent3D{Width: w, Height: h, DepthOrArrayLayers: 1},
			}}
		}
		t.Run("copyBufferToBuffer", func(t *testing.T) {
			mid := newPublicBuffer(t, device, w*h*4, wgpu.BufferUsageCopySrc|wgpu.BufferUsageCopyDst)
			staging := newPublicBuffer(t, device, w*h*4, wgpu.BufferUsageMapRead|wgpu.BufferUsageCopyDst)
			enc := newEncoder(t, device)
			enc.CopyTextureToBuffer(src, mid, region(src))
			enc.CopyBufferToBuffer(mid, 0, staging, 0, w*h*4)
			submit(t, device, enc)
			if got := mapStaging(t, staging, w*h*4); !bytes.Equal(got, want) {
				t.Errorf("texture -> buffer -> buffer: first texels %v, want %v", got[:8], want[:8])
			}
		})
		t.Run("copyBufferToTexture", func(t *testing.T) {
			mid := newPublicBuffer(t, device, w*h*4, wgpu.BufferUsageCopySrc|wgpu.BufferUsageCopyDst)
			dst := confTexture(t, device, confTexDesc{w: w, h: h})
			enc := newEncoder(t, device)
			enc.CopyTextureToBuffer(src, mid, region(src))
			enc.CopyBufferToTexture(mid, dst, region(dst))
			submit(t, device, enc)
			if got := confRead(t, device, dst, 0, 0, w, h); !bytes.Equal(got, want) {
				t.Errorf("texture -> buffer -> texture: first texels %v, want %v", got[:8], want[:8])
			}
		})
		t.Run("stagingReusedByBufferCopy", func(t *testing.T) {
			// The staging buffer first receives a texture copy and is mapped,
			// then receives a buffer copy: the second map must see the second copy.
			staging := newPublicBuffer(t, device, w*h*4, wgpu.BufferUsageMapRead|wgpu.BufferUsageCopyDst)
			enc := newEncoder(t, device)
			enc.CopyTextureToBuffer(src, staging, region(src))
			submit(t, device, enc)
			if got := mapStaging(t, staging, w*h*4); !bytes.Equal(got, want) {
				t.Fatalf("texture -> staging: first texels %v, want %v", got[:8], want[:8])
			}
			other := newPublicBuffer(t, device, w*h*4, wgpu.BufferUsageCopySrc|wgpu.BufferUsageCopyDst)
			second := bytes.Repeat([]byte{0x5A}, w*h*4)
			if err := device.Queue().WriteBuffer(other, 0, second); err != nil {
				t.Fatal(err)
			}
			enc = newEncoder(t, device)
			enc.CopyBufferToBuffer(other, 0, staging, 0, w*h*4)
			submit(t, device, enc)
			if got := mapStaging(t, staging, w*h*4); !bytes.Equal(got, second) {
				t.Errorf("buffer -> staging after a texture copy: first bytes %x, want %x", got[:8], second[:8])
			}
		})
	})
}

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !android && !(js && wasm) && !rust

package allbackends_test

import (
	"bytes"
	"fmt"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
)

// TestWriteTextureKeepsDrawnImages clears every layer of mip 0 of a 2D array
// texture in render passes, then writes one image of it with WriteTexture,
// and reads mip 0 back: the write must leave what the passes drew in the
// other images. Metal wrote a Shared texture with replaceRegion from the CPU;
// on the Apple Paravirtual GPU of GitHub's macOS runners that wiped what the
// GPU had drawn into the texture's other images.
func TestWriteTextureKeepsDrawnImages(t *testing.T) {
	targets := []struct {
		name       string
		mip, layer uint32
	}{
		{"mip1-layer0", 1, 0},
		{"mip0-layer3", 0, 3},
	}
	forEachOverrideBackend(t, 0, func(t *testing.T, device *wgpu.Device) {
		for _, tg := range targets {
			for _, wait := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s/wait=%v", tg.name, wait), func(t *testing.T) {
					writeDrawnTexture(t, device, tg.mip, tg.layer, wait)
				})
			}
		}
	})
}

const drawnLayers = 6

// drawnClear is the color the render pass clears layer z to.
func drawnClear(z uint32) []byte {
	return []byte{byte(40 * (z + 1)), 255 - byte(30*z), 128, 255}
}

// drawnWritten is the texel WriteTexture stores.
var drawnWritten = []byte{7, 9, 11, 255}

func writeDrawnTexture(t *testing.T, device *wgpu.Device, mip, layer uint32, wait bool) {
	t.Helper()
	tex, err := device.CreateTexture(&wgpu.TextureDescriptor{
		Label:         "drawn-then-written",
		Size:          wgpu.Extent3D{Width: layeredBaseSize, Height: layeredBaseSize, DepthOrArrayLayers: drawnLayers},
		MipLevelCount: 2,
		SampleCount:   1,
		Dimension:     gputypes.TextureDimension2D,
		Format:        gputypes.TextureFormatRGBA8Unorm,
		Usage:         wgpu.TextureUsageRenderAttachment | wgpu.TextureUsageCopyDst | wgpu.TextureUsageCopySrc | wgpu.TextureUsageTextureBinding,
	})
	if err != nil {
		t.Fatalf("CreateTexture: %v", err)
	}
	t.Cleanup(tex.Release)

	submitCopy(t, device, func(enc *wgpu.CommandEncoder) {
		for z := uint32(0); z < drawnLayers; z++ {
			view, err := device.CreateTextureView(tex, &wgpu.TextureViewDescriptor{
				Label: "drawn-layer", Dimension: gputypes.TextureViewDimension2D,
				MipLevelCount: 1, BaseArrayLayer: z, ArrayLayerCount: 1,
			})
			if err != nil {
				t.Fatalf("CreateTextureView: %v", err)
			}
			t.Cleanup(view.Release)
			c := drawnClear(z)
			pass, err := enc.BeginRenderPass(&wgpu.RenderPassDescriptor{
				ColorAttachments: []wgpu.RenderPassColorAttachment{{
					View: view, LoadOp: gputypes.LoadOpClear, StoreOp: gputypes.StoreOpStore,
					ClearValue: gputypes.Color{R: float64(c[0]) / 255, G: float64(c[1]) / 255, B: float64(c[2]) / 255, A: 1},
				}},
			})
			if err != nil {
				t.Fatalf("BeginRenderPass: %v", err)
			}
			if err := pass.End(); err != nil {
				t.Fatalf("End: %v", err)
			}
		}
	})
	full := wgpu.Extent3D{Width: layeredBaseSize, Height: layeredBaseSize, DepthOrArrayLayers: drawnLayers}
	if wait {
		// Reading it back waits until the passes are done.
		readLayered(t, device, tex, 0, 0, full)
	}

	w, h := uint32(layeredBaseSize>>mip), uint32(layeredBaseSize>>mip)
	img := make([]byte, layeredRowStride*h)
	for y := uint32(0); y < h; y++ {
		for x := uint32(0); x < w; x++ {
			copy(img[y*layeredRowStride+x*4:], drawnWritten)
		}
	}
	dst := wgpu.ImageCopyTexture{Texture: tex, MipLevel: mip, Origin: wgpu.Origin3D{Z: layer}}
	layout := wgpu.ImageDataLayout{BytesPerRow: layeredRowStride, RowsPerImage: h}
	if err := device.Queue().WriteTexture(&dst, img, &layout, &wgpu.Extent3D{Width: w, Height: h, DepthOrArrayLayers: 1}); err != nil {
		t.Fatalf("WriteTexture: %v", err)
	}

	got := readLayered(t, device, tex, 0, 0, full)
	bad := 0
	for z := uint32(0); z < drawnLayers; z++ {
		want := drawnClear(z)
		if mip == 0 && z == layer {
			want = drawnWritten
		}
		for y := uint32(0); y < layeredBaseSize; y++ {
			for x := uint32(0); x < layeredBaseSize; x++ {
				o := (z*layeredBaseSize+y)*layeredRowStride + x*4
				if p := got[o : o+4]; !bytes.Equal(p, want) {
					if bad < 4 {
						t.Errorf("layer %d texel (%d,%d) = %v, want %v", z, x, y, p, want)
					}
					bad++
				}
			}
		}
	}
	if bad > 4 {
		t.Errorf("%d texels wrong in all", bad)
	}
}

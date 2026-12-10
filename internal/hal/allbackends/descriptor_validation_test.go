// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !android && !(js && wasm) && !rust

package allbackends_test

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
)

// WebGPU makes each of these a validation error. Core let them through to
// the backend: Vulkan's validation layer reported the image and image view
// ones (VUID-VkImageCreateInfo-imageType-00956,
// VUID-VkImageViewCreateInfo-subresourceRange-01478, -image-01003 and
// others), and a WriteBuffer offset near the top of uint64 wrapped the bounds
// check and reached vkCmdCopyBuffer (VUID-vkCmdCopyBuffer-dstOffset-00114),
// or panicked in the software backend.
func TestInvalidDescriptorsAreRejected(t *testing.T) {
	forEachDynamicOffsetDevice(t, 0, func(t *testing.T, _ overrideBackend, device *wgpu.Device) {
		base := wgpu.TextureDescriptor{
			Size:          wgpu.Extent3D{Width: 8, Height: 8, DepthOrArrayLayers: 1},
			MipLevelCount: 1, SampleCount: 1,
			Dimension: gputypes.TextureDimension2D, Format: gputypes.TextureFormatRGBA8Unorm,
			Usage: gputypes.TextureUsageCopyDst | gputypes.TextureUsageTextureBinding,
		}
		texture := func(change func(d *wgpu.TextureDescriptor)) error {
			d := base
			change(&d)
			tex, err := device.CreateTexture(&d)
			if err == nil {
				tex.Release()
			}
			return err
		}
		view := func(d wgpu.TextureViewDescriptor) error {
			tex, err := device.CreateTexture(&base)
			if err != nil {
				t.Fatalf("CreateTexture: %v", err)
			}
			defer tex.Release()
			v, err := device.CreateTextureView(tex, &d)
			if err == nil {
				v.Release()
			}
			return err
		}
		// layeredView is view on a texture of six array layers, where a
		// layer count that does not suit the view dimension is the only fault.
		layeredView := func(d wgpu.TextureViewDescriptor) error {
			desc := base
			desc.Size.DepthOrArrayLayers = 6
			tex, err := device.CreateTexture(&desc)
			if err != nil {
				t.Fatalf("CreateTexture: %v", err)
			}
			defer tex.Release()
			v, err := device.CreateTextureView(tex, &d)
			if err == nil {
				v.Release()
			}
			return err
		}
		cases := []struct {
			name string
			run  func() error
		}{
			{"buffer mapped at creation with size 6", func() error {
				b, err := device.CreateBuffer(&wgpu.BufferDescriptor{Size: 6, Usage: gputypes.BufferUsageCopySrc, MappedAtCreation: true})
				if err == nil {
					b.Release()
				}
				return err
			}},
			{"WriteBuffer offset that wraps", func() error {
				b, err := device.CreateBuffer(&wgpu.BufferDescriptor{Size: 16, Usage: gputypes.BufferUsageCopyDst})
				if err != nil {
					t.Fatalf("CreateBuffer: %v", err)
				}
				defer b.Release()
				return device.Queue().WriteBuffer(b, ^uint64(0)-3, make([]byte, 8))
			}},
			{"1D texture of height 2", func() error {
				return texture(func(d *wgpu.TextureDescriptor) { d.Dimension = gputypes.TextureDimension1D; d.Size.Height = 2 })
			}},
			{"1D texture of 2 layers", func() error {
				return texture(func(d *wgpu.TextureDescriptor) {
					d.Dimension = gputypes.TextureDimension1D
					d.Size.Height = 1
					d.Size.DepthOrArrayLayers = 2
				})
			}},
			{"1D render attachment", func() error {
				return texture(func(d *wgpu.TextureDescriptor) {
					d.Dimension = gputypes.TextureDimension1D
					d.Size.Height = 1
					d.Usage |= gputypes.TextureUsageRenderAttachment
				})
			}},
			{"3D depth texture", func() error {
				return texture(func(d *wgpu.TextureDescriptor) {
					d.Dimension = gputypes.TextureDimension3D
					d.Format = gputypes.TextureFormatDepth24Plus
				})
			}},
			{"multisampled texture without RenderAttachment", func() error {
				return texture(func(d *wgpu.TextureDescriptor) { d.SampleCount = 4 })
			}},
			{"view of mip level 5 of 1", func() error {
				return view(wgpu.TextureViewDescriptor{BaseMipLevel: 5, MipLevelCount: 1})
			}},
			{"view of 2 mip levels of 1", func() error {
				return view(wgpu.TextureViewDescriptor{MipLevelCount: 2})
			}},
			{"view of array layer 3 of 1", func() error {
				return view(wgpu.TextureViewDescriptor{BaseArrayLayer: 3, ArrayLayerCount: 1})
			}},
			{"cube view of 1 layer", func() error {
				return view(wgpu.TextureViewDescriptor{Dimension: gputypes.TextureViewDimensionCube})
			}},
			{"2D view of 2 layers", func() error {
				return view(wgpu.TextureViewDescriptor{Dimension: gputypes.TextureViewDimension2D, ArrayLayerCount: 2})
			}},
			{"stencil view of a color texture", func() error {
				return view(wgpu.TextureViewDescriptor{Aspect: gputypes.TextureAspectStencilOnly})
			}},
			{"depth view of a color texture", func() error {
				return view(wgpu.TextureViewDescriptor{Aspect: gputypes.TextureAspectDepthOnly})
			}},
			{"2D view of 2 of 6 layers", func() error {
				return layeredView(wgpu.TextureViewDescriptor{Dimension: gputypes.TextureViewDimension2D, ArrayLayerCount: 2})
			}},
			{"cube view of 2 of 6 layers", func() error {
				return layeredView(wgpu.TextureViewDescriptor{Dimension: gputypes.TextureViewDimensionCube, ArrayLayerCount: 2})
			}},
			{"cube array view of 3 of 6 layers", func() error {
				return layeredView(wgpu.TextureViewDescriptor{Dimension: gputypes.TextureViewDimensionCubeArray, ArrayLayerCount: 3})
			}},
		}
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				err := c.run()
				if err == nil {
					t.Fatal("accepted, want a validation error")
				}
				if err.Error() == "" {
					t.Error("rejected with an empty message")
				}
			})
		}
	})
}

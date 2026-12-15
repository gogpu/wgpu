// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !android && !(js && wasm) && !rust

package allbackends_test

import (
	"errors"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
	"github.com/gogpu/wgpu/internal/core"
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
		// The view dimension cases are TestTextureViewDimensionRules.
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

// viewShape is a texture descriptor and a view of it.
type viewShape struct {
	name    string
	texture wgpu.TextureDescriptor
	view    wgpu.TextureViewDescriptor
}

// shapeTexture is an 8x8 RGBA8 texture of the given dimension and depth or
// array layers.
func shapeTexture(dim gputypes.TextureDimension, w, h, layers uint32) wgpu.TextureDescriptor {
	return wgpu.TextureDescriptor{
		Size:          wgpu.Extent3D{Width: w, Height: h, DepthOrArrayLayers: layers},
		MipLevelCount: 1, SampleCount: 1,
		Dimension: dim, Format: gputypes.TextureFormatRGBA8Unorm,
		Usage: gputypes.TextureUsageCopyDst | gputypes.TextureUsageTextureBinding,
	}
}

// invalidViewShapes are views whose dimension the texture cannot have
// (including any but 2D of a multisampled texture), or cube views of a
// texture that is not square. WebGPU createView requires
// the match; Rust wgpu-core rejects them with InvalidTextureViewDimension
// and InvalidCubeTextureViewSize, and Vulkan's layer with
// VUID-VkImageViewCreateInfo-image-06728 when they reach the driver.
var invalidViewShapes = []viewShape{
	{"2D view of a 3D texture", shapeTexture(gputypes.TextureDimension3D, 8, 8, 4),
		wgpu.TextureViewDescriptor{Dimension: gputypes.TextureViewDimension2D}},
	{"2D-array view of a 3D texture", shapeTexture(gputypes.TextureDimension3D, 8, 8, 4),
		wgpu.TextureViewDescriptor{Dimension: gputypes.TextureViewDimension2DArray}},
	{"3D view of a 2D texture", shapeTexture(gputypes.TextureDimension2D, 8, 8, 1),
		wgpu.TextureViewDescriptor{Dimension: gputypes.TextureViewDimension3D}},
	{"1D view of a 2D texture", shapeTexture(gputypes.TextureDimension2D, 8, 1, 1),
		wgpu.TextureViewDescriptor{Dimension: gputypes.TextureViewDimension1D}},
	{"2D view of a 1D texture", shapeTexture(gputypes.TextureDimension1D, 8, 1, 1),
		wgpu.TextureViewDescriptor{Dimension: gputypes.TextureViewDimension2D}},
	{"cube view of an 8x4 texture", shapeTexture(gputypes.TextureDimension2D, 8, 4, 6),
		wgpu.TextureViewDescriptor{Dimension: gputypes.TextureViewDimensionCube}},
	{"cube array view of an 8x4 texture", shapeTexture(gputypes.TextureDimension2D, 8, 4, 12),
		wgpu.TextureViewDescriptor{Dimension: gputypes.TextureViewDimensionCubeArray}},
	{"2D-array view of a multisampled texture", multisampledShape(),
		wgpu.TextureViewDescriptor{Dimension: gputypes.TextureViewDimension2DArray}},
}

// multisampledShape is a 4-sample 8x8 render target: WebGPU createView
// allows only 2D views of it.
func multisampledShape() wgpu.TextureDescriptor {
	d := shapeTexture(gputypes.TextureDimension2D, 8, 8, 1)
	d.SampleCount = 4
	d.Usage = gputypes.TextureUsageRenderAttachment
	return d
}

// validViewShapes are the legal view dimensions of each texture dimension,
// with the dimension left to its default where WebGPU derives one.
var validViewShapes = []viewShape{
	{"1D view of a 1D texture", shapeTexture(gputypes.TextureDimension1D, 8, 1, 1),
		wgpu.TextureViewDescriptor{Dimension: gputypes.TextureViewDimension1D}},
	{"default view of a 1D texture", shapeTexture(gputypes.TextureDimension1D, 8, 1, 1),
		wgpu.TextureViewDescriptor{}},
	{"2D view of a 2D texture", shapeTexture(gputypes.TextureDimension2D, 8, 4, 1),
		wgpu.TextureViewDescriptor{Dimension: gputypes.TextureViewDimension2D}},
	{"2D view of layer 3 of 6", shapeTexture(gputypes.TextureDimension2D, 8, 4, 6),
		wgpu.TextureViewDescriptor{Dimension: gputypes.TextureViewDimension2D, BaseArrayLayer: 3, ArrayLayerCount: 1}},
	{"2D-array view of one layer", shapeTexture(gputypes.TextureDimension2D, 8, 4, 1),
		wgpu.TextureViewDescriptor{Dimension: gputypes.TextureViewDimension2DArray}},
	{"default view of 6 layers", shapeTexture(gputypes.TextureDimension2D, 8, 4, 6),
		wgpu.TextureViewDescriptor{}},
	{"cube view of a square texture", shapeTexture(gputypes.TextureDimension2D, 8, 8, 6),
		wgpu.TextureViewDescriptor{Dimension: gputypes.TextureViewDimensionCube}},
	{"3D view of a 3D texture", shapeTexture(gputypes.TextureDimension3D, 8, 4, 4),
		wgpu.TextureViewDescriptor{Dimension: gputypes.TextureViewDimension3D}},
	{"default view of a 3D texture", shapeTexture(gputypes.TextureDimension3D, 8, 4, 4),
		wgpu.TextureViewDescriptor{}},
	{"2D view of a multisampled texture", multisampledShape(),
		wgpu.TextureViewDescriptor{Dimension: gputypes.TextureViewDimension2D}},
	{"default view of a multisampled texture", multisampledShape(),
		wgpu.TextureViewDescriptor{}},
}

// viewOf creates a texture from td and a view of it from vd, and returns
// the view's error.
func viewOf(t *testing.T, device *wgpu.Device, td wgpu.TextureDescriptor, vd wgpu.TextureViewDescriptor) error {
	t.Helper()
	tex, err := device.CreateTexture(&td)
	if err != nil {
		t.Fatalf("CreateTexture: %v", err)
	}
	defer tex.Release()
	v, err := device.CreateTextureView(tex, &vd)
	if err == nil {
		v.Release()
	}
	return err
}

// The view dimension rules reject only what WebGPU rejects, with the typed
// error.
func TestTextureViewDimensionRules(t *testing.T) {
	forEachDynamicOffsetDevice(t, 0, func(t *testing.T, _ overrideBackend, device *wgpu.Device) {
		for _, c := range validViewShapes {
			t.Run("accepts "+c.name, func(t *testing.T) {
				if err := viewOf(t, device, c.texture, c.view); err != nil {
					t.Fatalf("rejected: %v", err)
				}
			})
		}
		for _, c := range invalidViewShapes {
			t.Run("rejects "+c.name, func(t *testing.T) {
				err := viewOf(t, device, c.texture, c.view)
				var cve *core.CreateTextureViewError
				if !errors.As(err, &cve) {
					t.Fatalf("error = %v, want a *core.CreateTextureViewError", err)
				}
				switch cve.Kind {
				case core.CreateTextureViewErrorInvalidDimension, core.CreateTextureViewErrorInvalidCubeSize,
					core.CreateTextureViewErrorInvalidMultisampledDimension:
				default:
					t.Errorf("kind = %v (%v), want a dimension or cube size kind", cve.Kind, err)
				}
			})
		}
	})
}

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !android && !(js && wasm) && !rust

package allbackends_test

import (
	"math"
	"strings"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
)

// Sampling cases the software backend once got wrong, checked on every
// backend: address modes of a linear filter on 3D textures and linear
// filtering across the edges of a cube map.

// confSampleScene builds a raster rig scene that samples an RGBA8 texture of
// the given dimension with a sampler; fsBody computes the color from "pos"
// (the fragment position), texture t and sampler s.
func confSampleScene(t *testing.T, device *wgpu.Device, size int, texDim gputypes.TextureDimension,
	viewDim gputypes.TextureViewDimension, wgslType string, w, h, d uint32, texels []byte,
	samp wgpu.SamplerDescriptor, fsBody string) rigScene {
	t.Helper()
	tex, err := device.CreateTexture(&wgpu.TextureDescriptor{
		Label: "conformance", Size: wgpu.Extent3D{Width: w, Height: h, DepthOrArrayLayers: d},
		MipLevelCount: 1, SampleCount: 1, Dimension: texDim, Format: gputypes.TextureFormatRGBA8Unorm,
		Usage: wgpu.TextureUsageTextureBinding | wgpu.TextureUsageCopyDst,
	})
	if err != nil {
		t.Fatalf("CreateTexture: %v", err)
	}
	t.Cleanup(tex.Release)
	if err := device.Queue().WriteTexture(&wgpu.ImageCopyTexture{Texture: tex}, texels,
		&wgpu.ImageDataLayout{BytesPerRow: 4 * w, RowsPerImage: h},
		&wgpu.Extent3D{Width: w, Height: h, DepthOrArrayLayers: d}); err != nil {
		t.Fatalf("WriteTexture: %v", err)
	}
	view := confView(t, device, tex, &wgpu.TextureViewDescriptor{Label: "conformance", Dimension: viewDim})
	sampler, err := device.CreateSampler(&samp)
	if err != nil {
		t.Fatalf("CreateSampler: %v", err)
	}
	t.Cleanup(sampler.Release)
	bgl := newBindGroupLayout(t, device,
		gputypes.BindGroupLayoutEntry{
			Binding: 0, Visibility: wgpu.ShaderStageFragment,
			Texture: &gputypes.TextureBindingLayout{SampleType: gputypes.TextureSampleTypeFloat, ViewDimension: viewDim},
		},
		gputypes.BindGroupLayoutEntry{
			Binding: 1, Visibility: wgpu.ShaderStageFragment,
			Sampler: &gputypes.SamplerBindingLayout{Type: gputypes.SamplerBindingTypeFiltering},
		})
	group := newBindGroup(t, device, bgl,
		wgpu.BindGroupEntry{Binding: 0, TextureView: view},
		wgpu.BindGroupEntry{Binding: 1, Sampler: sampler})
	wgsl := `
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(p[i], 0.5, 1.0);
}
@group(0) @binding(0) var t: ` + wgslType + `;
@group(0) @binding(1) var s: sampler;
@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
` + fsBody + `
}
`
	return rigScene{
		size: size, wgsl: wgsl, vsEntry: "vs", fsEntry: "fs", targets: 1, noDepth: true,
		layouts: []*wgpu.BindGroupLayout{bgl},
		draw: func(_ *testing.T, _ *wgpu.Device, pass *wgpu.RenderPassEncoder) {
			pass.SetBindGroup(0, group, nil)
			pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
		},
	}
}

// confRamp is the value a sampler reads at coordinate c along one axis of a
// texture of n texels whose texel i holds i/(n-1): each texel index of the
// filter's footprint is wrapped by the address mode on its own (WebGPU and
// Vulkan "texel filtering").
func confRamp(c float64, n int, mode gputypes.AddressMode, filter gputypes.FilterMode) float64 {
	texel := func(i int) float64 {
		switch mode {
		case gputypes.AddressModeRepeat:
			i = ((i % n) + n) % n
		case gputypes.AddressModeMirrorRepeat:
			i = ((i % (2 * n)) + 2*n) % (2 * n)
			if i >= n {
				i = 2*n - 1 - i
			}
		default:
			i = min(max(i, 0), n-1)
		}
		return float64(i) / float64(n-1)
	}
	if filter != gputypes.FilterModeLinear {
		return texel(int(math.Floor(c * float64(n))))
	}
	s := c*float64(n) - 0.5
	i := int(math.Floor(s))
	f := s - float64(i)
	return texel(i)*(1-f) + texel(i+1)*f
}

// TestConformanceTexture3DAddressModes: a 3D texture sampled over [-1.25,
// 2.25) on u and w with each address mode and filter.
func TestConformanceTexture3DAddressModes(t *testing.T) {
	const size, n = 16, 4
	texels := make([]byte, 0, 4*n*n*n)
	for z := range n {
		for y := range n {
			for x := range n {
				texels = append(texels, byte(x*85), byte(y*85), byte(z*85), 255)
			}
		}
	}
	// The coordinates avoid texel edges, where a nearest filter may round
	// either way.
	coord := func(p int) float64 { return (float64(p)+0.5+0.13)/size*3.5 - 1.25 }
	forEachOverrideBackend(t, 0, func(t *testing.T, device *wgpu.Device) {
		for _, mode := range []struct {
			name string
			m    gputypes.AddressMode
		}{{"repeat", gputypes.AddressModeRepeat}, {"mirror", gputypes.AddressModeMirrorRepeat}, {"clamp", gputypes.AddressModeClampToEdge}} {
			for _, filter := range []struct {
				name string
				f    gputypes.FilterMode
			}{{"linear", gputypes.FilterModeLinear}, {"nearest", gputypes.FilterModeNearest}} {
				t.Run(mode.name+"-"+filter.name, func(t *testing.T) {
					samp := wgpu.SamplerDescriptor{AddressModeU: mode.m, AddressModeV: mode.m, AddressModeW: mode.m,
						MagFilter: filter.f, MinFilter: filter.f}
					img := confSampleScene(t, device, size, gputypes.TextureDimension3D, gputypes.TextureViewDimension3D,
						"texture_3d<f32>", n, n, n, texels, samp,
						`let u = (pos.x + 0.13) / 16.0 * 3.5 - 1.25;
    let w = (pos.y + 0.13) / 16.0 * 3.5 - 1.25;
    return textureSampleLevel(t, s, vec3<f32>(u, 0.4, w), 0.0);`).run(t, device)
					g := confRamp(0.4, n, mode.m, filter.f)
					for y := range size {
						for x := range size {
							want := [4]float64{confRamp(coord(x), n, mode.m, filter.f), g, confRamp(coord(y), n, mode.m, filter.f), 1}
							checkTexel(t, "sample", x, y, img.at(0, x, y), want, 0.02)
						}
					}
				})
			}
		}
	})
}

// TestConformanceCubeSeam: a linear filter on a cube view filters across the
// cube's edges. The faces are 2x2 and solid, face f red f/5 and green
// 1 - f/5; the direction sweeps from +X to +Z through their shared edge.
// Within half a texel of the edge the footprint takes its outer texels from
// the other face, so the color passes through the mean of the two faces at
// the edge instead of jumping there.
func TestConformanceCubeSeam(t *testing.T) {
	const size = 16
	texels := make([]byte, 0, 6*4*4)
	for f := range 6 {
		for range 4 {
			texels = append(texels, byte(f*51), byte(255-f*51), 0, 255)
		}
	}
	linear := wgpu.SamplerDescriptor{
		AddressModeU: gputypes.AddressModeClampToEdge, AddressModeV: gputypes.AddressModeClampToEdge, AddressModeW: gputypes.AddressModeClampToEdge,
		MagFilter: gputypes.FilterModeLinear, MinFilter: gputypes.FilterModeLinear,
	}
	forEachOverrideBackend(t, 0, func(t *testing.T, device *wgpu.Device) {
		if strings.Contains(t.Name(), "/gles") {
			// A gap of the GL backend, not of this test: desktop GL filters
			// each cube face on its own unless GL_TEXTURE_CUBE_MAP_SEAMLESS
			// is enabled, which the backend does not do.
			t.Skip("the GL backend does not enable seamless cube map filtering")
		}
		img := confSampleScene(t, device, size, gputypes.TextureDimension2D, gputypes.TextureViewDimensionCube,
			"texture_cube<f32>", 2, 2, 6, texels, linear,
			`let a = (pos.x / 16.0) * 1.5707963;
    return textureSampleLevel(t, s, vec3<f32>(cos(a), 0.0, sin(a)), 0.0);`).run(t, device)
		const posX, posZ = 0.0, 0.8 // the red of faces +X (0) and +Z (4)
		for x := range size {
			a := (float64(x) + 0.5) / size * math.Pi / 2
			// The weight of face +Z: on +X the face coordinate of the
			// direction is (1 - tan a)/2, on +Z (1 + cot a)/2, and a 2-texel
			// face reads its neighbor within a quarter of the face of the
			// edge.
			var z float64
			if a < math.Pi/4 {
				z = min(max(math.Tan(a)-0.5, 0), 1)
			} else {
				z = 1 - min(max(1/math.Tan(a)-0.5, 0), 1)
			}
			r := posX + (posZ-posX)*z
			checkTexel(t, "cube", x, 0, img.at(0, x, 0), [4]float64{r, 1 - r, 0, 1}, 0.02)
		}
	})
}

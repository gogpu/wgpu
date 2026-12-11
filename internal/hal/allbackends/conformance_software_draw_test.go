// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !android && !(js && wasm) && !rust

package allbackends_test

import (
	"encoding/binary"
	"math"
	"strings"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
)

// Draw cases the software backend once got wrong, checked on every backend:
// point and line topologies, inter-stage locations, vertex buffer slots,
// vertex formats and the slope and float forms of depth bias.

// confCornersShader places vertices 0..3 on the pixel centers (1,1), (6,1),
// (1,6) and (6,6) of an 8x8 target.
const confCornersShader = `
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 4>(
        vec2<f32>(-0.625, 0.625), vec2<f32>(0.625, 0.625), vec2<f32>(-0.625, -0.625), vec2<f32>(0.625, -0.625),
    );
    return vec4<f32>(p[i], 0.5, 1.0);
}
@fragment
fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.0, 1.0, 0.0, 1.0); }
`

// confCoverage draws count vertices of confCornersShader with the topology
// and compares the pixels drawn with want, one string per row: '#' drawn,
// '.' not drawn, '?' either.
func confCoverage(t *testing.T, device *wgpu.Device, topology gputypes.PrimitiveTopology, count uint32, want []string) {
	t.Helper()
	s := rigScene{
		size: 8, wgsl: confCornersShader, vsEntry: "vs", fsEntry: "fs", targets: 1, noDepth: true,
		primitive: gputypes.PrimitiveState{Topology: topology},
		draw: func(_ *testing.T, _ *wgpu.Device, pass *wgpu.RenderPassEncoder) {
			pass.Draw(gputypes.DrawArgs{VertexCount: count, InstanceCount: 1})
		},
	}
	img := s.run(t, device)
	got := make([]string, 0, img.size)
	bad := false
	for y := range img.size {
		var row strings.Builder
		for x := range img.size {
			drawn := img.at(0, x, y) == [4]float64{0, 1, 0, 1}
			if !drawn && img.at(0, x, y)[0] != rigClearColor {
				t.Errorf("pixel (%d, %d) = %v, want the fragment color or the clear value", x, y, img.at(0, x, y))
			}
			c := byte('.')
			if drawn {
				c = '#'
			}
			row.WriteByte(c)
			if want[y][x] != '?' && want[y][x] != c {
				bad = true
			}
		}
		got = append(got, row.String())
	}
	if bad {
		t.Errorf("drawn pixels:\n%s\nwant ('?' either):\n%s", strings.Join(got, "\n"), strings.Join(want, "\n"))
	}
}

// TestConformancePointList: WebGPU "point-list": every vertex is a point,
// which covers the one pixel it lies in.
func TestConformancePointList(t *testing.T) {
	forEachOverrideBackend(t, 0, func(t *testing.T, device *wgpu.Device) {
		confCoverage(t, device, gputypes.PrimitiveTopologyPointList, 3, []string{
			"........",
			".#....#.",
			"........",
			"........",
			"........",
			"........",
			".#......",
			"........",
		})
	})
}

// TestConformanceLineList: WebGPU "line-list": vertices 0-1 and 2-3 are
// lines one pixel wide. Which of a line's two end pixels is drawn differs
// between implementations (Vulkan's parallelogram and GL's diamond-exit
// rule), so the pixel under the last vertex is not checked.
func TestConformanceLineList(t *testing.T) {
	forEachOverrideBackend(t, 0, func(t *testing.T, device *wgpu.Device) {
		confCoverage(t, device, gputypes.PrimitiveTopologyLineList, 4, []string{
			"........",
			".#####?.",
			"........",
			"........",
			"........",
			"........",
			".#####?.",
			"........",
		})
	})
}

// TestConformanceLineStrip: WebGPU "line-strip": each vertex after the first
// ends a line that starts at the vertex before it.
func TestConformanceLineStrip(t *testing.T) {
	forEachOverrideBackend(t, 0, func(t *testing.T, device *wgpu.Device) {
		confCoverage(t, device, gputypes.PrimitiveTopologyLineStrip, 4, []string{
			"........",
			".#####?.",
			".....#..",
			"....#...",
			"...#....",
			"..#.....",
			".#####?.",
			"........",
		})
	})
}

const confFullNoBufferShader = `
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(p[i], 0.5, 1.0);
}
@fragment
fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.0, 1.0, 0.0, 1.0); }
`

const confPositionBufferShader = `
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) c: vec4<f32> }
@vertex
fn vs(@location(0) p: vec2<f32>) -> VOut {
    return VOut(vec4<f32>(p, 0.5, 1.0), vec4<f32>(0.0, 1.0, 0.0, 1.0));
}
@fragment
fn fs(v: VOut) -> @location(0) vec4<f32> { return v.c; }
`

// TestConformanceVertexBufferSlots: a draw reads the vertex buffers of the
// slots its pipeline's layouts name, and no others.
func TestConformanceVertexBufferSlots(t *testing.T) {
	forEachOverrideBackend(t, 0, func(t *testing.T, device *wgpu.Device) {
		green := [4]float64{0, 1, 0, 1}
		// A buffer bound to a slot the pipeline does not use changes nothing.
		t.Run("unused-buffer-bound", func(t *testing.T) {
			s := rigScene{
				size: 8, wgsl: confFullNoBufferShader, vsEntry: "vs", fsEntry: "fs", targets: 1, noDepth: true,
				draw: func(t *testing.T, device *wgpu.Device, pass *wgpu.RenderPassEncoder) {
					vb := confBuffer(t, device, confF32(0, 0, 0, 0, 0, 0, 0, 0), wgpu.BufferUsageVertex)
					pass.SetVertexBuffer(0, vb, 0)
					pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
				},
			}
			confExpectAll(t, s.run(t, device), green, 1e-6)
		})
		// The pipeline's only vertex buffer is slot 1; slot 0 has no
		// attributes and nothing bound.
		t.Run("slot-1-only", func(t *testing.T) {
			s := rigScene{
				size: 8, wgsl: confPositionBufferShader, vsEntry: "vs", fsEntry: "fs", targets: 1, noDepth: true,
				buffers: []gputypes.VertexBufferLayout{
					{ArrayStride: 0},
					{ArrayStride: 8, Attributes: []gputypes.VertexAttribute{
						{Format: gputypes.VertexFormatFloat32x2, Offset: 0, ShaderLocation: 0}}},
				},
				draw: func(t *testing.T, device *wgpu.Device, pass *wgpu.RenderPassEncoder) {
					vb := confBuffer(t, device, confF32(-1, -1, 3, -1, -1, 3), wgpu.BufferUsageVertex)
					pass.SetVertexBuffer(1, vb, 0)
					pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
				},
			}
			confExpectAll(t, s.run(t, device), green, 1e-6)
		})
	})
}

// TestConformanceInterStageLocations: a fragment input takes the vertex
// output of the same @location, whatever order either stage declares them
// in and whichever outputs the fragment stage leaves unread.
func TestConformanceInterStageLocations(t *testing.T) {
	forEachOverrideBackend(t, 0, func(t *testing.T, device *wgpu.Device) {
		for _, tc := range []struct {
			name, wgsl string
			want       [4]float64
		}{
			{"subset", `
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) a: vec4<f32>, @location(1) b: vec4<f32> }
@vertex
fn vs(@builtin(vertex_index) i: u32) -> VOut {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return VOut(vec4<f32>(p[i], 0.5, 1.0), vec4<f32>(1.0, 0.0, 0.0, 1.0), vec4<f32>(0.0, 1.0, 0.0, 1.0));
}
@fragment
fn fs(@location(1) b: vec4<f32>) -> @location(0) vec4<f32> { return b; }
`, [4]float64{0, 1, 0, 1}},
			{"reordered", `
struct VOut { @builtin(position) pos: vec4<f32>, @location(1) b: vec4<f32>, @location(0) a: vec4<f32> }
struct FIn { @location(0) a: vec4<f32>, @location(1) b: vec4<f32> }
@vertex
fn vs(@builtin(vertex_index) i: u32) -> VOut {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return VOut(vec4<f32>(p[i], 0.5, 1.0), vec4<f32>(0.0, 1.0, 0.0, 1.0), vec4<f32>(1.0, 0.0, 0.0, 1.0));
}
@fragment
fn fs(v: FIn) -> @location(0) vec4<f32> { return v.b; }
`, [4]float64{0, 1, 0, 1}},
			{"gap", `
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) a: f32, @location(3) b: vec4<f32>, @location(2) c: vec2<f32> }
struct FIn { @location(3) b: vec4<f32>, @location(0) a: f32 }
@vertex
fn vs(@builtin(vertex_index) i: u32) -> VOut {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return VOut(vec4<f32>(p[i], 0.5, 1.0), 0.25, vec4<f32>(0.0, 1.0, 0.0, 1.0), vec2<f32>(0.75, 0.75));
}
@fragment
fn fs(v: FIn) -> @location(0) vec4<f32> { return vec4<f32>(v.b.xyz, v.a); }
`, [4]float64{0, 1, 0, 0.25}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				s := rigScene{
					size: 8, wgsl: tc.wgsl, vsEntry: "vs", fsEntry: "fs", targets: 1, noDepth: true,
					draw: func(_ *testing.T, _ *wgpu.Device, pass *wgpu.RenderPassEncoder) {
						pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
					},
				}
				confExpectAll(t, s.run(t, device), tc.want, 1e-6)
			})
		}
	})
}

// TestConformanceVertexFormats: every float-typed vertex format read into a
// vec4<f32> input. An attribute with fewer components than its input is
// filled from (0, 0, 0, 1).
func TestConformanceVertexFormats(t *testing.T) {
	const wgsl = `
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) c: vec4<f32> }
@vertex
fn vs(@builtin(vertex_index) i: u32, @location(1) a: vec4<f32>) -> VOut {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return VOut(vec4<f32>(p[i], 0.5, 1.0), a);
}
@fragment
fn fs(v: VOut) -> @location(0) vec4<f32> { return v.c; }
`
	u16 := func(v ...uint16) []byte {
		var out []byte
		for _, x := range v {
			out = binary.LittleEndian.AppendUint16(out, x)
		}
		return out
	}
	cases := []struct {
		name   string
		format gputypes.VertexFormat
		data   []byte
		want   [4]float64
	}{
		{"float32", gputypes.VertexFormatFloat32, confF32(0.25), [4]float64{0.25, 0, 0, 1}},
		{"float32x2", gputypes.VertexFormatFloat32x2, confF32(0.25, 0.5), [4]float64{0.25, 0.5, 0, 1}},
		{"float32x3", gputypes.VertexFormatFloat32x3, confF32(0.25, 0.5, 0.75), [4]float64{0.25, 0.5, 0.75, 1}},
		{"float32x4", gputypes.VertexFormatFloat32x4, confF32(0.25, 0.5, 0.75, 0.125), [4]float64{0.25, 0.5, 0.75, 0.125}},
		{"unorm8x2", gputypes.VertexFormatUnorm8x2, []byte{51, 255}, [4]float64{0.2, 1, 0, 1}},
		{"unorm8x4", gputypes.VertexFormatUnorm8x4, []byte{0, 51, 102, 255}, [4]float64{0, 0.2, 0.4, 1}},
		{"snorm8x2", gputypes.VertexFormatSnorm8x2, []byte{0x81, 127}, [4]float64{-1, 1, 0, 1}},
		{"snorm8x4", gputypes.VertexFormatSnorm8x4, []byte{0x80, 0x81, 0, 127}, [4]float64{-1, -1, 0, 1}},
		{"unorm16x2", gputypes.VertexFormatUnorm16x2, u16(13107, 65535), [4]float64{0.2, 1, 0, 1}},
		{"unorm16x4", gputypes.VertexFormatUnorm16x4, u16(0, 13107, 26214, 65535), [4]float64{0, 0.2, 0.4, 1}},
		{"snorm16x2", gputypes.VertexFormatSnorm16x2, u16(0x8001, 32767), [4]float64{-1, 1, 0, 1}},
		{"snorm16x4", gputypes.VertexFormatSnorm16x4, u16(0x8000, 0x8001, 0, 32767), [4]float64{-1, -1, 0, 1}},
		{"float16x2", gputypes.VertexFormatFloat16x2, u16(0x3400, 0xC000), [4]float64{0.25, -2, 0, 1}},
		{"float16x4", gputypes.VertexFormatFloat16x4, u16(0x3400, 0xC000, 0x3C00, 0x3800), [4]float64{0.25, -2, 1, 0.5}},
		{"unorm10-10-10-2", gputypes.VertexFormatUnorm1010102,
			binary.LittleEndian.AppendUint32(nil, 1023|0<<10|1023<<20|3<<30), [4]float64{1, 0, 1, 1}},
	}
	forEachOverrideBackend(t, 0, func(t *testing.T, device *wgpu.Device) {
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				s := rigScene{
					size: 4, wgsl: wgsl, vsEntry: "vs", fsEntry: "fs", targets: 1, noDepth: true,
					buffers: []gputypes.VertexBufferLayout{{ArrayStride: 0, StepMode: gputypes.VertexStepModeInstance,
						Attributes: []gputypes.VertexAttribute{{Format: tc.format, Offset: 0, ShaderLocation: 1}}}},
					draw: func(t *testing.T, device *wgpu.Device, pass *wgpu.RenderPassEncoder) {
						vb := confBuffer(t, device, tc.data, wgpu.BufferUsageVertex)
						pass.SetVertexBuffer(0, vb, 0)
						pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
					},
				}
				confExpectAll(t, s.run(t, device), tc.want, 1e-4)
			})
		}
	})
}

// confSlopedDepth draws a full-target triangle whose depth rises with x,
// 0.03125 per pixel of an 8-pixel target, into a Depth32Float attachment
// with the given bias state, and returns the depth of each pixel of row 0.
func confSlopedDepth(t *testing.T, device *wgpu.Device, bias int32, slope float32) []float64 {
	t.Helper()
	const size = 8
	const wgsl = `
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec3<f32>, 3>(vec3<f32>(-1.0, -1.0, 0.125), vec3<f32>(3.0, -1.0, 0.625), vec3<f32>(-1.0, 3.0, 0.125));
    return vec4<f32>(p[i], 1.0);
}
`
	depth := confTexture(t, device, confTexDesc{format: gputypes.TextureFormatDepth32Float, w: size, h: size,
		usage: wgpu.TextureUsageRenderAttachment | wgpu.TextureUsageCopySrc})
	p := confPipeline(t, device, wgsl, "vs", "", 0, func(d *wgpu.RenderPipelineDescriptor) {
		d.DepthStencil = &wgpu.DepthStencilState{
			Format: gputypes.TextureFormatDepth32Float, DepthWriteEnabled: true, DepthCompare: gputypes.CompareFunctionAlways,
			StencilFront: wgpu.StencilFaceState{Compare: gputypes.CompareFunctionAlways},
			StencilBack:  wgpu.StencilFaceState{Compare: gputypes.CompareFunctionAlways},
			DepthBias:    bias, DepthBiasSlopeScale: slope,
		}
	})
	enc := newEncoder(t, device)
	confPass(t, enc, &wgpu.RenderPassDescriptor{
		DepthStencilAttachment: &wgpu.RenderPassDepthStencilAttachment{
			View: confView(t, device, depth, nil), DepthLoadOp: gputypes.LoadOpClear, DepthStoreOp: gputypes.StoreOpStore, DepthClearValue: 1,
		},
	}, func(pass *wgpu.RenderPassEncoder) {
		pass.SetPipeline(p)
		pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
	})
	submit(t, device, enc)
	raw := confReadAspect(t, device, depth, 0, 0, size, size, 4, gputypes.TextureAspectDepthOnly)
	out := make([]float64, size)
	for x := range out {
		out[x] = float64(math.Float32frombits(binary.LittleEndian.Uint32(raw[x*4:])))
	}
	return out
}

// TestConformanceDepthBiasSlope: WebGPU "depth bias": the biased depth is
// z + depthBias*r + depthBiasSlopeScale*maxDepthSlope. For a float depth
// format r is 2^(e-23), e the exponent of the primitive's largest depth: the
// triangle's is 0.625, so r = 2^-24 and a depthBias of 2^21 adds 0.125.
func TestConformanceDepthBiasSlope(t *testing.T) {
	forEachOverrideBackend(t, 0, func(t *testing.T, device *wgpu.Device) {
		for _, tc := range []struct {
			name  string
			bias  int32
			slope float32
			add   float64
		}{
			{"none", 0, 0, 0},
			{"slope", 0, 4, 4 * 0.03125},
			{"negative-slope", 0, -2, -2 * 0.03125},
			{"constant", 1 << 21, 0, 0.125},
			{"constant-and-slope", 1 << 21, 4, 0.125 + 4*0.03125},
		} {
			t.Run(tc.name, func(t *testing.T) {
				// GL leaves the unit of the constant part to the driver, as
				// TestConformanceDepthBias explains: NVIDIA's GL applies it
				// twice over. Anything from once to twice is the bias applied.
				constant := 0.0
				if tc.bias != 0 {
					constant = 0.125
				}
				for x, got := range confSlopedDepth(t, device, tc.bias, tc.slope) {
					want := 0.125 + 0.03125*(float64(x)+0.5) + tc.add
					if strings.Contains(t.Name(), "/gles") && constant != 0 {
						if got < want-1e-4 || got > want+constant+1e-4 {
							t.Errorf("depth (%d, 0) = %g, want %g to %g", x, got, want, want+constant)
						}
						continue
					}
					if math.Abs(got-want) > 1e-4 {
						t.Errorf("depth (%d, 0) = %g, want %g", x, got, want)
					}
				}
			})
		}
	})
}

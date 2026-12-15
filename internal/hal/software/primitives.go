// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !(js && wasm)

package software

import (
	"math"
	"slices"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/hal"
	"github.com/gogpu/wgpu/internal/hal/software/raster"
)

// primitiveAssembler turns the clip-space vertices of a draw into the screen
// triangles the rasterizer takes: it groups them by the pipeline's topology,
// clips every primitive in clip space and maps it through the pass's
// viewport. Every draw path (vertex buffers or not, any fragment path)
// assembles through it, so clipping and the transform exist once.
//
// The rasterizer draws triangles only. A point is assembled as the square of
// one pixel centered on it, and a line as the square of every pixel it
// covers (emitPoint, emitLine), each square two triangles whose vertices all
// carry the fragment's depth and attributes.
type primitiveAssembler struct {
	topology gputypes.PrimitiveTopology
	masks    varyingMasks
	xf       raster.ViewportTransform
	clip     raster.Clipper
	bias     depthBias
	// width and height are the render area in pixels.
	width, height int
	// flipSquares makes the triangles of a pixel square wind the other way,
	// so that they are front-facing under the pipeline's front face: points
	// and lines use the front stencil state.
	flipSquares bool
	// arena holds the attributes of line fragments.
	arena []float32
}

// varyingMasks are raster.Triangle.Flat and NoPerspective of every triangle
// of a draw (interpolationMasks).
type varyingMasks struct {
	flat, linear uint64
}

// depthBias is the depth bias state of a pipeline (WebGPU
// GPUDepthStencilState.depthBias, depthBiasSlopeScale, depthBiasClamp) for
// the depth format it renders to.
type depthBias struct {
	on              bool
	constant        float32
	slopeScale, max float32
	// unit is r, the smallest resolvable depth difference of a fixed-point
	// depth format; 0 for a floating-point format, whose r depends on the
	// primitive's depth.
	unit float32
}

// hasDepthBias reports whether ds biases the depth of triangles.
func hasDepthBias(ds *hal.DepthStencilState) bool {
	return ds != nil && (ds.DepthBias != 0 || ds.DepthBiasSlopeScale != 0)
}

// newDepthBias returns the depth bias state of ds.
func newDepthBias(ds *hal.DepthStencilState) depthBias {
	if !hasDepthBias(ds) {
		return depthBias{}
	}
	b := depthBias{on: true, constant: float32(ds.DepthBias), slopeScale: ds.DepthBiasSlopeScale, max: ds.DepthBiasClamp}
	switch ds.Format {
	case gputypes.TextureFormatDepth16Unorm:
		b.unit = 0x1p-16
	case gputypes.TextureFormatDepth24Plus, gputypes.TextureFormatDepth24PlusStencil8:
		b.unit = 0x1p-24
	}
	return b
}

// isTriangleTopology reports whether topology assembles triangles.
func isTriangleTopology(topology gputypes.PrimitiveTopology) bool {
	switch topology {
	case gputypes.PrimitiveTopologyPointList, gputypes.PrimitiveTopologyLineList, gputypes.PrimitiveTopologyLineStrip:
		return false
	}
	return true
}

// isStripTopology reports whether topology is a strip, in which the largest
// index value restarts the primitive.
func isStripTopology(topology gputypes.PrimitiveTopology) bool {
	return topology == gputypes.PrimitiveTopologyLineStrip || topology == gputypes.PrimitiveTopologyTriangleStrip
}

// newPrimitiveAssembler returns the assembler of the current pipeline and
// viewport for a w x h render area, whose varyings interpolate as masks
// says.
func (r *RenderPassEncoder) newPrimitiveAssembler(w, h int, masks varyingMasks) primitiveAssembler {
	a := primitiveAssembler{
		topology: gputypes.PrimitiveTopologyTriangleList,
		masks:    masks,
		xf:       r.viewportTransform(w, h),
		width:    w,
		height:   h,
	}
	a.clip = raster.NewClipper(&a.xf, w, h, masks.flat, masks.linear)
	if r.pipeline != nil && r.pipeline.desc != nil {
		desc := r.pipeline.desc
		a.topology = desc.Primitive.Topology
		if isTriangleTopology(a.topology) {
			a.bias = newDepthBias(desc.DepthStencil)
		}
		square := raster.CreateScreenTriangle(0, 0, 0, 1, 0, 0, 0, 1, 0)
		a.flipSquares = raster.IsBackFacing(square, convertFrontFace(desc.Primitive.FrontFace))
	}
	return a
}

// viewportTransform returns the pass's viewport: the last SetViewport, or
// the whole w x h render area with depth 0..1 when none was set (WebGPU
// beginRenderPass default).
func (r *RenderPassEncoder) viewportTransform(w, h int) raster.ViewportTransform {
	if !r.hasViewport {
		return raster.FullViewport(w, h)
	}
	vp := r.viewport
	return raster.ViewportTransform{
		X: vp.X, Y: vp.Y, Width: vp.Width, Height: vp.Height,
		MinDepth: vp.MinDepth, MaxDepth: vp.MaxDepth,
	}
}

// assemble appends the triangles of vertices, one run of the topology, to
// dst. V0 of every triangle is its provoking vertex, the first vertex of the
// primitive (WebGPU "flat" interpolation), and a.masks.flat marks the
// attributes the rasterizer copies from it.
func (a *primitiveAssembler) assemble(dst []raster.Triangle, vertices []raster.ClipSpaceVertex) []raster.Triangle {
	n := len(vertices)
	switch a.topology {
	case gputypes.PrimitiveTopologyPointList:
		for i := range vertices {
			dst = a.emitPoint(dst, &vertices[i])
		}
	case gputypes.PrimitiveTopologyLineList:
		for i := 0; i+1 < n; i += 2 {
			dst = a.emitLine(dst, &vertices[i], &vertices[i+1])
		}
	case gputypes.PrimitiveTopologyLineStrip:
		for i := 0; i+1 < n; i++ {
			dst = a.emitLine(dst, &vertices[i], &vertices[i+1])
		}
	case gputypes.PrimitiveTopologyTriangleStrip:
		// TriangleStrip: N vertices produce N-2 triangles. Triangle i is
		// (i, i+1, i+2) for even i and (i+1, i, i+2) for odd i, to keep the
		// winding; the odd one is stored rotated as (i, i+2, i+1), the same
		// winding with vertex i, its provoking vertex, first.
		triCount := n - 2
		if triCount <= 0 {
			return dst
		}
		dst = slices.Grow(dst, triCount)
		for i := range triCount {
			if i%2 == 0 {
				dst = a.emit(dst, &vertices[i], &vertices[i+1], &vertices[i+2])
			} else {
				dst = a.emit(dst, &vertices[i], &vertices[i+2], &vertices[i+1])
			}
		}
	default: // TriangleList
		triCount := n / 3
		dst = slices.Grow(dst, triCount)
		for i := range triCount {
			dst = a.emit(dst, &vertices[i*3], &vertices[i*3+1], &vertices[i*3+2])
		}
	}
	return dst
}

// emit appends the visible part of the triangle (v0, v1, v2), v0 provoking,
// in screen space: none, the triangle itself, or a fan over the clipped
// polygon. The fan keeps the winding, and its center, the polygon's first
// vertex, carries the provoking vertex's flat attributes (Clipper.Clip).
func (a *primitiveAssembler) emit(dst []raster.Triangle, v0, v1, v2 *raster.ClipSpaceVertex) []raster.Triangle {
	poly := a.clip.Clip(v0, v1, v2)
	first := len(dst)
	for i := 2; i < len(poly); i++ {
		dst = append(dst, raster.Triangle{
			V0:            a.xf.Project(&poly[0]),
			V1:            a.xf.Project(&poly[i-1]),
			V2:            a.xf.Project(&poly[i]),
			Flat:          a.masks.flat,
			NoPerspective: a.masks.linear,
		})
	}
	if a.bias.on && len(dst) > first {
		a.applyDepthBias(dst[first:], [3]*raster.ClipSpaceVertex{v0, v1, v2})
	}
	return dst
}

// applyDepthBias adds the pipeline's depth bias to the depth of fan, the
// screen triangles of the primitive prim (WebGPU "depth bias", as Vulkan
// defines it):
//
//	bias = depthBias*r + depthBiasSlopeScale*max(|dz/dx|, |dz/dy|)
//
// clamped by depthBiasClamp, where r is the smallest resolvable difference
// of the depth format: 2^-n for an n-bit fixed-point format and
// 2^(e-23) for a float format, e being the exponent of the primitive's
// largest depth. The fan lies in one plane, so one bias holds for all of it
// and adding it to the vertices adds it to every fragment.
func (a *primitiveAssembler) applyDepthBias(fan []raster.Triangle, prim [3]*raster.ClipSpaceVertex) {
	var slope float32
	for i := range fan {
		t := &fan[i]
		x1, y1, z1 := float64(t.V1.X-t.V0.X), float64(t.V1.Y-t.V0.Y), float64(t.V1.Z-t.V0.Z)
		x2, y2, z2 := float64(t.V2.X-t.V0.X), float64(t.V2.Y-t.V0.Y), float64(t.V2.Z-t.V0.Z)
		area := x1*y2 - x2*y1
		if area == 0 {
			continue
		}
		dzdx := (z1*y2 - z2*y1) / area
		dzdy := (z2*x1 - z1*x2) / area
		slope = float32(max(math.Abs(dzdx), math.Abs(dzdy)))
		break
	}
	unit := a.bias.unit
	if unit == 0 {
		unit = floatDepthUnit(a.maxDepth(fan, prim))
	}
	bias := a.bias.constant*unit + a.bias.slopeScale*slope
	switch limit := a.bias.max; {
	case limit > 0:
		bias = min(bias, limit)
	case limit < 0:
		bias = max(bias, limit)
	}
	if bias != bias { // NaN: a degenerate slope
		return
	}
	for i := range fan {
		fan[i].V0.Z += bias
		fan[i].V1.Z += bias
		fan[i].V2.Z += bias
	}
}

// maxDepth returns the largest depth of the primitive prim: of its three
// vertices when all lie in front of the eye, otherwise of its clipped fan.
func (a *primitiveAssembler) maxDepth(fan []raster.Triangle, prim [3]*raster.ClipSpaceVertex) float32 {
	z := float32(math.Inf(-1))
	for _, v := range prim {
		w := v.Position[3]
		if !(w > 0) {
			z = float32(math.Inf(-1))
			for i := range fan {
				z = max(z, fan[i].V0.Z, fan[i].V1.Z, fan[i].V2.Z)
			}
			return z
		}
		z = max(z, a.xf.MinDepth+v.Position[2]/w*(a.xf.MaxDepth-a.xf.MinDepth))
	}
	return z
}

// floatDepthUnit is r of a float32 depth format for a primitive whose
// largest depth is z: 2^(e-23), e the exponent of z.
func floatDepthUnit(z float32) float32 {
	if !(z > 0) || math.IsInf(float64(z), 0) {
		return 0
	}
	_, exp := math.Frexp(float64(z)) // z = frac * 2^exp, frac in [0.5, 1)
	return float32(math.Ldexp(1, max(exp-1, -126)-23))
}

// insideClipVolume reports whether clip-space position p lies in the clip
// volume, in front of the eye.
func insideClipVolume(p *[4]float32) bool {
	x, y, z, w := p[0], p[1], p[2], p[3]
	return w > 0 && x >= -w && x <= w && y >= -w && y <= w && z >= 0 && z <= w
}

// emitPoint appends the point v: the square of one pixel centered on its
// position, which under the rasterizer's top-left rule covers the center of
// exactly one pixel, the one the point lies in. A point outside the clip
// volume is not drawn.
func (a *primitiveAssembler) emitPoint(dst []raster.Triangle, v *raster.ClipSpaceVertex) []raster.Triangle {
	if !insideClipVolume(&v.Position) {
		return dst
	}
	sv := a.xf.Project(v)
	return a.emitSquare(dst, sv.X-0.5, sv.Y-0.5, sv)
}

// emitSquare appends the one-pixel square whose top-left corner is (x, y)
// as two triangles; every fragment of it gets the depth, 1/w and attributes
// of sv.
func (a *primitiveAssembler) emitSquare(dst []raster.Triangle, x, y float32, sv raster.ScreenVertex) []raster.Triangle {
	corner := func(cx, cy float32) raster.ScreenVertex {
		c := sv
		c.X, c.Y = cx, cy
		return c
	}
	tl, tr, bl, br := corner(x, y), corner(x+1, y), corner(x, y+1), corner(x+1, y+1)
	// Every lane is the same at all three vertices; marking them flat makes
	// the rasterizer copy them rather than interpolate.
	const allFlat = ^uint64(0)
	if a.flipSquares {
		return append(dst,
			raster.Triangle{V0: tl, V1: bl, V2: tr, Flat: allFlat},
			raster.Triangle{V0: tr, V1: bl, V2: br, Flat: allFlat})
	}
	return append(dst,
		raster.Triangle{V0: tl, V1: tr, V2: bl, Flat: allFlat},
		raster.Triangle{V0: tr, V1: br, V2: bl, Flat: allFlat})
}

// clipLine clips the segment p0-p1 to the clip volume (-w <= x, y <= w,
// 0 <= z <= w, w > 0) and returns the parameters of the visible part along
// it, 0 at p0 and 1 at p1. ok is false when nothing is visible.
func clipLine(p0, p1 *[4]float32) (t0, t1 float32, ok bool) {
	const minW = 0x1p-40
	t0, t1 = 0, 1
	// Each plane keeps the points whose distance is not negative; the
	// distance is linear along the segment.
	planes := [7][2]float32{
		{p0[3] - minW, p1[3] - minW},
		{p0[2], p1[2]},
		{p0[3] - p0[2], p1[3] - p1[2]},
		{p0[3] + p0[0], p1[3] + p1[0]},
		{p0[3] - p0[0], p1[3] - p1[0]},
		{p0[3] + p0[1], p1[3] + p1[1]},
		{p0[3] - p0[1], p1[3] - p1[1]},
	}
	for _, d := range planes {
		in0, in1 := d[0] >= 0, d[1] >= 0
		switch {
		case in0 && in1:
		case !in0 && !in1: // both outside, or a NaN position
			return 0, 0, false
		case in0:
			t1 = min(t1, d[0]/(d[0]-d[1]))
		default:
			t0 = max(t0, d[0]/(d[0]-d[1]))
		}
	}
	return t0, t1, t0 < t1
}

// emitLine appends the line from v0 to v1, v0 its provoking vertex, as the
// squares of the pixels it covers.
//
// The pixels are those of Vulkan's non-strict lines: the line is the
// parallelogram that extends it by half a pixel to each side across its
// major axis, filled under the top-left rule. Along its major axis the line
// so produces one fragment in every column (row, for a y-major line) whose
// center c satisfies min <= c < max between its ends, in the pixel the line
// passes through at that center. Consecutive segments of a strip therefore
// never draw their shared pixel twice. Implementations differ only in the
// pixels at a line's two ends.
//
// Each fragment's depth and 1/w are linear along the line in screen space;
// its attributes are interpolated as their masks say (perspective-correct,
// linear, or the provoking vertex's).
func (a *primitiveAssembler) emitLine(dst []raster.Triangle, v0, v1 *raster.ClipSpaceVertex) []raster.Triangle {
	t0, t1, ok := clipLine(&v0.Position, &v1.Position)
	if !ok {
		return dst
	}
	lerp4 := func(t float32) raster.ClipSpaceVertex {
		var p raster.ClipSpaceVertex
		for i := range p.Position {
			p.Position[i] = v0.Position[i] + t*(v1.Position[i]-v0.Position[i])
		}
		return p
	}
	ca, cb := lerp4(t0), lerp4(t1)
	sa, sb := a.xf.Project(&ca), a.xf.Project(&cb)
	dx, dy := float64(sb.X-sa.X), float64(sb.Y-sa.Y)
	xMajor := math.Abs(dx) >= math.Abs(dy)
	// m is the coordinate along the major axis, n the size of the render
	// area along it.
	m0, m1, n := float64(sa.X), float64(sb.X), a.width
	if !xMajor {
		m0, m1, n = float64(sa.Y), float64(sb.Y), a.height
	}
	if m0 == m1 || m0 != m0 || m1 != m1 {
		return dst
	}
	// The pixels i whose center i+0.5 lies in [min(m0, m1), max(m0, m1)).
	first, end := ceilPixel(min(m0, m1)-0.5, n), ceilPixel(max(m0, m1)-0.5, n)

	attrCount := min(len(v0.Attributes), len(v1.Attributes))
	wa, wb := float64(ca.Position[3]), float64(cb.Position[3])
	for i := first; i < end; i++ {
		// s is the fragment's position along the visible part of the line in
		// screen space, 0 to 1.
		s := (float64(i) + 0.5 - m0) / (m1 - m0)
		x, y := i, int(math.Floor(float64(sa.Y)+s*dy))
		if !xMajor {
			x, y = int(math.Floor(float64(sa.X)+s*dx)), i
		}
		if x < 0 || x >= a.width || y < 0 || y >= a.height {
			continue
		}
		frag := raster.ScreenVertex{
			Z: sa.Z + float32(s)*(sb.Z-sa.Z),
			W: sa.W + float32(s)*(sb.W-sa.W),
		}
		if attrCount > 0 {
			// u is the same position in clip space (perspective-correct),
			// and t that position along the whole line.
			u := s
			if den := (1-s)*wb + s*wa; den != 0 {
				u = s * wa / den
			}
			t := float64(t0) + u*float64(t1-t0)
			frag.Attributes = a.alloc(attrCount)
			for k := range frag.Attributes {
				bit := uint64(0)
				if k < 64 {
					bit = 1 << k
				}
				a0, a1 := v0.Attributes[k], v1.Attributes[k]
				switch {
				case a.masks.flat&bit != 0:
					frag.Attributes[k] = a0
				case a.masks.linear&bit != 0:
					// Linear in screen space between the ends of the
					// visible part.
					ea := float64(a0) + float64(t0)*float64(a1-a0)
					eb := float64(a0) + float64(t1)*float64(a1-a0)
					frag.Attributes[k] = float32(ea + s*(eb-ea))
				default:
					frag.Attributes[k] = float32(float64(a0) + t*float64(a1-a0))
				}
			}
		}
		dst = a.emitSquare(dst, float32(x), float32(y), frag)
	}
	return dst
}

// ceilPixel is ceil(v) clamped to [0, n].
func ceilPixel(v float64, n int) int {
	return int(min(max(math.Ceil(v), 0), float64(n)))
}

// alloc returns n float32s from the assembler's arena. A full chunk is left
// to the triangles that use it, never reused.
func (a *primitiveAssembler) alloc(n int) []float32 {
	if len(a.arena) < n {
		a.arena = make([]float32, max(4096, n))
	}
	s := a.arena[:n:n]
	a.arena = a.arena[n:]
	return s
}

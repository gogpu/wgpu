//go:build !(js && wasm)

package software

import (
	"encoding/binary"
	"errors"
	"maps"
	"math"
	"slices"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/hal"
	"github.com/gogpu/wgpu/internal/hal/software/raster"
	"github.com/gogpu/wgpu/internal/hal/software/shader"
)

// executeDraw is the core draw implementation.
// It selects between fullscreen texture blit and vertex-buffer-based rasterization.
// instanceCount > 1 enables instanced rendering; firstInstance offsets the instance ID.
func (r *RenderPassEncoder) executeDraw(vertexCount, instanceCount, firstVertex, firstInstance uint32) {
	// Zero instances draw nothing, as on the GPU backends; an indirect record
	// a culling pass zeroed relies on it.
	if r.pipeline == nil || instanceCount == 0 {
		return
	}

	// A pass may have no color attachment at all (a depth-only shadow pass):
	// it still rasterizes into its depth/stencil attachment.
	w, h, ok := r.renderExtent()
	if !ok {
		return
	}
	target := r.getTargetTexture()

	// A pipeline with a vertex stage runs it, whichever vertex buffer slots
	// its layouts use and whatever else is bound. A stage the interpreter
	// cannot run draws nothing: it never falls through to the paths below,
	// which would read vertex buffer 0 as positions or blit a bound texture.
	if r.pipeline.vertex != nil {
		if !r.executeShaderDraw(w, h, vertexCount, instanceCount, firstVertex, firstInstance) {
			hal.Logger().Warn("software: draw skipped, the vertex stage could not run",
				"pipeline", r.pipeline.desc.Label, "drawIndex", r.drawCount)
			if !r.cleared {
				r.applyClear()
			}
		}
		return
	}

	// The paths below serve only a pipeline without a vertex module, which
	// core rejects (CreateRenderPipelineErrorMissingVertexModule): HAL-level
	// callers such as this package's tests reach them.
	//
	// No vertex stage and no vertex buffer bound: the fullscreen blit.
	if r.vertexBufs[0].buffer == nil {
		if target != nil && r.executeFullscreenBlit(target) {
			hal.Logger().Debug("software: executeDraw → Tier 0 blit (fast memcpy)",
				"width", target.width, "height", target.height)
			r.cleared = true
			return
		}
		if !r.cleared {
			r.applyClear()
		}
		hal.Logger().Debug("software: executeDraw → clear only (no VB, no texture)")
		return
	}

	// Vertex draw: triangles may not cover all pixels → clear first.
	if !r.cleared {
		r.applyClear()
	}
	r.executeVertexDraw(target, w, h, vertexCount, firstVertex)
}

// renderExtent returns the size of the pass's render area: the size of its
// attachments, which WebGPU requires to match. It takes the first color
// target, or the depth/stencil attachment's mip level when the pass has no
// color target. ok is false when the pass has neither.
func (r *RenderPassEncoder) renderExtent() (w, h int, ok bool) {
	for _, t := range r.colorTargets {
		if t != nil {
			return int(t.width), int(t.height), true
		}
	}
	tex, level, _, ok := depthAttachmentImage(r.desc.DepthStencilAttachment)
	if !ok {
		return 0, 0, false
	}
	dw, dh, _ := tex.levelExtent(level)
	return int(dw), int(dh), dw > 0 && dh > 0
}

// getTargetTexture returns the texture the first color attachment renders
// into (resolveColorTargets), or nil.
func (r *RenderPassEncoder) getTargetTexture() *Texture {
	if len(r.colorTargets) == 0 {
		return nil
	}
	return r.colorTargets[0]
}

// getTargetTextures returns the textures all color attachments render into;
// an entry is nil when the pass writes nothing for that attachment.
// Index i corresponds to @location(i) in the fragment shader. Callers must
// not modify the slice.
func (r *RenderPassEncoder) getTargetTextures() []*Texture {
	return r.colorTargets
}

// hasMRT returns true if the render pass has more than one color attachment.
func (r *RenderPassEncoder) hasMRT() bool {
	return len(r.desc.ColorAttachments) > 1
}

// executeFullscreenBlit blits the first bound texture to the target.
// This is the fast path for a pipeline without shader stages (no vertex
// buffer, texture in bind group). Returns true if blit was performed, false if
// no source texture was found (caller should apply clear instead).
//
// When scissor is active, only pixels within the scissor rect are written.
// The blit loop bounds are clamped to the scissor rect to maintain the
// fast-path advantage (no per-pixel branch, just narrowed iteration range).
// blitStateValid checks whether the current pipeline render state allows a
// direct memcpy blit (Skia SkSpriteBlitter_Memcpy::Supports pattern). Returns
// false if any active state would produce different results than a raw copy.
//
// A pipeline with a vertex or fragment shader always runs it: nothing proves
// that a shader is an identity copy of the first bound texture, and one that
// positions the quad, samples another coordinate or changes the color drew
// the wrong image when a blit stood in for it.
func (r *RenderPassEncoder) blitStateValid() bool {
	if r.pipeline == nil || r.pipeline.desc == nil {
		return false
	}
	desc := r.pipeline.desc
	if desc.Vertex.Module != nil || (desc.Fragment != nil && desc.Fragment.Module != nil) {
		return false
	}
	if desc.DepthStencil != nil {
		return false
	}
	// The blit copies the quad without per-triangle facing; a culled quad
	// must draw nothing.
	if desc.Primitive.CullMode != gputypes.CullModeNone {
		return false
	}
	if desc.Multisample.Count > 1 {
		return false
	}
	if desc.Fragment == nil {
		return true
	}
	for _, t := range desc.Fragment.Targets {
		if t.WriteMask != gputypes.ColorWriteMaskAll {
			return false
		}
		if !isBlitSafeBlend(t.Blend) {
			return false
		}
	}
	return true
}

// tryFullscreenBlit attempts Tier 1 fast-path: if 2 triangles form a fullscreen
// quad, the bound texture matches target dimensions, and render state is safe
// (which includes a pipeline without shader stages), copy the texture with a
// direct memcpy/swizzle.
func (r *RenderPassEncoder) tryFullscreenBlit(triangles []raster.Triangle, target *Texture, w, h int) bool {
	if target == nil || len(triangles) != 2 || !r.blitStateValid() || !isFullscreenQuad(triangles, w, h) {
		return false
	}
	// The copy is texel for texel: a viewport other than the whole target
	// moves or scales the quad, which isFullscreenQuad's tolerance can miss.
	if vp := r.viewport; r.hasViewport &&
		(vp.X != 0 || vp.Y != 0 || vp.Width != float32(w) || vp.Height != float32(h)) {
		return false
	}
	srcView := r.findBoundTexture()
	if srcView == nil || srcView.texture == nil {
		return false
	}
	srcView.texture.mu.RLock()
	img, ok := srcView.baseImage()
	srcView.texture.mu.RUnlock()
	if !ok || int(img.width) != w || int(img.height) != h {
		return false
	}
	return r.executeFullscreenBlit(target)
}

// isFullscreenQuad checks whether 2 triangles form an axis-aligned quad covering
// the full render target. Tolerance of 1.5 pixels handles sub-pixel vertex positions.
// This is the Tier 1 detection from ADR-SOFTWARE-BLIT-OPTIMIZATION.
func isFullscreenQuad(triangles []raster.Triangle, w, h int) bool {
	if len(triangles) != 2 {
		return false
	}
	const eps = 1.5
	fw, fh := float32(w), float32(h)
	minX, minY := float32(fw), float32(fh)
	maxX, maxY := float32(0), float32(0)
	for i := range triangles {
		tri := &triangles[i]
		for _, v := range [3]raster.ScreenVertex{tri.V0, tri.V1, tri.V2} {
			if v.X < minX {
				minX = v.X
			}
			if v.Y < minY {
				minY = v.Y
			}
			if v.X > maxX {
				maxX = v.X
			}
			if v.Y > maxY {
				maxY = v.Y
			}
		}
	}
	return minX < eps && minY < eps && maxX > fw-eps && maxY > fh-eps
}

// isBlitSafeBlend returns true if the blend state allows a direct memcpy blit.
// Safe modes: no blend (replace), Src (One/Zero), SrcOver (One/OneMinusSrcAlpha).
func isBlitSafeBlend(b *gputypes.BlendState) bool {
	if b == nil {
		return true
	}
	srcOver := b.Color.SrcFactor == gputypes.BlendFactorOne &&
		b.Color.DstFactor == gputypes.BlendFactorOneMinusSrcAlpha
	src := b.Color.SrcFactor == gputypes.BlendFactorOne &&
		b.Color.DstFactor == gputypes.BlendFactorZero
	return srcOver || src
}

func (r *RenderPassEncoder) executeFullscreenBlit(target *Texture) bool {
	if !r.blitStateValid() {
		return false
	}
	srcView := r.findBoundTexture()
	if srcView == nil || srcView.texture == nil {
		return false
	}

	// The view's base mip level and layer, not the whole texture storage.
	src := srcView.texture
	src.mu.RLock()
	img, ok := srcView.baseImage()
	src.mu.RUnlock()
	// The blit copies bytes, which equals a sampled draw only between 8-bit
	// RGBA or BGRA views of the same encoding: an sRGB view decodes on fetch
	// and encodes on write, a unorm one does neither.
	srcFmt := srcView.viewFormat()
	dstFmt := r.colorFormat(0)
	if !ok || !isBlitFormat(srcFmt) || !isBlitFormat(dstFmt) || srcFmt.IsSrgb() != dstFmt.IsSrgb() {
		return false
	}
	srcData := img.data
	srcW := int(img.width)
	srcH := int(img.height)

	dstW := int(target.width)
	dstH := int(target.height)

	target.mu.Lock()
	defer target.mu.Unlock()

	// Hoist format check before all loops — constant for entire blit operation.
	swizzle := needsSwizzle(srcFmt, dstFmt)

	// Pre-validate buffer sizes to eliminate per-pixel bounds checks.
	srcSize := srcW * srcH * 4
	dstSize := dstW * dstH * 4
	if len(srcData) < srcSize || len(target.data) < dstSize {
		return false // Buffers too small — skip entire blit
	}

	// Determine blit bounds. Without scissor, the full destination is written.
	// With scissor, clamp iteration range to the scissor rect so that pixels
	// outside the rect remain untouched — no per-pixel branch needed.
	blitMinX, blitMinY := 0, 0
	blitMaxX, blitMaxY := dstW, dstH
	if r.hasScissor {
		blitMinX, blitMinY, blitMaxX, blitMaxY = clampBlitBounds(
			blitMinX, blitMinY, blitMaxX, blitMaxY, r.scissorRect)
		if blitMinX >= blitMaxX || blitMinY >= blitMaxY {
			return true // Scissor is fully outside — nothing to blit, but blit "succeeded"
		}
	}

	// Fast path: same-size blit without scissor (no scaling, no clipping).
	if srcW == dstW && srcH == dstH && !r.hasScissor {
		if swizzle {
			for i := 0; i < srcSize; i += 4 {
				target.data[i+0] = srcData[i+2] // B←R
				target.data[i+1] = srcData[i+1] // G
				target.data[i+2] = srcData[i+0] // R←B
				target.data[i+3] = srcData[i+3] // A
			}
		} else {
			copy(target.data[:dstSize], srcData[:srcSize])
		}
		return true
	}

	// General blit: handles scaling and/or scissor clipping.
	// Uses nearest-neighbor sampling with pre-computed column map.
	dstRowBytes := dstW * 4
	colMap := make([]int, dstW)
	for dx := blitMinX; dx < blitMaxX; dx++ {
		sx := dx * srcW / dstW
		if sx >= srcW {
			sx = srcW - 1
		}
		colMap[dx] = sx * 4
	}

	for dy := blitMinY; dy < blitMaxY; dy++ {
		sy := dy * srcH / dstH
		if sy >= srcH {
			sy = srcH - 1
		}

		srcRowOff := sy * srcW * 4
		if swizzle {
			for dx := blitMinX; dx < blitMaxX; dx++ {
				srcIdx := srcRowOff + colMap[dx]
				dstIdx := dy*dstRowBytes + dx*4
				target.data[dstIdx+0] = srcData[srcIdx+2]
				target.data[dstIdx+1] = srcData[srcIdx+1]
				target.data[dstIdx+2] = srcData[srcIdx+0]
				target.data[dstIdx+3] = srcData[srcIdx+3]
			}
		} else {
			for dx := blitMinX; dx < blitMaxX; dx++ {
				srcIdx := srcRowOff + colMap[dx]
				dstIdx := dy*dstRowBytes + dx*4
				target.data[dstIdx+0] = srcData[srcIdx+0]
				target.data[dstIdx+1] = srcData[srcIdx+1]
				target.data[dstIdx+2] = srcData[srcIdx+2]
				target.data[dstIdx+3] = srcData[srcIdx+3]
			}
		}
	}
	return true
}

// isBlitFormat reports whether the fullscreen blit can copy texels of format:
// the 8-bit RGBA and BGRA formats, unorm or sRGB.
func isBlitFormat(f gputypes.TextureFormat) bool {
	switch f {
	case gputypes.TextureFormatRGBA8Unorm, gputypes.TextureFormatRGBA8UnormSrgb,
		gputypes.TextureFormatBGRA8Unorm, gputypes.TextureFormatBGRA8UnormSrgb:
		return true
	}
	return false
}

// needsSwizzle returns true when source and destination formats require R/B channel swap.
func needsSwizzle(src, dst gputypes.TextureFormat) bool {
	srcBGRA := src == gputypes.TextureFormatBGRA8Unorm || src == gputypes.TextureFormatBGRA8UnormSrgb
	dstBGRA := dst == gputypes.TextureFormatBGRA8Unorm || dst == gputypes.TextureFormatBGRA8UnormSrgb
	return srcBGRA != dstBGRA
}

// isBGRA returns true when the texture format stores pixels in BGRA byte order.
// Used to determine whether raster pipeline output (RGBA) needs R↔B swap
// before writing to the target texture.
func isBGRA(fmt gputypes.TextureFormat) bool {
	return fmt == gputypes.TextureFormatBGRA8Unorm || fmt == gputypes.TextureFormatBGRA8UnormSrgb
}

// findBoundTexture searches all bind groups for the first texture view binding.
func (r *RenderPassEncoder) findBoundTexture() *TextureView {
	for i := range r.bindGroups {
		bg := r.bindGroups[i]
		if bg == nil {
			continue
		}
		for _, tv := range bg.textureViews {
			if tv != nil {
				return tv
			}
		}
	}
	return nil
}

// executeVertexDraw draws a pipeline without a vertex stage (a module with
// no source): the positions are read from vertex buffer 0 as NDC.
func (r *RenderPassEncoder) executeVertexDraw(target *Texture, w, h int, vertexCount, firstVertex uint32) {
	if r.pipeline.desc == nil {
		return
	}
	layouts := r.pipeline.desc.Vertex.Buffers
	if len(layouts) == 0 {
		return
	}

	pipe := r.rasterPipeline(w, h)
	r.configureRasterPipeline(pipe)
	targets := r.routeColorOutput(pipe)

	triangles := r.fetchTriangles(layouts, vertexCount, firstVertex, w, h)

	// Tier 1 fast-path: fullscreen textured quad → direct memcpy (#241).
	if r.tryFullscreenBlit(triangles, target, w, h) {
		return
	}

	// Determine fragment color source: if vertices carry attributes, interpolate.
	hasAttrs := false
	for i := range triangles {
		if len(triangles[i].V0.Attributes) >= 3 {
			hasAttrs = true
			break
		}
	}

	// A shader with derivatives or implicit-LOD samples runs in quads,
	// whatever the vertices carry: it reads per-fragment input.
	if r.drawQuads(pipe, triangles, targets) {
		return
	}

	// MRT path: when multiple color attachments exist, use the MRT fragment
	// shader to write outputs for all @location(N) targets simultaneously.
	if r.hasMRT() && hasAttrs {
		if mrtFunc, mayDiscard := r.buildMRTFragmentShaderFunc(); mrtFunc != nil {
			pipe.DrawTrianglesWithMRTShader(triangles, mrtFunc, writeMRTLocations(targets), mayDiscard)
			return
		}
	}

	// As in executeShaderDraw: a fragment shader that reads any per-fragment
	// input runs per pixel, one that reads none once for the draw, whether or
	// not the vertex shader writes @location outputs. Only a pipeline without
	// a fragment shader takes its color from the vertices or a uniform.
	switch fragFunc, mayDiscard := r.buildFragmentShaderFunc(); {
	case fragFunc != nil:
		pipe.DrawTrianglesWithFragmentShader(triangles, fragFunc, mayDiscard)
	case r.pipeline.fragment != nil:
		if color, discard := r.executeSPIRVFragment(); !discard {
			pipe.DrawTriangles(triangles, color)
		}
	case hasAttrs, r.hasVertexColors(layouts):
		pipe.DrawTrianglesInterpolated(triangles)
	default:
		pipe.DrawTriangles(triangles, r.resolveFragmentColor())
	}
}

// fetchTriangles reads vertex data from bound buffers, applies viewport transform,
// and groups vertices into triangles (TriangleList topology).
// This is the legacy non-SPIR-V path for single-instance draws without a shader module.
func (r *RenderPassEncoder) fetchTriangles(
	layouts []gputypes.VertexBufferLayout,
	vertexCount, firstVertex uint32,
	targetW, targetH int,
) []raster.Triangle {
	layout := layouts[0]
	vb := r.vertexBufs[0]
	if vb.buffer == nil {
		return nil
	}

	vb.buffer.mu.RLock()
	bufData := vb.buffer.data
	vb.buffer.mu.RUnlock()

	// arrayStride 0 is WebGPU's broadcast: every vertex reads element 0.
	stride := layout.ArrayStride

	// Classify attributes: find position (location 0) and others.
	var posAttr *gputypes.VertexAttribute
	var extraAttrs []gputypes.VertexAttribute
	for i := range layout.Attributes {
		attr := &layout.Attributes[i]
		if attr.ShaderLocation == 0 {
			posAttr = attr
		} else {
			extraAttrs = append(extraAttrs, *attr)
		}
	}
	if posAttr == nil {
		return nil
	}

	// Read all vertices.
	asm := r.newPrimitiveAssembler(targetW, targetH, varyingMasks{})
	var triangles []raster.Triangle
	vertices := make([]raster.ClipSpaceVertex, 0, vertexCount)
	for i := uint32(0); i < vertexCount; i++ {
		if r.isRestart(i) {
			triangles = asm.assemble(triangles, vertices)
			vertices = vertices[:0]
			continue
		}
		vi := r.drawVertexIndex(firstVertex, i)
		base := vb.offset + uint64(vi)*stride

		// Read position. Without a vertex shader the position is taken as
		// NDC: x, y in [-1, 1], z in [0, 1], that is clip space with w = 1.
		pos := readVertexAttribute(bufData, base+posAttr.Offset, posAttr.Format)
		sv := raster.ClipSpaceVertex{Position: [4]float32{pos[0], pos[1], 0, 1}}
		if len(pos) > 2 {
			sv.Position[2] = pos[2]
		}

		// Read extra attributes (color, UV, etc.).
		for _, attr := range extraAttrs {
			vals := readVertexAttribute(bufData, base+attr.Offset, attr.Format)
			sv.Attributes = append(sv.Attributes, vals...)
		}

		// Ensure at least 4 attribute components (RGBA) for interpolated color.
		// RGB vertex colors (Float32x3) need alpha=1.0 padding.
		for len(sv.Attributes) < 4 {
			sv.Attributes = append(sv.Attributes, 1.0)
		}

		vertices = append(vertices, sv)
	}

	return asm.assemble(triangles, vertices)
}

// interpolationMasks returns the attribute lanes the rasterizer must not
// interpolate (raster.Triangle.Flat) and those it interpolates linearly in
// screen space (raster.Triangle.NoPerspective): the lanes of every fragment
// @location input that InterpolatesFlat, or else InterpolatesLinear,
// reports, in the order fragmentInterface.inputs takes them from the
// interpolated attributes. Every other lane is perspective-correct.
func (r *RenderPassEncoder) interpolationMasks() varyingMasks {
	var m varyingMasks
	fi, ok := r.fragmentInterfaceOf()
	if !ok {
		return m
	}
	offset := 0
	for _, li := range fi.locationInputs {
		width := fi.inputWidth(li.varID)
		if offset < 64 {
			lanes := uint64(1<<width-1) << offset
			switch {
			case fi.parsed.InterpolatesFlat(li.varID):
				m.flat |= lanes
			case fi.parsed.InterpolatesLinear(li.varID):
				m.linear |= lanes
			}
		}
		offset += width
	}
	return m
}

// buildExecutionContext creates a shader ExecutionContext populated with all
// bind group resources (buffers, textures, samplers).
func (r *RenderPassEncoder) buildExecutionContext() *shader.ExecutionContext {
	return bindGroupExecutionContext(&r.bindGroups)
}

// bindGroupExecutionContext creates a shader ExecutionContext with the
// resources of the bound groups, for draws and dispatches alike.
func bindGroupExecutionContext(groups *[4]*BindGroup) *shader.ExecutionContext {
	ctx := &shader.ExecutionContext{
		Buffers:  make(map[shader.BindingKey][]byte),
		Textures: make(map[shader.BindingKey]*shader.Texture2D),
		Samplers: make(map[shader.BindingKey]*shader.Sampler),
	}
	for groupIdx, bg := range groups {
		if bg == nil {
			continue
		}
		addBufferBindings(ctx, uint32(groupIdx), bg)
		addTextureBindings(ctx, uint32(groupIdx), bg)
	}
	return ctx
}

// addBufferBindings adds the buffer bindings of bind group groupIdx to ctx,
// each the slice of the buffer's storage its offset, dynamic offset and
// size select, so storage buffer writes land in the buffer itself. Dynamic
// offsets are consumed in binding order by the bindings with
// HasDynamicOffset, as WebGPU orders them.
func addBufferBindings(ctx *shader.ExecutionContext, groupIdx uint32, bg *BindGroup) {
	dynIdx := 0
	for _, bindingIdx := range slices.Sorted(maps.Keys(bg.bufferBindings)) {
		bs := bg.bufferBindings[bindingIdx]
		if bs.buf == nil {
			continue
		}
		off := bs.offset
		if bg.hasDynamicOffset[bindingIdx] && dynIdx < len(bg.dynamicOffsets) {
			off += uint64(bg.dynamicOffsets[dynIdx])
			dynIdx++
		}
		bs.buf.mu.RLock()
		data := bs.buf.data
		end := uint64(len(data))
		if bs.size > 0 && off+bs.size <= end {
			end = off + bs.size
		}
		if off < uint64(len(data)) {
			data = data[off:end]
		}
		ctx.Buffers[shader.BindingKey{Group: groupIdx, Binding: bindingIdx}] = data
		bs.buf.mu.RUnlock()
	}
}

// addTextureBindings adds the texture views and samplers of bind group
// groupIdx to ctx. A texture's Data aliases the texture's storage, so a
// storage texture write (OpImageWrite) lands in the texture itself.
func addTextureBindings(ctx *shader.ExecutionContext, groupIdx uint32, bg *BindGroup) {
	for bindingIdx, tv := range bg.textureViews {
		if tv == nil || tv.texture == nil {
			continue
		}
		tv.texture.mu.RLock()
		ctx.Textures[shader.BindingKey{Group: groupIdx, Binding: bindingIdx}] = viewToShader(tv)
		tv.texture.mu.RUnlock()
	}
	for bindingIdx, samp := range bg.samplers {
		if samp == nil {
			continue
		}
		ctx.Samplers[shader.BindingKey{Group: groupIdx, Binding: bindingIdx}] = samplerResourceToShader(samp)
	}
}

// viewToShader describes texture view tv to the interpreter: the view's mip
// levels and array layers (or the depth slices of a 3D view), each level's
// data aliasing the texture's storage. Levels is filled only for a view of
// more than one level, so the common single-level binding allocates nothing
// beyond the Texture2D itself. The caller holds the texture's lock.
func viewToShader(tv *TextureView) *shader.Texture2D {
	t := tv.texture
	base, mips := tv.baseMipLevel, tv.mipLevels()
	is3D := t.is3D()
	first, layers := tv.baseArrayLayer, tv.arrayLayers()
	if is3D {
		first = 0
	}
	images := func(level uint32) uint32 {
		if !is3D {
			return layers
		}
		_, _, depth := t.levelExtent(level)
		return depth
	}
	w, h, _ := t.levelExtent(base)
	st := &shader.Texture2D{
		Width:  w,
		Height: h,
		Data:   t.levelData(base, first, images(base)),
		// The view's format: an sRGB view of a unorm texture decodes on
		// fetch, a unorm view of an sRGB texture reads the raw bytes. The
		// stride is the texture's storage.
		Format:        uint32(tv.viewFormat()),
		Aspect:        uint32(tv.viewAspect()),
		BytesPerPixel: uint32(formatBytesPerPixel(t.format)),
		MipLevels:     mips,
		SampleCount:   t.sampleCount,
		Layers:        layers,
		Dimension:     viewDimensionToShader(tv.viewDimension()),
	}
	if is3D {
		st.Layers, st.Depth = 1, images(base)
	}
	if mips > 1 {
		st.Levels = make([]shader.TextureLevel, mips)
		for i := range mips {
			lw, lh, _ := t.levelExtent(base + i)
			n := images(base + i)
			st.Levels[i] = shader.TextureLevel{Width: lw, Height: lh, Images: n, Data: t.levelData(base+i, first, n)}
		}
	}
	return st
}

// viewDimensionToShader converts a view dimension to the interpreter's
// TexDim constant.
func viewDimensionToShader(d gputypes.TextureViewDimension) uint32 {
	switch d {
	case gputypes.TextureViewDimension1D:
		return shader.TexDim1D
	case gputypes.TextureViewDimension2DArray:
		return shader.TexDim2DArray
	case gputypes.TextureViewDimensionCube:
		return shader.TexDimCube
	case gputypes.TextureViewDimensionCubeArray:
		return shader.TexDimCubeArray
	case gputypes.TextureViewDimension3D:
		return shader.TexDim3D
	default:
		return shader.TexDim2D
	}
}

// samplerResourceToShader converts a SamplerResource to a shader.Sampler
// using the addressing, filtering and LOD clamps from the HAL descriptor.
// The clamps are taken literally, like every backend's: the root package
// resolves the public descriptor's zero LodMaxClamp to 32.
func samplerResourceToShader(s *SamplerResource) *shader.Sampler {
	if s == nil || s.Desc == nil {
		return &shader.Sampler{LodMaxClamp: shader.LodClampNone} // Default: nearest, repeat, no LOD clamp.
	}
	return &shader.Sampler{
		MinFilter:    filterModeToShader(s.Desc.MinFilter),
		MagFilter:    filterModeToShader(s.Desc.MagFilter),
		MipmapFilter: filterModeToShader(s.Desc.MipmapFilter),
		WrapU:        wrapModeToShader(s.Desc.AddressModeU),
		WrapV:        wrapModeToShader(s.Desc.AddressModeV),
		WrapW:        wrapModeToShader(s.Desc.AddressModeW),
		LodMinClamp:  s.Desc.LodMinClamp,
		LodMaxClamp:  s.Desc.LodMaxClamp,
		Compare:      s.Desc.Compare,
	}
}

// filterModeToShader converts a gputypes.FilterMode to shader filter constant.
func filterModeToShader(mode gputypes.FilterMode) uint32 {
	switch mode {
	case gputypes.FilterModeLinear:
		return shader.FilterLinear
	default:
		return shader.FilterNearest
	}
}

// wrapModeToShader converts a gputypes.AddressMode to shader wrap constant.
func wrapModeToShader(mode gputypes.AddressMode) uint32 {
	switch mode {
	case gputypes.AddressModeClampToEdge:
		return shader.WrapClampToEdge
	case gputypes.AddressModeMirrorRepeat:
		return shader.WrapMirroredRepeat
	default: // AddressModeRepeat or undefined
		return shader.WrapRepeat
	}
}

// intVertexFormat is the layout of an integer vertex format.
type intVertexFormat struct {
	lanes, bytes int
	signed       bool
}

// intVertexFormats are the integer vertex formats.
var intVertexFormats = map[gputypes.VertexFormat]intVertexFormat{
	gputypes.VertexFormatUint8x2:  {2, 1, false},
	gputypes.VertexFormatUint8x4:  {4, 1, false},
	gputypes.VertexFormatSint8x2:  {2, 1, true},
	gputypes.VertexFormatSint8x4:  {4, 1, true},
	gputypes.VertexFormatUint16x2: {2, 2, false},
	gputypes.VertexFormatUint16x4: {4, 2, false},
	gputypes.VertexFormatSint16x2: {2, 2, true},
	gputypes.VertexFormatSint16x4: {4, 2, true},
	gputypes.VertexFormatUint32:   {1, 4, false},
	gputypes.VertexFormatUint32x2: {2, 4, false},
	gputypes.VertexFormatUint32x3: {3, 4, false},
	gputypes.VertexFormatUint32x4: {4, 4, false},
	gputypes.VertexFormatSint32:   {1, 4, true},
	gputypes.VertexFormatSint32x2: {2, 4, true},
	gputypes.VertexFormatSint32x3: {3, 4, true},
	gputypes.VertexFormatSint32x4: {4, 4, true},
}

// readIntVertexAttribute reads an integer attribute of layout f as interface
// lanes (shader.InterfaceValue): each component widened to its 32-bit word,
// zero- or sign-extended, and carried as the word's bits.
func readIntVertexAttribute(d []byte, f intVertexFormat) []float32 {
	if len(d) < f.lanes*f.bytes {
		return nil
	}
	lanes := make([]float32, f.lanes)
	for i := range lanes {
		var w uint32
		switch b := d[i*f.bytes:]; {
		case f.bytes == 1 && f.signed:
			w = uint32(int32(int8(b[0])))
		case f.bytes == 1:
			w = uint32(b[0])
		case f.bytes == 2 && f.signed:
			w = uint32(int32(int16(binary.LittleEndian.Uint16(b))))
		case f.bytes == 2:
			w = uint32(binary.LittleEndian.Uint16(b))
		default:
			w = binary.LittleEndian.Uint32(b)
		}
		lanes[i] = math.Float32frombits(w)
	}
	return lanes
}

// readVertexAttribute reads the attribute at offset as interface lanes
// (shader.InterfaceValue): float values for a float format, the bits of the
// 32-bit words for an integer format.
func readVertexAttribute(data []byte, offset uint64, format gputypes.VertexFormat) []float32 {
	if int(offset) >= len(data) {
		return nil
	}
	d := data[offset:]
	if f, ok := intVertexFormats[format]; ok {
		return readIntVertexAttribute(d, f)
	}

	switch format {
	case gputypes.VertexFormatFloat32:
		if len(d) < 4 {
			return nil
		}
		return []float32{math.Float32frombits(binary.LittleEndian.Uint32(d))}

	case gputypes.VertexFormatFloat32x2:
		if len(d) < 8 {
			return nil
		}
		return []float32{
			math.Float32frombits(binary.LittleEndian.Uint32(d[0:])),
			math.Float32frombits(binary.LittleEndian.Uint32(d[4:])),
		}

	case gputypes.VertexFormatFloat32x3:
		if len(d) < 12 {
			return nil
		}
		return []float32{
			math.Float32frombits(binary.LittleEndian.Uint32(d[0:])),
			math.Float32frombits(binary.LittleEndian.Uint32(d[4:])),
			math.Float32frombits(binary.LittleEndian.Uint32(d[8:])),
		}

	case gputypes.VertexFormatFloat32x4:
		if len(d) < 16 {
			return nil
		}
		return []float32{
			math.Float32frombits(binary.LittleEndian.Uint32(d[0:])),
			math.Float32frombits(binary.LittleEndian.Uint32(d[4:])),
			math.Float32frombits(binary.LittleEndian.Uint32(d[8:])),
			math.Float32frombits(binary.LittleEndian.Uint32(d[12:])),
		}
	}
	return readNormVertexAttribute(d, format)
}

// readNormVertexAttribute reads an attribute of a normalized, half-float or
// packed format as float lanes; nil for a format it does not know or data
// too short for it.
func readNormVertexAttribute(d []byte, format gputypes.VertexFormat) []float32 {
	if uint64(len(d)) < format.Size() {
		return nil
	}
	u8 := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(d[i]) / 255
		}
		return out
	}
	s8 := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = max(float32(int8(d[i]))/127, -1)
		}
		return out
	}
	u16 := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(binary.LittleEndian.Uint16(d[2*i:])) / 65535
		}
		return out
	}
	s16 := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = max(float32(int16(binary.LittleEndian.Uint16(d[2*i:])))/32767, -1)
		}
		return out
	}
	f16 := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = shader.HalfToFloat32(binary.LittleEndian.Uint16(d[2*i:]))
		}
		return out
	}
	switch format {
	case gputypes.VertexFormatUnorm8x2:
		return u8(2)
	case gputypes.VertexFormatUnorm8x4:
		return u8(4)
	case gputypes.VertexFormatSnorm8x2:
		return s8(2)
	case gputypes.VertexFormatSnorm8x4:
		return s8(4)
	case gputypes.VertexFormatUnorm16x2:
		return u16(2)
	case gputypes.VertexFormatUnorm16x4:
		return u16(4)
	case gputypes.VertexFormatSnorm16x2:
		return s16(2)
	case gputypes.VertexFormatSnorm16x4:
		return s16(4)
	case gputypes.VertexFormatFloat16x2:
		return f16(2)
	case gputypes.VertexFormatFloat16x4:
		return f16(4)
	case gputypes.VertexFormatUnorm1010102:
		w := binary.LittleEndian.Uint32(d)
		return []float32{
			float32(w&1023) / 1023, float32(w>>10&1023) / 1023,
			float32(w>>20&1023) / 1023, float32(w>>30) / 3,
		}
	}
	return nil
}

// hasVertexColors returns true if the vertex layout has color-like attributes
// (4+ float components) beyond position (location 0).
func (r *RenderPassEncoder) hasVertexColors(layouts []gputypes.VertexBufferLayout) bool {
	if len(layouts) == 0 {
		return false
	}
	for _, attr := range layouts[0].Attributes {
		if attr.ShaderLocation == 0 {
			continue
		}
		// 3 or 4-component attribute is likely RGB/RGBA color.
		switch attr.Format {
		case gputypes.VertexFormatFloat32x3, gputypes.VertexFormatFloat32x4, gputypes.VertexFormatUnorm8x4:
			return true
		}
	}
	return false
}

// resolveFragmentColor determines the solid color for non-color-interpolated draws.
// Checks uniform buffers in bind groups for color data, falls back to white.
func (r *RenderPassEncoder) resolveFragmentColor() [4]float32 {
	// Try reading a color from the first uniform buffer in any bind group.
	for i := range r.bindGroups {
		bg := r.bindGroups[i]
		if bg == nil {
			continue
		}
		for _, bs := range bg.bufferBindings {
			if bs.buf == nil {
				continue
			}
			bs.buf.mu.RLock()
			d := bs.buf.data
			if bs.offset > 0 && bs.offset < uint64(len(d)) {
				d = d[bs.offset:]
			}
			if len(d) < 16 {
				bs.buf.mu.RUnlock()
				continue
			}
			// Attempt to read 4 floats as RGBA color.
			cr := math.Float32frombits(binary.LittleEndian.Uint32(d[0:]))
			cg := math.Float32frombits(binary.LittleEndian.Uint32(d[4:]))
			cb := math.Float32frombits(binary.LittleEndian.Uint32(d[8:]))
			ca := math.Float32frombits(binary.LittleEndian.Uint32(d[12:]))
			bs.buf.mu.RUnlock()

			// Sanity check: values should be in [0,1] range for normalized color.
			if cr >= 0 && cr <= 1 && cg >= 0 && cg <= 1 && cb >= 0 && cb <= 1 && ca >= 0 && ca <= 1 {
				return [4]float32{cr, cg, cb, ca}
			}
		}
	}

	return [4]float32{1, 1, 1, 1} // Default: white.
}

// executeSPIRVFragment runs the fragment shader entry point to get a color.
// Falls back to white if no fragment shader is available.
// It is used only when the shader reads no per-fragment input (see
// buildFragmentShaderFunc). discard reports that the invocation discarded,
// which then holds for every fragment of the draw.
func (r *RenderPassEncoder) executeSPIRVFragment() (color [4]float32, discard bool) {
	if r.pipeline.desc.Fragment == nil {
		return [4]float32{1, 1, 1, 1}, false
	}

	parsed := r.pipeline.fragment
	if parsed == nil {
		return [4]float32{1, 1, 1, 1}, false
	}

	fsEntry := r.pipeline.desc.Fragment.EntryPoint
	ep, ok := parsed.EntryPoints[fsEntry]
	if !ok || ep.ExecutionModel != shader.ExecutionModelFragment {
		return [4]float32{1, 1, 1, 1}, false
	}

	// Find the output variable (location 0).
	var colorVarID uint32
	hasColorOut := false
	for _, varID := range ep.InterfaceIDs {
		vi, ok := parsed.Variables[varID]
		if !ok || vi.StorageClass != shader.StorageClassOutput {
			continue
		}
		loc := parsed.GetLocation(varID)
		if loc == 0 {
			colorVarID = varID
			hasColorOut = true
			break
		}
	}

	if !hasColorOut {
		return [4]float32{1, 1, 1, 1}, false
	}

	// No per-fragment input, so one invocation stands for every fragment of
	// the draw; it still reads the bound resources (uniforms, textures).
	outputs, err := parsed.ExecuteWithContext(fsEntry, r.buildExecutionContext())
	if errors.Is(err, shader.ErrDiscarded) {
		return [4]float32{}, true
	}
	if err != nil {
		return [4]float32{1, 1, 1, 1}, false
	}

	colorVal, ok := outputs[colorVarID]
	if !ok {
		return [4]float32{1, 1, 1, 1}, false
	}

	return fragmentColor(colorVal, colorKindOf(r.colorFormat(0))), false
}

// fragmentColor returns a fragment shader color output as the four channels
// the color target of kind stores (colorTarget): float values, or for an
// integer target the bits of the 32-bit integers. Integer scalars and vectors
// hold their lanes as words in Value.U, so every channel is exact.
func fragmentColor(v shader.Value, kind colorKind) [4]float32 {
	if kind == colorKindFloat {
		switch v.Tag {
		case shader.TagUint32:
			return [4]float32{float32(v.U[0]), 0, 0, 1}
		case shader.TagInt32:
			return [4]float32{float32(int32(v.U[0])), 0, 0, 1}
		}
		return shader.Vec4ToFloat32(v)
	}
	switch v.Tag {
	case shader.TagUint32, shader.TagInt32:
		return intBitsColor([4]uint32{v.U[0], 0, 0, 1})
	case shader.TagUVec2, shader.TagUVec3, shader.TagUVec4,
		shader.TagIVec2, shader.TagIVec3, shader.TagIVec4:
		// Integer vectors hold their lanes as words: exact.
		bits := [4]uint32{0, 0, 0, 1}
		copy(bits[:v.Lanes()], v.U[:v.Lanes()])
		return intBitsColor(bits)
	}
	f := shader.Vec4ToFloat32(v)
	var bits [4]uint32
	for i, c := range f {
		if kind == colorKindSint {
			bits[i] = uint32(int32(c))
		} else {
			bits[i] = uint32(int64(c))
		}
	}
	return intBitsColor(bits)
}

// fragmentInterface classifies the interface variables of a fragment entry
// point: the @location inputs fed from interpolated attributes, the position
// builtin (FragCoord) and the @location outputs.
type fragmentInterface struct {
	parsed         *shader.Module
	entry          string
	locationInputs []fragmentLocationVar
	outputs        []fragmentLocationVar
	fragCoordVar   uint32 // 0 when the shader does not read @builtin(position)
	hasInputs      bool   // any Input variable, location or builtin
}

type fragmentLocationVar struct {
	varID    uint32
	location int
}

// fragmentInterfaceOf returns the classified interface of the pipeline's
// fragment entry point, or false when there is no SPIR-V fragment stage.
func (r *RenderPassEncoder) fragmentInterfaceOf() (fragmentInterface, bool) {
	if r.pipeline == nil || r.pipeline.desc == nil || r.pipeline.desc.Fragment == nil || r.pipeline.fragment == nil {
		return fragmentInterface{}, false
	}
	parsed := r.pipeline.fragment
	fi := fragmentInterface{parsed: parsed, entry: r.pipeline.desc.Fragment.EntryPoint}
	ep, ok := parsed.EntryPoints[fi.entry]
	if !ok || ep.ExecutionModel != shader.ExecutionModelFragment {
		return fragmentInterface{}, false
	}
	for _, varID := range ep.InterfaceIDs {
		vi, exists := parsed.Variables[varID]
		if !exists {
			continue
		}
		loc := parsed.GetLocation(varID)
		switch vi.StorageClass {
		case shader.StorageClassInput:
			fi.hasInputs = true
			if loc >= 0 {
				fi.locationInputs = append(fi.locationInputs, fragmentLocationVar{varID: varID, location: loc})
			} else if parsed.GetBuiltIn(varID) == shader.BuiltInFragCoord {
				fi.fragCoordVar = varID
			}
		case shader.StorageClassOutput:
			if loc >= 0 {
				fi.outputs = append(fi.outputs, fragmentLocationVar{varID: varID, location: loc})
			}
		}
	}
	// By ascending location: the order of the interpolated attributes
	// (varyingLayout), whatever order either stage declares them in.
	slices.SortStableFunc(fi.locationInputs, func(a, b fragmentLocationVar) int {
		return a.location - b.location
	})
	return fi, true
}

// inputWidth returns the number of attribute lanes @location input varID
// takes: its component count, 4 for a type without one.
func (fi *fragmentInterface) inputWidth(varID uint32) int {
	if width := fi.parsed.GetTypeComponentCount(varID); width != 0 {
		return width
	}
	return 4
}

// inputs builds the input values of one fragment invocation. Interpolated
// attributes are the flat concatenation of the fragment's @location inputs in
// location order, each fed by the vertex output of that location
// (varyingLayout); they are handed back by component count and converted by
// each input's type (shader.Module.InterfaceValue). The position builtin is
// the pixel center in framebuffer coordinates, the depth and 1/w.
func (fi *fragmentInterface) inputs(frag *raster.Fragment) map[uint32]shader.Value {
	return fi.fillInputs(frag, make(map[uint32]shader.Value, len(fi.locationInputs)+1))
}

// fillInputs stores the input values of frag (see inputs) in inputs, which
// it creates when nil, and returns it. The quad path reuses one map per
// lane, so it allocates no map per fragment.
func (fi *fragmentInterface) fillInputs(frag *raster.Fragment, inputs map[uint32]shader.Value) map[uint32]shader.Value {
	if inputs == nil {
		inputs = make(map[uint32]shader.Value, len(fi.locationInputs)+1)
	}
	attrs := frag.Attributes
	offset := 0
	for _, li := range fi.locationInputs {
		if offset >= len(attrs) {
			break
		}
		end := min(offset+fi.inputWidth(li.varID), len(attrs))
		inputs[li.varID] = fi.parsed.InterfaceValue(li.varID, attrs[offset:end])
		offset = end
	}
	if fi.fragCoordVar != 0 {
		inputs[fi.fragCoordVar] = shader.ValVec4(float32(frag.X)+0.5, float32(frag.Y)+0.5, frag.Depth, frag.InvW)
	}
	return inputs
}

// buildQuadShaderFunc creates a raster.QuadShaderFunc that runs the SPIR-V
// fragment shader for a 2x2 quad at a time (shader.Module.ExecuteQuad) and
// returns every lane's colors by @location, as buildMRTFragmentShaderFunc
// does per fragment. It is built only for a shader that needs quads: one
// whose entry point reaches a derivative or an implicit-LOD sample
// (shader.Module.NeedsQuads), and that reads a per-fragment input. Every
// other shader keeps the cheaper per-fragment path, whose results are the
// same for it. The second result reports whether the shader may discard.
func (r *RenderPassEncoder) buildQuadShaderFunc() (raster.QuadShaderFunc, bool) {
	fi, ok := r.fragmentInterfaceOf()
	if !ok || !fi.hasInputs || len(fi.outputs) == 0 || !fi.parsed.NeedsQuads(fi.entry) {
		return nil, false
	}
	numOutputs := 0
	for _, lo := range fi.outputs {
		numOutputs = max(numOutputs, lo.location+1)
	}

	ctx := r.buildExecutionContext()
	kinds := r.colorKinds()
	a2c := r.alphaToCoverageSamples()

	// One set of input and output maps and color slices for the whole draw:
	// the raster reads a quad's colors before it runs the next quad.
	var sq shader.Quad
	var colors [raster.QuadLanes][][4]float32
	storage := make([][4]float32, raster.QuadLanes*numOutputs)
	for lane := range colors {
		colors[lane] = storage[lane*numOutputs : (lane+1)*numOutputs : (lane+1)*numOutputs]
	}

	return func(q *raster.Quad, helpers uint8) (*[raster.QuadLanes][][4]float32, uint8) {
		for lane := range q.Frags {
			sq.Inputs[lane] = fi.fillInputs(&q.Frags[lane], sq.Inputs[lane])
		}
		sq.Helpers = helpers
		if err := fi.parsed.ExecuteQuad(fi.entry, ctx, &sq); err != nil {
			// As the per-fragment paths do on an error: white for every target.
			for _, c := range colors {
				for i := range c {
					c[i] = [4]float32{1, 1, 1, 1}
				}
			}
			return &colors, 0
		}
		for lane, c := range colors {
			clear(c)
			for _, lo := range fi.outputs {
				if v, ok := sq.Outputs[lane][lo.varID]; ok {
					c[lo.location] = fragmentColor(v, kindAt(kinds, lo.location))
				}
			}
		}
		discarded := sq.Discarded
		if a2c != 0 {
			// Alpha to coverage: a lane keeps the samples its location 0
			// alpha selects, and one left with none writes nothing.
			for lane := range colors {
				frag := &q.Frags[lane]
				frag.Coverage &= alphaCoverage(colors[lane][0][3], a2c)
				if frag.Coverage == 0 {
					discarded |= 1 << lane
				}
			}
		}
		return &colors, discarded
	}, r.pipeline.fragmentMayDiscard || a2c != 0
}

// drawQuads draws triangles through buildQuadShaderFunc and reports true,
// or reports false when the fragment shader does not need quads.
func (r *RenderPassEncoder) drawQuads(pipe *raster.Pipeline, triangles []raster.Triangle, targets []*colorTarget) bool {
	quadFunc, mayDiscard := r.buildQuadShaderFunc()
	if quadFunc == nil {
		return false
	}
	var mrtOut raster.MRTOutput
	if r.hasMRT() {
		mrtOut = writeMRTLocations(targets)
	}
	pipe.DrawTrianglesWithQuadShader(triangles, quadFunc, mrtOut, mayDiscard)
	return true
}

// buildFragmentShaderFunc creates a raster.FragmentShaderFunc that executes
// the SPIR-V fragment shader per pixel and returns the location 0 color, and
// whether the shader may discard (the raster then runs it before the depth
// and stencil tests).
//
// Returns nil when the shader reads no per-fragment input (no @location input
// and no builtin): every fragment then gets the same result, and the caller
// uses executeSPIRVFragment once for the draw.
func (r *RenderPassEncoder) buildFragmentShaderFunc() (raster.FragmentShaderFunc, bool) {
	fi, ok := r.fragmentInterfaceOf()
	if !ok || !fi.hasInputs {
		return nil, false
	}
	var colorOutputVarID uint32
	for _, o := range fi.outputs {
		if o.location == 0 {
			colorOutputVarID = o.varID
		}
	}
	if colorOutputVarID == 0 {
		return nil, false
	}

	// Build execution context with bind group resources (uniform buffers, textures, etc.).
	ctx := r.buildExecutionContext()
	kind := colorKindOf(r.colorFormat(0))
	a2c := r.alphaToCoverageSamples()

	return func(frag *raster.Fragment) ([4]float32, bool) {
		ctx.Inputs = fi.inputs(frag)
		outputs, err := fi.parsed.ExecuteWithContext(fi.entry, ctx)
		if errors.Is(err, shader.ErrDiscarded) {
			return [4]float32{}, true
		}
		if err != nil {
			return [4]float32{1, 1, 1, 1}, false
		}

		colorVal, ok := outputs[colorOutputVarID]
		if !ok {
			return [4]float32{1, 1, 1, 1}, false
		}
		color := fragmentColor(colorVal, kind)
		if a2c != 0 {
			// Alpha to coverage: the fragment keeps the samples its alpha
			// selects; with none left it writes nothing, depth included.
			frag.Coverage &= alphaCoverage(color[3], a2c)
			return color, frag.Coverage == 0
		}
		return color, false
	}, r.pipeline.fragmentMayDiscard || a2c != 0
}

// buildMRTFragmentShaderFunc creates a raster.MRTFragmentShaderFunc that executes
// the SPIR-V fragment shader per pixel and returns colors for ALL @location(N)
// outputs, supporting Multiple Render Targets. The returned slice is indexed by
// location number (0..N).
//
// A shader that reads no per-fragment input gives every fragment the same
// colors: it runs once, here, and the function returns that result. Returns
// nil when the shader has no @location output. The second result reports
// whether a fragment may be discarded.
func (r *RenderPassEncoder) buildMRTFragmentShaderFunc() (raster.MRTFragmentShaderFunc, bool) {
	fi, ok := r.fragmentInterfaceOf()
	if !ok || len(fi.outputs) == 0 {
		return nil, false
	}

	// Determine the max output location to size the result slice.
	maxLoc := 0
	for _, lo := range fi.outputs {
		if lo.location > maxLoc {
			maxLoc = lo.location
		}
	}
	numOutputs := maxLoc + 1

	ctx := r.buildExecutionContext()
	kinds := r.colorKinds()
	a2c := r.alphaToCoverageSamples()

	// shade runs the shader with ctx's inputs and returns the colors by
	// location.
	shade := func() ([][4]float32, bool) {
		outputs, err := fi.parsed.ExecuteWithContext(fi.entry, ctx)
		if errors.Is(err, shader.ErrDiscarded) {
			return nil, true
		}
		result := make([][4]float32, numOutputs)
		if err != nil {
			// On error, return white for all targets.
			for i := range result {
				result[i] = [4]float32{1, 1, 1, 1}
			}
			return result, false
		}
		for _, lo := range fi.outputs {
			if colorVal, ok := outputs[lo.varID]; ok {
				result[lo.location] = fragmentColor(colorVal, kindAt(kinds, lo.location))
			}
		}
		return result, false
	}
	// cover applies alpha to coverage to a shaded fragment.
	cover := func(frag *raster.Fragment, colors [][4]float32) bool {
		if a2c == 0 {
			return false
		}
		frag.Coverage &= alphaCoverage(colors[0][3], a2c)
		return frag.Coverage == 0
	}

	if !fi.hasInputs {
		ctx.Inputs = nil
		colors, discard := shade()
		return func(frag *raster.Fragment) ([][4]float32, bool) {
			if discard {
				return nil, true
			}
			return colors, cover(frag, colors)
		}, discard || a2c != 0
	}

	return func(frag *raster.Fragment) ([][4]float32, bool) {
		ctx.Inputs = fi.inputs(frag)
		colors, discard := shade()
		if discard {
			return nil, true
		}
		return colors, cover(frag, colors)
	}, r.pipeline.fragmentMayDiscard || a2c != 0
}

// clampBlitBounds narrows blit iteration bounds to the scissor rectangle.
// Returns the clamped (minX, minY, maxX, maxY).
func clampBlitBounds(minX, minY, maxX, maxY int, scissor [4]uint32) (int, int, int, int) {
	sx := int(scissor[0])
	sy := int(scissor[1])
	sw := int(scissor[2])
	sh := int(scissor[3])
	if sx > minX {
		minX = sx
	}
	if sy > minY {
		minY = sy
	}
	if sx+sw < maxX {
		maxX = sx + sw
	}
	if sy+sh < maxY {
		maxY = sy + sh
	}
	return minX, minY, maxX, maxY
}

// rasterPipeline returns the pass's raster pipeline for an extent: created by
// the pass's first draw and reset for each further draw, so the color and
// depth buffers a draw needs are allocated once per pass instead of once per
// draw (#419). The extent is the pass's render area, the same for every draw
// of the pass, so the reset keeps the allocations; a draw of another size gets
// a pipeline of its own.
func (r *RenderPassEncoder) rasterPipeline(w, h int) *raster.Pipeline {
	if r.drawPipe == nil || r.drawPipe.Width() != w || r.drawPipe.Height() != h {
		r.drawPipe = raster.NewPipeline(w, h)
		return r.drawPipe
	}
	r.drawPipe.Reset(w, h)
	return r.drawPipe
}

// configureRasterPipeline applies scissor, depth, stencil, and blend state
// from the command encoder to the raster pipeline of a draw. This is the
// single point where WebGPU render pass state is translated to the raster
// package's config.
func (r *RenderPassEncoder) configureRasterPipeline(pipe *raster.Pipeline) {
	// Viewport: primitives are rasterized only on the pixels whose centers
	// lie in the viewport rectangle (the clip volume ends at its edges).
	xf := r.viewportTransform(pipe.Width(), pipe.Height())
	pipe.SetViewport(xf.PixelBounds(pipe.Width(), pipe.Height()))

	// Scissor: clip fragments to the scissor rectangle set by SetScissorRect.
	if r.hasScissor {
		pipe.SetScissor(&raster.Rect{
			X:      int(r.scissorRect[0]),
			Y:      int(r.scissorRect[1]),
			Width:  int(r.scissorRect[2]),
			Height: int(r.scissorRect[3]),
		})
	}

	if r.pipeline == nil || r.pipeline.desc == nil {
		return
	}

	// Face culling. Set before the DepthStencil early return below: a
	// pipeline without depth/stencil culls too (P1-SW-014 — the raster
	// pipeline stayed at CullNone for every draw).
	// Points and lines have no facing: they are never culled.
	triangles := isTriangleTopology(r.pipeline.desc.Primitive.Topology)
	if triangles {
		pipe.SetCullMode(convertCullMode(r.pipeline.desc.Primitive.CullMode))
	}
	pipe.SetFrontFace(convertFrontFace(r.pipeline.desc.Primitive.FrontFace))

	// Coverage is tested at the pipeline's samples, under its mask (only
	// the low 32 bits are used, as in WebGPU).
	multisample := r.pipeline.desc.Multisample
	pipe.SetMultisampleState(raster.MultisampleState{Count: int(multisample.Count), Mask: uint32(multisample.Mask)})

	// Blending happens in the color targets (routeColorOutput), in each
	// attachment's format.

	// Depth and stencil state from the render pipeline descriptor.
	if r.pipeline.desc.DepthStencil == nil {
		return
	}
	ds := r.pipeline.desc.DepthStencil

	// Every draw of the pass tests against and writes into the pass's depth
	// buffer, the depth attachment's contents.
	if d := r.passDepthBuffer; d != nil && d.Width() == pipe.Width() && d.Height() == pipe.Height() {
		pipe.SetDepthBuffer(d)
	}

	// Depth testing.
	depthCompare := convertCompareFunction(ds.DepthCompare)
	depthEnabled := ds.DepthCompare != gputypes.CompareFunctionUndefined &&
		ds.DepthCompare != gputypes.CompareFunctionAlways
	pipe.SetDepthTest(depthEnabled, depthCompare)
	pipe.SetDepthWrite(ds.DepthWriteEnabled)

	// Depth bias moves the depth of a triangle's fragments
	// (primitiveAssembler.applyDepthBias); the result is clamped to the
	// viewport's depth range.
	if triangles && hasDepthBias(ds) {
		pipe.SetDepthClamp(min(xf.MinDepth, xf.MaxDepth), max(xf.MinDepth, xf.MaxDepth))
	}

	// Stencil: front-facing triangles use stencilFront, back-facing ones
	// stencilBack (index.bs "stencil test"). The test runs when either face is
	// not the default, as Vulkan's stencilTestEnable and Dawn's UsesStencil
	// decide; a default face then gets compare "always", ops "keep", which
	// leaves its fragments and the stencil values unchanged.
	if (isStencilEnabled(ds.StencilFront) || isStencilEnabled(ds.StencilBack)) && r.passStencilBuffer != nil {
		// Use the persistent stencil buffer created at BeginRenderPass.
		// This is the same buffer for ALL draw calls in this pass, matching
		// GPU behavior where the depth/stencil attachment texture persists.
		pipe.SetStencilBuffer(r.passStencilBuffer)
		pipe.SetStencilFaceStates(r.stencilFaceState(ds, ds.StencilFront), r.stencilFaceState(ds, ds.StencilBack))
	}
}

// stencilFaceState is the raster stencil state of one face of ds, with the
// pass's stencil reference. Undefined members convert to their spec defaults
// (compare "always", op "keep"), as absent members do.
func (r *RenderPassEncoder) stencilFaceState(ds *hal.DepthStencilState, sf hal.StencilFaceState) raster.StencilState {
	return raster.StencilState{
		Enabled:     true,
		ReadMask:    uint8(ds.StencilReadMask),
		WriteMask:   uint8(ds.StencilWriteMask),
		Compare:     convertCompareFunction(sf.Compare),
		FailOp:      convertStencilOp(sf.FailOp),
		DepthFailOp: convertStencilOp(sf.DepthFailOp),
		PassOp:      convertStencilOp(sf.PassOp),
		Reference:   uint8(r.stencilRef),
	}
}

// isStencilEnabled returns true if the stencil face state is not the WebGPU
// default (compare "always", all ops "keep"), the rule core's
// stencilFaceIgnored applies. An Undefined member counts as its default, as an
// absent member does; a face with an Undefined compare and a real op still
// writes the stencil.
func isStencilEnabled(sf hal.StencilFaceState) bool {
	keep := func(op gputypes.StencilOperation) bool {
		return op == hal.StencilOperationKeep || op == gputypes.StencilOperationUndefined
	}
	return (sf.Compare != gputypes.CompareFunctionAlways && sf.Compare != gputypes.CompareFunctionUndefined) ||
		!keep(sf.FailOp) || !keep(sf.DepthFailOp) || !keep(sf.PassOp)
}

// convertCullMode maps gputypes.CullMode to raster.CullMode. The values differ
// (raster uses iota), so the mapping is explicit.
func convertCullMode(m gputypes.CullMode) raster.CullMode {
	switch m {
	case gputypes.CullModeFront:
		return raster.CullFront
	case gputypes.CullModeBack:
		return raster.CullBack
	default:
		return raster.CullNone
	}
}

// convertFrontFace maps gputypes.FrontFace to raster.FrontFace.
func convertFrontFace(f gputypes.FrontFace) raster.FrontFace {
	if f == gputypes.FrontFaceCW {
		return raster.FrontFaceCW
	}
	return raster.FrontFaceCCW
}

// convertCompareFunction maps gputypes.CompareFunction to raster.CompareFunc.
func convertCompareFunction(cf gputypes.CompareFunction) raster.CompareFunc {
	switch cf {
	case gputypes.CompareFunctionNever:
		return raster.CompareNever
	case gputypes.CompareFunctionLess:
		return raster.CompareLess
	case gputypes.CompareFunctionEqual:
		return raster.CompareEqual
	case gputypes.CompareFunctionLessEqual:
		return raster.CompareLessEqual
	case gputypes.CompareFunctionGreater:
		return raster.CompareGreater
	case gputypes.CompareFunctionNotEqual:
		return raster.CompareNotEqual
	case gputypes.CompareFunctionGreaterEqual:
		return raster.CompareGreaterEqual
	case gputypes.CompareFunctionAlways:
		return raster.CompareAlways
	default:
		return raster.CompareAlways
	}
}

// convertStencilOp maps gputypes.StencilOperation to raster.StencilOp.
func convertStencilOp(op gputypes.StencilOperation) raster.StencilOp {
	switch op {
	case hal.StencilOperationZero:
		return raster.StencilOpZero
	case hal.StencilOperationReplace:
		return raster.StencilOpReplace
	case hal.StencilOperationInvert:
		return raster.StencilOpInvert
	case hal.StencilOperationIncrementClamp:
		return raster.StencilOpIncrementClamp
	case hal.StencilOperationDecrementClamp:
		return raster.StencilOpDecrementClamp
	case hal.StencilOperationIncrementWrap:
		return raster.StencilOpIncrementWrap
	case hal.StencilOperationDecrementWrap:
		return raster.StencilOpDecrementWrap
	default: // Keep or undefined
		return raster.StencilOpKeep
	}
}

// convertBlendState maps a gputypes.BlendState to raster.BlendState.
func convertBlendState(bs *gputypes.BlendState) raster.BlendState {
	return raster.BlendState{
		Enabled:  true,
		SrcColor: convertBlendFactor(bs.Color.SrcFactor),
		DstColor: convertBlendFactor(bs.Color.DstFactor),
		ColorOp:  convertBlendOp(bs.Color.Operation),
		SrcAlpha: convertBlendFactor(bs.Alpha.SrcFactor),
		DstAlpha: convertBlendFactor(bs.Alpha.DstFactor),
		AlphaOp:  convertBlendOp(bs.Alpha.Operation),
	}
}

// convertBlendFactor maps gputypes.BlendFactor to raster.BlendFactor.
func convertBlendFactor(f gputypes.BlendFactor) raster.BlendFactor {
	switch f {
	case gputypes.BlendFactorZero:
		return raster.BlendFactorZero
	case gputypes.BlendFactorOne:
		return raster.BlendFactorOne
	case gputypes.BlendFactorSrc:
		return raster.BlendFactorSrc
	case gputypes.BlendFactorOneMinusSrc:
		return raster.BlendFactorOneMinusSrc
	case gputypes.BlendFactorSrcAlpha:
		return raster.BlendFactorSrcAlpha
	case gputypes.BlendFactorOneMinusSrcAlpha:
		return raster.BlendFactorOneMinusSrcAlpha
	case gputypes.BlendFactorDst:
		return raster.BlendFactorDst
	case gputypes.BlendFactorOneMinusDst:
		return raster.BlendFactorOneMinusDst
	case gputypes.BlendFactorDstAlpha:
		return raster.BlendFactorDstAlpha
	case gputypes.BlendFactorOneMinusDstAlpha:
		return raster.BlendFactorOneMinusDstAlpha
	case gputypes.BlendFactorSrcAlphaSaturated:
		return raster.BlendFactorSrcAlphaSaturated
	case gputypes.BlendFactorConstant:
		return raster.BlendFactorConstant
	case gputypes.BlendFactorOneMinusConstant:
		return raster.BlendFactorOneMinusConstant
	default:
		return raster.BlendFactorOne
	}
}

// convertBlendOp maps gputypes.BlendOperation to raster.BlendOperation.
func convertBlendOp(op gputypes.BlendOperation) raster.BlendOperation {
	switch op {
	case gputypes.BlendOperationAdd:
		return raster.BlendOpAdd
	case gputypes.BlendOperationSubtract:
		return raster.BlendOpSubtract
	case gputypes.BlendOperationReverseSubtract:
		return raster.BlendOpReverseSubtract
	case gputypes.BlendOperationMin:
		return raster.BlendOpMin
	case gputypes.BlendOperationMax:
		return raster.BlendOpMax
	default:
		return raster.BlendOpAdd
	}
}

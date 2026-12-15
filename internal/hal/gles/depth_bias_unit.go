// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build (windows || linux) && !(js && wasm)

package gles

import (
	"math"
	"strings"
	"unsafe"

	"github.com/gogpu/wgpu/internal/hal"
	"github.com/gogpu/wgpu/internal/hal/gles/gl"
)

// depthBiasProbeUnits is the polygon offset the probe draws with. On a
// 32-bit float depth buffer at depth 0.5 one WebGPU depth bias unit is 2^-24
// (Vulkan's and Direct3D's rule for a float format: 2^(exponent of the depth
// - 23)), so 2^20 units move the depth by depthBiasProbeOffset.
const (
	depthBiasProbeUnits  = 1 << 20
	depthBiasProbeOffset = 1.0 / 16
)

// measureDepthBiasUnitScale returns the factor that turns a WebGPU depth
// bias into glPolygonOffset units on this driver.
//
// GL defines one unit as "the smallest value guaranteed to produce a
// resolvable offset for a given implementation", so its size is the
// driver's choice. Mesa uses the Vulkan and Direct3D unit; NVIDIA's GL
// driver uses twice that (measured on 16-bit unorm and 32-bit float depth),
// which doubled every depth bias. The probe draws at depth 0.5 with a known
// offset into a 1x1 float depth buffer and reads the result back.
//
// It returns 1 wherever it does not measure (depthBiasProbeWanted), where a
// step fails, or where the result is not a power of two between 1/4 and 4.
func measureDepthBiasUnitScale(ctx *gl.Context, isES bool, glMajor, glMinor int, renderer string) float32 {
	if !depthBiasProbeWanted(isES, glMajor, glMinor, renderer) {
		return 1
	}
	const (
		vs = "#version 330 core\nvoid main() {\n" +
			"  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n" +
			"  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n}\n"
		fs = "#version 330 core\nvoid main() {}\n"
	)
	program := depthBiasProbeProgram(ctx, vs, fs)
	if program == 0 {
		return 1
	}
	defer ctx.DeleteProgram(program)

	var prevFBO, prevVAO int32
	ctx.GetIntegerv(gl.FRAMEBUFFER_BINDING, &prevFBO)
	ctx.GetIntegerv(gl.VERTEX_ARRAY_BINDING, &prevVAO)

	fbo := ctx.GenFramebuffers(1)
	depth := ctx.GenRenderbuffers(1)
	vao := ctx.GenVertexArrays(1)
	defer func() {
		ctx.BindFramebuffer(gl.FRAMEBUFFER, uint32(prevFBO))
		ctx.BindRenderbuffer(gl.RENDERBUFFER, 0)
		ctx.BindVertexArray(uint32(prevVAO))
		ctx.UseProgram(0)
		ctx.DeleteFramebuffers(fbo)
		ctx.DeleteRenderbuffers(depth)
		ctx.DeleteVertexArrays(vao)
		// Back to the state a new context has.
		ctx.Disable(gl.POLYGON_OFFSET_FILL)
		ctx.PolygonOffset(0, 0)
		ctx.Disable(gl.DEPTH_TEST)
		ctx.DepthFunc(gl.LESS)
		for ctx.GetError() != 0 { //nolint:revive // drain: a probe error must not surface in a later check
		}
	}()

	ctx.BindRenderbuffer(gl.RENDERBUFFER, depth)
	ctx.RenderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT32F, 1, 1)
	ctx.BindFramebuffer(gl.FRAMEBUFFER, fbo)
	ctx.FramebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth)
	// Depth only: the measurement needs no color.
	ctx.DrawBuffers([]uint32{0}) // GL_NONE
	if ctx.CheckFramebufferStatus(gl.FRAMEBUFFER) != gl.FRAMEBUFFER_COMPLETE {
		return 1
	}

	ctx.Viewport(0, 0, 1, 1)
	ctx.DepthRange(0, 1)
	ctx.Disable(gl.SCISSOR_TEST)
	ctx.Disable(gl.CULL_FACE)
	ctx.Enable(gl.DEPTH_TEST)
	ctx.DepthFunc(gl.ALWAYS)
	ctx.DepthMask(true)
	ctx.UseProgram(program)
	ctx.BindVertexArray(vao)
	ctx.BindBuffer(gl.PIXEL_PACK_BUFFER, 0)
	ctx.PixelStorei(gl.PACK_ALIGNMENT, 4)

	draw := func(units float32) float32 {
		ctx.ClearDepth(1)
		ctx.Clear(gl.DEPTH_BUFFER_BIT)
		if units != 0 {
			ctx.Enable(gl.POLYGON_OFFSET_FILL)
		} else {
			ctx.Disable(gl.POLYGON_OFFSET_FILL)
		}
		ctx.PolygonOffset(0, units)
		ctx.DrawArrays(gl.TRIANGLES, 0, 3)
		got := float32(-1)
		ctx.ReadPixels(0, 0, 1, 1, gl.DEPTH_COMPONENT, gl.FLOAT, unsafe.Pointer(&got))
		return got
	}
	base := draw(0)
	moved := draw(depthBiasProbeUnits)
	if ctx.GetError() != 0 {
		return 1
	}
	scale := depthBiasUnitScale(base, moved)
	if scale != 1 {
		hal.Logger().Info("gles: driver's polygon offset unit differs from WebGPU's depth bias unit",
			"scale", scale, "depth", base, "offsetDepth", moved)
	}
	return scale
}

// depthBiasProbeWanted reports whether to measure the unit on this context.
// Not on GLES, where glReadPixels reads no depth, nor on desktop GL below
// 3.3, which the probe's shaders need.
//
// Not on Mesa's llvmpipe either. Its unit is WebGPU's (measured), and any
// draw before the application's first one moves llvmpipe's later draws onto
// its linear rasterizer, which reads the blend constant in the wrong channel
// order: the Mesa bug that the lavapipe run of TestBlendConstantAndWriteMask
// shows, appearing one draw earlier.
func depthBiasProbeWanted(isES bool, glMajor, glMinor int, renderer string) bool {
	if isES || !glVersionAtLeast(glMajor, glMinor, isES, [2]int{0, 0}, [2]int{3, 3}) {
		return false
	}
	return !strings.Contains(strings.ToLower(renderer), "llvmpipe")
}

// depthBiasUnitScale turns the probe's two depths into the scale: the
// expected offset over the measured one, when the draw landed at 0.5 and the
// ratio is a power of two between 1/4 and 4. Anything else is a probe that
// did not measure what it meant to, and leaves the units alone.
func depthBiasUnitScale(base, moved float32) float32 {
	offset := float64(moved) - float64(base)
	if math.Abs(float64(base)-0.5) > 1e-4 || offset <= 0 {
		return 1
	}
	exp := math.Log2(depthBiasProbeOffset / offset)
	rounded := math.Round(exp)
	if math.Abs(exp-rounded) > 0.05 || rounded < -2 || rounded > 2 {
		return 1
	}
	return float32(math.Exp2(rounded))
}

// depthBiasProbeProgram links the probe's program, or returns 0.
func depthBiasProbeProgram(ctx *gl.Context, vsSource, fsSource string) uint32 {
	compile := func(kind uint32, source string) uint32 {
		shader := ctx.CreateShader(kind)
		if shader == 0 {
			return 0
		}
		ctx.ShaderSource(shader, source)
		ctx.CompileShader(shader)
		var ok int32
		ctx.GetShaderiv(shader, gl.COMPILE_STATUS, &ok)
		if ok == 0 {
			ctx.DeleteShader(shader)
			return 0
		}
		return shader
	}
	vs := compile(gl.VERTEX_SHADER, vsSource)
	if vs == 0 {
		return 0
	}
	defer ctx.DeleteShader(vs)
	fs := compile(gl.FRAGMENT_SHADER, fsSource)
	if fs == 0 {
		return 0
	}
	defer ctx.DeleteShader(fs)
	program := ctx.CreateProgram()
	if program == 0 {
		return 0
	}
	ctx.AttachShader(program, vs)
	ctx.AttachShader(program, fs)
	ctx.LinkProgram(program)
	var ok int32
	ctx.GetProgramiv(program, gl.LINK_STATUS, &ok)
	if ok == 0 {
		ctx.DeleteProgram(program)
		return 0
	}
	return program
}

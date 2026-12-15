// Copyright 2025 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build windows && !(js && wasm)

package gles

import (
	"fmt"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/hal"
	"github.com/gogpu/wgpu/internal/hal/gles/gl"
)

// Adapter implements hal.Adapter for OpenGL.
// Holds a shared *AdapterContext (owned by Instance, not by Adapter).
type Adapter struct {
	ctx      *AdapterContext
	version  string
	renderer string

	// caps holds the probed adapter capabilities (extensions, features,
	// limits, MSAA support). Populated by queryAdapterCapabilities during
	// adapter enumeration.
	caps AdapterCapabilities
}

// Open creates a logical device with the requested features and limits.
// The GL context is owned by Instance's AdapterContext; Device and Queue
// share the same *AdapterContext pointer.
func (a *Adapter) Open(_ gputypes.Features, _ gputypes.Limits) (hal.OpenDevice, error) {
	if a.ctx == nil {
		return hal.OpenDevice{}, fmt.Errorf("gles: adapter context not initialized")
	}

	glCtx := a.ctx.Lock()
	defer a.ctx.Unlock()

	framebufferSRGB := enableFramebufferSRGB(glCtx, a.caps.IsES)
	useFirstProvokingVertex(glCtx, a.caps.IsES, a.caps.Extensions)

	// Create and bind a persistent VAO. OpenGL Core Profile requires a VAO
	// to be bound for any draw call. We keep one bound for the device lifetime.
	vao := glCtx.GenVertexArrays(1)
	glCtx.BindVertexArray(vao)

	// Query hardware texture unit limit for binding validation.
	var maxTexUnits int32
	glCtx.GetIntegerv(gl.MAX_TEXTURE_IMAGE_UNITS, &maxTexUnits)
	if maxTexUnits <= 0 {
		maxTexUnits = 8 // Conservative default
	}

	vendor := glCtx.GetString(gl.VENDOR)

	hal.Logger().Info("gles: device opened",
		"vendor", vendor,
		"version", a.version,
		"renderer", a.renderer,
		"maxTextureUnits", maxTexUnits,
	)

	glslVer := GLSLVersionToNaga(a.caps.GLSLVersion, a.caps.IsES)

	if seamlessCubeMapsNeedEnable(a.caps.IsES, a.caps.GLMajor, a.caps.GLMinor) {
		glCtx.Enable(gl.TEXTURE_CUBE_MAP_SEAMLESS)
	}

	device := &Device{
		ctx:                 a.ctx,
		vao:                 vao,
		maxTextureUnits:     maxTexUnits,
		glslVersion:         glslVer,
		shaderBindingLayout: glslVer.SupportsExplicitLocations(),
		fullInstancing:      a.caps.FullyFeaturedInstancing,
		cubeArrays:          a.caps.DownlevelFlags.Contains(gputypes.DownlevelFlagsCubeArrayTextures),
		independentBlend:    a.caps.DownlevelFlags.Contains(gputypes.DownlevelFlagsIndependentBlend),
		depthBiasClamp:      a.caps.DownlevelFlags.Contains(gputypes.DownlevelFlagsDepthBiasClamp),
		stateCaps:           queryPipelineStateCaps(a.caps.Extensions, a.caps.GLMajor, a.caps.GLMinor, a.caps.IsES),
		depthBiasUnitScale:  measureDepthBiasUnitScale(glCtx, a.caps.IsES, a.caps.GLMajor, a.caps.GLMinor, a.renderer),
		depthStencilTextureMode: glVersionAtLeast(a.caps.GLMajor, a.caps.GLMinor, a.caps.IsES,
			[2]int{3, 1}, [2]int{4, 3}),
		maxColorAttachments: a.caps.Limits.MaxColorAttachments,
		isES:                a.caps.IsES,
		immutableStorage:    a.caps.TextureStorage,
	}

	queue := &Queue{
		ctx:             a.ctx,
		fence:           NewFence(glCtx),
		framebufferSRGB: framebufferSRGB,
	}

	return hal.OpenDevice{
		Device: device,
		Queue:  queue,
	}, nil
}

// TextureFormatCapabilities returns capabilities for a texture format.
// Uses probed GL extension and MSAA information for accurate per-format detection.
func (a *Adapter) TextureFormatCapabilities(format gputypes.TextureFormat) hal.TextureFormatCapabilities {
	return queryTextureFormatCapabilities(format, a.caps.Features, a.caps.MaxMSAASamples, a.caps.Extensions)
}

// SurfaceCapabilities returns surface capabilities.
func (a *Adapter) SurfaceCapabilities(_ hal.Surface) *hal.SurfaceCapabilities {
	return &hal.SurfaceCapabilities{
		Formats: []gputypes.TextureFormat{
			gputypes.TextureFormatBGRA8Unorm,
			gputypes.TextureFormatRGBA8Unorm,
			gputypes.TextureFormatBGRA8UnormSrgb,
			gputypes.TextureFormatRGBA8UnormSrgb,
		},
		PresentModes: []gputypes.PresentMode{
			hal.PresentModeFifo,      // VSync on
			hal.PresentModeImmediate, // VSync off (if supported)
		},
		AlphaModes: []gputypes.CompositeAlphaMode{
			hal.CompositeAlphaModeOpaque,
			hal.CompositeAlphaModePremultiplied,
		},
	}
}

// Destroy releases the adapter.
func (a *Adapter) Destroy() {
	// Adapter doesn't own the GL context
}

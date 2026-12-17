// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package wgpu

// Conversions from the public encoder argument types to the encoder domain's
// handle types. The public wrappers are thin handles (ADR-070), so a value
// converts to its implementation; the plain struct fields convert directly
// (Origin3D and Extent3D have the same shape as their gputypes twins).

import (
	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/encoder"
	"github.com/gogpu/wgpu/internal/pipeline"
	"github.com/gogpu/wgpu/internal/resource"
)

// encoderBuffer maps a public buffer wrapper to its resource handle. A
// non-nil wrapper with a nil implementation stays a non-nil zero buffer, so
// the encoder reports it released exactly as it did before the move; an
// absent buffer stays nil.
func encoderBuffer(b *Buffer) *resource.Buffer {
	if b == nil {
		return nil
	}
	if b.impl == nil {
		return &resource.Buffer{}
	}
	return b.impl
}

// encoderBindGroup maps a public bind group wrapper to its resource handle. An
// absent wrapper and a wrapper without an implementation both stay nil: the
// pass reports "bind group is nil" for both, exactly as the pre-move check on
// the wrapper's own impl field did.
func encoderBindGroup(g *BindGroup) *resource.BindGroup {
	if g == nil {
		return nil
	}
	return g.impl
}

// encoderPipeline maps a public pipeline wrapper to its implementation. A
// non-nil wrapper with a nil implementation stays a non-nil zero pipeline: the
// pass reads the zero values through the nil-safe accessors, and a bundle
// records the pipeline, so Finish reports it as another device's (its nil
// device view fails the identity check) exactly as the pre-move wrapper did. A
// nil wrapper stays nil, and the destination reports the nil pipeline, as the
// pre-move pass did.
func encoderPipeline(p *RenderPipeline) *pipeline.RenderPipeline {
	if p == nil {
		return nil
	}
	if p.impl == nil {
		return &pipeline.RenderPipeline{}
	}
	return p.impl
}

// encoderComputePipeline maps a public compute pipeline wrapper to its
// implementation, by the same rule as encoderPipeline.
func encoderComputePipeline(p *ComputePipeline) *pipeline.ComputePipeline {
	if p == nil {
		return nil
	}
	if p.impl == nil {
		return &pipeline.ComputePipeline{}
	}
	return p.impl
}

// encoderTexture maps a public texture wrapper to its resource handle, with
// the same nil-implementation rule as encoderBuffer.
func encoderTexture(t *Texture) *resource.Texture {
	if t == nil {
		return nil
	}
	if t.impl == nil {
		return &resource.Texture{}
	}
	return t.impl
}

// encoderTextureView maps a public texture-view wrapper to its resource
// handle: a present attachment with a nil implementation stays a non-nil zero
// view, so BeginRenderPass refuses it as released, as before the move.
func encoderTextureView(v *TextureView) *resource.TextureView {
	if v == nil {
		return nil
	}
	if v.impl == nil {
		return &resource.TextureView{}
	}
	return v.impl
}

// encoderImageCopyTexture converts a public image copy target.
func encoderImageCopyTexture(t *ImageCopyTexture) encoder.ImageCopyTexture {
	return encoder.ImageCopyTexture{
		Texture:  encoderTexture(t.Texture),
		MipLevel: t.MipLevel,
		Origin:   gputypes.Origin3D(t.Origin),
		Aspect:   t.Aspect,
	}
}

// copyRegionsOnStack is how many regions a copy command converts into the
// caller's stack storage; a copy with more regions converts into a new slice.
const copyRegionsOnStack = 4

// encoderBufferTextureCopies converts buffer-texture copy regions, into
// dst's storage when it has room: the native encoder only reads the regions
// during the call, so a caller can pass stack storage (dst may be nil). A nil
// regions stays nil.
func encoderBufferTextureCopies(dst []encoder.BufferTextureCopy, regions []BufferTextureCopy) []encoder.BufferTextureCopy {
	if regions == nil {
		return nil
	}
	out := dst[:0]
	if cap(out) < len(regions) {
		out = make([]encoder.BufferTextureCopy, 0, len(regions))
	}
	for _, r := range regions {
		out = append(out, encoder.BufferTextureCopy{
			BufferLayout: encoder.ImageDataLayout{
				Offset:       r.BufferLayout.Offset,
				BytesPerRow:  r.BufferLayout.BytesPerRow,
				RowsPerImage: r.BufferLayout.RowsPerImage,
			},
			TextureBase: encoderImageCopyTexture(&r.TextureBase),
			Size:        gputypes.Extent3D(r.Size),
		})
	}
	return out
}

// encoderTextureCopies converts texture-to-texture copy regions, into dst's
// storage when it has room, as encoderBufferTextureCopies does.
func encoderTextureCopies(dst []encoder.TextureCopy, regions []TextureCopy) []encoder.TextureCopy {
	if regions == nil {
		return nil
	}
	out := dst[:0]
	if cap(out) < len(regions) {
		out = make([]encoder.TextureCopy, 0, len(regions))
	}
	for _, r := range regions {
		out = append(out, encoder.TextureCopy{
			Source:      encoderImageCopyTexture(&r.Source),
			Destination: encoderImageCopyTexture(&r.Destination),
			Size:        gputypes.Extent3D(r.Size),
		})
	}
	return out
}

// encoderTextureBarriers converts explicit texture barriers.
func encoderTextureBarriers(barriers []TextureBarrier) []encoder.TextureBarrier {
	if barriers == nil {
		return nil
	}
	out := make([]encoder.TextureBarrier, len(barriers))
	for i, b := range barriers {
		out[i] = encoder.TextureBarrier{
			Texture: encoderTexture(b.Texture),
			Range: encoder.TextureRange{
				Aspect:          b.Range.Aspect,
				BaseMipLevel:    b.Range.BaseMipLevel,
				MipLevelCount:   b.Range.MipLevelCount,
				BaseArrayLayer:  b.Range.BaseArrayLayer,
				ArrayLayerCount: b.Range.ArrayLayerCount,
			},
			Usage: encoder.TextureUsageTransition{
				OldUsage: b.Usage.OldUsage,
				NewUsage: b.Usage.NewUsage,
			},
		}
	}
	return out
}

//go:build !rust && !(js && wasm)

package wgpu

import (
	"testing"
)

// TestCopyCommandsCloneBufferRefOnce: the copy commands keep a buffer alive
// with one reference per command buffer, however many copies and clears use
// it, as trackTexture does for textures; the reference is dropped when the
// command buffer is released.
func TestCopyCommandsCloneBufferRefOnce(t *testing.T) {
	t.Parallel()

	f := newZeroSizeFixture(t)
	enc := f.encoder(t)
	for i := uint64(0); i < 3; i++ {
		enc.CopyBufferToBuffer(f.srcBuf, i*64, f.dstBuf, i*64, 64)
		enc.ClearBuffer(f.dstBuf, 1024+i*64, 64)
	}
	enc.CopyBufferToTexture(f.srcBuf, f.dstTex, []BufferTextureCopy{{
		TextureBase:  ImageCopyTexture{Texture: f.dstTex},
		BufferLayout: ImageDataLayout{BytesPerRow: 256, RowsPerImage: 4},
		Size:         Extent3D{Width: 4, Height: 4, DepthOrArrayLayers: 1},
	}})

	src, dst := f.srcBuf.impl.CoreBuffer().Ref, f.dstBuf.impl.CoreBuffer().Ref
	if got := src.RefCount(); got != 2 {
		t.Fatalf("source buffer refcount after encoding = %d, want 2", got)
	}
	if got := dst.RefCount(); got != 2 {
		t.Fatalf("destination buffer refcount after encoding = %d, want 2", got)
	}
	if got := len(enc.impl.TrackedRefs()); got != 3 {
		t.Fatalf("tracked refs = %d, want 3 (the two buffers and the texture)", got)
	}
	if got := f.raw.encoder.bufferToBuffer; got != 3 {
		t.Fatalf("buffer copies reaching the backend = %d, want 3", got)
	}

	cb, err := enc.Finish()
	if err != nil {
		t.Fatalf("Finish: %v", err)
	}
	cb.Release()
	if got := src.RefCount(); got != 1 {
		t.Fatalf("source buffer refcount after releasing the command buffer = %d, want 1", got)
	}
	if got := dst.RefCount(); got != 1 {
		t.Fatalf("destination buffer refcount after releasing the command buffer = %d, want 1", got)
	}
}

// TestCopyRegionsPerCall: the region lists the encoder hands the backend are
// reused from copy to copy; each call still sees exactly its own regions.
func TestCopyRegionsPerCall(t *testing.T) {
	t.Parallel()

	f := newZeroSizeFixture(t)
	enc := f.encoder(t)
	region := func(x uint32) BufferTextureCopy {
		return BufferTextureCopy{
			TextureBase:  ImageCopyTexture{Texture: f.dstTex, Origin: Origin3D{X: x}},
			BufferLayout: ImageDataLayout{BytesPerRow: 256, RowsPerImage: 1},
			Size:         Extent3D{Width: 1, Height: 1, DepthOrArrayLayers: 1},
		}
	}

	enc.CopyBufferToTexture(f.srcBuf, f.dstTex, []BufferTextureCopy{region(1), region(2)})
	got := f.raw.encoder.lastBufferToTexture
	if len(got) != 2 || got[0].TextureBase.Origin.X != 1 || got[1].TextureBase.Origin.X != 2 {
		t.Fatalf("first copy regions = %+v, want origins 1 and 2", got)
	}
	enc.CopyBufferToTexture(f.srcBuf, f.dstTex, []BufferTextureCopy{region(3)})
	got = f.raw.encoder.lastBufferToTexture
	if len(got) != 1 || got[0].TextureBase.Origin.X != 3 {
		t.Fatalf("second copy regions = %+v, want one region at origin 3", got)
	}
	// An empty region among non-empty ones is dropped, the rest kept in order.
	empty := region(0)
	empty.Size.Width = 0
	enc.CopyBufferToTexture(f.srcBuf, f.dstTex, []BufferTextureCopy{region(1), empty, region(3)})
	got = f.raw.encoder.lastBufferToTexture
	if len(got) != 2 || got[0].TextureBase.Origin.X != 1 || got[1].TextureBase.Origin.X != 3 {
		t.Fatalf("copy with an empty region reached the backend as %+v, want origins 1 and 3", got)
	}
	if _, err := enc.Finish(); err != nil {
		t.Fatalf("Finish: %v", err)
	}
}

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

// TestCopyManyRegionsReachHALInOrder: a copy with more regions than the
// public wrapper converts on the stack (copyRegionsOnStack) converts into a
// new slice, and every region still reaches the backend, in order.
func TestCopyManyRegionsReachHALInOrder(t *testing.T) {
	t.Parallel()

	const n = copyRegionsOnStack + 2
	origin := func(i int) Origin3D { return Origin3D{X: uint32(i % 4), Y: uint32(i / 4)} }
	checkOrigins := func(t *testing.T, what string, got []Origin3D) {
		t.Helper()
		if len(got) != n {
			t.Fatalf("%s: %d regions reached the backend, want %d", what, len(got), n)
		}
		for i, o := range got {
			if o != origin(i) {
				t.Fatalf("%s: region %d origin = %+v, want %+v", what, i, o, origin(i))
			}
		}
	}
	one := Extent3D{Width: 1, Height: 1, DepthOrArrayLayers: 1}
	layout := ImageDataLayout{BytesPerRow: 256, RowsPerImage: 1}

	t.Run("buffer to texture", func(t *testing.T) {
		t.Parallel()
		f := newZeroSizeFixture(t)
		enc := f.encoder(t)
		regions := make([]BufferTextureCopy, n)
		for i := range regions {
			regions[i] = BufferTextureCopy{
				BufferLayout: layout,
				TextureBase:  ImageCopyTexture{Texture: f.dstTex, Origin: origin(i)},
				Size:         one,
			}
		}
		enc.CopyBufferToTexture(f.srcBuf, f.dstTex, regions)
		got := make([]Origin3D, 0, n)
		for _, r := range f.raw.encoder.lastBufferToTexture {
			got = append(got, Origin3D(r.TextureBase.Origin))
		}
		checkOrigins(t, "CopyBufferToTexture", got)
		if _, err := enc.Finish(); err != nil {
			t.Fatalf("Finish: %v", err)
		}
	})

	t.Run("texture to buffer", func(t *testing.T) {
		t.Parallel()
		f := newZeroSizeFixture(t)
		enc := f.encoder(t)
		regions := make([]BufferTextureCopy, n)
		for i := range regions {
			regions[i] = BufferTextureCopy{
				BufferLayout: layout,
				TextureBase:  ImageCopyTexture{Texture: f.srcTex, Origin: origin(i)},
				Size:         one,
			}
		}
		enc.CopyTextureToBuffer(f.srcTex, f.dstBuf, regions)
		got := make([]Origin3D, 0, n)
		for _, r := range f.raw.encoder.lastTextureToBuffer {
			got = append(got, Origin3D(r.TextureBase.Origin))
		}
		checkOrigins(t, "CopyTextureToBuffer", got)
		if _, err := enc.Finish(); err != nil {
			t.Fatalf("Finish: %v", err)
		}
	})

	t.Run("texture to texture", func(t *testing.T) {
		t.Parallel()
		f := newZeroSizeFixture(t)
		enc := f.encoder(t)
		regions := make([]TextureCopy, n)
		for i := range regions {
			regions[i] = TextureCopy{
				Source:      ImageCopyTexture{Texture: f.srcTex, Origin: origin(i)},
				Destination: ImageCopyTexture{Texture: f.dstTex, Origin: origin(n - 1 - i)},
				Size:        one,
			}
		}
		enc.CopyTextureToTexture(f.srcTex, f.dstTex, regions)
		src, dst := make([]Origin3D, 0, n), make([]Origin3D, 0, n)
		for _, r := range f.raw.encoder.lastTextureToTexture {
			src = append(src, Origin3D(r.SrcBase.Origin))
			dst = append(dst, Origin3D(r.DstBase.Origin))
		}
		checkOrigins(t, "CopyTextureToTexture source", src)
		for i := range dst {
			if want := origin(n - 1 - i); dst[i] != want {
				t.Fatalf("CopyTextureToTexture: region %d destination origin = %+v, want %+v", i, dst[i], want)
			}
		}
		if _, err := enc.Finish(); err != nil {
			t.Fatalf("Finish: %v", err)
		}
	})
}

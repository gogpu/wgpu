//go:build !rust && !(js && wasm)

package queue

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/hal"
)

// capturingWriteQueue is a HAL queue that keeps a copy of each WriteTexture's
// arguments, as every real backend does, never the pointers.
type capturingWriteQueue struct {
	testHALQueue
	dst    hal.ImageCopyTexture
	layout hal.ImageDataLayout
	size   hal.Extent3D
}

func (q *capturingWriteQueue) WriteTexture(dst *hal.ImageCopyTexture, data []byte, layout *hal.ImageDataLayout, size *hal.Extent3D) error {
	q.dst, q.layout, q.size = *dst, *layout, *size
	return q.testHALQueue.WriteTexture(dst, data, layout, size)
}

// TestWriteTextureScratchDescriptors checks the HAL descriptors the queue keeps
// for WriteTexture: the backend receives the converted write, the call does
// not allocate, and the queue holds no texture once the write returns.
func TestWriteTextureScratchDescriptors(t *testing.T) {
	host, device := newTestHost(t, false)
	halQueue := &capturingWriteQueue{}
	q := New(halQueue, nil)
	q.SetDevice(host)

	tex := newTestUploadTexture(t, device, host, gputypes.TextureUsageCopyDst, 2, 1)
	dst := &ImageCopyTexture{Texture: tex, MipLevel: 1, Origin: Origin3D{X: 0, Y: 1, Z: 1}, Aspect: gputypes.TextureAspectAll}
	layout := &ImageDataLayout{Offset: 4, BytesPerRow: 8, RowsPerImage: 1}
	size := &Extent3D{Width: 2, Height: 1, DepthOrArrayLayers: 1}
	data := make([]byte, 12)

	if err := q.WriteTexture(dst, data, layout, size); err != nil {
		t.Fatalf("WriteTexture: %v", err)
	}
	wantDst := hal.ImageCopyTexture{Texture: tex.ResolveHAL(), MipLevel: 1, Origin: hal.Origin3D{X: 0, Y: 1, Z: 1}, Aspect: gputypes.TextureAspectAll}
	if halQueue.dst != wantDst {
		t.Errorf("HAL destination = %+v, want %+v", halQueue.dst, wantDst)
	}
	if want := (hal.ImageDataLayout{Offset: 4, BytesPerRow: 8, RowsPerImage: 1}); halQueue.layout != want {
		t.Errorf("HAL layout = %+v, want %+v", halQueue.layout, want)
	}
	if want := (hal.Extent3D{Width: 2, Height: 1, DepthOrArrayLayers: 1}); halQueue.size != want {
		t.Errorf("HAL size = %+v, want %+v", halQueue.size, want)
	}
	if q.writeDst.Texture != nil {
		t.Error("the queue still references the destination texture after WriteTexture returned")
	}

	allocs := testing.AllocsPerRun(100, func() {
		if err := q.WriteTexture(dst, data, layout, size); err != nil {
			t.Fatalf("WriteTexture: %v", err)
		}
	})
	if allocs != 0 {
		t.Errorf("WriteTexture allocated %v times per call, want 0", allocs)
	}
}

// TestToHALIntoWithoutHALTexture checks the conversion of a destination that
// has no HAL texture (none at all, or a released one): it answers nil and
// leaves the caller's value untouched, so writeTextureLocked passes nil on to
// the backend as the allocating conversion did.
func TestToHALIntoWithoutHALTexture(t *testing.T) {
	host, device := newTestHost(t, false)
	released := newTestTrackedTexture(t, device, host, "released conversion target")
	released.Release()

	sentinel := hal.ImageCopyTexture{MipLevel: 7}
	for _, tt := range []struct {
		name string
		dst  *ImageCopyTexture
	}{
		{name: "nil destination", dst: nil},
		{name: "nil texture", dst: &ImageCopyTexture{}},
		{name: "released texture", dst: &ImageCopyTexture{Texture: released, MipLevel: 1}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			out := sentinel
			if got := tt.dst.toHALInto(&out); got != nil {
				t.Errorf("toHALInto = %+v, want nil", got)
			}
			if out != sentinel {
				t.Errorf("toHALInto wrote %+v into the caller's value, want it untouched", out)
			}
		})
	}
}

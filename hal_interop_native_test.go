//go:build !rust && !(js && wasm)

package wgpu

import (
	"reflect"
	"testing"

	"github.com/gogpu/gputypes"
	publichal "github.com/gogpu/wgpu/hal"
	"github.com/gogpu/wgpu/internal/core"
	"github.com/gogpu/wgpu/internal/hal"
	"github.com/gogpu/wgpu/internal/hal/noop"
	instancepkg "github.com/gogpu/wgpu/internal/instance"
	surfacepkg "github.com/gogpu/wgpu/internal/surface"
)

// TestHALAccessorSignatures pins the method set: all four accessors take no
// arguments and return hal.Handles, on every build.
func TestHALAccessorSignatures(t *testing.T) {
	want := reflect.TypeOf(publichal.Handles{})
	for _, typ := range []reflect.Type{
		reflect.TypeOf((*Instance)(nil)),
		reflect.TypeOf((*Adapter)(nil)),
		reflect.TypeOf((*Device)(nil)),
		reflect.TypeOf((*Surface)(nil)),
	} {
		method, ok := typ.MethodByName("HAL")
		if !ok {
			t.Fatalf("%s has no HAL method", typ.Elem())
		}
		if got := method.Type; got.NumIn() != 1 || got.NumOut() != 1 || got.Out(0) != want {
			t.Fatalf("%s.HAL type = %v, want func() hal.Handles", typ.Elem(), got)
		}
	}
}

// TestHALNativeNilObjects checks the nil guard of every accessor.
func TestHALNativeNilObjects(t *testing.T) {
	var (
		instance *Instance
		adapter  *Adapter
		device   *Device
		surface  *Surface
	)
	for name, got := range map[string]publichal.Handles{
		"Instance": instance.HAL(),
		"Adapter":  adapter.HAL(),
		"Device":   device.HAL(),
		"Surface":  surface.HAL(),
	} {
		if got != (publichal.Handles{}) {
			t.Errorf("nil %s.HAL() = %+v, want zero Handles", name, got)
		}
	}
}

// TestHALNativeNoopDevice proves the plumbing without a GPU: the core device
// hands the HAL device through, the no-op backend names its Kind, and a device
// with no HAL implementation yields the zero Handles.
func TestHALNativeNoopDevice(t *testing.T) {
	device := NewTestDeviceWithCore(core.NewDevice(&noop.Device{}, nil, 0, gputypes.DefaultLimits(), "hal-test"))
	want := publichal.Handles{Kind: publichal.KindNoop}
	if got := device.HAL(); got != want {
		t.Fatalf("noop device HAL() = %+v, want %+v", got, want)
	}

	coreOnly := NewTestDeviceWithCore(core.NewDevice(nil, nil, 0, gputypes.DefaultLimits(), "hal-test"))
	if got := coreOnly.HAL(); got != (publichal.Handles{}) {
		t.Fatalf("device without HAL HAL() = %+v, want zero Handles", got)
	}
}

// TestHALNativeAdapterAndSurface checks the adapter and surface accessors
// against HAL objects with no native handles.
func TestHALNativeAdapterAndSurface(t *testing.T) {
	adapter := &Adapter{}
	if got := adapter.HAL(); got != (publichal.Handles{}) {
		t.Fatalf("adapter without HAL HAL() = %+v, want zero Handles", got)
	}

	surface := &Surface{impl: surfacepkg.NewFromHAL(core.NewSurface(&noop.Surface{}, "hal-test"))}
	defer surface.Release()
	want := publichal.Handles{Kind: publichal.KindNoop}
	if got := surface.HAL(); got != want {
		t.Fatalf("noop surface HAL() = %+v, want %+v", got, want)
	}
}

// TestHALNativeInstanceWithoutHAL checks that an instance created without HAL
// instances yields the zero Handles.
func TestHALNativeInstanceWithoutHAL(t *testing.T) {
	instance := &Instance{impl: instancepkg.New(core.NewInstanceWithMock(nil))}
	if got := instance.HAL(); got != (publichal.Handles{}) {
		t.Fatalf("instance without HAL HAL() = %+v, want zero Handles", got)
	}
}

// TestHALNativeReleasedObjects pins the documented promise that a released
// object yields the zero Handles (Kind KindUnknown, no pointers): hal/hal.go
// and the accessor docs state it, and a signature golden cannot see it. Each
// release path must keep nil-ing the HAL object its accessor reports.
func TestHALNativeReleasedObjects(t *testing.T) {
	t.Run("Surface", func(t *testing.T) {
		surface := &Surface{impl: surfacepkg.NewFromHAL(core.NewSurface(&noop.Surface{}, "hal-test"))}
		surface.Release()
		if got := surface.HAL(); got != (publichal.Handles{}) {
			t.Fatalf("released surface HAL() = %+v, want zero Handles", got)
		}
	})

	t.Run("Device", func(t *testing.T) {
		device := NewTestDeviceWithCore(core.NewDevice(&noop.Device{}, nil, 0, gputypes.DefaultLimits(), "hal-test"))
		device.Release()
		if got := device.HAL(); got != (publichal.Handles{}) {
			t.Fatalf("released device HAL() = %+v, want zero Handles", got)
		}
	})

	t.Run("SoftwareInstance", func(t *testing.T) {
		instance := newSoftwareSurfaceTestInstance(t)
		instance.Release()
		if got := instance.HAL(); got != (publichal.Handles{}) {
			t.Fatalf("released instance HAL() = %+v, want zero Handles", got)
		}
	})

	// A cached adapter is instance-owned. Releasing the wrapper yields the zero
	// Handles as a contract choice, consistent with Instance.HAL(); releasing
	// the owning instance destroys the HAL adapter and the instance behind the
	// handles. The live check proves the guard is scoped.
	t.Run("Adapter", func(t *testing.T) {
		instance := newSoftwareSurfaceTestInstance(t)
		adapter, err := instance.RequestAdapter(nil)
		if err != nil {
			t.Fatalf("RequestAdapter: %v", err)
		}
		if got := adapter.HAL(); got.Kind != publichal.KindSoftware {
			t.Fatalf("live software adapter HAL() = %+v, want KindSoftware", got)
		}
		adapter.Release()
		if got := adapter.HAL(); got != (publichal.Handles{}) {
			t.Fatalf("released adapter HAL() = %+v, want zero Handles", got)
		}
	})

	t.Run("AdapterAfterInstanceRelease", func(t *testing.T) {
		instance := newSoftwareSurfaceTestInstance(t)
		adapter, err := instance.RequestAdapter(nil)
		if err != nil {
			t.Fatalf("RequestAdapter: %v", err)
		}
		if got := adapter.HAL(); got.Kind != publichal.KindSoftware {
			t.Fatalf("live software adapter HAL() = %+v, want KindSoftware", got)
		}
		instance.Release()
		if got := adapter.HAL(); got != (publichal.Handles{}) {
			t.Fatalf("adapter of a released instance HAL() = %+v, want zero Handles", got)
		}
	})
}

// Give the no-op backend a nonzero texture handle even on non-Metal builds.
// A foreign handle must never be handed out as an id<MTLTexture>.
type borrowDevice struct {
	noop.Device
	kind publichal.BackendKind
}

func (d *borrowDevice) NativeHandles() publichal.Handles {
	return publichal.Handles{Kind: d.kind}
}

func (*borrowDevice) CreateTexture(*hal.TextureDescriptor) (hal.Texture, error) {
	return &borrowTexture{}, nil
}

type borrowTexture struct{ noop.Texture }

func (*borrowTexture) NativeHandle() uintptr { return 42 }

func newBorrowTexture(t *testing.T, kind publichal.BackendKind, usage gputypes.TextureUsage) *Texture {
	t.Helper()
	d := NewTestDeviceWithCore(core.NewDevice(&borrowDevice{kind: kind}, nil, 0, DefaultLimits(), "borrow"))
	t.Cleanup(d.Release)
	tex, err := d.CreateTexture(&TextureDescriptor{
		Size: Extent3D{Width: 8}, Format: TextureFormatBGRA8Unorm, Usage: usage,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(tex.Release)
	return tex
}

func TestBorrowMetalTexture(t *testing.T) {
	tex := newBorrowTexture(t, publichal.KindMetal, TextureUsageTextureBinding)
	ref := tex.impl.Ref()
	handle, done := tex.BorrowMetalTexture()
	if handle != 42 || done == nil {
		t.Fatalf("borrow: handle = %d, has return function = %t", handle, done != nil)
	}
	tex.Release()
	if h, release := tex.BorrowMetalTexture(); h != 0 || release != nil {
		t.Fatal("released wrapper allowed a new borrow")
	}
	if got := ref.RefCount(); got != 1 {
		t.Fatalf("references while borrowed = %d, want 1", got)
	}
	done()
	done()
	if got := ref.RefCount(); got != 0 {
		t.Fatalf("references after return = %d, want 0", got)
	}
}

func TestBorrowMetalTextureUnavailable(t *testing.T) {
	for name, tex := range map[string]*Texture{
		"nil":         nil,
		"zero":        {},
		"render only": newBorrowTexture(t, publichal.KindMetal, TextureUsageRenderAttachment),
		"foreign":     newBorrowTexture(t, publichal.KindVulkan, TextureUsageTextureBinding),
	} {
		if h, done := tex.BorrowMetalTexture(); h != 0 || done != nil {
			t.Errorf("%s: unexpected borrow", name)
		}
		if tex != nil && tex.impl != nil && tex.impl.Ref().RefCount() != 1 {
			t.Errorf("%s: failed borrow changed the reference count", name)
		}
	}
}

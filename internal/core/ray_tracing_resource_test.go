//go:build !(js && wasm)

package core

import (
	"errors"
	"sync"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/hal"
)

type mockAccelerationStructure struct{}

func (mockAccelerationStructure) Destroy()              {}
func (mockAccelerationStructure) NativeHandle() uintptr { return 0 }

// asRecordingHALDevice is a mock HAL device that creates acceleration
// structures and records destroy calls, flagging any made after the HAL
// device itself was destroyed.
type asRecordingHALDevice struct {
	mockHALDevice
	mu                 sync.Mutex
	asDestroys         int
	bufferDestroys     int
	destroyAfterDevice bool
}

func (m *asRecordingHALDevice) CreateAccelerationStructure(_ *hal.AccelerationStructureDescriptor) (hal.AccelerationStructure, error) {
	return mockAccelerationStructure{}, nil
}

func (m *asRecordingHALDevice) DestroyAccelerationStructure(_ hal.AccelerationStructure) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.asDestroys++
	m.destroyAfterDevice = m.destroyAfterDevice || m.destroyed
}

func (m *asRecordingHALDevice) DestroyBuffer(_ hal.Buffer) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.bufferDestroys++
	m.destroyAfterDevice = m.destroyAfterDevice || m.destroyed
}

func (m *asRecordingHALDevice) Destroy() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.destroyed = true
}

func newASTestDevice(t *testing.T) (*Device, *asRecordingHALDevice) {
	t.Helper()
	halDevice := &asRecordingHALDevice{}
	limits := gputypes.DefaultLimits().UsingMinimumSupportedAccelerationStructureValues()
	device := NewDevice(halDevice, &Adapter{}, gputypes.Features(gputypes.FeatureRayQuery), limits, "as-test")
	return device, halDevice
}

func TestTlasDestroy_DestroysASAndInstanceBufferOnce(t *testing.T) {
	device, halDevice := newASTestDevice(t)
	tlas, err := device.CreateTlas(&gputypes.CreateTlasDescriptor{MaxInstances: 1})
	if err != nil {
		t.Fatalf("CreateTlas: %v", err)
	}
	tlas.Destroy()
	tlas.Destroy()
	if halDevice.asDestroys != 1 || halDevice.bufferDestroys != 1 {
		t.Errorf("destroys: AS %d, buffer %d; want 1 and 1", halDevice.asDestroys, halDevice.bufferDestroys)
	}
	if !tlas.IsDestroyed() {
		t.Error("TLAS not destroyed")
	}
}

// TestTlasDestroy_InstanceBufferAfterASSnatched pins that the instance buffer
// is destroyed even when the acceleration structure was already snatched.
func TestTlasDestroy_InstanceBufferAfterASSnatched(t *testing.T) {
	device, halDevice := newASTestDevice(t)
	tlas, err := device.CreateTlas(&gputypes.CreateTlasDescriptor{MaxInstances: 1})
	if err != nil {
		t.Fatalf("CreateTlas: %v", err)
	}
	guard := device.SnatchLock().Write()
	tlas.raw.Snatch(guard)
	guard.Release()

	tlas.Destroy()
	if halDevice.asDestroys != 0 || halDevice.bufferDestroys != 1 {
		t.Errorf("destroys: AS %d, buffer %d; want 0 and 1", halDevice.asDestroys, halDevice.bufferDestroys)
	}
}

// TestASDestroy_AfterDeviceDestroy pins that BLAS and TLAS destroys make no
// HAL call once the HAL device is destroyed.
func TestASDestroy_AfterDeviceDestroy(t *testing.T) {
	device, halDevice := newASTestDevice(t)
	tlas, err := device.CreateTlas(&gputypes.CreateTlasDescriptor{MaxInstances: 1})
	if err != nil {
		t.Fatalf("CreateTlas: %v", err)
	}
	blas, err := device.CreateBlas(nil, gputypes.BlasGeometrySizeDescriptors{
		Triangles: []gputypes.BlasTriangleGeometrySizeDescriptor{{VertexFormat: gputypes.VertexFormatFloat32x3, VertexCount: 3}},
	})
	if err != nil {
		t.Fatalf("CreateBlas: %v", err)
	}
	device.Destroy()
	tlas.Destroy()
	blas.Destroy()
	if halDevice.asDestroys != 0 || halDevice.destroyAfterDevice {
		t.Errorf("HAL destroy after device destroy (AS destroys %d)", halDevice.asDestroys)
	}
}

// TestTlasBuild_ZeroBlasAddress pins that a TLAS build refuses an instance
// whose BLAS has device address 0 instead of handing it to the backend: on
// Metal a zero gpuResourceID means the device has no ray tracing, and the
// driver aborts on the indirect TLAS path (P1-MTL-012).
func TestTlasBuild_ZeroBlasAddress(t *testing.T) {
	device, _ := newASTestDevice(t)
	blas, err := device.CreateBlas(nil, gputypes.BlasGeometrySizeDescriptors{
		Triangles: []gputypes.BlasTriangleGeometrySizeDescriptor{{VertexFormat: gputypes.VertexFormatFloat32x3, VertexCount: 3}},
	})
	if err != nil {
		t.Fatalf("CreateBlas: %v", err)
	}
	if got := blas.Handle(); got != 0 {
		t.Fatalf("mock BLAS address = %d, want 0", got)
	}
	tlas, err := device.CreateTlas(&gputypes.CreateTlasDescriptor{MaxInstances: 1})
	if err != nil {
		t.Fatalf("CreateTlas: %v", err)
	}
	enc, err := device.CreateCommandEncoder("build")
	if err != nil {
		t.Fatalf("CreateCommandEncoder: %v", err)
	}
	err = enc.BuildAccelerationStructures(nil, []TlasPackage{{
		Tlas:      tlas,
		Instances: []*TlasInstance{{Blas: blas}},
	}})
	var buildErr *BuildAccelerationStructureError
	if !errors.As(err, &buildErr) || buildErr.Kind != BuildASErrorZeroBlasAddress {
		t.Fatalf("BuildAccelerationStructures with zero BLAS address: got %v, want BuildASErrorZeroBlasAddress", err)
	}
}

// TestASDestroy_ConcurrentWithDeviceDestroy races BLAS and TLAS destroys
// against Device.Destroy: no HAL destroy may run after the HAL device is
// gone. Run with -race.
func TestASDestroy_ConcurrentWithDeviceDestroy(t *testing.T) {
	for range 50 {
		device, halDevice := newASTestDevice(t)
		tlas, err := device.CreateTlas(&gputypes.CreateTlasDescriptor{MaxInstances: 1})
		if err != nil {
			t.Fatalf("CreateTlas: %v", err)
		}
		blas, err := device.CreateBlas(nil, gputypes.BlasGeometrySizeDescriptors{
			Triangles: []gputypes.BlasTriangleGeometrySizeDescriptor{{VertexFormat: gputypes.VertexFormatFloat32x3, VertexCount: 3}},
		})
		if err != nil {
			t.Fatalf("CreateBlas: %v", err)
		}
		var wg sync.WaitGroup
		wg.Go(tlas.Destroy)
		wg.Go(blas.Destroy)
		wg.Go(device.Destroy)
		wg.Wait()
		if halDevice.destroyAfterDevice {
			t.Fatal("acceleration structure HAL destroy ran after the HAL device was destroyed")
		}
	}
}

//go:build !rust && !(js && wasm)

package wgpu

import (
	"encoding/binary"
	"errors"
	"math"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/core"
	"github.com/gogpu/wgpu/internal/hal/software"

	_ "github.com/gogpu/wgpu/internal/hal/allbackends"
)

// newRayTracingTestDevice returns a device that can create acceleration
// structures. It prefers an adapter that offers FeatureRayQuery; without one
// (CI has no ray tracing GPU) it falls back to the software HAL, which
// implements acceleration structure builds but does not advertise
// FeatureRayQuery (its SPIR-V interpreter cannot run ray queries), so the
// feature is forced on. If rayQuery is true the device enables
// FeatureRayQuery.
func newRayTracingTestDevice(t *testing.T, rayQuery bool) *Device {
	t.Helper()
	var features gputypes.Features
	if rayQuery {
		features = gputypes.Features(FeatureRayQuery)
	}
	instance, err := CreateInstance(nil)
	if err != nil {
		t.Fatalf("CreateInstance: %v", err)
	}
	t.Cleanup(instance.Release)
	var adapter *Adapter
	for _, candidate := range instance.EnumerateAdapters() {
		if adapter == nil && candidate.Features().Contains(gputypes.FeatureRayQuery) {
			adapter = candidate
			continue
		}
		candidate.Release()
	}
	if adapter == nil {
		return newSoftwareRayTracingTestDevice(t, features)
	}
	t.Cleanup(adapter.Release)
	device, err := adapter.RequestDevice(&DeviceDescriptor{RequiredFeatures: features})
	if err != nil {
		t.Fatalf("RequestDevice: %v", err)
	}
	t.Cleanup(device.Release)
	return device
}

// newSoftwareRayTracingTestDevice opens the software HAL directly and wraps
// it in a Device with the given features.
func newSoftwareRayTracingTestDevice(t *testing.T, features gputypes.Features) *Device {
	t.Helper()
	exposed := (&software.Instance{}).EnumerateAdapters(nil)[0]
	limits := exposed.Capabilities.Limits
	open, err := exposed.Adapter.Open(features, limits)
	if err != nil {
		t.Fatalf("software Open: %v", err)
	}
	// The adapter carries the software HAL's downlevel capabilities, which
	// pipeline creation checks (ComputeShaders).
	coreAdapter := &core.Adapter{
		Features:              features,
		Limits:                limits,
		DownlevelCapabilities: exposed.Capabilities.DownlevelCapabilities,
	}
	device := newDeviceFromHALAdapter(open.Device, open.Queue, coreAdapter, features, limits, "rt-software")
	t.Cleanup(device.Release)
	return device
}

func f32Bytes(values ...float32) []byte {
	out := make([]byte, 4*len(values))
	for i, v := range values {
		binary.LittleEndian.PutUint32(out[4*i:], math.Float32bits(v))
	}
	return out
}

// rtTriangle is a one-triangle BLAS with the buffers it is built from.
type rtTriangle struct {
	blas     *Blas
	size     gputypes.BlasTriangleGeometrySizeDescriptor
	vertices *Buffer
}

func newRTTriangle(t *testing.T, device *Device, vertexUsage gputypes.BufferUsage) *rtTriangle {
	t.Helper()
	data := f32Bytes(-1, -1, 0, 1, -1, 0, 0, 1, 0)
	vertices, err := device.CreateBuffer(&BufferDescriptor{
		Label: "rt-vertices",
		Size:  uint64(len(data)),
		Usage: vertexUsage | BufferUsageCopyDst,
	})
	if err != nil {
		t.Fatalf("CreateBuffer: %v", err)
	}
	t.Cleanup(vertices.Release)
	if err := device.Queue().WriteBuffer(vertices, 0, data); err != nil {
		t.Fatalf("WriteBuffer: %v", err)
	}

	size := gputypes.BlasTriangleGeometrySizeDescriptor{
		VertexFormat: gputypes.VertexFormatFloat32x3,
		VertexCount:  3,
		Flags:        ASGeometryFlagOpaque,
	}
	blas, err := device.CreateBlas(&gputypes.CreateBlasDescriptor{Label: "rt-blas", Flags: ASFlagPreferFastTrace},
		gputypes.BlasGeometrySizeDescriptors{Triangles: []gputypes.BlasTriangleGeometrySizeDescriptor{size}})
	if err != nil {
		t.Fatalf("CreateBlas: %v", err)
	}
	t.Cleanup(blas.Release)
	return &rtTriangle{blas: blas, size: size, vertices: vertices}
}

func (tri *rtTriangle) buildEntry() BlasBuildEntry {
	return BlasBuildEntry{
		Blas: tri.blas,
		Geometry: BlasGeometries{Triangles: []BlasTriangleGeometry{{
			Size:         &tri.size,
			VertexBuffer: tri.vertices,
			VertexStride: 12,
		}}},
	}
}

func newRTTlas(t *testing.T, device *Device, maxInstances uint32) *Tlas {
	t.Helper()
	tlas, err := device.CreateTlas(&gputypes.CreateTlasDescriptor{Label: "rt-tlas", MaxInstances: maxInstances})
	if err != nil {
		t.Fatalf("CreateTlas: %v", err)
	}
	t.Cleanup(tlas.Release)
	return tlas
}

var identity3x4 = [12]float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0}

// buildAndSubmit records one BuildAccelerationStructures call and submits it.
func buildAndSubmit(t *testing.T, device *Device, blas []BlasBuildEntry, tlas []*Tlas) error {
	t.Helper()
	encoder, err := device.CreateCommandEncoder(nil)
	if err != nil {
		t.Fatalf("CreateCommandEncoder: %v", err)
	}
	encoder.BuildAccelerationStructures(blas, tlas)
	cmd, err := encoder.Finish()
	if err != nil {
		return err
	}
	if _, err := device.Queue().Submit(cmd); err != nil {
		cmd.Release()
		return err
	}
	return nil
}

func TestCreateAccelerationStructures_RequireFeature(t *testing.T) {
	device := newRayTracingTestDevice(t, false)

	_, err := device.CreateBlas(&gputypes.CreateBlasDescriptor{}, gputypes.BlasGeometrySizeDescriptors{})
	var blasErr *core.CreateBlasError
	if !errors.As(err, &blasErr) || blasErr.Kind != core.CreateBlasErrorMissingFeature {
		t.Errorf("CreateBlas without FeatureRayQuery: got %v, want CreateBlasErrorMissingFeature", err)
	}
	_, err = device.CreateTlas(&gputypes.CreateTlasDescriptor{MaxInstances: 1})
	var tlasErr *core.CreateTlasError
	if !errors.As(err, &tlasErr) || tlasErr.Kind != core.CreateTlasErrorMissingFeature {
		t.Errorf("CreateTlas without FeatureRayQuery: got %v, want CreateTlasErrorMissingFeature", err)
	}
}

func TestCreateBlas_Validation(t *testing.T) {
	device := newRayTracingTestDevice(t, true)
	u32 := gputypes.IndexFormatUint32
	three := uint32(3)
	limits := device.Limits()

	tests := []struct {
		name  string
		sizes gputypes.BlasGeometrySizeDescriptors
		want  core.CreateBlasErrorKind
	}{
		{
			name: "index count without format",
			sizes: gputypes.BlasGeometrySizeDescriptors{Triangles: []gputypes.BlasTriangleGeometrySizeDescriptor{{
				VertexFormat: gputypes.VertexFormatFloat32x3, VertexCount: 3, IndexCount: &three,
			}}},
			want: core.CreateBlasErrorMissingIndexData,
		},
		{
			name: "index format without count",
			sizes: gputypes.BlasGeometrySizeDescriptors{Triangles: []gputypes.BlasTriangleGeometrySizeDescriptor{{
				VertexFormat: gputypes.VertexFormatFloat32x3, VertexCount: 3, IndexFormat: &u32,
			}}},
			want: core.CreateBlasErrorMissingIndexData,
		},
		{
			name: "vertex format",
			sizes: gputypes.BlasGeometrySizeDescriptors{Triangles: []gputypes.BlasTriangleGeometrySizeDescriptor{{
				VertexFormat: gputypes.VertexFormatFloat32x4, VertexCount: 3,
			}}},
			want: core.CreateBlasErrorInvalidVertexFormat,
		},
		{
			name: "too many primitives",
			sizes: gputypes.BlasGeometrySizeDescriptors{AABBs: []gputypes.BlasAABBGeometrySizeDescriptor{{
				PrimitiveCount: limits.MaxBlasPrimitiveCount + 1,
			}}},
			want: core.CreateBlasErrorTooManyPrimitives,
		},
		{
			name: "too many geometries",
			sizes: gputypes.BlasGeometrySizeDescriptors{
				AABBs: make([]gputypes.BlasAABBGeometrySizeDescriptor, limits.MaxBlasGeometryCount+1),
			},
			want: core.CreateBlasErrorTooManyGeometries,
		},
		{
			name: "triangles and AABBs",
			sizes: gputypes.BlasGeometrySizeDescriptors{
				Triangles: []gputypes.BlasTriangleGeometrySizeDescriptor{{VertexFormat: gputypes.VertexFormatFloat32x3, VertexCount: 3}},
				AABBs:     []gputypes.BlasAABBGeometrySizeDescriptor{{PrimitiveCount: 1}},
			},
			want: core.CreateBlasErrorGeometryKind,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			blas, err := device.CreateBlas(&gputypes.CreateBlasDescriptor{}, tt.sizes)
			if err == nil {
				blas.Release()
			}
			var blasErr *core.CreateBlasError
			if !errors.As(err, &blasErr) || blasErr.Kind != tt.want {
				t.Fatalf("got %v, want kind %d", err, tt.want)
			}
		})
	}
}

func TestCreateTlas_Validation(t *testing.T) {
	device := newRayTracingTestDevice(t, true)

	_, err := device.CreateTlas(&gputypes.CreateTlasDescriptor{MaxInstances: device.Limits().MaxTlasInstanceCount + 1})
	var tlasErr *core.CreateTlasError
	if !errors.As(err, &tlasErr) || tlasErr.Kind != core.CreateTlasErrorTooManyInstances {
		t.Errorf("too many instances: got %v", err)
	}
	_, err = device.CreateTlas(&gputypes.CreateTlasDescriptor{MaxInstances: 1, Flags: ASFlagUseTransform})
	if !errors.As(err, &tlasErr) || tlasErr.Kind != core.CreateTlasErrorDisallowedFlag {
		t.Errorf("UseTransform: got %v", err)
	}

	tlas := newRTTlas(t, device, 4)
	if got := tlas.MaxInstances(); got != 4 {
		t.Errorf("MaxInstances = %d, want 4", got)
	}
	if got := len(tlas.Instances()); got != 4 {
		t.Errorf("len(Instances) = %d, want 4", got)
	}
	if _, ok := tlas.InstanceAt(4); ok {
		t.Error("InstanceAt(4) should report false for 4 slots")
	}
}

func TestBuildAccelerationStructures_SubmitAssignsBuildIndices(t *testing.T) {
	device := newRayTracingTestDevice(t, true)
	tri := newRTTriangle(t, device, BufferUsageBlasInput)
	tlas := newRTTlas(t, device, 2)
	tlas.SetInstance(1, NewTlasInstance(tri.blas, identity3x4, 7, 0xff))

	if handle, ok := tri.blas.Handle(); !ok || handle == 0 {
		t.Errorf("Blas.Handle() = %d, %v; want a non-zero address", handle, ok)
	}

	if err := buildAndSubmit(t, device, []BlasBuildEntry{tri.buildEntry()}, []*Tlas{tlas}); err != nil {
		t.Fatalf("build: %v", err)
	}
	blasIndex, tlasIndex := tri.blas.impl.Core().BuiltIndex(), tlas.impl.Core().BuiltIndex()
	if blasIndex == 0 || blasIndex != tlasIndex {
		t.Fatalf("built indices: BLAS %d, TLAS %d; want equal and non-zero", blasIndex, tlasIndex)
	}

	// Rebuilding only the TLAS gives it a newer index than the BLAS.
	if err := buildAndSubmit(t, device, nil, []*Tlas{tlas}); err != nil {
		t.Fatalf("TLAS rebuild: %v", err)
	}
	if got := tlas.impl.Core().BuiltIndex(); got <= blasIndex {
		t.Errorf("TLAS index after rebuild = %d, want > %d", got, blasIndex)
	}
}

func TestBuildAccelerationStructures_TlasWithUnbuiltBlas(t *testing.T) {
	device := newRayTracingTestDevice(t, true)
	tri := newRTTriangle(t, device, BufferUsageBlasInput)
	tlas := newRTTlas(t, device, 1)
	tlas.SetInstance(0, NewTlasInstance(tri.blas, identity3x4, 0, 0xff))

	err := buildAndSubmit(t, device, nil, []*Tlas{tlas})
	var asErr *core.ValidateAsActionsError
	if !errors.As(err, &asErr) || asErr.Kind != core.ValidateAsActionsErrorUsedUnbuiltBlas {
		t.Fatalf("got %v, want ValidateAsActionsErrorUsedUnbuiltBlas", err)
	}
}

func TestSubmit_TlasUseValidation(t *testing.T) {
	device := newRayTracingTestDevice(t, true)
	tri := newRTTriangle(t, device, BufferUsageBlasInput)
	tlas := newRTTlas(t, device, 1)
	tlas.SetInstance(0, NewTlasInstance(tri.blas, identity3x4, 0, 0xff))

	// useTlas records what binding a bind group with the TLAS does.
	useTlas := func() error {
		t.Helper()
		encoder, err := device.CreateCommandEncoder(nil)
		if err != nil {
			t.Fatalf("CreateCommandEncoder: %v", err)
		}
		encoder.impl.Core().RecordTlasUse(tlas.impl.Core())
		cmd, err := encoder.Finish()
		if err != nil {
			t.Fatalf("Finish: %v", err)
		}
		_, err = device.Queue().Submit(cmd)
		if err != nil {
			cmd.Release()
		}
		return err
	}
	wantKind := func(err error, kind core.ValidateAsActionsErrorKind) {
		t.Helper()
		var asErr *core.ValidateAsActionsError
		if !errors.As(err, &asErr) || asErr.Kind != kind {
			t.Fatalf("got %v, want ValidateAsActionsError kind %d", err, kind)
		}
	}

	wantKind(useTlas(), core.ValidateAsActionsErrorUsedUnbuiltTlas)

	if err := buildAndSubmit(t, device, []BlasBuildEntry{tri.buildEntry()}, []*Tlas{tlas}); err != nil {
		t.Fatalf("build: %v", err)
	}
	if err := useTlas(); err != nil {
		t.Fatalf("use after build: %v", err)
	}

	// Rebuilding the BLAS alone makes it newer than the TLAS built from it.
	if err := buildAndSubmit(t, device, []BlasBuildEntry{tri.buildEntry()}, nil); err != nil {
		t.Fatalf("BLAS rebuild: %v", err)
	}
	wantKind(useTlas(), core.ValidateAsActionsErrorBlasNewerThanTlas)
}

func TestBuildAccelerationStructures_Validation(t *testing.T) {
	device := newRayTracingTestDevice(t, true)

	wantBuildError := func(t *testing.T, err error, kind core.BuildAccelerationStructureErrorKind) {
		t.Helper()
		var buildErr *core.BuildAccelerationStructureError
		if !errors.As(err, &buildErr) || buildErr.Kind != kind {
			t.Fatalf("got %v, want BuildAccelerationStructureError kind %d", err, kind)
		}
	}

	t.Run("missing BLAS_INPUT usage", func(t *testing.T) {
		tri := newRTTriangle(t, device, BufferUsageVertex)
		err := buildAndSubmit(t, device, []BlasBuildEntry{tri.buildEntry()}, nil)
		wantBuildError(t, err, core.BuildASErrorMissingBufferUsage)
	})
	t.Run("more vertices than at creation", func(t *testing.T) {
		tri := newRTTriangle(t, device, BufferUsageBlasInput)
		entry := tri.buildEntry()
		size := tri.size
		size.VertexCount = 6
		entry.Geometry.Triangles[0].Size = &size
		wantBuildError(t, buildAndSubmit(t, device, []BlasBuildEntry{entry}, nil),
			core.BuildASErrorIncompatibleBlasVertexCount)
	})
	t.Run("vertex stride too small", func(t *testing.T) {
		tri := newRTTriangle(t, device, BufferUsageBlasInput)
		entry := tri.buildEntry()
		entry.Geometry.Triangles[0].VertexStride = 8
		wantBuildError(t, buildAndSubmit(t, device, []BlasBuildEntry{entry}, nil),
			core.BuildASErrorVertexStrideTooSmall)
	})
	t.Run("vertex buffer too small", func(t *testing.T) {
		tri := newRTTriangle(t, device, BufferUsageBlasInput)
		entry := tri.buildEntry()
		entry.Geometry.Triangles[0].FirstVertex = 1
		wantBuildError(t, buildAndSubmit(t, device, []BlasBuildEntry{entry}, nil),
			core.BuildASErrorInsufficientBufferSize)
	})
	t.Run("geometry kind mismatch", func(t *testing.T) {
		tri := newRTTriangle(t, device, BufferUsageBlasInput)
		entry := BlasBuildEntry{Blas: tri.blas, Geometry: BlasGeometries{AABBs: []BlasAabbGeometry{{
			Size:       &gputypes.BlasAABBGeometrySizeDescriptor{PrimitiveCount: 1},
			Stride:     24,
			AabbBuffer: tri.vertices,
		}}}}
		wantBuildError(t, buildAndSubmit(t, device, []BlasBuildEntry{entry}, nil),
			core.BuildASErrorBlasGeometryKindMismatch)
	})
	t.Run("custom data out of range", func(t *testing.T) {
		tri := newRTTriangle(t, device, BufferUsageBlasInput)
		tlas := newRTTlas(t, device, 1)
		tlas.SetInstance(0, NewTlasInstance(tri.blas, identity3x4, 1<<24, 0xff))
		wantBuildError(t, buildAndSubmit(t, device, []BlasBuildEntry{tri.buildEntry()}, []*Tlas{tlas}),
			core.BuildASErrorTlasInvalidCustomIndex)
	})
}

func TestTlas_InstanceSlotsKeepBlasAlive(t *testing.T) {
	device := newRayTracingTestDevice(t, true)
	tri := newRTTriangle(t, device, BufferUsageBlasInput)
	tlas := newRTTlas(t, device, 1)
	coreBlas := tri.blas.impl.Core()

	if err := buildAndSubmit(t, device, []BlasBuildEntry{tri.buildEntry()}, nil); err != nil {
		t.Fatalf("BLAS build: %v", err)
	}

	// The TLAS slot holds the BLAS after the application releases it, as a
	// Rust TlasInstance holds an Arc<Blas>.
	tlas.SetInstance(0, NewTlasInstance(tri.blas, identity3x4, 0, 0xff))
	tri.blas.Release()
	if coreBlas.IsDestroyed() {
		t.Fatal("BLAS destroyed while a TLAS instance slot references it")
	}
	if err := buildAndSubmit(t, device, nil, []*Tlas{tlas}); err != nil {
		t.Fatalf("TLAS build after BLAS release: %v", err)
	}

	// Emptying the slot leaves the built TLAS's dependency reference.
	tlas.SetInstance(0, TlasInstance{})
	device.Poll(PollWait)
	if coreBlas.IsDestroyed() {
		t.Fatal("BLAS destroyed while a built TLAS depends on it")
	}

	// Releasing the TLAS drops the last reference once the GPU is done.
	tlas.Release()
	device.Poll(PollWait)
	device.Queue().Poll()
	if dq := device.TestDestroyQueue(); dq != nil {
		dq.Triage(device.Queue().Poll())
	}
	if !coreBlas.IsDestroyed() {
		t.Errorf("BLAS still alive after TLAS release (refcount %d)", coreBlas.Ref.RefCount())
	}
}

func TestBuildAccelerationStructures_DiscardDestroysTempBuffers(t *testing.T) {
	device := newRayTracingTestDevice(t, true)
	tri := newRTTriangle(t, device, BufferUsageBlasInput)

	encoder, err := device.CreateCommandEncoder(nil)
	if err != nil {
		t.Fatalf("CreateCommandEncoder: %v", err)
	}
	encoder.BuildAccelerationStructures([]BlasBuildEntry{tri.buildEntry()}, nil)
	if encoder.impl.Core().Error() != nil {
		t.Fatalf("build: %v", encoder.impl.Core().Error())
	}
	encoder.DiscardEncoding()
	if n := encoder.impl.Core().TempBufferCount(); n != 0 {
		t.Errorf("%d temp buffers left after DiscardEncoding", n)
	}
}

func TestBindGroup_AccelerationStructureLayoutMismatch(t *testing.T) {
	device := newRayTracingTestDevice(t, true)
	tlas := newRTTlas(t, device, 1)

	layout, err := device.CreateBindGroupLayout(&BindGroupLayoutDescriptor{
		Entries: []gputypes.BindGroupLayoutEntry{{
			Binding:    0,
			Visibility: gputypes.ShaderStageCompute,
			Buffer:     &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeUniform},
		}},
	})
	if err != nil {
		t.Fatalf("CreateBindGroupLayout: %v", err)
	}
	defer layout.Release()

	_, err = device.CreateBindGroup(&BindGroupDescriptor{
		Layout:  layout,
		Entries: []BindGroupEntry{{Binding: 0, AccelerationStructure: tlas}},
	})
	if err == nil {
		t.Fatal("binding a TLAS to a uniform buffer slot succeeded")
	}
}

// wantPanic fails the test unless f panics.
func wantPanic(t *testing.T, name string, f func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Errorf("%s did not panic", name)
		}
	}()
	f()
}

func TestTlas_SetInstanceCopiesValue(t *testing.T) {
	device := newRayTracingTestDevice(t, true)
	triA := newRTTriangle(t, device, BufferUsageBlasInput)
	triB := newRTTriangle(t, device, BufferUsageBlasInput)
	tlas := newRTTlas(t, device, 2)
	coreA, coreB := triA.blas.impl.Core(), triB.blas.impl.Core()
	refsA, refsB := coreA.Ref.RefCount(), coreB.Ref.RefCount()

	inst := NewTlasInstance(triA.blas, identity3x4, 5, 0xff)
	tlas.SetInstance(0, inst)
	if got := coreA.Ref.RefCount(); got != refsA+1 {
		t.Errorf("BLAS A refcount after SetInstance = %d, want %d", got, refsA+1)
	}

	// Changing the caller's copy after SetInstance does not change the TLAS.
	inst.Blas = triB.blas
	inst.CustomData = 9
	inst.Transform[3] = 42
	got, ok := tlas.InstanceAt(0)
	if !ok || got.Blas != triA.blas || got.CustomData != 5 || got.Transform != identity3x4 {
		t.Errorf("InstanceAt(0) = %+v, %v; want the instance as set", got, ok)
	}
	if coreB.Ref.RefCount() != refsB {
		t.Error("mutating the caller's copy retained the other BLAS")
	}

	// Neither does changing a snapshot from Instances.
	snapshot := tlas.Instances()
	snapshot[0].CustomData = 11
	snapshot[1] = NewTlasInstance(triB.blas, identity3x4, 0, 0xff)
	if got, _ := tlas.InstanceAt(0); got.CustomData != 5 {
		t.Errorf("slot 0 CustomData = %d after changing the snapshot, want 5", got.CustomData)
	}
	if got, _ := tlas.InstanceAt(1); got.Blas != nil {
		t.Error("slot 1 changed through the snapshot")
	}

	// The build converts the slots as they are, not the caller's copies.
	pkg, err := tlas.buildPackage()
	if err != nil {
		t.Fatalf("buildPackage: %v", err)
	}
	if len(pkg.Instances) != 1 || pkg.Instances[0].Blas != triA.blas.impl || pkg.Instances[0].CustomData != 5 {
		t.Errorf("build package instances = %+v, want only slot 0 as set", pkg.Instances)
	}

	// Emptying the slot drops its reference.
	tlas.SetInstance(0, TlasInstance{})
	if got := coreA.Ref.RefCount(); got != refsA {
		t.Errorf("BLAS A refcount after emptying the slot = %d, want %d", got, refsA)
	}
}

func TestTlas_InstanceAt(t *testing.T) {
	device := newRayTracingTestDevice(t, true)
	tlas := newRTTlas(t, device, 2)

	if got, ok := tlas.InstanceAt(1); !ok || got != (TlasInstance{}) {
		t.Errorf("InstanceAt(1) on an empty slot = %+v, %v; want zero, true", got, ok)
	}
	for _, i := range []int{-1, 2} {
		if got, ok := tlas.InstanceAt(i); ok || got != (TlasInstance{}) {
			t.Errorf("InstanceAt(%d) = %+v, %v; want zero, false", i, got, ok)
		}
	}
	wantPanic(t, "SetInstance(2)", func() { tlas.SetInstance(2, TlasInstance{}) })
	wantPanic(t, "SetInstance(-1)", func() { tlas.SetInstance(-1, TlasInstance{}) })
}

func TestTlas_SetAll(t *testing.T) {
	device := newRayTracingTestDevice(t, true)
	tri := newRTTriangle(t, device, BufferUsageBlasInput)
	tlas := newRTTlas(t, device, 3)
	coreBlas := tri.blas.impl.Core()
	refs := coreBlas.Ref.RefCount()

	wantPanic(t, "SetAll with 2 of 3 slots", func() { tlas.SetAll(make([]TlasInstance, 2)) })
	wantPanic(t, "SetAll with 4 of 3 slots", func() { tlas.SetAll(make([]TlasInstance, 4)) })

	slots := []TlasInstance{
		NewTlasInstance(tri.blas, identity3x4, 1, 0xff),
		{},
		NewTlasInstance(tri.blas, identity3x4, 3, 0xff),
	}
	tlas.SetAll(slots)
	if got := coreBlas.Ref.RefCount(); got != refs+2 {
		t.Errorf("BLAS refcount after SetAll = %d, want %d (one per non-empty slot)", got, refs+2)
	}
	slots[0].CustomData = 99
	if got, _ := tlas.InstanceAt(0); got.CustomData != 1 {
		t.Errorf("slot 0 CustomData = %d after changing the SetAll argument, want 1", got.CustomData)
	}

	// Empty slots are compacted out of the build, in slot order.
	pkg, err := tlas.buildPackage()
	if err != nil {
		t.Fatalf("buildPackage: %v", err)
	}
	if len(pkg.Instances) != 2 || pkg.Instances[0].CustomData != 1 || pkg.Instances[1].CustomData != 3 {
		t.Errorf("build package instances = %+v, want CustomData 1 then 3", pkg.Instances)
	}
	if err := buildAndSubmit(t, device, []BlasBuildEntry{tri.buildEntry()}, []*Tlas{tlas}); err != nil {
		t.Fatalf("build: %v", err)
	}

	tlas.SetAll(make([]TlasInstance, 3))
	for i := range 3 {
		if got, _ := tlas.InstanceAt(i); got.Blas != nil {
			t.Errorf("slot %d not empty after SetAll with empty slots", i)
		}
		if tlas.impl.HoldsSlot(i, tri.blas.impl) {
			t.Errorf("slot %d still holds the BLAS after SetAll with empty slots", i)
		}
	}
}

func TestTlas_SetInstanceWithDestroyedBlas(t *testing.T) {
	device := newRayTracingTestDevice(t, true)
	tri := newRTTriangle(t, device, BufferUsageBlasInput)
	live := newRTTriangle(t, device, BufferUsageBlasInput)
	tlas := newRTTlas(t, device, 1)
	coreLive := live.blas.impl.Core()
	liveRefs := coreLive.Ref.RefCount()

	tlas.SetInstance(0, NewTlasInstance(live.blas, identity3x4, 0, 0xff))
	tri.blas.Release()
	if !tri.blas.impl.Core().IsDestroyed() {
		t.Fatal("BLAS not destroyed after its only reference was released")
	}

	// Setting a destroyed BLAS drops the slot's old reference and fails the
	// next build with ErrReleased.
	tlas.SetInstance(0, NewTlasInstance(tri.blas, identity3x4, 0, 0xff))
	if got := coreLive.Ref.RefCount(); got != liveRefs {
		t.Errorf("old BLAS refcount = %d, want %d", got, liveRefs)
	}
	err := buildAndSubmit(t, device, nil, []*Tlas{tlas})
	if !errors.Is(err, ErrReleased) {
		t.Errorf("build with a destroyed BLAS: got %v, want ErrReleased", err)
	}
}

// TestTlas_SetInstanceAfterRelease pins that setting slots on a released TLAS
// takes no BLAS reference: Release has already stopped the cleanup that would
// drop it, so the reference would leak and keep the BLAS alive.
func TestTlas_SetInstanceAfterRelease(t *testing.T) {
	device := newRayTracingTestDevice(t, true)
	tri := newRTTriangle(t, device, BufferUsageBlasInput)
	coreBlas := tri.blas.impl.Core()
	tlas := newRTTlas(t, device, 1)
	tlas.Release()

	refs := coreBlas.Ref.RefCount()
	tlas.SetInstance(0, NewTlasInstance(tri.blas, identity3x4, 0, 0xff))
	if got := coreBlas.Ref.RefCount(); got != refs {
		t.Errorf("SetInstance after Release: BLAS refcount = %d, want %d", got, refs)
	}
	tlas.SetAll([]TlasInstance{NewTlasInstance(tri.blas, identity3x4, 0, 0xff)})
	if got := coreBlas.Ref.RefCount(); got != refs {
		t.Errorf("SetAll after Release: BLAS refcount = %d, want %d", got, refs)
	}
	if inst, _ := tlas.InstanceAt(0); inst.Blas != tri.blas {
		t.Error("SetInstance after Release did not record the value")
	}

	tri.blas.Release()
	if !coreBlas.IsDestroyed() {
		t.Errorf("BLAS alive after its release (refcount %d)", coreBlas.Ref.RefCount())
	}
}

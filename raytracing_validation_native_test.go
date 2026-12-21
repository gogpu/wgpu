//go:build !rust && !(js && wasm)

package wgpu

import (
	"errors"
	"testing"

	"github.com/gogpu/gputypes"

	"github.com/gogpu/wgpu/internal/core"
)

// newRTBuffer returns a buffer of size bytes with BufferUsageCopyDst added to
// usage, released at the end of the test.
func newRTBuffer(t *testing.T, device *Device, label string, size uint64, usage gputypes.BufferUsage) *Buffer {
	t.Helper()
	buf, err := device.CreateBuffer(&BufferDescriptor{Label: label, Size: size, Usage: usage | BufferUsageCopyDst})
	if err != nil {
		t.Fatalf("CreateBuffer %s: %v", label, err)
	}
	t.Cleanup(buf.Release)
	return buf
}

// newRTBlas creates a BLAS, released at the end of the test.
func newRTBlas(t *testing.T, device *Device, flags gputypes.AccelerationStructureFlags, sizes gputypes.BlasGeometrySizeDescriptors) *Blas {
	t.Helper()
	blas, err := device.CreateBlas(&gputypes.CreateBlasDescriptor{Label: "rt-blas", Flags: flags}, sizes)
	if err != nil {
		t.Fatalf("CreateBlas: %v", err)
	}
	t.Cleanup(blas.Release)
	return blas
}

func ptr[T any](v T) *T { return &v }

func wantBuildASError(t *testing.T, err error, kind core.BuildAccelerationStructureErrorKind) {
	t.Helper()
	var buildErr *core.BuildAccelerationStructureError
	if !errors.As(err, &buildErr) || buildErr.Kind != kind {
		t.Fatalf("got %v, want BuildAccelerationStructureError kind %d", err, kind)
	}
	if buildErr.Error() == "" {
		t.Error("empty error message")
	}
}

// TestBuildAccelerationStructures_TriangleValidation covers the triangle
// geometry checks of a BLAS build: each case builds one geometry against a
// BLAS created from an indexed triangle size descriptor, after mutating the
// size descriptor or geometry.
func TestBuildAccelerationStructures_TriangleValidation(t *testing.T) {
	device := newRayTracingTestDevice(t, true)
	inputs := BufferUsageBlasInput
	vertices := newRTBuffer(t, device, "vertices", 3*12, inputs)
	indices := newRTBuffer(t, device, "indices", 3*4, inputs)
	transform := newRTBuffer(t, device, "transform", 48, inputs)
	smallTransform := newRTBuffer(t, device, "small-transform", 32, inputs)
	noUsage := newRTBuffer(t, device, "no-usage", 64, BufferUsageVertex)

	created := func() gputypes.BlasTriangleGeometrySizeDescriptor {
		return gputypes.BlasTriangleGeometrySizeDescriptor{
			VertexFormat: gputypes.VertexFormatFloat32x3,
			VertexCount:  3,
			IndexFormat:  ptr(gputypes.IndexFormatUint32),
			IndexCount:   ptr[uint32](3),
			Flags:        ASGeometryFlagOpaque,
		}
	}
	geometry := func(size *gputypes.BlasTriangleGeometrySizeDescriptor) BlasTriangleGeometry {
		return BlasTriangleGeometry{
			Size:         size,
			VertexBuffer: vertices,
			VertexStride: 12,
			IndexBuffer:  indices,
			FirstIndex:   ptr[uint32](0),
		}
	}

	type testCase struct {
		name      string
		blasFlags gputypes.AccelerationStructureFlags
		// creation mutates the creation-time size descriptor.
		creation func(*gputypes.BlasTriangleGeometrySizeDescriptor)
		// mutate changes the build geometries (one geometry to start).
		mutate func(geoms *[]BlasTriangleGeometry)
		// want is the expected error kind; -1 means the build succeeds.
		want core.BuildAccelerationStructureErrorKind
	}
	const ok = core.BuildAccelerationStructureErrorKind(-1)
	cases := []testCase{
		{name: "indexed", want: ok},
		{name: "uint16 indices", creation: func(s *gputypes.BlasTriangleGeometrySizeDescriptor) {
			s.IndexFormat = ptr(gputypes.IndexFormatUint16)
		}, mutate: func(g *[]BlasTriangleGeometry) {
			(*g)[0].Size.IndexFormat = ptr(gputypes.IndexFormatUint16)
		}, want: ok},
		{name: "transform", blasFlags: ASFlagUseTransform, mutate: func(g *[]BlasTriangleGeometry) {
			(*g)[0].TransformBuffer = transform
			(*g)[0].TransformBufferOffset = ptr[uint64](0)
		}, want: ok},
		{name: "geometry flags differ", mutate: func(g *[]BlasTriangleGeometry) {
			(*g)[0].Size.Flags = 0
		}, want: core.BuildASErrorIncompatibleBlasFlags},
		{name: "vertex format differs", mutate: func(g *[]BlasTriangleGeometry) {
			(*g)[0].Size.VertexFormat = gputypes.VertexFormatFloat32x2
		}, want: core.BuildASErrorDifferentBlasVertexFormats},
		{name: "vertex stride unaligned", mutate: func(g *[]BlasTriangleGeometry) {
			(*g)[0].VertexStride = 13
		}, want: core.BuildASErrorVertexStrideUnaligned},
		{name: "index count only at build", creation: func(s *gputypes.BlasTriangleGeometrySizeDescriptor) {
			s.IndexCount, s.IndexFormat = nil, nil
		}, want: core.BuildASErrorBlasIndexCountProvidedMismatch},
		{name: "more indices than at creation", mutate: func(g *[]BlasTriangleGeometry) {
			(*g)[0].Size.IndexCount = ptr[uint32](6)
		}, want: core.BuildASErrorIncompatibleBlasIndexCount},
		{name: "index format differs", mutate: func(g *[]BlasTriangleGeometry) {
			(*g)[0].Size.IndexFormat = ptr(gputypes.IndexFormatUint16)
		}, want: core.BuildASErrorDifferentBlasIndexFormats},
		{name: "missing index buffer", mutate: func(g *[]BlasTriangleGeometry) {
			(*g)[0].IndexBuffer = nil
		}, want: core.BuildASErrorMissingIndexBuffer},
		{name: "missing first index", mutate: func(g *[]BlasTriangleGeometry) {
			(*g)[0].FirstIndex = nil
		}, want: core.BuildASErrorMissingAssociatedData},
		{name: "index count not divisible by 3", creation: func(s *gputypes.BlasTriangleGeometrySizeDescriptor) {
			s.IndexCount = ptr[uint32](4)
		}, mutate: func(g *[]BlasTriangleGeometry) {
			(*g)[0].Size.IndexCount = ptr[uint32](2)
		}, want: core.BuildASErrorInvalidIndexCount},
		{name: "index buffer too small", mutate: func(g *[]BlasTriangleGeometry) {
			(*g)[0].FirstIndex = ptr[uint32](1)
		}, want: core.BuildASErrorInsufficientBufferSize},
		{name: "index buffer missing usage", mutate: func(g *[]BlasTriangleGeometry) {
			(*g)[0].IndexBuffer = noUsage
		}, want: core.BuildASErrorMissingBufferUsage},
		{name: "transform buffer missing", blasFlags: ASFlagUseTransform,
			want: core.BuildASErrorTransformMissing},
		{name: "transform without UseTransform", mutate: func(g *[]BlasTriangleGeometry) {
			(*g)[0].TransformBuffer = transform
			(*g)[0].TransformBufferOffset = ptr[uint64](0)
		}, want: core.BuildASErrorUseTransformMissing},
		{name: "transform offset missing", blasFlags: ASFlagUseTransform, mutate: func(g *[]BlasTriangleGeometry) {
			(*g)[0].TransformBuffer = transform
		}, want: core.BuildASErrorMissingAssociatedData},
		{name: "transform offset unaligned", blasFlags: ASFlagUseTransform, mutate: func(g *[]BlasTriangleGeometry) {
			(*g)[0].TransformBuffer = transform
			(*g)[0].TransformBufferOffset = ptr[uint64](8)
		}, want: core.BuildASErrorUnalignedTransformBufferOffset},
		{name: "transform buffer too small", blasFlags: ASFlagUseTransform, mutate: func(g *[]BlasTriangleGeometry) {
			(*g)[0].TransformBuffer = smallTransform
			(*g)[0].TransformBufferOffset = ptr[uint64](0)
		}, want: core.BuildASErrorInsufficientBufferSize},
		{name: "more geometries than at creation", mutate: func(g *[]BlasTriangleGeometry) {
			*g = append(*g, (*g)[0])
		}, want: core.BuildASErrorIncompatibleBlasBuildSizes},
		{name: "geometry without size", mutate: func(g *[]BlasTriangleGeometry) {
			(*g)[0].Size = nil
		}, want: core.BuildASErrorIncompatibleBlasBuildSizes},
		{name: "vertex buffer missing", mutate: func(g *[]BlasTriangleGeometry) {
			(*g)[0].VertexBuffer = nil
		}, want: core.BuildASErrorMissingAssociatedData},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			createdSize := created()
			if tc.creation != nil {
				tc.creation(&createdSize)
			}
			blas := newRTBlas(t, device, tc.blasFlags, gputypes.BlasGeometrySizeDescriptors{
				Triangles: []gputypes.BlasTriangleGeometrySizeDescriptor{createdSize},
			})
			buildSize := created()
			geoms := []BlasTriangleGeometry{geometry(&buildSize)}
			if tc.mutate != nil {
				tc.mutate(&geoms)
			}
			err := buildAndSubmit(t, device, []BlasBuildEntry{{Blas: blas, Geometry: BlasGeometries{Triangles: geoms}}}, nil)
			if tc.want == ok {
				if err != nil {
					t.Fatalf("build: %v", err)
				}
				return
			}
			wantBuildASError(t, err, tc.want)
		})
	}
}

// TestBuildAccelerationStructures_AabbValidation covers the AABB geometry
// path of a BLAS build, and a TLAS built over an AABB BLAS.
func TestBuildAccelerationStructures_AabbValidation(t *testing.T) {
	device := newRayTracingTestDevice(t, true)
	aabbs := newRTBuffer(t, device, "aabbs", 2*24, BufferUsageBlasInput)
	noUsage := newRTBuffer(t, device, "no-usage", 2*24, BufferUsageVertex)
	if err := device.Queue().WriteBuffer(aabbs, 0, f32Bytes(-1, -1, -1, 1, 1, 1, 0, 0, 0, 2, 2, 2)); err != nil {
		t.Fatalf("WriteBuffer: %v", err)
	}
	created := gputypes.BlasAABBGeometrySizeDescriptor{PrimitiveCount: 2, Flags: ASGeometryFlagOpaque}

	const ok = core.BuildAccelerationStructureErrorKind(-1)
	cases := []struct {
		name   string
		mutate func(geoms *[]BlasAabbGeometry)
		want   core.BuildAccelerationStructureErrorKind
	}{
		{name: "valid", want: ok},
		{name: "more geometries than at creation", mutate: func(g *[]BlasAabbGeometry) {
			*g = append(*g, (*g)[0])
		}, want: core.BuildASErrorIncompatibleBlasBuildSizes},
		{name: "geometry without size", mutate: func(g *[]BlasAabbGeometry) {
			(*g)[0].Size = nil
		}, want: core.BuildASErrorIncompatibleBlasBuildSizes},
		{name: "geometry flags differ", mutate: func(g *[]BlasAabbGeometry) {
			(*g)[0].Size.Flags = 0
		}, want: core.BuildASErrorIncompatibleBlasFlags},
		{name: "more AABBs than at creation", mutate: func(g *[]BlasAabbGeometry) {
			(*g)[0].Size.PrimitiveCount = 3
		}, want: core.BuildASErrorIncompatibleBlasAabbPrimitiveCount},
		{name: "primitive offset unaligned", mutate: func(g *[]BlasAabbGeometry) {
			(*g)[0].PrimitiveOffset = 4
		}, want: core.BuildASErrorUnalignedAabbPrimitiveOffset},
		{name: "stride too small", mutate: func(g *[]BlasAabbGeometry) {
			(*g)[0].Stride = 16
		}, want: core.BuildASErrorInvalidAabbStride},
		{name: "buffer too small", mutate: func(g *[]BlasAabbGeometry) {
			(*g)[0].PrimitiveOffset = 8
		}, want: core.BuildASErrorInsufficientBufferSize},
		{name: "buffer missing usage", mutate: func(g *[]BlasAabbGeometry) {
			(*g)[0].AabbBuffer = noUsage
		}, want: core.BuildASErrorMissingBufferUsage},
		{name: "buffer missing", mutate: func(g *[]BlasAabbGeometry) {
			(*g)[0].AabbBuffer = nil
		}, want: core.BuildASErrorMissingAssociatedData},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			blas := newRTBlas(t, device, ASFlagPreferFastTrace, gputypes.BlasGeometrySizeDescriptors{
				AABBs: []gputypes.BlasAABBGeometrySizeDescriptor{created},
			})
			size := created
			geoms := []BlasAabbGeometry{{Size: &size, Stride: 24, AabbBuffer: aabbs}}
			if tc.mutate != nil {
				tc.mutate(&geoms)
			}
			err := buildAndSubmit(t, device, []BlasBuildEntry{{Blas: blas, Geometry: BlasGeometries{AABBs: geoms}}}, nil)
			if tc.want == ok {
				if err != nil {
					t.Fatalf("build: %v", err)
				}
				return
			}
			wantBuildASError(t, err, tc.want)
		})
	}

	t.Run("triangles on an AABB BLAS", func(t *testing.T) {
		blas := newRTBlas(t, device, 0, gputypes.BlasGeometrySizeDescriptors{
			AABBs: []gputypes.BlasAABBGeometrySizeDescriptor{created},
		})
		tri := newRTTriangle(t, device, BufferUsageBlasInput)
		entry := tri.buildEntry()
		entry.Blas = blas
		wantBuildASError(t, buildAndSubmit(t, device, []BlasBuildEntry{entry}, nil),
			core.BuildASErrorBlasGeometryKindMismatch)
	})
	t.Run("both geometry kinds", func(t *testing.T) {
		tri := newRTTriangle(t, device, BufferUsageBlasInput)
		entry := tri.buildEntry()
		size := created
		entry.Geometry.AABBs = []BlasAabbGeometry{{Size: &size, Stride: 24, AabbBuffer: aabbs}}
		wantBuildASError(t, buildAndSubmit(t, device, []BlasBuildEntry{entry}, nil), core.BuildASErrorGeometryKind)
	})
	t.Run("TLAS over an AABB BLAS", func(t *testing.T) {
		blas := newRTBlas(t, device, 0, gputypes.BlasGeometrySizeDescriptors{
			AABBs: []gputypes.BlasAABBGeometrySizeDescriptor{created},
		})
		tlas := newRTTlas(t, device, 1)
		tlas.SetInstance(0, NewTlasInstance(blas, identity3x4, 0, 0xff))
		size := created
		entry := BlasBuildEntry{Blas: blas, Geometry: BlasGeometries{AABBs: []BlasAabbGeometry{{
			Size: &size, Stride: 24, AabbBuffer: aabbs,
		}}}}
		if err := buildAndSubmit(t, device, []BlasBuildEntry{entry}, []*Tlas{tlas}); err != nil {
			t.Fatalf("build: %v", err)
		}
		if got := blas.impl.Core().Sizes().AABBs; len(got) != 1 || got[0] != created {
			t.Errorf("Sizes().AABBs = %+v, want [%+v]", got, created)
		}
	})
}

// TestBuildAccelerationStructures_EncoderErrors covers the errors the public
// and encoder layers report before the core validates a build.
func TestBuildAccelerationStructures_EncoderErrors(t *testing.T) {
	device := newRayTracingTestDevice(t, true)

	t.Run("nil BLAS", func(t *testing.T) {
		if err := buildAndSubmit(t, device, []BlasBuildEntry{{}}, nil); err == nil {
			t.Fatal("build with a nil BLAS succeeded")
		}
	})
	t.Run("released BLAS", func(t *testing.T) {
		tri := newRTTriangle(t, device, BufferUsageBlasInput)
		tri.blas.Release()
		if err := buildAndSubmit(t, device, []BlasBuildEntry{tri.buildEntry()}, nil); !errors.Is(err, ErrReleased) {
			t.Fatalf("got %v, want ErrReleased", err)
		}
	})
	t.Run("released vertex buffer", func(t *testing.T) {
		tri := newRTTriangle(t, device, BufferUsageBlasInput)
		tri.vertices.Release()
		if err := buildAndSubmit(t, device, []BlasBuildEntry{tri.buildEntry()}, nil); !errors.Is(err, ErrReleased) {
			t.Fatalf("got %v, want ErrReleased", err)
		}
	})
	t.Run("released index buffer", func(t *testing.T) {
		tri := newRTTriangle(t, device, BufferUsageBlasInput)
		indices := newRTBuffer(t, device, "indices", 12, BufferUsageBlasInput)
		indices.Release()
		entry := tri.buildEntry()
		entry.Geometry.Triangles[0].IndexBuffer = indices
		if err := buildAndSubmit(t, device, []BlasBuildEntry{entry}, nil); !errors.Is(err, ErrReleased) {
			t.Fatalf("got %v, want ErrReleased", err)
		}
	})
	t.Run("released transform buffer", func(t *testing.T) {
		tri := newRTTriangle(t, device, BufferUsageBlasInput)
		transform := newRTBuffer(t, device, "transform", 48, BufferUsageBlasInput)
		transform.Release()
		entry := tri.buildEntry()
		entry.Geometry.Triangles[0].TransformBuffer = transform
		if err := buildAndSubmit(t, device, []BlasBuildEntry{entry}, nil); !errors.Is(err, ErrReleased) {
			t.Fatalf("got %v, want ErrReleased", err)
		}
	})
	t.Run("released AABB buffer", func(t *testing.T) {
		blas := newRTBlas(t, device, 0, gputypes.BlasGeometrySizeDescriptors{
			AABBs: []gputypes.BlasAABBGeometrySizeDescriptor{{PrimitiveCount: 1}},
		})
		aabbs := newRTBuffer(t, device, "aabbs", 24, BufferUsageBlasInput)
		aabbs.Release()
		entry := BlasBuildEntry{Blas: blas, Geometry: BlasGeometries{AABBs: []BlasAabbGeometry{{
			Size: &gputypes.BlasAABBGeometrySizeDescriptor{PrimitiveCount: 1}, Stride: 24, AabbBuffer: aabbs,
		}}}}
		if err := buildAndSubmit(t, device, []BlasBuildEntry{entry}, nil); !errors.Is(err, ErrReleased) {
			t.Fatalf("got %v, want ErrReleased", err)
		}
	})
	t.Run("nil TLAS", func(t *testing.T) {
		if err := buildAndSubmit(t, device, nil, []*Tlas{nil}); err == nil {
			t.Fatal("build with a nil TLAS succeeded")
		}
	})
	t.Run("released TLAS", func(t *testing.T) {
		tlas := newRTTlas(t, device, 1)
		tlas.Release()
		if err := buildAndSubmit(t, device, nil, []*Tlas{tlas}); !errors.Is(err, ErrReleased) {
			t.Fatalf("got %v, want ErrReleased", err)
		}
	})
	t.Run("released encoder", func(t *testing.T) {
		NewReleasedTestCommandEncoder().BuildAccelerationStructures(nil, nil) // must not panic
	})
	t.Run("finished encoder", func(t *testing.T) {
		encoder, err := device.CreateCommandEncoder(nil)
		if err != nil {
			t.Fatalf("CreateCommandEncoder: %v", err)
		}
		cmd, err := encoder.Finish()
		if err != nil {
			t.Fatalf("Finish: %v", err)
		}
		defer cmd.Release()
		encoder.BuildAccelerationStructures(nil, nil) // must not panic
	})
	t.Run("nothing to build", func(t *testing.T) {
		if err := buildAndSubmit(t, device, nil, nil); err != nil {
			t.Fatalf("empty build: %v", err)
		}
	})
	t.Run("without FeatureRayQuery", func(t *testing.T) {
		plain := newRayTracingTestDevice(t, false)
		err := buildAndSubmit(t, plain, nil, nil)
		wantBuildASError(t, err, core.BuildASErrorMissingFeature)
	})
}

// TestAccelerationStructures_PreferUpdate builds a BLAS and TLAS created
// with AccelerationStructureUpdateModePreferUpdate, which falls back to a
// rebuild.
func TestAccelerationStructures_PreferUpdate(t *testing.T) {
	device := newRayTracingTestDevice(t, true)
	tri := newRTTriangle(t, device, BufferUsageBlasInput)
	blas, err := device.CreateBlas(&gputypes.CreateBlasDescriptor{
		Label:      "prefer-update",
		Flags:      ASFlagAllowUpdate,
		UpdateMode: AccelerationStructureUpdateModePreferUpdate,
	}, gputypes.BlasGeometrySizeDescriptors{Triangles: []gputypes.BlasTriangleGeometrySizeDescriptor{tri.size}})
	if err != nil {
		t.Fatalf("CreateBlas: %v", err)
	}
	t.Cleanup(blas.Release)
	tlas, err := device.CreateTlas(&gputypes.CreateTlasDescriptor{
		Label:        "prefer-update",
		MaxInstances: 1,
		Flags:        ASFlagAllowUpdate,
		UpdateMode:   AccelerationStructureUpdateModePreferUpdate,
	})
	if err != nil {
		t.Fatalf("CreateTlas: %v", err)
	}
	t.Cleanup(tlas.Release)
	tlas.SetInstance(0, NewTlasInstance(blas, identity3x4, 0, 0xff))

	entry := tri.buildEntry()
	entry.Blas = blas
	if err := buildAndSubmit(t, device, []BlasBuildEntry{entry}, []*Tlas{tlas}); err != nil {
		t.Fatalf("build: %v", err)
	}

	coreBlas, coreTlas := blas.impl.Core(), tlas.impl.Core()
	if !coreBlas.Flags().Contains(ASFlagAllowUpdate) || !coreTlas.Flags().Contains(ASFlagAllowUpdate) {
		t.Error("Flags() lost ASFlagAllowUpdate")
	}
	if coreBlas.SizeInfo().AccelerationStructureSize == 0 || coreTlas.SizeInfo().AccelerationStructureSize == 0 {
		t.Error("SizeInfo() reports a zero acceleration structure size")
	}
	if got := coreBlas.Sizes().Triangles; len(got) != 1 || got[0].VertexCount != tri.size.VertexCount {
		t.Errorf("Sizes().Triangles = %+v", got)
	}
	if coreTlas.HAL() == nil || tlas.impl.HAL() == nil {
		t.Error("HAL() is nil for a live TLAS")
	}
	if coreTlas.IsDestroyed() {
		t.Error("live TLAS reports destroyed")
	}
}

// TestAccelerationStructures_VertexReturn covers the
// AllowRayHitVertexReturn flag, which needs FeatureRayHitVertexReturn on the
// device and on every BLAS a TLAS with the flag references. It runs on the
// software HAL, where both features can be forced on.
func TestAccelerationStructures_VertexReturn(t *testing.T) {
	plain := newSoftwareRayTracingTestDevice(t, gputypes.Features(FeatureRayQuery))
	_, err := plain.CreateBlas(&gputypes.CreateBlasDescriptor{Flags: ASFlagAllowRayHitVertexReturn},
		gputypes.BlasGeometrySizeDescriptors{Triangles: []gputypes.BlasTriangleGeometrySizeDescriptor{{
			VertexFormat: gputypes.VertexFormatFloat32x3, VertexCount: 3,
		}}})
	var blasErr *core.CreateBlasError
	if !errors.As(err, &blasErr) || blasErr.Kind != core.CreateBlasErrorMissingFeature {
		t.Errorf("BLAS AllowRayHitVertexReturn without the feature: got %v", err)
	}
	_, err = plain.CreateTlas(&gputypes.CreateTlasDescriptor{MaxInstances: 1, Flags: ASFlagAllowRayHitVertexReturn})
	var tlasErr *core.CreateTlasError
	if !errors.As(err, &tlasErr) || tlasErr.Kind != core.CreateTlasErrorMissingFeature {
		t.Errorf("TLAS AllowRayHitVertexReturn without the feature: got %v", err)
	}

	features := gputypes.Features(FeatureRayQuery)
	features.Insert(gputypes.FeatureRayHitVertexReturn)
	device := newSoftwareRayTracingTestDevice(t, features)
	tri := newRTTriangle(t, device, BufferUsageBlasInput)
	tlas, err := device.CreateTlas(&gputypes.CreateTlasDescriptor{MaxInstances: 1, Flags: ASFlagAllowRayHitVertexReturn})
	if err != nil {
		t.Fatalf("CreateTlas: %v", err)
	}
	t.Cleanup(tlas.Release)
	tlas.SetInstance(0, NewTlasInstance(tri.blas, identity3x4, 0, 0xff))
	wantBuildASError(t, buildAndSubmit(t, device, []BlasBuildEntry{tri.buildEntry()}, []*Tlas{tlas}),
		core.BuildASErrorTlasDependentMissingVertexReturn)
}

// TestCreateAccelerationStructures_Defaults covers nil descriptors and the
// size descriptor forms CreateBlas copies.
func TestCreateAccelerationStructures_Defaults(t *testing.T) {
	device := newRayTracingTestDevice(t, true)

	tlas, err := device.CreateTlas(nil)
	if err == nil {
		tlas.Release()
	}
	blas, err := device.CreateBlas(nil, gputypes.BlasGeometrySizeDescriptors{
		Triangles: []gputypes.BlasTriangleGeometrySizeDescriptor{{
			VertexFormat: gputypes.VertexFormatFloat32x3,
			VertexCount:  3,
			IndexFormat:  ptr(gputypes.IndexFormatUint16),
			IndexCount:   ptr[uint32](3),
		}},
	})
	if err != nil {
		t.Fatalf("CreateBlas(nil desc): %v", err)
	}
	defer blas.Release()
	sizes := blas.impl.Core().Sizes().Triangles
	if len(sizes) != 1 || sizes[0].IndexFormat == nil || *sizes[0].IndexFormat != gputypes.IndexFormatUint16 ||
		sizes[0].IndexCount == nil || *sizes[0].IndexCount != 3 {
		t.Errorf("Sizes().Triangles = %+v, want the indexed descriptor", sizes)
	}

	transformed := newRTBlas(t, device, ASFlagUseTransform, gputypes.BlasGeometrySizeDescriptors{
		Triangles: []gputypes.BlasTriangleGeometrySizeDescriptor{{
			VertexFormat: gputypes.VertexFormatFloat32x3, VertexCount: 3,
		}},
	})
	if !transformed.impl.Core().Flags().Contains(ASFlagUseTransform) {
		t.Error("Flags() lost ASFlagUseTransform")
	}

	_, err = device.CreateBlas(nil, gputypes.BlasGeometrySizeDescriptors{
		AABBs: make([]gputypes.BlasAABBGeometrySizeDescriptor, device.Limits().MaxBlasGeometryCount+1),
	})
	var blasErr *core.CreateBlasError
	if !errors.As(err, &blasErr) || blasErr.Kind != core.CreateBlasErrorTooManyGeometries {
		t.Errorf("too many AABB geometries: got %v", err)
	}
	_, err = device.CreateBlas(nil, gputypes.BlasGeometrySizeDescriptors{
		Triangles: []gputypes.BlasTriangleGeometrySizeDescriptor{{
			VertexFormat: gputypes.VertexFormatFloat32x3,
			VertexCount:  device.Limits().MaxBlasPrimitiveCount + 1,
		}},
	})
	if !errors.As(err, &blasErr) || blasErr.Kind != core.CreateBlasErrorTooManyPrimitives {
		t.Errorf("too many vertices: got %v", err)
	}
}

// TestBindGroup_AccelerationStructure binds a TLAS through a bind group, and
// covers the bind group's TLAS checks.
func TestBindGroup_AccelerationStructure(t *testing.T) {
	device := newRayTracingTestDevice(t, true)
	tri := newRTTriangle(t, device, BufferUsageBlasInput)
	tlas := newRTTlas(t, device, 1)
	tlas.SetInstance(0, NewTlasInstance(tri.blas, identity3x4, 0, 0xff))

	layout, err := device.CreateBindGroupLayout(&BindGroupLayoutDescriptor{
		Entries: []gputypes.BindGroupLayoutEntry{{
			Binding:               0,
			Visibility:            gputypes.ShaderStageCompute,
			AccelerationStructure: &gputypes.AccelerationStructureBindingLayout{},
		}},
	})
	if err != nil {
		t.Fatalf("CreateBindGroupLayout: %v", err)
	}
	defer layout.Release()

	group, err := device.CreateBindGroup(&BindGroupDescriptor{
		Label:   "tlas-group",
		Layout:  layout,
		Entries: []BindGroupEntry{{Binding: 0, AccelerationStructure: tlas}},
	})
	if err != nil {
		t.Fatalf("CreateBindGroup: %v", err)
	}
	defer group.Release()

	shader, err := device.CreateShaderModule(&ShaderModuleDescriptor{
		Label: "empty-compute",
		WGSL:  "@compute @workgroup_size(1) fn main() {}",
	})
	if err != nil {
		t.Fatalf("CreateShaderModule: %v", err)
	}
	defer shader.Release()
	pipelineLayout, err := device.CreatePipelineLayout(&PipelineLayoutDescriptor{BindGroupLayouts: []*BindGroupLayout{layout}})
	if err != nil {
		t.Fatalf("CreatePipelineLayout: %v", err)
	}
	defer pipelineLayout.Release()
	pipeline, err := device.CreateComputePipeline(&ComputePipelineDescriptor{
		Layout: pipelineLayout, Module: shader, EntryPoint: "main",
	})
	if err != nil {
		t.Fatalf("CreateComputePipeline: %v", err)
	}
	defer pipeline.Release()

	// useGroup records a compute pass that sets the bind group, dispatches if
	// dispatch is set, then builds the TLAS in the same encoder if build is
	// set, and submits it.
	useGroup := func(dispatch, build bool) error {
		t.Helper()
		encoder, err := device.CreateCommandEncoder(nil)
		if err != nil {
			t.Fatalf("CreateCommandEncoder: %v", err)
		}
		pass, err := encoder.BeginComputePass(nil)
		if err != nil {
			t.Fatalf("BeginComputePass: %v", err)
		}
		pass.SetPipeline(pipeline)
		pass.SetBindGroup(0, group, nil)
		if dispatch {
			pass.Dispatch(1, 1, 1)
		}
		if err := pass.End(); err != nil {
			t.Fatalf("End: %v", err)
		}
		if build {
			encoder.BuildAccelerationStructures([]BlasBuildEntry{tri.buildEntry()}, []*Tlas{tlas})
		}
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

	var asErr *core.ValidateAsActionsError
	if err := useGroup(true, false); !errors.As(err, &asErr) || asErr.Kind != core.ValidateAsActionsErrorUsedUnbuiltTlas {
		t.Fatalf("dispatch with an unbuilt TLAS: got %v, want ValidateAsActionsErrorUsedUnbuiltTlas", err)
	}
	// The TLAS use is recorded at the dispatch, not at SetBindGroup, as in
	// Rust's flush_bindings: setting the group without dispatching, then
	// building the TLAS in the same encoder, is accepted.
	if err := useGroup(false, true); err != nil {
		t.Fatalf("set without dispatch, then build: %v", err)
	}
	if err := useGroup(true, false); err != nil {
		t.Fatalf("dispatch with a built TLAS: %v", err)
	}

	t.Run("binding missing from the layout", func(t *testing.T) {
		_, err := device.CreateBindGroup(&BindGroupDescriptor{
			Layout:  layout,
			Entries: []BindGroupEntry{{Binding: 3, AccelerationStructure: tlas}},
		})
		if err == nil {
			t.Fatal("binding a TLAS outside the layout succeeded")
		}
	})
	t.Run("released TLAS", func(t *testing.T) {
		released := newRTTlas(t, device, 1)
		released.Release()
		_, err := device.CreateBindGroup(&BindGroupDescriptor{
			Layout:  layout,
			Entries: []BindGroupEntry{{Binding: 0, AccelerationStructure: released}},
		})
		if !errors.Is(err, ErrReleased) {
			t.Fatalf("got %v, want ErrReleased", err)
		}
	})
	t.Run("TLAS from another device", func(t *testing.T) {
		other := newSoftwareRayTracingTestDevice(t, gputypes.Features(FeatureRayQuery))
		foreign := newRTTlas(t, other, 1)
		_, err := device.CreateBindGroup(&BindGroupDescriptor{
			Layout:  layout,
			Entries: []BindGroupEntry{{Binding: 0, AccelerationStructure: foreign}},
		})
		var bgErr *core.CreateBindGroupError
		if !errors.As(err, &bgErr) || bgErr.Kind != core.CreateBindGroupErrorDeviceMismatch {
			t.Fatalf("got %v, want CreateBindGroupErrorDeviceMismatch", err)
		}
	})
}

// TestBindGroupLayout_AccelerationStructureFeatures covers the feature checks
// on an acceleration structure layout entry, and the TLAS vertex return check
// of a bind group (Rust create_bind_group_layout and create_tlas_binding).
func TestBindGroupLayout_AccelerationStructureFeatures(t *testing.T) {
	asLayout := func(device *Device, vertexReturn bool) (*BindGroupLayout, error) {
		return device.CreateBindGroupLayout(&BindGroupLayoutDescriptor{
			Entries: []gputypes.BindGroupLayoutEntry{{
				Binding:               0,
				Visibility:            gputypes.ShaderStageCompute,
				AccelerationStructure: &gputypes.AccelerationStructureBindingLayout{VertexReturn: vertexReturn},
			}},
		})
	}
	var featureErr *core.FeatureError

	noRT := newSoftwareRayTracingTestDevice(t, 0)
	if _, err := asLayout(noRT, false); !errors.As(err, &featureErr) || featureErr.Feature != "FeatureRayQuery" {
		t.Errorf("AS layout entry without FeatureRayQuery: got %v", err)
	}

	rayQuery := newSoftwareRayTracingTestDevice(t, gputypes.Features(FeatureRayQuery))
	if _, err := asLayout(rayQuery, true); !errors.As(err, &featureErr) || featureErr.Feature != "FeatureRayHitVertexReturn" {
		t.Errorf("VertexReturn without FeatureRayHitVertexReturn: got %v", err)
	}

	features := gputypes.Features(FeatureRayQuery)
	features.Insert(gputypes.FeatureRayHitVertexReturn)
	device := newSoftwareRayTracingTestDevice(t, features)
	layout, err := asLayout(device, true)
	if err != nil {
		t.Fatalf("VertexReturn layout with the feature: %v", err)
	}
	defer layout.Release()

	plainTlas := newRTTlas(t, device, 1)
	_, err = device.CreateBindGroup(&BindGroupDescriptor{
		Layout:  layout,
		Entries: []BindGroupEntry{{Binding: 0, AccelerationStructure: plainTlas}},
	})
	var bgErr *core.CreateBindGroupError
	if !errors.As(err, &bgErr) || bgErr.Kind != core.CreateBindGroupErrorMissingTLASVertexReturn {
		t.Errorf("TLAS without AllowRayHitVertexReturn on a VertexReturn layout: got %v", err)
	}

	vrTlas, err := device.CreateTlas(&gputypes.CreateTlasDescriptor{MaxInstances: 1, Flags: ASFlagAllowRayHitVertexReturn})
	if err != nil {
		t.Fatalf("CreateTlas: %v", err)
	}
	defer vrTlas.Release()
	group, err := device.CreateBindGroup(&BindGroupDescriptor{
		Layout:  layout,
		Entries: []BindGroupEntry{{Binding: 0, AccelerationStructure: vrTlas}},
	})
	if err != nil {
		t.Fatalf("TLAS with AllowRayHitVertexReturn on a VertexReturn layout: %v", err)
	}
	group.Release()
}

// TestBuildAccelerationStructures_DeviceMismatch covers the same-device
// checks of a build: the BLAS, its input buffers, the TLAS and each instance's
// BLAS must belong to the encoder's device (Rust same_device).
func TestBuildAccelerationStructures_DeviceMismatch(t *testing.T) {
	device := newRayTracingTestDevice(t, true)
	other := newSoftwareRayTracingTestDevice(t, gputypes.Features(FeatureRayQuery))
	local := newRTTriangle(t, device, BufferUsageBlasInput)
	foreign := newRTTriangle(t, other, BufferUsageBlasInput)

	t.Run("BLAS", func(t *testing.T) {
		wantBuildASError(t, buildAndSubmit(t, device, []BlasBuildEntry{foreign.buildEntry()}, nil),
			core.BuildASErrorDeviceMismatch)
	})
	t.Run("vertex buffer", func(t *testing.T) {
		entry := local.buildEntry()
		entry.Geometry.Triangles[0].VertexBuffer = foreign.vertices
		wantBuildASError(t, buildAndSubmit(t, device, []BlasBuildEntry{entry}, nil),
			core.BuildASErrorDeviceMismatch)
	})
	t.Run("TLAS", func(t *testing.T) {
		tlas := newRTTlas(t, other, 1)
		wantBuildASError(t, buildAndSubmit(t, device, nil, []*Tlas{tlas}),
			core.BuildASErrorDeviceMismatch)
	})
	t.Run("instance BLAS", func(t *testing.T) {
		tlas := newRTTlas(t, device, 1)
		tlas.SetInstance(0, NewTlasInstance(foreign.blas, identity3x4, 0, 0xff))
		wantBuildASError(t, buildAndSubmit(t, device, nil, []*Tlas{tlas}),
			core.BuildASErrorDeviceMismatch)
	})
}

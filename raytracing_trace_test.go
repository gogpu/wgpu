//go:build !rust && !(js && wasm)

package wgpu

import (
	"context"
	"encoding/binary"
	"math"
	"testing"

	"github.com/gogpu/gputypes"
)

// These tests trace rays on a GPU and compare the hits with the geometry; they
// need an adapter that offers FeatureRayQuery.

// newTracingTestDevice returns a device that can run ray queries.
func newTracingTestDevice(t *testing.T) *Device {
	t.Helper()
	instance, err := CreateInstance(nil)
	if err != nil {
		t.Fatal(err)
	}
	defer instance.Release()
	found := false
	for _, adapter := range instance.EnumerateAdapters() {
		found = found || adapter.Features().Contains(gputypes.FeatureRayQuery)
		adapter.Release()
	}
	if !found {
		t.Skip("no adapter offers FeatureRayQuery")
	}
	device := newRayTracingTestDevice(t, true)
	if device.Limits().MaxAccelerationStructuresPerShaderStage == 0 {
		t.Fatal("the adapter offers FeatureRayQuery with no acceleration structure binding")
	}
	return device
}

func rtInitBuffer(t *testing.T, device *Device, data []byte, usage gputypes.BufferUsage) *Buffer {
	t.Helper()
	buffer, err := device.CreateBuffer(&BufferDescriptor{Size: uint64(len(data)), Usage: usage | BufferUsageCopyDst})
	if err != nil {
		t.Fatalf("CreateBuffer: %v", err)
	}
	t.Cleanup(buffer.Release)
	if err := device.Queue().WriteBuffer(buffer, 0, data); err != nil {
		t.Fatalf("WriteBuffer: %v", err)
	}
	return buffer
}

// rtBlas creates a BLAS of one geometry with sizes taken from the geometry.
func rtBlas(t *testing.T, device *Device, flags gputypes.AccelerationStructureFlags, geometry BlasGeometries) BlasBuildEntry {
	t.Helper()
	var sizes gputypes.BlasGeometrySizeDescriptors
	for _, g := range geometry.Triangles {
		sizes.Triangles = append(sizes.Triangles, *g.Size)
	}
	for _, g := range geometry.AABBs {
		sizes.AABBs = append(sizes.AABBs, *g.Size)
	}
	blas, err := device.CreateBlas(&gputypes.CreateBlasDescriptor{Flags: flags}, sizes)
	if err != nil {
		t.Fatalf("CreateBlas: %v", err)
	}
	t.Cleanup(blas.Release)
	return BlasBuildEntry{Blas: blas, Geometry: geometry}
}

type rtRay struct{ origin, dir [3]float32 }

type rtHit struct {
	kind, primitive, custom, candidates uint32
	t                                   float32
}

const rtTracePrelude = `enable wgpu_ray_query;
struct Ray { origin: vec3<f32>, dir: vec3<f32> }
struct Hit { kind: u32, primitive: u32, custom: u32, candidates: u32, t: f32 }
@group(0) @binding(0) var acc: acceleration_structure;
@group(0) @binding(1) var<storage, read> rays: array<Ray>;
@group(0) @binding(2) var<storage, read_write> hits: array<Hit>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let ray = rays[id.x];
    var candidates = 0u;
    var q: ray_query;
    rayQueryInitialize(&q, acc, RayDesc(0u, 0xFFu, 0.0, 1000.0, ray.origin, ray.dir));
`

const rtTraceEnd = `
    let hit = rayQueryGetCommittedIntersection(&q);
    hits[id.x] = Hit(hit.kind, hit.primitive_index, hit.instance_custom_data, candidates, hit.t);
}`

// rtTracer traces rays in a TLAS.
type rtTracer struct {
	device         *Device
	pipeline       *ComputePipeline
	group          *BindGroup
	hits, readback *Buffer
	rays           uint32
	hitBytes       uint64
}

// newRTTracer returns a tracer whose shader runs traverse on the query q.
func newRTTracer(t *testing.T, device *Device, tlas *Tlas, traverse string, rays ...rtRay) *rtTracer {
	t.Helper()
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	shader, err := device.CreateShaderModule(&ShaderModuleDescriptor{WGSL: rtTracePrelude + traverse + rtTraceEnd})
	must(err)
	t.Cleanup(shader.Release)
	storage := func(binding uint32, kind gputypes.BufferBindingType) gputypes.BindGroupLayoutEntry {
		return gputypes.BindGroupLayoutEntry{Binding: binding, Visibility: gputypes.ShaderStageCompute,
			Buffer: &gputypes.BufferBindingLayout{Type: kind}}
	}
	bgl, err := device.CreateBindGroupLayout(&BindGroupLayoutDescriptor{Entries: []gputypes.BindGroupLayoutEntry{
		{Binding: 0, Visibility: gputypes.ShaderStageCompute, AccelerationStructure: &gputypes.AccelerationStructureBindingLayout{}},
		storage(1, gputypes.BufferBindingTypeReadOnlyStorage),
		storage(2, gputypes.BufferBindingTypeStorage),
	}})
	must(err)
	t.Cleanup(bgl.Release)
	layout, err := device.CreatePipelineLayout(&PipelineLayoutDescriptor{BindGroupLayouts: []*BindGroupLayout{bgl}})
	must(err)
	t.Cleanup(layout.Release)
	pipeline, err := device.CreateComputePipeline(&ComputePipelineDescriptor{Layout: layout, Module: shader, EntryPoint: "main"})
	must(err)
	t.Cleanup(pipeline.Release)

	var data []float32
	for _, r := range rays {
		data = append(data, r.origin[0], r.origin[1], r.origin[2], 0, r.dir[0], r.dir[1], r.dir[2], 0)
	}
	tr := &rtTracer{device: device, pipeline: pipeline, rays: uint32(len(rays)), hitBytes: uint64(20 * len(rays))}
	rayBuffer := rtInitBuffer(t, device, f32Bytes(data...), BufferUsageStorage)
	tr.hits, err = device.CreateBuffer(&BufferDescriptor{Size: tr.hitBytes, Usage: BufferUsageStorage | BufferUsageCopySrc})
	must(err)
	t.Cleanup(tr.hits.Release)
	tr.readback, err = device.CreateBuffer(&BufferDescriptor{Size: tr.hitBytes, Usage: BufferUsageMapRead | BufferUsageCopyDst})
	must(err)
	t.Cleanup(tr.readback.Release)
	tr.group, err = device.CreateBindGroup(&BindGroupDescriptor{Layout: bgl, Entries: []BindGroupEntry{
		{Binding: 0, AccelerationStructure: tlas},
		{Binding: 1, Buffer: rayBuffer, Size: rayBuffer.Size()},
		{Binding: 2, Buffer: tr.hits, Size: tr.hitBytes},
	}})
	must(err)
	t.Cleanup(tr.group.Release)
	return tr
}

// record records the trace and the copy of its hits.
func (tr *rtTracer) record(t *testing.T, encoder *CommandEncoder) {
	t.Helper()
	pass, err := encoder.BeginComputePass(nil)
	if err != nil {
		t.Fatal(err)
	}
	pass.SetPipeline(tr.pipeline)
	pass.SetBindGroup(0, tr.group, nil)
	pass.Dispatch(tr.rays, 1, 1)
	if err := pass.End(); err != nil {
		t.Fatal(err)
	}
	encoder.CopyBufferToBuffer(tr.hits, 0, tr.readback, 0, tr.hitBytes)
}

func (tr *rtTracer) read(t *testing.T) []rtHit {
	t.Helper()
	if err := tr.readback.Map(context.Background(), MapModeRead, 0, tr.hitBytes); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = tr.readback.Unmap() }()
	mapped, err := tr.readback.MappedRange(0, tr.hitBytes)
	if err != nil {
		t.Fatal(err)
	}
	data := mapped.Bytes()
	hits := make([]rtHit, tr.rays)
	for i := range hits {
		word := func(n int) uint32 { return binary.LittleEndian.Uint32(data[20*i+4*n:]) }
		hits[i] = rtHit{word(0), word(1), word(2), word(3), math.Float32frombits(word(4))}
	}
	return hits
}

// rtSubmit records with each function into one command buffer and submits it.
func rtSubmit(t *testing.T, device *Device, record ...func(*CommandEncoder)) {
	t.Helper()
	encoder, err := device.CreateCommandEncoder(nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range record {
		f(encoder)
	}
	cmd, err := encoder.Finish()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := device.Queue().Submit(cmd); err != nil {
		t.Fatal(err)
	}
}

func (tr *rtTracer) trace(t *testing.T) []rtHit {
	t.Helper()
	rtSubmit(t, tr.device, func(e *CommandEncoder) { tr.record(t, e) })
	return tr.read(t)
}

// wantHits compares hits; one of kind none has no other field but candidates.
func wantHits(t *testing.T, got []rtHit, want ...rtHit) {
	t.Helper()
	for i, w := range want {
		g := got[i]
		if g.kind == 0 {
			g = rtHit{candidates: g.candidates}
		}
		dt := math.Abs(float64(g.t - w.t))
		g.t = w.t
		if g != w || dt > 1e-3 {
			t.Errorf("ray %d: got %+v, want %+v", i, got[i], w)
		}
	}
}

const (
	rtProceedOnce  = `rayQueryProceed(&q);`
	rtKindTriangle = 1
	rtKindBox      = 2
)

func down(x, y float32) rtRay { return rtRay{[3]float32{x, y, 5}, [3]float32{0, 0, -1}} }

// TestRayQuery_IndexedGrid traces a mesh of 20000 indexed triangles: a size
// query that misses the triangle count makes a structure too small for it.
func TestRayQuery_IndexedGrid(t *testing.T) {
	device := newTracingTestDevice(t)
	const n = 100
	var positions []float32
	var indices []byte
	for y := 0; y <= n; y++ {
		for x := 0; x <= n; x++ {
			positions = append(positions, float32(x), float32(y), 0)
		}
	}
	for y := uint32(0); y < n; y++ {
		for x := uint32(0); x < n; x++ {
			a := y*(n+1) + x
			for _, i := range []uint32{a, a + 1, a + n + 1, a + 1, a + n + 2, a + n + 1} {
				indices = binary.LittleEndian.AppendUint32(indices, i)
			}
		}
	}
	format, count, first := gputypes.IndexFormatUint32, uint32(len(indices)/4), uint32(0)
	entry := rtBlas(t, device, ASFlagPreferFastTrace, BlasGeometries{Triangles: []BlasTriangleGeometry{{
		Size: &gputypes.BlasTriangleGeometrySizeDescriptor{VertexFormat: gputypes.VertexFormatFloat32x3,
			VertexCount: uint32(len(positions) / 3), IndexFormat: &format, IndexCount: &count, Flags: ASGeometryFlagOpaque},
		VertexBuffer: rtInitBuffer(t, device, f32Bytes(positions...), BufferUsageBlasInput), VertexStride: 12,
		IndexBuffer: rtInitBuffer(t, device, indices, BufferUsageBlasInput), FirstIndex: &first,
	}}})
	tlas := newRTTlas(t, device, 1)
	tlas.SetInstance(0, NewTlasInstance(entry.Blas, identity3x4, 7, 0xff))
	if err := buildAndSubmit(t, device, []BlasBuildEntry{entry}, []*Tlas{tlas}); err != nil {
		t.Fatal(err)
	}
	// Built and traced by different submissions.
	wantHits(t, newRTTracer(t, device, tlas, rtProceedOnce,
		down(0.25, 0.25), down(99.75, 99.75), down(50.75, 20.75), down(-1, 5)).trace(t),
		rtHit{kind: rtKindTriangle, primitive: 0, custom: 7, t: 5},
		rtHit{kind: rtKindTriangle, primitive: 2*n*n - 1, custom: 7, t: 5},
		rtHit{kind: rtKindTriangle, primitive: 2*(20*n+50) + 1, custom: 7, t: 5},
		rtHit{})
}

// TestRayQuery_BlasTransform: the 3x4 transform of a geometry is row-major.
func TestRayQuery_BlasTransform(t *testing.T) {
	device := newTracingTestDevice(t)
	offset := uint64(0)
	entry := rtBlas(t, device, ASFlagPreferFastTrace|ASFlagUseTransform, BlasGeometries{Triangles: []BlasTriangleGeometry{{
		Size:         &gputypes.BlasTriangleGeometrySizeDescriptor{VertexFormat: gputypes.VertexFormatFloat32x3, VertexCount: 3, Flags: ASGeometryFlagOpaque},
		VertexBuffer: rtInitBuffer(t, device, f32Bytes(-1, -1, 0, 1, -1, 0, 0, 1, 0), BufferUsageBlasInput), VertexStride: 12,
		// A quarter turn about z, then a move by (10, 20, 2).
		TransformBuffer:       rtInitBuffer(t, device, f32Bytes(0, -1, 0, 10, 1, 0, 0, 20, 0, 0, 1, 2), BufferUsageBlasInput),
		TransformBufferOffset: &offset,
	}}})
	tlas := newRTTlas(t, device, 1)
	tlas.SetInstance(0, NewTlasInstance(entry.Blas, identity3x4, 0, 0xff))
	if err := buildAndSubmit(t, device, []BlasBuildEntry{entry}, []*Tlas{tlas}); err != nil {
		t.Fatal(err)
	}
	// The triangle's apex (0, 1) goes to (9, 20), its base to x = 11.
	wantHits(t, newRTTracer(t, device, tlas, rtProceedOnce,
		down(9.2, 20), down(10.9, 20.9), down(9.2, 20.9), down(0, 0)).trace(t),
		rtHit{kind: rtKindTriangle, t: 3}, rtHit{kind: rtKindTriangle, t: 3}, rtHit{}, rtHit{})
}

// TestRayQuery_RebuildInOneSubmission: a trace sees the build recorded before
// it, not the one after, and keeps the BLASes its TLAS was built from alive
// although the TLAS no longer refers to them.
func TestRayQuery_RebuildInOneSubmission(t *testing.T) {
	device := newTracingTestDevice(t)
	first, second := newRTTriangle(t, device, BufferUsageBlasInput), newRTTriangle(t, device, BufferUsageBlasInput)
	tlas := newRTTlas(t, device, 1)
	rays := []rtRay{down(0, 0), down(10, 0)}
	before, after := newRTTracer(t, device, tlas, rtProceedOnce, rays...), newRTTracer(t, device, tlas, rtProceedOnce, rays...)
	moved := identity3x4
	moved[3] = 10

	rtSubmit(t, device,
		func(e *CommandEncoder) {
			tlas.SetInstance(0, NewTlasInstance(first.blas, identity3x4, 1, 0xff))
			e.BuildAccelerationStructures([]BlasBuildEntry{first.buildEntry()}, []*Tlas{tlas})
			before.record(t, e)
		},
		func(e *CommandEncoder) {
			tlas.SetInstance(0, NewTlasInstance(second.blas, moved, 2, 0xff))
			first.blas.Release()
			e.BuildAccelerationStructures([]BlasBuildEntry{second.buildEntry()}, []*Tlas{tlas})
			after.record(t, e)
		})
	wantHits(t, before.read(t), rtHit{kind: rtKindTriangle, custom: 1, t: 5}, rtHit{})
	wantHits(t, after.read(t), rtHit{}, rtHit{kind: rtKindTriangle, custom: 2, t: 5})
	// Later submissions still trace the second build.
	wantHits(t, after.trace(t), rtHit{}, rtHit{kind: rtKindTriangle, custom: 2, t: 5})
}

// TestRayQuery_ConfirmTriangles: a non-opaque triangle is a candidate, which
// hits only if the shader confirms it.
func TestRayQuery_ConfirmTriangles(t *testing.T) {
	device := newTracingTestDevice(t)
	entry := rtBlas(t, device, ASFlagPreferFastTrace, BlasGeometries{Triangles: []BlasTriangleGeometry{{
		Size: &gputypes.BlasTriangleGeometrySizeDescriptor{VertexFormat: gputypes.VertexFormatFloat32x3, VertexCount: 6},
		VertexBuffer: rtInitBuffer(t, device, f32Bytes(
			-1, -1, 1, 1, -1, 1, 0, 1, 1,
			-1, -1, 0, 1, -1, 0, 0, 1, 0), BufferUsageBlasInput), VertexStride: 12,
	}}})
	tlas := newRTTlas(t, device, 1)
	tlas.SetInstance(0, NewTlasInstance(entry.Blas, identity3x4, 0, 0xff))
	if err := buildAndSubmit(t, device, []BlasBuildEntry{entry}, []*Tlas{tlas}); err != nil {
		t.Fatal(err)
	}
	// Only the farther triangle, primitive 1, is confirmed. The loop is
	// bounded so that a broken query cannot hang the GPU.
	got := newRTTracer(t, device, tlas, `
    var seen = 0u;
    for (var i = 0u; i < 16u && rayQueryProceed(&q); i++) {
        let c = rayQueryGetCandidateIntersection(&q);
        if (c.kind == RAY_QUERY_INTERSECTION_TRIANGLE) { seen |= 1u << c.primitive_index; }
        if (c.primitive_index == 1u) { rayQueryConfirmIntersection(&q); }
    }
    candidates = seen & 2u;`, down(0, 0), down(3, 0)).trace(t)
	wantHits(t, got, rtHit{kind: rtKindTriangle, primitive: 1, candidates: 2, t: 5}, rtHit{})
}

// TestRayQuery_GenerateAABB: a box is a candidate whose hit the shader makes.
func TestRayQuery_GenerateAABB(t *testing.T) {
	device := newTracingTestDevice(t)
	entry := rtBlas(t, device, ASFlagPreferFastTrace, BlasGeometries{AABBs: []BlasAabbGeometry{{
		Size:       &gputypes.BlasAABBGeometrySizeDescriptor{PrimitiveCount: 2},
		Stride:     24,
		AabbBuffer: rtInitBuffer(t, device, f32Bytes(-1, -1, -1, 1, 1, 1, 9, -1, -1, 11, 1, 1), BufferUsageBlasInput),
	}}})
	tlas := newRTTlas(t, device, 1)
	tlas.SetInstance(0, NewTlasInstance(entry.Blas, identity3x4, 3, 0xff))
	if err := buildAndSubmit(t, device, []BlasBuildEntry{entry}, []*Tlas{tlas}); err != nil {
		t.Fatal(err)
	}
	// A unit sphere in the first box; the second box is refused.
	got := newRTTracer(t, device, tlas, `
    for (var i = 0u; i < 16u && rayQueryProceed(&q); i++) {
        let c = rayQueryGetCandidateIntersection(&q);
        if (c.kind != RAY_QUERY_INTERSECTION_AABB) { continue; }
        candidates = 1u;
        let b = dot(ray.origin, ray.dir);
        let d = b * b - dot(ray.origin, ray.origin) + 1.0;
        if (c.primitive_index == 0u && d >= 0.0) { rayQueryGenerateIntersection(&q, -b - sqrt(d)); }
    }`, down(0, 0), down(0.6, 0), down(0.9, 0.9), down(10, 0), down(5, 0)).trace(t)
	wantHits(t, got,
		rtHit{kind: rtKindBox, custom: 3, candidates: 1, t: 4},
		rtHit{kind: rtKindBox, custom: 3, candidates: 1, t: 4.2},
		rtHit{candidates: 1}, rtHit{candidates: 1}, rtHit{})
}

// TestRayQuery_Fragment traces in the fragment stage, whose acceleration
// structure is bound and synchronized separately from the compute stage's.
func TestRayQuery_Fragment(t *testing.T) {
	device := newTracingTestDevice(t)
	tri := newRTTriangle(t, device, BufferUsageBlasInput)
	tlas := newRTTlas(t, device, 1)
	tlas.SetInstance(0, NewTlasInstance(tri.blas, identity3x4, 0, 0xff))
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	shader, err := device.CreateShaderModule(&ShaderModuleDescriptor{WGSL: `enable wgpu_ray_query;
@group(0) @binding(0) var acc: acceleration_structure;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    let origin = vec3<f32>(p.x / 32.0 - 1.0, 1.0 - p.y / 32.0, 5.0);
    var q: ray_query;
    rayQueryInitialize(&q, acc, RayDesc(0u, 0xFFu, 0.0, 100.0, origin, vec3<f32>(0.0, 0.0, -1.0)));
    rayQueryProceed(&q);
    let hit = rayQueryGetCommittedIntersection(&q);
    return vec4<f32>(f32(hit.kind == RAY_QUERY_INTERSECTION_TRIANGLE), 0.0, 0.0, 1.0);
}`})
	must(err)
	t.Cleanup(shader.Release)
	bgl, err := device.CreateBindGroupLayout(&BindGroupLayoutDescriptor{Entries: []gputypes.BindGroupLayoutEntry{
		{Binding: 0, Visibility: gputypes.ShaderStageFragment, AccelerationStructure: &gputypes.AccelerationStructureBindingLayout{}}}})
	must(err)
	t.Cleanup(bgl.Release)
	layout, err := device.CreatePipelineLayout(&PipelineLayoutDescriptor{BindGroupLayouts: []*BindGroupLayout{bgl}})
	must(err)
	t.Cleanup(layout.Release)
	pipeline, err := device.CreateRenderPipeline(&RenderPipelineDescriptor{
		Layout: layout,
		Vertex: VertexState{Module: shader, EntryPoint: "vs"},
		Fragment: &FragmentState{Module: shader, EntryPoint: "fs", Targets: []gputypes.ColorTargetState{
			{Format: gputypes.TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll}}},
		Primitive:   gputypes.PrimitiveState{Topology: gputypes.PrimitiveTopologyTriangleList},
		Multisample: gputypes.MultisampleState{Count: 1, Mask: 0xffffffff},
	})
	must(err)
	t.Cleanup(pipeline.Release)
	group, err := device.CreateBindGroup(&BindGroupDescriptor{Layout: bgl, Entries: []BindGroupEntry{{Binding: 0, AccelerationStructure: tlas}}})
	must(err)
	t.Cleanup(group.Release)
	size := Extent3D{Width: 64, Height: 64, DepthOrArrayLayers: 1}
	texture, err := device.CreateTexture(&TextureDescriptor{Size: size, MipLevelCount: 1, SampleCount: 1,
		Dimension: gputypes.TextureDimension2D, Format: gputypes.TextureFormatRGBA8Unorm,
		Usage: gputypes.TextureUsageRenderAttachment | gputypes.TextureUsageCopySrc})
	must(err)
	t.Cleanup(texture.Release)
	view, err := device.CreateTextureView(texture, nil)
	must(err)
	t.Cleanup(view.Release)
	readback, err := device.CreateBuffer(&BufferDescriptor{Size: 256 * 64, Usage: BufferUsageMapRead | BufferUsageCopyDst})
	must(err)
	t.Cleanup(readback.Release)

	rtSubmit(t, device, func(e *CommandEncoder) {
		e.BuildAccelerationStructures([]BlasBuildEntry{tri.buildEntry()}, []*Tlas{tlas})
		pass, err := e.BeginRenderPass(&RenderPassDescriptor{ColorAttachments: []RenderPassColorAttachment{
			{View: view, LoadOp: gputypes.LoadOpClear, StoreOp: gputypes.StoreOpStore}}})
		must(err)
		pass.SetPipeline(pipeline)
		pass.SetBindGroup(0, group, nil)
		pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
		must(pass.End())
		e.CopyTextureToBuffer(texture, readback, []BufferTextureCopy{{
			BufferLayout: ImageDataLayout{BytesPerRow: 256, RowsPerImage: 64},
			TextureBase:  ImageCopyTexture{Texture: texture},
			Size:         size,
		}})
	})
	must(readback.Map(context.Background(), MapModeRead, 0, 256*64))
	defer func() { _ = readback.Unmap() }()
	mapped, err := readback.MappedRange(0, 256*64)
	must(err)
	for _, p := range []struct {
		x, y int
		want byte
	}{{32, 32, 255}, {32, 60, 255}, {4, 60, 255}, {4, 4, 0}, {60, 32, 0}} {
		if got := mapped.Bytes()[256*p.y+4*p.x]; got != p.want {
			t.Errorf("pixel (%d, %d): %d, want %d", p.x, p.y, got, p.want)
		}
	}
}

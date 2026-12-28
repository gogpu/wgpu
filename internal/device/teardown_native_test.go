//go:build !rust && !(js && wasm)

package device

import (
	"context"
	"errors"
	"image"
	"log/slog"
	"reflect"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/core"
	"github.com/gogpu/wgpu/internal/hal"
	"github.com/gogpu/wgpu/internal/loststate"
	"github.com/gogpu/wgpu/internal/pipeline"
	"github.com/gogpu/wgpu/internal/queue"
	"github.com/gogpu/wgpu/internal/resource"
	"github.com/gogpu/wgpu/internal/surface"
)

// Fake HAL resource handles for the teardown fixture. Only the interfaces the
// device domain reads are implemented; Destroy exists because hal.Resource
// requires it (the HAL device's Destroy* methods do the recording).
type (
	tdBuffer          struct{ label string }
	tdTexture         struct{ label string }
	tdTextureView     struct{ label string }
	tdSampler         struct{ label string }
	tdBindGroupLayout struct{ label string }
	tdPipelineLayout  struct{ label string }
	tdBindGroup       struct{ label string }
	tdShaderModule    struct{ label string }
	tdRenderPipeline  struct{ label string }
	tdComputePipeline struct{ label string }
	tdQuerySet        struct{ label string }
	tdFence           struct{}
	tdAccelStruct     struct{ label string }
)

func (tdBuffer) Destroy()                             {}
func (tdBuffer) NativeHandle() uintptr                { return 0 }
func (tdTexture) Destroy()                            {}
func (tdTexture) NativeHandle() uintptr               { return 0 }
func (tdTexture) CurrentUsage() gputypes.TextureUsage { return 0 }
func (tdTexture) AddPendingRef()                      {}
func (tdTexture) DecPendingRef()                      {}
func (tdTextureView) Destroy()                        {}
func (tdTextureView) NativeHandle() uintptr           { return 0 }
func (tdSampler) Destroy()                            {}
func (tdSampler) NativeHandle() uintptr               { return 0 }
func (tdBindGroupLayout) Destroy()                    {}
func (tdPipelineLayout) Destroy()                     {}
func (tdBindGroup) Destroy()                          {}
func (tdShaderModule) Destroy()                       {}
func (tdRenderPipeline) Destroy()                     {}
func (tdComputePipeline) Destroy()                    {}
func (tdQuerySet) Destroy()                           {}
func (tdFence) Destroy()                              {}
func (tdAccelStruct) Destroy()                        {}
func (tdAccelStruct) NativeHandle() uintptr           { return 0 }

func tdLabel(v any) string {
	switch x := v.(type) {
	case tdBuffer:
		return x.label
	case tdTexture:
		return x.label
	case tdTextureView:
		return x.label
	case tdSampler:
		return x.label
	case tdBindGroupLayout:
		return x.label
	case tdPipelineLayout:
		return x.label
	case tdBindGroup:
		return x.label
	case tdShaderModule:
		return x.label
	case tdRenderPipeline:
		return x.label
	case tdComputePipeline:
		return x.label
	case tdQuerySet:
		return x.label
	case tdAccelStruct:
		return x.label
	default:
		return ""
	}
}

// teardownHALDevice is the hermetic HAL double for the sweep tests: it
// records every child destroy and the device destroy in order and flags any
// child destroy that runs after the HAL device was destroyed.
type teardownHALDevice struct {
	hal.Device
	mu          sync.Mutex
	events      []string
	destroyed   bool
	postDestroy bool
	waitErr     error
}

func (d *teardownHALDevice) record(event string) {
	d.mu.Lock()
	if d.destroyed {
		d.postDestroy = true
		d.events = append(d.events, "post-destroy:"+event)
	} else {
		d.events = append(d.events, event)
	}
	d.mu.Unlock()
}

func (d *teardownHALDevice) eventList() []string {
	d.mu.Lock()
	defer d.mu.Unlock()
	return append([]string(nil), d.events...)
}

func (d *teardownHALDevice) eventsSince(start int) []string {
	events := d.eventList()
	if start >= len(events) {
		return nil
	}
	return events[start:]
}

func (d *teardownHALDevice) destroyedStatus() bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.destroyed
}

func (d *teardownHALDevice) CreateBuffer(desc *hal.BufferDescriptor) (hal.Buffer, error) {
	return tdBuffer{label: desc.Label}, nil
}
func (d *teardownHALDevice) DestroyBuffer(b hal.Buffer) {
	d.record("destroy-buffer:" + tdLabel(b))
}

var tdMappedMemory [4096]byte

func (d *teardownHALDevice) MapBuffer(_ hal.Buffer, _, _ uint64) (hal.BufferMapping, error) {
	return hal.BufferMapping{Ptr: unsafe.Pointer(&tdMappedMemory[0]), IsCoherent: true}, nil
}
func (d *teardownHALDevice) UnmapBuffer(hal.Buffer) error { return nil }
func (d *teardownHALDevice) CreateTexture(desc *hal.TextureDescriptor) (hal.Texture, error) {
	return tdTexture{label: desc.Label}, nil
}
func (d *teardownHALDevice) DestroyTexture(t hal.Texture) {
	d.record("destroy-texture:" + tdLabel(t))
}
func (d *teardownHALDevice) CreateTextureView(_ hal.Texture, desc *hal.TextureViewDescriptor) (hal.TextureView, error) {
	label := ""
	if desc != nil {
		label = desc.Label
	}
	return tdTextureView{label: label}, nil
}
func (d *teardownHALDevice) DestroyTextureView(v hal.TextureView) {
	d.record("destroy-textureview:" + tdLabel(v))
}
func (d *teardownHALDevice) CreateSampler(desc *hal.SamplerDescriptor) (hal.Sampler, error) {
	return tdSampler{label: desc.Label}, nil
}
func (d *teardownHALDevice) DestroySampler(s hal.Sampler) {
	d.record("destroy-sampler:" + tdLabel(s))
}
func (d *teardownHALDevice) CreateBindGroupLayout(desc *hal.BindGroupLayoutDescriptor) (hal.BindGroupLayout, error) {
	return tdBindGroupLayout{label: desc.Label}, nil
}
func (d *teardownHALDevice) DestroyBindGroupLayout(l hal.BindGroupLayout) {
	d.record("destroy-bindgrouplayout:" + tdLabel(l))
}
func (d *teardownHALDevice) CreatePipelineLayout(desc *hal.PipelineLayoutDescriptor) (hal.PipelineLayout, error) {
	return tdPipelineLayout{label: desc.Label}, nil
}
func (d *teardownHALDevice) DestroyPipelineLayout(l hal.PipelineLayout) {
	d.record("destroy-pipelinedlayout:" + tdLabel(l))
}
func (d *teardownHALDevice) CreateBindGroup(desc *hal.BindGroupDescriptor) (hal.BindGroup, error) {
	return tdBindGroup{label: desc.Label}, nil
}
func (d *teardownHALDevice) DestroyBindGroup(g hal.BindGroup) {
	d.record("destroy-bindgroup:" + tdLabel(g))
}
func (d *teardownHALDevice) CreateShaderModule(desc *hal.ShaderModuleDescriptor) (hal.ShaderModule, error) {
	return tdShaderModule{label: desc.Label}, nil
}
func (d *teardownHALDevice) DestroyShaderModule(m hal.ShaderModule) {
	d.record("destroy-shadermodule:" + tdLabel(m))
}
func (d *teardownHALDevice) CreateRenderPipeline(desc *hal.RenderPipelineDescriptor) (hal.RenderPipeline, error) {
	return tdRenderPipeline{label: desc.Label}, nil
}
func (d *teardownHALDevice) DestroyRenderPipeline(p hal.RenderPipeline) {
	d.record("destroy-renderpipeline:" + tdLabel(p))
}
func (d *teardownHALDevice) CreateComputePipeline(desc *hal.ComputePipelineDescriptor) (hal.ComputePipeline, error) {
	return tdComputePipeline{label: desc.Label}, nil
}
func (d *teardownHALDevice) DestroyComputePipeline(p hal.ComputePipeline) {
	d.record("destroy-computepipeline:" + tdLabel(p))
}
func (d *teardownHALDevice) CreateQuerySet(desc *hal.QuerySetDescriptor) (hal.QuerySet, error) {
	return tdQuerySet{label: desc.Label}, nil
}
func (d *teardownHALDevice) DestroyQuerySet(q hal.QuerySet) {
	d.record("destroy-queryset:" + tdLabel(q))
}
func (d *teardownHALDevice) CreateFence() (hal.Fence, error) {
	return tdFence{}, nil
}
func (d *teardownHALDevice) DestroyFence(f hal.Fence) {
	label := ""
	if x, ok := f.(tdFence); ok {
		_ = x
	}
	d.record("destroy-fence:" + label)
}
func (d *teardownHALDevice) CreateAccelerationStructure(desc *hal.AccelerationStructureDescriptor) (hal.AccelerationStructure, error) {
	return tdAccelStruct{label: desc.Label}, nil
}
func (d *teardownHALDevice) DestroyAccelerationStructure(as hal.AccelerationStructure) {
	d.record("destroy-accelerationstructure:" + tdLabel(as))
}
func (d *teardownHALDevice) GetAccelerationStructureBuildSizes(*hal.GetAccelerationStructureBuildSizesDescriptor) hal.AccelerationStructureBuildSizes {
	return hal.AccelerationStructureBuildSizes{AccelerationStructureSize: 64}
}
func (d *teardownHALDevice) GetAccelerationStructureDeviceAddress(hal.AccelerationStructure) uint64 {
	return 0
}
func (d *teardownHALDevice) WaitIdle() error { return d.waitErr }
func (d *teardownHALDevice) Destroy() {
	d.mu.Lock()
	d.destroyed = true
	d.events = append(d.events, "destroy-device")
	d.mu.Unlock()
}

// newTeardownTestDevice builds the destination over the hermetic HAL double
// with compute downlevel support and no indirect-validation resources (the
// workgroup limit is zero, so NewIndirectValidation skips creation).
func newTeardownTestDevice(t *testing.T, halDev hal.Device, features gputypes.Features) *Device {
	t.Helper()
	limits := gputypes.DefaultLimits()
	limits.MaxComputeWorkgroupsPerDimension = 0
	limits.MaxTlasInstanceCount = 16
	limits.MaxBlasGeometryCount = 16
	limits.MaxBlasPrimitiveCount = 1024
	adapter := &core.Adapter{
		Features: features,
		Limits:   limits,
		Backend:  gputypes.BackendVulkan,
		DownlevelCapabilities: gputypes.DownlevelCapabilities{
			Flags: gputypes.DownlevelFlagsComputeShaders,
		},
	}
	coreDevice := core.NewDevice(halDev, adapter, features, limits, "teardown-test")
	q := queue.New(&tdPresentQueue{}, nil)
	d := New(coreDevice, q, nil)
	q.SetDevice(d)
	return d
}

// tdPresentQueue is testHALQueue with a no-op Present, for surface tests that
// present an acquired surface texture through the device queue seam.
type tdPresentQueue struct {
	testHALQueue
}

func (*tdPresentQueue) Present(hal.Surface, hal.SurfaceTexture, []image.Rectangle) error {
	return nil
}

const teardownWGSL = `
@vertex fn vs() -> @builtin(position) vec4<f32> {
	return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> {
	return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
@compute @workgroup_size(1) fn cs() {}
`

// tdFixture holds one of every covered public resource created through d,
// each with a distinct label, plus its Release method.
type tdFixture struct {
	buffer   *resource.Buffer
	texture  *resource.Texture
	view     *resource.TextureView
	sampler  *resource.Sampler
	bgl      *resource.BindGroupLayout
	pl       *resource.PipelineLayout
	bg       *resource.BindGroup
	module   *resource.ShaderModule
	rp       *pipeline.RenderPipeline
	cp       *pipeline.ComputePipeline
	qs       *resource.QuerySet
	fence    *resource.Fence
	releases []func()
}

func newTDFixture(t *testing.T, d *Device) tdFixture {
	t.Helper()
	var f tdFixture

	buf, err := d.CreateBuffer(&hal.BufferDescriptor{
		Label: "survivor-buffer", Size: 16,
		Usage: gputypes.BufferUsageUniform | gputypes.BufferUsageCopyDst,
	})
	if err != nil {
		t.Fatalf("CreateBuffer: %v", err)
	}
	f.buffer = buf

	tex, err := d.CreateTexture(&hal.TextureDescriptor{
		Label:         "survivor-texture",
		Size:          hal.Extent3D{Width: 4, Height: 4, DepthOrArrayLayers: 1},
		MipLevelCount: 1, SampleCount: 1,
		Dimension: gputypes.TextureDimension2D,
		Format:    gputypes.TextureFormatRGBA8Unorm,
		Usage:     gputypes.TextureUsageTextureBinding | gputypes.TextureUsageRenderAttachment,
	})
	if err != nil {
		t.Fatalf("CreateTexture: %v", err)
	}
	f.texture = tex

	view, err := d.CreateTextureView(tex, &hal.TextureViewDescriptor{Label: "survivor-view"})
	if err != nil {
		t.Fatalf("CreateTextureView: %v", err)
	}
	f.view = view

	sampler, err := d.CreateSampler(&hal.SamplerDescriptor{Label: "survivor-sampler"})
	if err != nil {
		t.Fatalf("CreateSampler: %v", err)
	}
	f.sampler = sampler

	module, err := d.CreateShaderModule(&hal.ShaderModuleDescriptor{
		Label: "survivor-module", Source: hal.ShaderSource{WGSL: teardownWGSL},
	})
	if err != nil {
		t.Fatalf("CreateShaderModule: %v", err)
	}
	f.module = module

	bgl, err := d.CreateBindGroupLayout(&hal.BindGroupLayoutDescriptor{Label: "survivor-bgl"})
	if err != nil {
		t.Fatalf("CreateBindGroupLayout: %v", err)
	}
	f.bgl = bgl

	pl, err := d.CreatePipelineLayout(&hal.PipelineLayoutDescriptor{Label: "survivor-pl"}, []*resource.BindGroupLayout{bgl})
	if err != nil {
		t.Fatalf("CreatePipelineLayout: %v", err)
	}
	f.pl = pl

	bg, err := d.CreateBindGroup(&BindGroupDescriptor{Label: "survivor-bg", Layout: bgl})
	if err != nil {
		t.Fatalf("CreateBindGroup: %v", err)
	}
	f.bg = bg

	targets := []gputypes.ColorTargetState{{
		Format: gputypes.TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll,
	}}
	rp, err := d.CreateRenderPipeline(&hal.RenderPipelineDescriptor{
		Label:       "survivor-rp",
		Layout:      pl.HAL(),
		Vertex:      hal.VertexState{Module: module.HAL(), EntryPoint: "vs"},
		Primitive:   gputypes.DefaultPrimitiveState(),
		Multisample: gputypes.DefaultMultisampleState(),
		Fragment:    &hal.FragmentState{Module: module.HAL(), EntryPoint: "fs", Targets: targets},
	}, RenderPipelineExtras{
		Layout: pl, VertexModule: module, FragmentModule: module, HasFragment: true, FragmentTargets: targets,
	})
	if err != nil {
		t.Fatalf("CreateRenderPipeline: %v", err)
	}
	f.rp = rp

	cp, err := d.CreateComputePipeline(&hal.ComputePipelineDescriptor{
		Label:   "survivor-cp",
		Layout:  pl.HAL(),
		Compute: hal.ComputeState{Module: module.HAL(), EntryPoint: "cs"},
	}, module, pl)
	if err != nil {
		t.Fatalf("CreateComputePipeline: %v", err)
	}
	f.cp = cp

	qs, err := d.CreateQuerySet(&hal.QuerySetDescriptor{
		Label: "survivor-qs", Type: hal.QueryTypeOcclusion, Count: 1,
	})
	if err != nil {
		t.Fatalf("CreateQuerySet: %v", err)
	}
	f.qs = qs

	fence, err := d.CreateFence()
	if err != nil {
		t.Fatalf("CreateFence: %v", err)
	}
	f.fence = fence

	f.releases = []func(){
		buf.Release, tex.Release, view.Release, sampler.Release,
		bgl.Release, pl.Release, bg.Release, module.Release,
		rp.Release, cp.Release, qs.Release, fence.Release,
	}
	return f
}

// expectedSweepEvents is the D5 order for the fixture labels.
func expectedSweepEvents() []string {
	return []string{
		"destroy-bindgroup:survivor-bg",
		"destroy-renderpipeline:survivor-rp",
		"destroy-computepipeline:survivor-cp",
		"destroy-pipelinedlayout:survivor-pl",
		"destroy-bindgrouplayout:survivor-bgl",
		"destroy-shadermodule:survivor-module",
		"destroy-textureview:survivor-view",
		"destroy-sampler:survivor-sampler",
		"destroy-queryset:survivor-qs",
		"destroy-fence:",
		"destroy-texture:survivor-texture",
		"destroy-buffer:survivor-buffer",
		"destroy-device",
	}
}

func expectedSurvivors() []core.Survivor {
	return []core.Survivor{
		{Kind: core.ChildKindBindGroup, Label: "survivor-bg"},
		{Kind: core.ChildKindRenderPipeline, Label: "survivor-rp"},
		{Kind: core.ChildKindComputePipeline, Label: "survivor-cp"},
		{Kind: core.ChildKindPipelineLayout, Label: "survivor-pl"},
		{Kind: core.ChildKindBindGroupLayout, Label: "survivor-bgl"},
		{Kind: core.ChildKindShaderModule, Label: "survivor-module"},
		{Kind: core.ChildKindTextureView, Label: "survivor-view"},
		{Kind: core.ChildKindSampler, Label: "survivor-sampler"},
		{Kind: core.ChildKindQuerySet, Label: "survivor-qs"},
		{Kind: core.ChildKindFence, Label: ""},
		{Kind: core.ChildKindTexture, Label: "survivor-texture"},
		{Kind: core.ChildKindBuffer, Label: "survivor-buffer"},
	}
}

func TestReleaseSweepsSurvivorsInDependencyOrder(t *testing.T) {
	halDev := &teardownHALDevice{}
	d := newTeardownTestDevice(t, halDev, 0)
	fx := newTDFixture(t, d)

	d.Release()

	if halDev.postDestroy {
		t.Fatalf("a child HAL destroy ran after the HAL device was destroyed: %v", halDev.eventList())
	}
	if got, want := halDev.eventList(), expectedSweepEvents(); !reflect.DeepEqual(got, want) {
		t.Fatalf("HAL events:\n got %v\nwant %v", got, want)
	}
	report := d.core.ReleaseSurvivors()
	if !reflect.DeepEqual(report, expectedSurvivors()) {
		t.Fatalf("survivor report:\n got %+v\nwant %+v", report, expectedSurvivors())
	}

	// A repeated Release is a no-op and keeps the last report.
	d.Release()
	if got := halDev.eventList(); !reflect.DeepEqual(got, expectedSweepEvents()) {
		t.Fatalf("repeated Release changed HAL events: %v", got)
	}
	if got := d.core.ReleaseSurvivors(); !reflect.DeepEqual(got, expectedSurvivors()) {
		t.Fatalf("repeated Release changed survivor report: %+v", got)
	}

	// Late child releases are no-ops and never reach the destroyed HAL device.
	for _, release := range fx.releases {
		release()
	}
	if got := halDev.eventList(); !reflect.DeepEqual(got, expectedSweepEvents()) {
		t.Fatalf("late child Release changed HAL events: %v", got)
	}
	if halDev.postDestroy {
		t.Fatal("late child Release called a HAL destroy after device destroy")
	}
}

func TestDirectCoreDestroySweepsRegisteredChildren(t *testing.T) {
	halDev := &teardownHALDevice{}
	d := newTeardownTestDevice(t, halDev, 0)
	_ = newTDFixture(t, d)

	d.core.Destroy()

	if halDev.postDestroy {
		t.Fatalf("child HAL destroy ran after device destroy: %v", halDev.eventList())
	}
	if got, want := halDev.eventList(), expectedSweepEvents(); !reflect.DeepEqual(got, want) {
		t.Fatalf("HAL events:\n got %v\nwant %v", got, want)
	}
	if got := d.core.ReleaseSurvivors(); !reflect.DeepEqual(got, expectedSurvivors()) {
		t.Fatalf("survivor report:\n got %+v\nwant %+v", got, expectedSurvivors())
	}
}

func TestReleaseWithNoSurvivorsReportsNil(t *testing.T) {
	halDev := &teardownHALDevice{}
	d := newTeardownTestDevice(t, halDev, 0)
	fx := newTDFixture(t, d)
	for _, release := range fx.releases {
		release()
	}

	capture := &teardownLogCapture{}
	prev := hal.Logger()
	hal.SetLogger(slog.New(capture))
	t.Cleanup(func() { hal.SetLogger(prev) })

	d.Release()

	if got := d.core.ReleaseSurvivors(); got != nil {
		t.Fatalf("survivors after clean Release = %+v, want nil", got)
	}
	if records := capture.snapshot(); len(records) != 0 {
		t.Fatalf("clean Release logged survivors debug records: %v", records)
	}
	events := halDev.eventList()
	if len(events) == 0 || events[len(events)-1] != "destroy-device" {
		t.Fatalf("HAL events = %v, want destroy-device last", events)
	}
	seen := make(map[string]int, len(events))
	for _, e := range events {
		seen[e]++
		if strings.HasPrefix(e, "post-destroy:") {
			t.Fatalf("post-destroy HAL call in %v", events)
		}
	}
	if seen["destroy-device"] != 1 {
		t.Fatalf("destroy-device ran %d times, want 1 (events %v)", seen["destroy-device"], events)
	}
	for _, e := range expectedSweepEvents()[:len(expectedSweepEvents())-1] {
		if seen[e] != 1 {
			t.Fatalf("%s ran %d times, want once (events %v)", e, seen[e], events)
		}
	}
	// Late release after device release remains a no-op.
	for _, release := range fx.releases {
		release()
	}
	if got := halDev.eventList(); len(got) != len(events) {
		t.Fatalf("late Release produced HAL events: before %d, after %d", len(events), len(got))
	}
}

// TestGCCleanupAfterSweepIsNoop drops the wrappers of GC-cleaned child types
// after Release swept them: the cleanup callbacks must observe the settled
// released flag and must neither warn nor call Destroy* on the destroyed HAL
// device again.
func TestGCCleanupAfterSweepIsNoop(t *testing.T) {
	halDev := &teardownHALDevice{}
	d := newTeardownTestDevice(t, halDev, 0)

	func() {
		if _, err := d.CreateBuffer(&hal.BufferDescriptor{
			Label: "gc-swept-buffer", Size: 16,
			Usage: gputypes.BufferUsageUniform | gputypes.BufferUsageCopyDst,
		}); err != nil {
			t.Fatalf("CreateBuffer: %v", err)
		}
		layout, err := d.CreateBindGroupLayout(&hal.BindGroupLayoutDescriptor{Label: "gc-swept-bgl"})
		if err != nil {
			t.Fatalf("CreateBindGroupLayout: %v", err)
		}
		if _, err := d.CreateBindGroup(&BindGroupDescriptor{Label: "gc-swept-bg", Layout: layout}); err != nil {
			t.Fatalf("CreateBindGroup: %v", err)
		}
	}()

	d.Release()
	want := []string{
		"destroy-bindgroup:gc-swept-bg",
		"destroy-bindgrouplayout:gc-swept-bgl",
		"destroy-buffer:gc-swept-buffer",
		"destroy-device",
	}
	if got := halDev.eventList(); !reflect.DeepEqual(got, want) {
		t.Fatalf("HAL events after Release:\n got %v\nwant %v", got, want)
	}

	capture := &teardownLogCapture{}
	prev := hal.Logger()
	hal.SetLogger(slog.New(capture))
	t.Cleanup(func() { hal.SetLogger(prev) })

	for i := 0; i < 10; i++ {
		runtime.GC()
		time.Sleep(5 * time.Millisecond)
	}
	for _, r := range capture.snapshot() {
		if strings.Contains(r.text, "released by GC") &&
			(strings.Contains(r.text, "gc-swept-bg") || strings.Contains(r.text, "gc-swept-buffer")) {
			t.Fatalf("GC cleanup after sweep warned: %s", r.text)
		}
	}
	if got := halDev.eventList(); !reflect.DeepEqual(got, want) {
		t.Fatalf("GC cleanup after sweep changed HAL events:\n got %v\nwant %v", got, want)
	}
	if halDev.postDestroy {
		t.Fatal("GC cleanup after sweep reached the destroyed HAL device")
	}
}

func waitForHALEvent(t *testing.T, halDev *teardownHALDevice, want string, each func() error) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		runtime.GC()
		if each != nil {
			if err := each(); err != nil {
				t.Fatalf("during GC wait for %s: %v", want, err)
			}
		}
		for _, e := range halDev.eventList() {
			if e == want {
				return
			}
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("GC cleanup never produced HAL event %q; events = %v", want, halDev.eventList())
}

// TestGCCleanupDestroysBindGroupBeforeSweep is the positive execution control
// for the BindGroup wrapper-independent destroyer: the wrapper must become
// unreachable and its AddCleanup must destroy the HAL bind group before any
// device release, which fails if the registry retains the wrapper.
func TestGCCleanupDestroysBindGroupBeforeSweep(t *testing.T) {
	halDev := &teardownHALDevice{}
	d := newTeardownTestDevice(t, halDev, 0)
	t.Cleanup(d.Release)
	layout, err := d.CreateBindGroupLayout(&hal.BindGroupLayoutDescriptor{Label: "gc-bg-bgl"})
	if err != nil {
		t.Fatalf("CreateBindGroupLayout: %v", err)
	}
	t.Cleanup(layout.Release)
	func() {
		if _, err := d.CreateBindGroup(&BindGroupDescriptor{Label: "gc-bindgroup", Layout: layout}); err != nil {
			t.Fatalf("CreateBindGroup: %v", err)
		}
	}()
	waitForHALEvent(t, halDev, "destroy-bindgroup:gc-bindgroup", d.WaitIdle)
	if halDev.destroyedStatus() {
		t.Fatal("device was destroyed before the GC cleanup path completed")
	}
}

// TestGCCleanupDestroysRayTracingStructuresBeforeSweep is the positive
// execution control for Blas and Tlas: each wrapper must be collectible and
// its AddCleanup must destroy the HAL acceleration structure before any device
// release.
func TestGCCleanupDestroysRayTracingStructuresBeforeSweep(t *testing.T) {
	var features gputypes.Features
	features.Insert(gputypes.FeatureRayQuery)

	t.Run("Blas", func(t *testing.T) {
		halDev := &teardownHALDevice{}
		d := newTeardownTestDevice(t, halDev, features)
		t.Cleanup(d.Release)
		func() {
			if _, err := d.CreateBlas(&gputypes.CreateBlasDescriptor{Label: "gc-blas"}, gputypes.BlasGeometrySizeDescriptors{}); err != nil {
				t.Fatalf("CreateBlas: %v", err)
			}
		}()
		waitForHALEvent(t, halDev, "destroy-accelerationstructure:gc-blas", nil)
		if halDev.destroyedStatus() {
			t.Fatal("device was destroyed before the Blas GC cleanup completed")
		}
	})
	t.Run("Tlas", func(t *testing.T) {
		halDev := &teardownHALDevice{}
		d := newTeardownTestDevice(t, halDev, features)
		t.Cleanup(d.Release)
		func() {
			if _, err := d.CreateTlas(&gputypes.CreateTlasDescriptor{Label: "gc-tlas", MaxInstances: 1}); err != nil {
				t.Fatalf("CreateTlas: %v", err)
			}
		}()
		waitForHALEvent(t, halDev, "destroy-accelerationstructure:gc-tlas", nil)
		waitForHALEvent(t, halDev, "destroy-buffer:(wgpu-core) instances_buffer", nil)
		if halDev.destroyedStatus() {
			t.Fatal("device was destroyed before the Tlas GC cleanup completed")
		}
	})
}

// rejectCreateDuringRelease pauses a creation before registration, starts
// Device.Release, and returns the creation error after the rejected cleanup
// and release complete.
func rejectCreateDuringRelease(t *testing.T, d *Device, create func() error) error {
	t.Helper()
	entered := make(chan struct{})
	unblock := make(chan struct{})
	testHookBeforeCommitChild = func() {
		close(entered)
		<-unblock
	}
	t.Cleanup(func() { testHookBeforeCommitChild = nil })
	resultCh := make(chan error, 1)
	go func() { resultCh <- create() }()
	<-entered
	released := make(chan struct{})
	go func() {
		defer close(released)
		d.Release()
	}()
	waitUntilInvalid(t, d.core)
	close(unblock)
	err := <-resultCh
	<-released
	if !errors.Is(err, core.ErrReleased) {
		t.Fatalf("rejected creation error = %v, want core.ErrReleased", err)
	}
	return err
}

func TestRejectedBufferCreationSettlesCleanup(t *testing.T) {
	halDev := &teardownHALDevice{}
	d := newTeardownTestDevice(t, halDev, 0)
	t.Cleanup(d.Release)
	rejectCreateDuringRelease(t, d, func() error {
		_, err := d.CreateBuffer(&hal.BufferDescriptor{
			Label: "rejected-buffer", Size: 16,
			Usage: gputypes.BufferUsageUniform | gputypes.BufferUsageCopyDst,
		})
		return err
	})
	want := []string{"destroy-buffer:rejected-buffer", "destroy-device"}
	if got := halDev.eventList(); !reflect.DeepEqual(got, want) {
		t.Fatalf("HAL events = %v, want %v", got, want)
	}
	if d.core.ReleaseSurvivors() != nil {
		t.Fatalf("rejected buffer was registered as a survivor: %+v", d.core.ReleaseSurvivors())
	}

	capture := &teardownLogCapture{}
	prev := hal.Logger()
	hal.SetLogger(slog.New(capture))
	t.Cleanup(func() { hal.SetLogger(prev) })
	for i := 0; i < 10; i++ {
		runtime.GC()
		time.Sleep(5 * time.Millisecond)
	}
	for _, r := range capture.snapshot() {
		if strings.Contains(r.text, "Buffer released by GC") {
			t.Fatalf("rejected buffer's GC cleanup was not settled: %s", r.text)
		}
	}
}

func TestRejectedBindGroupCreationSettlesCleanupAndDropsHeldRefs(t *testing.T) {
	halDev := &teardownHALDevice{}
	d := newTeardownTestDevice(t, halDev, 0)
	t.Cleanup(d.Release)
	layout, err := d.CreateBindGroupLayout(&hal.BindGroupLayoutDescriptor{
		Label: "rejected-bg-layout",
		Entries: []gputypes.BindGroupLayoutEntry{{
			Binding: 0, Visibility: gputypes.ShaderStageFragment,
			Texture: &gputypes.TextureBindingLayout{
				SampleType: gputypes.TextureSampleTypeFloat, ViewDimension: gputypes.TextureViewDimension2D,
			},
		}},
	})
	if err != nil {
		t.Fatalf("CreateBindGroupLayout: %v", err)
	}
	tex, err := d.CreateTexture(&hal.TextureDescriptor{
		Label:         "rejected-bg-texture",
		Size:          hal.Extent3D{Width: 1, Height: 1, DepthOrArrayLayers: 1},
		MipLevelCount: 1, SampleCount: 1,
		Dimension: gputypes.TextureDimension2D,
		Format:    gputypes.TextureFormatRGBA8Unorm,
		Usage:     gputypes.TextureUsageTextureBinding | gputypes.TextureUsageCopyDst,
	})
	if err != nil {
		t.Fatalf("CreateTexture: %v", err)
	}
	view, err := d.CreateTextureView(tex, &hal.TextureViewDescriptor{Label: "rejected-bg-view"})
	if err != nil {
		t.Fatalf("CreateTextureView: %v", err)
	}
	if view.Ref() == nil {
		t.Fatal("device texture view has no ResourceRef")
	}
	if got := view.Ref().RefCount(); got != 1 {
		t.Fatalf("view RefCount before bind group creation = %d, want 1", got)
	}

	rejectCreateDuringRelease(t, d, func() error {
		_, err := d.CreateBindGroup(&BindGroupDescriptor{
			Label: "rejected-bg", Layout: layout,
			Entries: []BindGroupEntry{{Binding: 0, TextureView: view}},
		})
		return err
	})

	if got := view.Ref().RefCount(); got != 1 {
		t.Fatalf("view RefCount after rejected bind group = %d, want 1 (held ref not dropped)", got)
	}
	want := []string{
		"destroy-bindgroup:rejected-bg",
		"destroy-bindgrouplayout:rejected-bg-layout",
		"destroy-textureview:rejected-bg-view",
		"destroy-texture:rejected-bg-texture",
		"destroy-device",
	}
	if got := halDev.eventList(); !reflect.DeepEqual(got, want) {
		t.Fatalf("HAL events = %v, want %v", got, want)
	}

	capture := &teardownLogCapture{}
	prev := hal.Logger()
	hal.SetLogger(slog.New(capture))
	t.Cleanup(func() { hal.SetLogger(prev) })
	for i := 0; i < 10; i++ {
		runtime.GC()
		time.Sleep(5 * time.Millisecond)
	}
	for _, r := range capture.snapshot() {
		if strings.Contains(r.text, "BindGroup released by GC") {
			t.Fatalf("rejected bind group's GC cleanup was not settled: %s", r.text)
		}
	}
}

func TestRejectedRayTracingCreationSettlesCleanup(t *testing.T) {
	var features gputypes.Features
	features.Insert(gputypes.FeatureRayQuery)

	t.Run("Blas", func(t *testing.T) {
		halDev := &teardownHALDevice{}
		d := newTeardownTestDevice(t, halDev, features)
		t.Cleanup(d.Release)
		rejectCreateDuringRelease(t, d, func() error {
			_, err := d.CreateBlas(&gputypes.CreateBlasDescriptor{Label: "rejected-blas"}, gputypes.BlasGeometrySizeDescriptors{})
			return err
		})
		want := []string{"destroy-accelerationstructure:rejected-blas", "destroy-device"}
		if got := halDev.eventList(); !reflect.DeepEqual(got, want) {
			t.Fatalf("HAL events = %v, want %v", got, want)
		}
		capture := &teardownLogCapture{}
		prev := hal.Logger()
		hal.SetLogger(slog.New(capture))
		t.Cleanup(func() { hal.SetLogger(prev) })
		for i := 0; i < 10; i++ {
			runtime.GC()
			time.Sleep(5 * time.Millisecond)
		}
		for _, r := range capture.snapshot() {
			if strings.Contains(r.text, "Blas released by GC") {
				t.Fatalf("rejected BLAS GC cleanup was not settled: %s", r.text)
			}
		}
	})

	t.Run("Tlas", func(t *testing.T) {
		halDev := &teardownHALDevice{}
		d := newTeardownTestDevice(t, halDev, features)
		t.Cleanup(d.Release)
		rejectCreateDuringRelease(t, d, func() error {
			_, err := d.CreateTlas(&gputypes.CreateTlasDescriptor{Label: "rejected-tlas", MaxInstances: 1})
			return err
		})
		want := []string{
			"destroy-accelerationstructure:rejected-tlas",
			"destroy-buffer:(wgpu-core) instances_buffer",
			"destroy-device",
		}
		if got := halDev.eventList(); !reflect.DeepEqual(got, want) {
			t.Fatalf("HAL events = %v, want %v", got, want)
		}
		capture := &teardownLogCapture{}
		prev := hal.Logger()
		hal.SetLogger(slog.New(capture))
		t.Cleanup(func() { hal.SetLogger(prev) })
		for i := 0; i < 10; i++ {
			runtime.GC()
			time.Sleep(5 * time.Millisecond)
		}
		for _, r := range capture.snapshot() {
			if strings.Contains(r.text, "Tlas released by GC") {
				t.Fatalf("rejected TLAS GC cleanup was not settled: %s", r.text)
			}
		}
	})
}

// teardownLogCapture records slog records in memory (level and rendered text).
type teardownLogRecord struct {
	level slog.Level
	text  string
}

type teardownLogCapture struct {
	mu      sync.Mutex
	records []teardownLogRecord
}

func (c *teardownLogCapture) Enabled(context.Context, slog.Level) bool { return true }
func (c *teardownLogCapture) Handle(_ context.Context, r slog.Record) error { //nolint:gocritic // hugeParam: slog.Handler takes the Record by value
	c.mu.Lock()
	c.records = append(c.records, teardownLogRecord{level: r.Level, text: teardownRecordText(&r)})
	c.mu.Unlock()
	return nil
}
func (c *teardownLogCapture) WithAttrs([]slog.Attr) slog.Handler { return c }
func (c *teardownLogCapture) WithGroup(string) slog.Handler      { return c }
func (c *teardownLogCapture) snapshot() []teardownLogRecord {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]teardownLogRecord(nil), c.records...)
}

func teardownRecordText(r *slog.Record) string {
	var b strings.Builder
	b.WriteString(r.Message)
	r.Attrs(func(a slog.Attr) bool {
		b.WriteByte(' ')
		b.WriteString(a.String())
		return true
	})
	return b.String()
}

func TestReleaseSweepsRayTracingSurvivors(t *testing.T) {
	halDev := &teardownHALDevice{}
	var features gputypes.Features
	features.Insert(gputypes.FeatureRayQuery)
	d := newTeardownTestDevice(t, halDev, features)
	blas, err := d.CreateBlas(&gputypes.CreateBlasDescriptor{Label: "survivor-blas"}, gputypes.BlasGeometrySizeDescriptors{
		Triangles: []gputypes.BlasTriangleGeometrySizeDescriptor{},
	})
	if err != nil {
		t.Fatalf("CreateBlas: %v", err)
	}
	if blas == nil {
		t.Fatal("CreateBlas returned nil BLAS")
	}
	tlas, err := d.CreateTlas(&gputypes.CreateTlasDescriptor{Label: "survivor-tlas", MaxInstances: 1})
	if err != nil {
		t.Fatalf("CreateTlas: %v", err)
	}
	if tlas == nil {
		t.Fatal("CreateTlas returned nil TLAS")
	}

	d.Release()

	if halDev.postDestroy {
		t.Fatalf("child HAL destroy ran after device destroy: %v", halDev.eventList())
	}
	want := []string{
		"destroy-accelerationstructure:survivor-tlas",
		"destroy-buffer:(wgpu-core) instances_buffer",
		"destroy-accelerationstructure:survivor-blas",
		"destroy-device",
	}
	if got := halDev.eventList(); !reflect.DeepEqual(got, want) {
		t.Fatalf("HAL events:\n got %v\nwant %v", got, want)
	}
	wantReport := []core.Survivor{
		{Kind: core.ChildKindTlas, Label: "survivor-tlas"},
		{Kind: core.ChildKindBlas, Label: "survivor-blas"},
	}
	if got := d.core.ReleaseSurvivors(); !reflect.DeepEqual(got, wantReport) {
		t.Fatalf("survivor report:\n got %+v\nwant %+v", got, wantReport)
	}
	// Late releases do not reach the destroyed HAL device.
	blas.Release()
	tlas.Release()
	if got := halDev.eventList(); !reflect.DeepEqual(got, want) {
		t.Fatalf("late ray-tracing Release changed events: %v", got)
	}
}

// tdStencilResources is a fake internal device-owned resource set whose
// Dispose defers a callback into the DestroyQueue, as the stencil-blit cache
// release does during teardown.
type tdStencilResources struct {
	queue  *core.DestroyQueue
	called *bool
}

func (r *tdStencilResources) Dispose() {
	r.queue.Defer(0, "internal-disposal", func() { *r.called = true })
}

func TestInternalDisposalDefersIntoDrainingBeforeClose(t *testing.T) {
	halDev := &teardownHALDevice{}
	d := newTeardownTestDevice(t, halDev, 0)

	called := false
	res := d.core.StencilBlitResources(func() core.StencilBlitResources {
		return &tdStencilResources{queue: d.core.DestroyQueueRef(), called: &called}
	})
	if res == nil {
		t.Fatal("StencilBlitResources returned nil before Release")
	}

	capture := &teardownLogCapture{}
	prev := hal.Logger()
	hal.SetLogger(slog.New(capture))
	t.Cleanup(func() { hal.SetLogger(prev) })

	d.Release()

	if !called {
		t.Fatal("the callback deferred by internal disposal never ran: the queue was closed before internal disposal drained")
	}
	for _, r := range capture.snapshot() {
		if r.level >= slog.LevelError {
			t.Fatalf("internal disposal Defer logged an error: %q", r.text)
		}
	}
	events := halDev.eventList()
	if len(events) == 0 || events[len(events)-1] != "destroy-device" {
		t.Fatalf("HAL events = %v, want destroy-device last", events)
	}
	if d.core.ReleaseSurvivors() != nil {
		t.Fatalf("internal disposal was reported as public survivors: %+v", d.core.ReleaseSurvivors())
	}
}

func TestPauseBeforeCreateRejectsAndCleansUpOnLiveDevice(t *testing.T) {
	halDev := &teardownHALDevice{}
	d := newTeardownTestDevice(t, halDev, 0)

	entered := make(chan struct{})
	unblock := make(chan struct{})
	testHookAfterBeginChildCreation = func() {
		close(entered)
		<-unblock
	}
	t.Cleanup(func() { testHookAfterBeginChildCreation = nil })

	created := make(chan error, 1)
	go func() {
		_, err := d.CreateSampler(&hal.SamplerDescriptor{Label: "paused-before"})
		created <- err
	}()
	<-entered

	released := make(chan struct{})
	go func() {
		defer close(released)
		d.Release()
	}()
	waitUntilInvalid(t, d.core)

	if halDev.destroyedStatus() {
		t.Fatal("HAL device destroyed while a creation was paused before its HAL call")
	}
	close(unblock)
	err := <-created
	<-released

	if !errors.Is(err, core.ErrReleased) {
		t.Fatalf("CreateSampler error = %v, want core.ErrReleased", err)
	}
	want := []string{"destroy-sampler:paused-before", "destroy-device"}
	if got := halDev.eventList(); !reflect.DeepEqual(got, want) {
		t.Fatalf("HAL events = %v, want %v", got, want)
	}
	if halDev.postDestroy {
		t.Fatal("rejected creation destroyed its object after device destroy")
	}
	if got := d.core.ReleaseSurvivors(); got != nil {
		t.Fatalf("rejected creation was registered as a survivor: %+v", got)
	}
}

func TestPauseAfterCreateBeforeRegisterRejectsOnLiveDevice(t *testing.T) {
	halDev := &teardownHALDevice{}
	d := newTeardownTestDevice(t, halDev, 0)

	entered := make(chan struct{})
	unblock := make(chan struct{})
	testHookBeforeCommitChild = func() {
		close(entered)
		<-unblock
	}
	t.Cleanup(func() { testHookBeforeCommitChild = nil })

	created := make(chan error, 1)
	go func() {
		_, err := d.CreateSampler(&hal.SamplerDescriptor{Label: "paused-before-register"})
		created <- err
	}()
	<-entered

	released := make(chan struct{})
	go func() {
		defer close(released)
		d.Release()
	}()
	waitUntilInvalid(t, d.core)

	if halDev.destroyedStatus() {
		t.Fatal("HAL device destroyed while the created object was paused before registration")
	}
	close(unblock)
	err := <-created
	<-released

	if !errors.Is(err, core.ErrReleased) {
		t.Fatalf("CreateSampler error = %v, want core.ErrReleased", err)
	}
	want := []string{"destroy-sampler:paused-before-register", "destroy-device"}
	if got := halDev.eventList(); !reflect.DeepEqual(got, want) {
		t.Fatalf("HAL events = %v, want %v", got, want)
	}
	if halDev.postDestroy {
		t.Fatal("rejected object was destroyed after device destroy")
	}
}

// blockingFenceDevice pauses inside DestroyFence, after the child was claimed
// and before the HAL call completed.
type blockingFenceDevice struct {
	*teardownHALDevice
	entered   chan struct{}
	releaseCh chan struct{}
	calls     atomic.Int32
}

func (d *blockingFenceDevice) DestroyFence(f hal.Fence) {
	if d.calls.Add(1) == 1 {
		close(d.entered)
	}
	<-d.releaseCh
	d.teardownHALDevice.DestroyFence(f)
}

func TestExplicitReleaseClaimPauseWaitsForDeviceRelease(t *testing.T) {
	base := &teardownHALDevice{}
	halDev := &blockingFenceDevice{
		teardownHALDevice: base,
		entered:           make(chan struct{}),
		releaseCh:         make(chan struct{}),
	}
	d := newTeardownTestDevice(t, halDev, 0)
	fence, err := d.CreateFence()
	if err != nil {
		t.Fatalf("CreateFence: %v", err)
	}

	childDone := make(chan struct{})
	go func() {
		defer close(childDone)
		fence.Release()
	}()
	<-halDev.entered

	released := make(chan struct{})
	go func() {
		defer close(released)
		d.Release()
	}()
	waitUntilInvalid(t, d.core)
	if base.destroyedStatus() {
		t.Fatal("HAL device destroyed while an explicit-Release child was between claim and HAL call")
	}
	close(halDev.releaseCh)
	<-childDone
	<-released

	if got := halDev.calls.Load(); got != 1 {
		t.Fatalf("DestroyFence ran %d times, want exactly 1", got)
	}
	want := []string{"destroy-fence:", "destroy-device"}
	if got := base.eventList(); !reflect.DeepEqual(got, want) {
		t.Fatalf("HAL events = %v, want %v", got, want)
	}
	if base.postDestroy {
		t.Fatal("explicit-Release child destroy ran after device destroy")
	}
}

type blockingSamplerDevice struct {
	*teardownHALDevice
	entered   chan struct{}
	releaseCh chan struct{}
	calls     atomic.Int32
}

func (d *blockingSamplerDevice) DestroySampler(s hal.Sampler) {
	if d.calls.Add(1) == 1 {
		close(d.entered)
	}
	<-d.releaseCh
	d.teardownHALDevice.DestroySampler(s)
}

func TestOnZeroClaimPauseWaitsForDeviceRelease(t *testing.T) {
	base := &teardownHALDevice{}
	halDev := &blockingSamplerDevice{
		teardownHALDevice: base,
		entered:           make(chan struct{}),
		releaseCh:         make(chan struct{}),
	}
	d := newTeardownTestDevice(t, halDev, 0)
	sampler, err := d.CreateSampler(&hal.SamplerDescriptor{Label: "onzero"})
	if err != nil {
		t.Fatalf("CreateSampler: %v", err)
	}

	// Dropping the last reference claims the child and defers its HAL
	// destroy; Device.Release's wait-idle flush then enters the blocked HAL
	// call.
	sampler.Release()
	released := make(chan struct{})
	go func() {
		defer close(released)
		d.Release()
	}()
	select {
	case <-halDev.entered:
	case <-time.After(5 * time.Second):
		t.Fatal("onZero deferred destroy never reached the HAL call")
	}
	if base.destroyedStatus() {
		t.Fatal("HAL device destroyed while an onZero child was between claim and HAL call")
	}
	close(halDev.releaseCh)
	<-released

	if got := halDev.calls.Load(); got != 1 {
		t.Fatalf("DestroySampler ran %d times, want exactly 1", got)
	}
	want := []string{"destroy-sampler:onzero", "destroy-device"}
	if got := base.eventList(); !reflect.DeepEqual(got, want) {
		t.Fatalf("HAL events = %v, want %v", got, want)
	}
	if base.postDestroy {
		t.Fatal("onZero destroy ran after device destroy")
	}
}

type blockingBufferDevice struct {
	*teardownHALDevice
	entered   chan struct{}
	releaseCh chan struct{}
	calls     atomic.Int32
}

func (d *blockingBufferDevice) DestroyBuffer(b hal.Buffer) {
	if d.calls.Add(1) == 1 {
		close(d.entered)
	}
	<-d.releaseCh
	d.teardownHALDevice.DestroyBuffer(b)
}

func TestAddCleanupClaimPauseWaitsForDeviceRelease(t *testing.T) {
	base := &teardownHALDevice{}
	halDev := &blockingBufferDevice{
		teardownHALDevice: base,
		entered:           make(chan struct{}),
		releaseCh:         make(chan struct{}),
	}
	d := newTeardownTestDevice(t, halDev, 0)

	func() {
		_, err := d.CreateBuffer(&hal.BufferDescriptor{
			Label: "gc-buffer", Size: 16,
			Usage: gputypes.BufferUsageUniform | gputypes.BufferUsageCopyDst,
		})
		if err != nil {
			t.Fatalf("CreateBuffer: %v", err)
		}
	}()

	stopGC := make(chan struct{})
	gcDone := make(chan struct{})
	go func() {
		defer close(gcDone)
		for {
			select {
			case <-stopGC:
				return
			default:
			}
			runtime.GC()
			time.Sleep(5 * time.Millisecond)
		}
	}()
	select {
	case <-halDev.entered:
	case <-time.After(5 * time.Second):
		close(stopGC)
		t.Fatal("buffer GC cleanup never reached the HAL destroy")
	}
	close(stopGC)

	released := make(chan struct{})
	go func() {
		defer close(released)
		d.Release()
	}()
	// Device.Release may block in WaitIdle on the child destroy's snatch write
	// lock before it reaches Closing; what matters is that it neither finishes
	// nor destroys the HAL device while the claimed child is paused.
	for !d.IsReleased() {
		time.Sleep(time.Millisecond)
	}
	select {
	case <-released:
		t.Fatal("Device.Release finished while a GC-cleanup child was between claim and HAL call")
	default:
	}
	if base.destroyedStatus() {
		t.Fatal("HAL device destroyed while a GC-cleanup child was between claim and HAL call")
	}
	close(halDev.releaseCh)
	<-released
	<-gcDone

	if got := halDev.calls.Load(); got != 1 {
		t.Fatalf("DestroyBuffer ran %d times, want exactly 1", got)
	}
	want := []string{"destroy-buffer:gc-buffer", "destroy-device"}
	if got := base.eventList(); !reflect.DeepEqual(got, want) {
		t.Fatalf("HAL events = %v, want %v", got, want)
	}
	if base.postDestroy {
		t.Fatal("GC cleanup destroy ran after device destroy")
	}
}

func TestReleaseAbortsPendingMapAndWakesWaiter(t *testing.T) {
	halDev := &teardownHALDevice{}
	d := newTeardownTestDevice(t, halDev, 0)
	buf, err := d.CreateBuffer(&hal.BufferDescriptor{
		Label: "pending-map-buffer", Size: 64,
		Usage: gputypes.BufferUsageMapRead | gputypes.BufferUsageCopyDst,
	})
	if err != nil {
		t.Fatalf("CreateBuffer: %v", err)
	}
	pending, err := buf.MapAsync(resource.MapModeRead, 0, 64)
	if err != nil {
		t.Fatalf("MapAsync: %v", err)
	}
	if ready, _ := pending.Status(); ready {
		t.Fatal("pending map resolved before any poll")
	}

	d.Release()

	ready, err := pending.Status()
	if !ready {
		t.Fatal("pending map was not resolved by Device.Release")
	}
	if !errors.Is(err, resource.ErrBufferDestroyed) {
		t.Fatalf("pending map error = %v, want ErrBufferDestroyed", err)
	}
	pending.Release()
	if d.core.HasPendingMaps() {
		t.Fatal("device pending-map tracker still holds buffers after Release")
	}
	want := []core.Survivor{{Kind: core.ChildKindBuffer, Label: "pending-map-buffer"}}
	if got := d.core.ReleaseSurvivors(); !reflect.DeepEqual(got, want) {
		t.Fatalf("survivor report = %+v, want %+v", got, want)
	}
}

// TestMapAsyncRacingReleaseDoesNotRegisterAfterAbort pauses MapAsync between
// BeginMap and RegisterPendingMap, completes Device.Release in that window,
// and proves the destroyed buffer is not appended to the already-aborted
// pending-map tracker.
func TestMapAsyncRacingReleaseDoesNotRegisterAfterAbort(t *testing.T) {
	halDev := &teardownHALDevice{}
	d := newTeardownTestDevice(t, halDev, 0)
	buf, err := d.CreateBuffer(&hal.BufferDescriptor{
		Label: "map-race-buffer", Size: 64,
		Usage: gputypes.BufferUsageMapRead | gputypes.BufferUsageCopyDst,
	})
	if err != nil {
		t.Fatalf("CreateBuffer: %v", err)
	}

	entered := make(chan struct{})
	unblock := make(chan struct{})
	resource.SetTestHookAfterBeginMap(func() {
		close(entered)
		<-unblock
	})
	t.Cleanup(func() { resource.SetTestHookAfterBeginMap(nil) })

	type mapResult struct {
		pending *resource.MapPending
		err     error
	}
	resultCh := make(chan mapResult, 1)
	go func() {
		pending, mapErr := buf.MapAsync(resource.MapModeRead, 0, 64)
		resultCh <- mapResult{pending: pending, err: mapErr}
	}()
	<-entered

	d.Release()
	close(unblock)
	res := <-resultCh
	if res.err != nil {
		t.Fatalf("MapAsync after Device.Release: %v", res.err)
	}
	if res.pending == nil {
		t.Fatal("MapAsync returned nil pending handle")
	}
	ready, werr := res.pending.Status()
	if !ready || !errors.Is(werr, resource.ErrBufferDestroyed) {
		t.Fatalf("MapAsync status after Device.Release = (ready=%v, err=%v), want ErrBufferDestroyed", ready, werr)
	}
	res.pending.Release()

	if d.core.HasPendingMaps() {
		t.Fatal("MapAsync appended a destroyed buffer after the final pending-map abort")
	}
	if halDev.postDestroy {
		t.Fatalf("HAL destroy ran after device destroy: %v", halDev.eventList())
	}
}

// tdSurfaceTexture is the acquired surface image double.
type tdSurfaceTexture struct{}

func (tdSurfaceTexture) Destroy()                            {}
func (tdSurfaceTexture) NativeHandle() uintptr               { return 0 }
func (tdSurfaceTexture) CurrentUsage() gputypes.TextureUsage { return 0 }
func (tdSurfaceTexture) AddPendingRef()                      {}
func (tdSurfaceTexture) DecPendingRef()                      {}

// tdHALSurface is the hal.Surface double: it hands out a tdSurfaceTexture
// and records discard/destroy into the shared HAL device event log.
type tdHALSurface struct {
	dev *teardownHALDevice
}

func (s *tdHALSurface) Destroy() { s.dev.record("destroy-surface") }
func (s *tdHALSurface) Configure(hal.Device, *hal.SurfaceConfiguration) error {
	s.dev.record("surface-configure")
	return nil
}
func (s *tdHALSurface) Unconfigure(hal.Device) {
	s.dev.record("surface-unconfigure")
}
func (s *tdHALSurface) AcquireTexture(hal.Fence) (*hal.AcquiredSurfaceTexture, error) {
	return &hal.AcquiredSurfaceTexture{Texture: tdSurfaceTexture{}}, nil
}
func (s *tdHALSurface) DiscardTexture(hal.SurfaceTexture) {
	s.dev.record("discard-surface-texture")
}
func (s *tdHALSurface) ActualExtent() (uint32, uint32) { return 4, 4 }

// tdSurfaceHost adapts the teardown test Device to the surface domain's
// DeviceHost seam.
type tdSurfaceHost struct{ d *Device }

func (h tdSurfaceHost) Core() *core.Device               { return h.d.core }
func (h tdSurfaceHost) IsReleased() bool                 { return h.d.IsReleased() }
func (h tdSurfaceHost) HALDevice() hal.Device            { return h.d.HALDevice() }
func (h tdSurfaceHost) DestroyQueue() *core.DestroyQueue { return h.d.DestroyQueue() }
func (h tdSurfaceHost) LastSubmissionIndex() uint64      { return h.d.LastSubmissionIndex() }
func (h tdSurfaceHost) Poll(t core.PollType) bool        { return h.d.Poll(t) }
func (h tdSurfaceHost) HALQueue() hal.Queue              { return h.d.HALQueue() }
func (h tdSurfaceHost) MarkDeviceLost(msg string)        { h.d.core.MarkLost(loststate.ReasonUnknown, msg) }
func (h tdSurfaceHost) DispatchDeviceCallbacks()         { h.d.core.DispatchPending() }

// tdInstanceHost is the InstanceHost double returning one configured surface.
type tdInstanceHost struct {
	surfaces     []*surface.Surface
	unregistered bool
}

func (h *tdInstanceHost) SurfacesForDevice(core.DeviceView) []*surface.Surface {
	return h.surfaces
}
func (h *tdInstanceHost) UnregisterDevice(core.DeviceView) { h.unregistered = true }

func TestReleaseSweepsSurfaceTextureViewBeforeDeviceDestroy(t *testing.T) {
	halDev := &teardownHALDevice{}
	d := newTeardownTestDevice(t, halDev, 0)
	backend := d.core.Backend()
	if backend == gputypes.BackendEmpty {
		t.Fatal("test device has no backend")
	}

	halSurf := &tdHALSurface{dev: halDev}
	coreSurf := core.NewSurface(halSurf, "surface")
	s := surface.New(surface.Init{
		Core:           coreSurf,
		Backend:        backend,
		HALSurfaces:    map[gputypes.Backend]hal.Surface{backend: halSurf},
		SurfaceCreated: true,
	})
	cfg := &surface.SurfaceConfiguration{
		Width: 4, Height: 4,
		Format:      gputypes.TextureFormatRGBA8Unorm,
		Usage:       gputypes.TextureUsageRenderAttachment,
		PresentMode: gputypes.PresentModeFifo,
		AlphaMode:   gputypes.CompositeAlphaModeAuto,
	}
	if err := s.Configure(tdSurfaceHost{d: d}, cfg, true, nil); err != nil {
		t.Fatalf("surface Configure: %v", err)
	}
	st, _, err := s.GetCurrentTexture()
	if err != nil {
		t.Fatalf("GetCurrentTexture: %v", err)
	}
	view, err := st.CreateView(&surface.TextureViewDescriptor{Label: "swapchain-view"})
	if err != nil {
		t.Fatalf("SurfaceTexture.CreateView: %v", err)
	}

	inst := &tdInstanceHost{surfaces: []*surface.Surface{s}}
	d.SetInstance(inst)
	d.Release()

	if halDev.postDestroy {
		t.Fatalf("HAL destroy ran after device destroy: %v", halDev.eventList())
	}
	events := halDev.eventList()
	wantOrder := []string{"discard-surface-texture", "destroy-textureview:swapchain-view", "destroy-device"}
	wantIdx := 0
	for _, e := range events {
		if wantIdx < len(wantOrder) && e == wantOrder[wantIdx] {
			wantIdx++
		}
	}
	if wantIdx != len(wantOrder) {
		t.Fatalf("HAL events = %v, want subsequence %v", events, wantOrder)
	}
	wantReport := []core.Survivor{{Kind: core.ChildKindTextureView, Label: "swapchain-view"}}
	if got := d.core.ReleaseSurvivors(); !reflect.DeepEqual(got, wantReport) {
		t.Fatalf("survivor report = %+v, want %+v", got, wantReport)
	}
	if !inst.unregistered {
		t.Fatal("device release did not unregister from the instance host")
	}
	// Late view Release is harmless.
	view.Release()
	if got := halDev.eventList(); !reflect.DeepEqual(got, events) {
		t.Fatalf("late surface view Release changed events: %v", got)
	}
}

func newTDSurface(t *testing.T, d *Device, halDev *teardownHALDevice) *surface.Surface {
	t.Helper()
	backend := d.core.Backend()
	if backend == gputypes.BackendEmpty {
		t.Fatal("test device has no backend")
	}
	halSurf := &tdHALSurface{dev: halDev}
	s := surface.New(surface.Init{
		Core:           core.NewSurface(halSurf, "surface"),
		Backend:        backend,
		HALSurfaces:    map[gputypes.Backend]hal.Surface{backend: halSurf},
		SurfaceCreated: true,
	})
	cfg := &surface.SurfaceConfiguration{
		Width: 4, Height: 4,
		Format:      gputypes.TextureFormatRGBA8Unorm,
		Usage:       gputypes.TextureUsageRenderAttachment,
		PresentMode: gputypes.PresentModeFifo,
		AlphaMode:   gputypes.CompositeAlphaModeAuto,
	}
	if err := s.Configure(tdSurfaceHost{d: d}, cfg, true, nil); err != nil {
		t.Fatalf("surface Configure: %v", err)
	}
	return s
}

// TestSurfaceTeardownSweepsViewsBeforeSwapchain pins the explicit surface
// lifecycle order: every registered view of the old swapchain must be
// HAL-destroyed before raw Unconfigure, raw reconfigure (old swapchain
// replacement) or raw Destroy runs, whether the view is still alive after
// acquire/present/discard or was already released into the deferred queue.
func TestSurfaceTeardownSweepsViewsBeforeSwapchain(t *testing.T) {
	type viewState struct {
		name string
		// act transitions the acquired surface texture while keeping the view
		// alive, or releases the view, before the surface operation.
		act func(t *testing.T, s *surface.Surface, st *surface.SurfaceTexture, view *resource.TextureView)
	}
	states := []viewState{
		{"acquired", func(*testing.T, *surface.Surface, *surface.SurfaceTexture, *resource.TextureView) {}},
		{"discarded", func(_ *testing.T, s *surface.Surface, _ *surface.SurfaceTexture, _ *resource.TextureView) {
			s.DiscardTexture()
		}},
		{"presented", func(t *testing.T, s *surface.Surface, st *surface.SurfaceTexture, _ *resource.TextureView) {
			if err := s.Present(st); err != nil {
				t.Fatalf("Present: %v", err)
			}
		}},
		{"released-after-discard", func(_ *testing.T, s *surface.Surface, _ *surface.SurfaceTexture, view *resource.TextureView) {
			s.DiscardTexture()
			view.Release()
		}},
		{"released-after-present", func(t *testing.T, s *surface.Surface, st *surface.SurfaceTexture, view *resource.TextureView) {
			if err := s.Present(st); err != nil {
				t.Fatalf("Present: %v", err)
			}
			view.Release()
		}},
	}
	type surfaceOp struct {
		name     string
		boundary []string
		run      func(t *testing.T, d *Device, s *surface.Surface)
	}
	ops := []surfaceOp{
		{
			name:     "Unconfigure",
			boundary: []string{"surface-unconfigure"},
			run: func(_ *testing.T, _ *Device, s *surface.Surface) {
				s.Unconfigure()
			},
		},
		{
			name:     "Reconfigure",
			boundary: []string{"surface-configure"},
			run: func(t *testing.T, d *Device, s *surface.Surface) {
				cfg := &surface.SurfaceConfiguration{
					Width: 8, Height: 8,
					Format:      gputypes.TextureFormatRGBA8Unorm,
					Usage:       gputypes.TextureUsageRenderAttachment,
					PresentMode: gputypes.PresentModeFifo,
					AlphaMode:   gputypes.CompositeAlphaModeAuto,
				}
				if err := s.Configure(tdSurfaceHost{d: d}, cfg, true, nil); err != nil {
					t.Fatalf("reconfigure: %v", err)
				}
			},
		},
		{
			name:     "Release",
			boundary: []string{"surface-unconfigure", "destroy-surface"},
			run: func(_ *testing.T, _ *Device, s *surface.Surface) {
				s.Release()
			},
		},
	}

	for _, op := range ops {
		for _, state := range states {
			if op.name == "Reconfigure" && state.name == "acquired" {
				// Reconfigure while acquired is rejected before touching the
				// old swapchain; covered by the lease test.
				continue
			}
			t.Run(op.name+"/"+state.name, func(t *testing.T) {
				halDev := &teardownHALDevice{}
				d := newTeardownTestDevice(t, halDev, 0)
				s := newTDSurface(t, d, halDev)
				st, _, err := s.GetCurrentTexture()
				if err != nil {
					t.Fatalf("GetCurrentTexture: %v", err)
				}
				const label = "surface-view"
				view, err := st.CreateView(&surface.TextureViewDescriptor{Label: label})
				if err != nil {
					t.Fatalf("SurfaceTexture.CreateView: %v", err)
				}
				state.act(t, s, &st, view)

				start := len(halDev.eventList())
				op.run(t, d, s)
				events := halDev.eventsSince(start)
				viewEvent := "destroy-textureview:" + label
				viewIdx := -1
				for i, e := range events {
					if e == viewEvent {
						if viewIdx >= 0 {
							t.Fatalf("HAL events = %v: view destroyed twice", events)
						}
						viewIdx = i
					}
				}
				if viewIdx < 0 {
					t.Fatalf("HAL events after %s = %v: missing %s", op.name, events, viewEvent)
				}
				for _, want := range op.boundary {
					idx := -1
					for i, e := range events {
						if e == want {
							idx = i
							break
						}
					}
					if idx < 0 {
						t.Fatalf("HAL events after %s = %v: missing %s", op.name, events, want)
					}
					if viewIdx > idx {
						t.Fatalf("HAL events after %s = %v: %s (index %d) destroyed the swapchain before %s (index %d)",
							op.name, events, want, idx, viewEvent, viewIdx)
					}
				}

				// A late view Release is a no-op: the surface sweep settled it.
				view.Release()
				if err := d.WaitIdle(); err != nil {
					t.Fatalf("WaitIdle: %v", err)
				}
				if got := halDev.eventsSince(start); !reflect.DeepEqual(got, events) {
					t.Fatalf("late view Release changed HAL events: %v -> %v", events, got)
				}
				if op.name != "Release" {
					s.Release()
				}
				d.Release()
				if halDev.postDestroy {
					t.Fatalf("a HAL child destroy ran after device destroy: %v", halDev.eventList())
				}
			})
		}
	}
}

// TestDeviceCreateTextureViewSerializesWithSurfaceTeardown covers the
// alternate surface-view creation path: a view created through
// Device.CreateTextureView from a surface texture (SurfaceTexture.AsTexture)
// must take the surface view gate and be swept before Configure, Unconfigure
// or Release tears the old swapchain down. The creation is paused before its
// commit while the surface operation is driven.
func TestDeviceCreateTextureViewSerializesWithSurfaceTeardown(t *testing.T) {
	type op struct {
		name        string
		boundaries  []string
		presentText bool
		run         func(*Device, *surface.Surface) error
	}
	ops := []op{
		{
			name:       "Unconfigure",
			boundaries: []string{"surface-unconfigure"},
			run: func(_ *Device, s *surface.Surface) error {
				s.Unconfigure()
				return nil
			},
		},
		{
			name:        "Reconfigure",
			boundaries:  []string{"surface-configure"},
			presentText: true,
			run: func(d *Device, s *surface.Surface) error {
				cfg := &surface.SurfaceConfiguration{
					Width: 8, Height: 8,
					Format:      gputypes.TextureFormatRGBA8Unorm,
					Usage:       gputypes.TextureUsageRenderAttachment,
					PresentMode: gputypes.PresentModeFifo,
					AlphaMode:   gputypes.CompositeAlphaModeAuto,
				}
				return s.Configure(tdSurfaceHost{d: d}, cfg, true, nil)
			},
		},
		{
			name:       "Release",
			boundaries: []string{"surface-unconfigure", "destroy-surface"},
			run: func(_ *Device, s *surface.Surface) error {
				s.Release()
				return nil
			},
		},
	}

	for _, tc := range ops {
		t.Run(tc.name, func(t *testing.T) {
			halDev := &teardownHALDevice{}
			d := newTeardownTestDevice(t, halDev, 0)
			s := newTDSurface(t, d, halDev)
			st, _, err := s.GetCurrentTexture()
			if err != nil {
				t.Fatalf("GetCurrentTexture: %v", err)
			}
			texture := st.Resource()
			if texture == nil {
				t.Fatal("SurfaceTexture.Resource returned nil for the acquired texture")
			}

			entered := make(chan struct{})
			unblock := make(chan struct{})
			testHookBeforeCommitChild = func() {
				close(entered)
				<-unblock
			}
			t.Cleanup(func() { testHookBeforeCommitChild = nil })

			type createResult struct {
				view *resource.TextureView
				err  error
			}
			created := make(chan createResult, 1)
			go func() {
				view, createErr := d.CreateTextureView(texture, &hal.TextureViewDescriptor{Label: "device-surface-view"})
				created <- createResult{view: view, err: createErr}
			}()
			<-entered

			if tc.presentText {
				if err := s.Present(&st); err != nil {
					close(unblock)
					t.Fatalf("Present: %v", err)
				}
			}

			start := len(halDev.eventList())
			opDone := make(chan error, 1)
			go func() { opDone <- tc.run(d, s) }()
			select {
			case opErr := <-opDone:
				close(unblock)
				t.Fatalf("surface %s completed while Device.CreateTextureView was paused before commit (err=%v, events=%v)",
					tc.name, opErr, halDev.eventsSince(start))
			case <-time.After(100 * time.Millisecond):
			}
			close(unblock)

			res := <-created
			if res.err != nil {
				t.Fatalf("Device.CreateTextureView: %v", res.err)
			}
			if res.view == nil {
				t.Fatal("Device.CreateTextureView returned nil view")
			}
			if err := <-opDone; err != nil {
				t.Fatalf("surface %s: %v", tc.name, err)
			}
			events := halDev.eventsSince(start)
			const viewEvent = "destroy-textureview:device-surface-view"
			viewIdx := -1
			for i, e := range events {
				if e == viewEvent {
					if viewIdx >= 0 {
						t.Fatalf("HAL events = %v: surface view destroyed twice", events)
					}
					viewIdx = i
				}
			}
			if viewIdx < 0 {
				t.Fatalf("HAL events after %s = %v: missing %s", tc.name, events, viewEvent)
			}
			for _, want := range tc.boundaries {
				idx := -1
				for i, e := range events {
					if e == want {
						idx = i
						break
					}
				}
				if idx < 0 {
					t.Fatalf("HAL events after %s = %v: missing %s", tc.name, events, want)
				}
				if viewIdx > idx {
					t.Fatalf("HAL events after %s = %v: %s (index %d) ran before %s (index %d)",
						tc.name, events, want, idx, viewEvent, viewIdx)
				}
			}

			res.view.Release()
			if err := d.WaitIdle(); err != nil {
				t.Fatalf("WaitIdle: %v", err)
			}
			if got := halDev.eventsSince(start); !reflect.DeepEqual(got, events) {
				t.Fatalf("late view Release changed HAL events: %v -> %v", events, got)
			}
			if tc.name != "Release" {
				s.Release()
			}
			d.Release()
			if halDev.postDestroy {
				t.Fatalf("a HAL child destroy ran after device destroy: %v", halDev.eventList())
			}
		})
	}
}

func TestReleaseInvalidatesMappedBuffer(t *testing.T) {
	halDev := &teardownHALDevice{}
	d := newTeardownTestDevice(t, halDev, 0)
	buf, err := d.CreateBuffer(&hal.BufferDescriptor{
		Label: "mapped-buffer", Size: 64,
		Usage:            gputypes.BufferUsageMapWrite | gputypes.BufferUsageCopySrc,
		MappedAtCreation: true,
	})
	if err != nil {
		t.Fatalf("CreateBuffer: %v", err)
	}
	rng, err := buf.MappedRange(0, 64)
	if err != nil {
		t.Fatalf("MappedRange: %v", err)
	}
	if got := len(rng.Bytes()); got != 64 {
		t.Fatalf("MappedRange.Bytes length = %d, want 64", got)
	}

	d.Release()

	if got := len(rng.Bytes()); got != 0 {
		t.Fatalf("MappedRange.Bytes length after Release = %d, want 0 (detached)", got)
	}
	rng.Release()
	want := []core.Survivor{{Kind: core.ChildKindBuffer, Label: "mapped-buffer"}}
	if got := d.core.ReleaseSurvivors(); !reflect.DeepEqual(got, want) {
		t.Fatalf("survivor report = %+v, want %+v", got, want)
	}
}

func TestReleaseLogsWaitIdleFailureStillSweepsAndKeepsLostReason(t *testing.T) {
	halDev := &teardownHALDevice{waitErr: errors.New("vkDeviceWaitIdle: VK_ERROR_DEVICE_LOST")}
	d := newTeardownTestDevice(t, halDev, 0)
	if _, err := d.CreateSampler(&hal.SamplerDescriptor{Label: "after-failed-wait"}); err != nil {
		t.Fatalf("CreateSampler: %v", err)
	}
	d.MarkDeviceLost("driver reported loss first")
	d.DispatchDeviceCallbacks()

	capture := &teardownLogCapture{}
	prev := hal.Logger()
	hal.SetLogger(slog.New(capture))
	t.Cleanup(func() { hal.SetLogger(prev) })

	d.Release()

	var loggedError bool
	for _, r := range capture.snapshot() {
		if r.level >= slog.LevelError && strings.Contains(r.text, "vkDeviceWaitIdle") {
			loggedError = true
		}
	}
	if !loggedError {
		t.Fatal("failed WaitIdle was not logged at error level")
	}
	if halDev.postDestroy {
		t.Fatalf("HAL destroy ran after device destroy: %v", halDev.eventList())
	}
	want := []string{"destroy-sampler:after-failed-wait", "destroy-device"}
	if got := halDev.eventList(); !reflect.DeepEqual(got, want) {
		t.Fatalf("HAL events = %v, want %v", got, want)
	}
	info, ok := d.core.LostInfo()
	if !ok || info.Reason != loststate.ReasonUnknown || info.Message != "driver reported loss first" {
		t.Fatalf("LostInfo after Release = (%+v, %v), want the first driver observation", info, ok)
	}
}

func TestReleaseLogsOneDebugLineForSurvivors(t *testing.T) {
	halDev := &teardownHALDevice{}
	d := newTeardownTestDevice(t, halDev, 0)
	if _, err := d.CreateSampler(&hal.SamplerDescriptor{Label: "leaked-sampler"}); err != nil {
		t.Fatalf("CreateSampler: %v", err)
	}

	capture := &teardownLogCapture{}
	prev := hal.Logger()
	hal.SetLogger(slog.New(capture))
	t.Cleanup(func() { hal.SetLogger(prev) })

	d.Release()

	records := capture.snapshot()
	if len(records) != 1 {
		t.Fatalf("Release logged %d records, want one debug survivor line: %v", len(records), records)
	}
	r := records[0]
	if r.level != slog.LevelDebug {
		t.Fatalf("survivor log level = %v, want Debug", r.level)
	}
	for _, want := range []string{"count=1", "Sampler:leaked-sampler"} {
		if !strings.Contains(r.text, want) {
			t.Fatalf("survivor log %q does not contain %q", r.text, want)
		}
	}
}

func TestReleaseLeavesExternalAndDetachedResourcesToOwner(t *testing.T) {
	halDev := &teardownHALDevice{}
	d := newTeardownTestDevice(t, halDev, 0)

	// Objects wrapped around caller-owned HAL handles are outside the device
	// registry (D4). One is released before the device, so its deferred
	// destroy must flush before the HAL device is destroyed; the other is
	// left to its owner after Release and must never reach the destroyed HAL
	// device. The detached texture has no HAL object and stays a no-op.
	extBefore := resource.NewTexture(tdTexture{label: "external-before"}, d, gputypes.TextureFormatRGBA8Unorm, nil, nil)
	extAfter := resource.NewTexture(tdTexture{label: "external-after"}, d, gputypes.TextureFormatRGBA8Unorm, nil, nil)
	detached := resource.NewDetachedTexture(gputypes.TextureFormatRGBA8Unorm, nil)

	extBefore.Release()
	extBefore.Release()
	detached.Release()

	d.Release()

	want := []string{"destroy-texture:external-before", "destroy-device"}
	if got := halDev.eventList(); !reflect.DeepEqual(got, want) {
		t.Fatalf("HAL events after Release:\n got %v\nwant %v", got, want)
	}
	if got := d.core.ReleaseSurvivors(); got != nil {
		t.Fatalf("external/detached resources reported as swept survivors: %+v", got)
	}

	extAfter.Release()
	detached.Release()
	extAfter.Release()
	if halDev.postDestroy {
		t.Fatalf("owner release reached the destroyed HAL device: %v", halDev.eventList())
	}
	if got := halDev.eventList(); !reflect.DeepEqual(got, want) {
		t.Fatalf("HAL events after owner releases:\n got %v\nwant %v", got, want)
	}
}

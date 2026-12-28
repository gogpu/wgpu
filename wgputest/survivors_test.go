//go:build !rust && !(js && wasm)

package wgputest

import (
	"errors"
	"reflect"
	"runtime"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
)

func TestSurvivorsNoopForcedAndClean(t *testing.T) {
	if got := Survivors(nil); got != nil {
		t.Fatalf("Survivors(nil) = %+v, want nil", got)
	}

	dev, _, cleanup, err := NewNoopDevice()
	if err != nil {
		t.Fatalf("NewNoopDevice: %v", err)
	}
	if got := Survivors(dev); got != nil {
		t.Fatalf("Survivors before Release = %+v, want nil", got)
	}
	sampler, err := dev.CreateSampler(&wgpu.SamplerDescriptor{Label: "leaked-sampler"})
	if err != nil {
		t.Fatalf("CreateSampler: %v", err)
	}
	buffer, err := dev.CreateBuffer(&wgpu.BufferDescriptor{
		Label: "leaked-buffer", Size: 16,
		Usage: gputypes.BufferUsageVertex | gputypes.BufferUsageCopyDst,
	})
	if err != nil {
		t.Fatalf("CreateBuffer: %v", err)
	}

	dev.Release()

	want := []Survivor{
		{Kind: SurvivorSampler, Label: "leaked-sampler"},
		{Kind: SurvivorBuffer, Label: "leaked-buffer"},
	}
	got := Survivors(dev)
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("Survivors after Release = %+v, want %+v", got, want)
	}
	// The returned slice is a copy.
	got[0].Label = "mutated"
	if again := Survivors(dev); !reflect.DeepEqual(again, want) {
		t.Fatalf("mutating the returned slice changed the report: %+v, want %+v", again, want)
	}
	// Repeated Release keeps the report.
	dev.Release()
	if again := Survivors(dev); !reflect.DeepEqual(again, want) {
		t.Fatalf("repeated Release changed the report: %+v, want %+v", again, want)
	}
	// Late child Release is harmless.
	sampler.Release()
	buffer.Release()
	cleanup()

	// Clean teardown reports nil.
	cleanDev, _, cleanCleanup, err := NewNoopDevice()
	if err != nil {
		t.Fatalf("NewNoopDevice clean: %v", err)
	}
	cs, err := cleanDev.CreateSampler(&wgpu.SamplerDescriptor{Label: "released-first"})
	if err != nil {
		t.Fatalf("CreateSampler clean: %v", err)
	}
	cs.Release()
	cleanDev.Release()
	if got := Survivors(cleanDev); got != nil {
		t.Fatalf("Survivors after clean Release = %+v, want nil", got)
	}
	cleanCleanup()
}

// TestSurvivorsRegistrySlotOrderAfterSlotReuse pins the documented order:
// survivors of one kind follow registry slot order, and a slot freed by a
// released child is reused LIFO, so the reused child can precede an older one.
func TestSurvivorsRegistrySlotOrderAfterSlotReuse(t *testing.T) {
	dev, _, cleanup, err := NewNoopDevice()
	if err != nil {
		t.Fatalf("NewNoopDevice: %v", err)
	}
	running := true
	stop := func() {
		if running {
			cleanup()
			running = false
		}
	}
	defer stop()

	a, err := dev.CreateBuffer(&wgpu.BufferDescriptor{
		Label: "slot-a", Size: 16, Usage: gputypes.BufferUsageVertex | gputypes.BufferUsageCopyDst,
	})
	if err != nil {
		t.Fatalf("CreateBuffer(a): %v", err)
	}
	b, err := dev.CreateBuffer(&wgpu.BufferDescriptor{
		Label: "slot-b", Size: 16, Usage: gputypes.BufferUsageVertex | gputypes.BufferUsageCopyDst,
	})
	if err != nil {
		t.Fatalf("CreateBuffer(b): %v", err)
	}
	a.Release()
	c, err := dev.CreateBuffer(&wgpu.BufferDescriptor{
		Label: "slot-c", Size: 16, Usage: gputypes.BufferUsageVertex | gputypes.BufferUsageCopyDst,
	})
	if err != nil {
		t.Fatalf("CreateBuffer(c): %v", err)
	}

	// Keep the expected survivors reachable through the release: without a
	// later use their Buffer wrappers could be GC-collected and their AddCleanup
	// could destroy them before the device sweep.
	runtime.GC()
	runtime.GC()
	if err := dev.WaitIdle(); err != nil {
		t.Fatalf("WaitIdle: %v", err)
	}
	dev.Release()
	want := []Survivor{
		{Kind: SurvivorBuffer, Label: "slot-c"},
		{Kind: SurvivorBuffer, Label: "slot-b"},
	}
	got := Survivors(dev)
	runtime.KeepAlive(b)
	runtime.KeepAlive(c)
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("Survivors after slot reuse = %+v, want %+v", got, want)
	}
	stop()
}

func TestSurvivorsSoftwareForced(t *testing.T) {
	dev, _, cleanup, err := NewSoftwareDevice()
	if errors.Is(err, ErrUnavailable) {
		t.Skipf("software backend unavailable: %v", err)
	}
	if err != nil {
		t.Fatalf("NewSoftwareDevice: %v", err)
	}
	if _, err := dev.CreateSampler(&wgpu.SamplerDescriptor{Label: "software-survivor"}); err != nil {
		t.Fatalf("CreateSampler: %v", err)
	}
	dev.Release()
	want := []Survivor{{Kind: SurvivorSampler, Label: "software-survivor"}}
	if got := Survivors(dev); !reflect.DeepEqual(got, want) {
		t.Fatalf("Survivors = %+v, want %+v", got, want)
	}
	cleanup()
}

// TestSurvivorKindValues pins the numeric values the bridge passes through:
// the public constants stay numerically identical to the core child kinds and
// the bridge SurvivorKind values.
func TestSurvivorKindValues(t *testing.T) {
	cases := []struct {
		kind SurvivorKind
		want uint8
	}{
		{SurvivorBuffer, 1},
		{SurvivorTexture, 2},
		{SurvivorTextureView, 3},
		{SurvivorSampler, 4},
		{SurvivorBindGroup, 5},
		{SurvivorBindGroupLayout, 6},
		{SurvivorPipelineLayout, 7},
		{SurvivorShaderModule, 8},
		{SurvivorRenderPipeline, 9},
		{SurvivorComputePipeline, 10},
		{SurvivorQuerySet, 11},
		{SurvivorFence, 12},
		{SurvivorBlas, 13},
		{SurvivorTlas, 14},
	}
	for _, tc := range cases {
		if uint8(tc.kind) != tc.want {
			t.Errorf("%s = %d, want %d", tc.kind, uint8(tc.kind), tc.want)
		}
	}
}

func TestSurvivorKindString(t *testing.T) {
	cases := []struct {
		kind SurvivorKind
		want string
	}{
		{SurvivorBuffer, "Buffer"},
		{SurvivorTexture, "Texture"},
		{SurvivorTextureView, "TextureView"},
		{SurvivorSampler, "Sampler"},
		{SurvivorBindGroup, "BindGroup"},
		{SurvivorBindGroupLayout, "BindGroupLayout"},
		{SurvivorPipelineLayout, "PipelineLayout"},
		{SurvivorShaderModule, "ShaderModule"},
		{SurvivorRenderPipeline, "RenderPipeline"},
		{SurvivorComputePipeline, "ComputePipeline"},
		{SurvivorQuerySet, "QuerySet"},
		{SurvivorFence, "Fence"},
		{SurvivorBlas, "Blas"},
		{SurvivorTlas, "Tlas"},
		{SurvivorKind(0), "SurvivorKind(0)"},
		{SurvivorKind(200), "SurvivorKind(200)"},
	}
	for _, tc := range cases {
		if got := tc.kind.String(); got != tc.want {
			t.Errorf("SurvivorKind(%d).String() = %q, want %q", tc.kind, got, tc.want)
		}
	}
}

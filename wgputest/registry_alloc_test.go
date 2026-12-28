//go:build !rust && !(js && wasm)

package wgputest

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
)

// TestRegistryAllocationBudget turns the registry benchmark allocation counts
// into an executable regression gate: a per-entry allocation added to the
// device registry raises the per-op count and fails here. The limits are the
// measured baseline counts of the matching benchmarks (allocs/op); growing one
// requires an explicit reviewed change together with the registry design.
func TestRegistryAllocationBudget(t *testing.T) {
	dev, _, cleanup, err := NewNoopDevice()
	if err != nil {
		t.Fatalf("NewNoopDevice: %v", err)
	}
	t.Cleanup(cleanup)
	waitIdle := func() {
		if err := dev.WaitIdle(); err != nil {
			t.Fatalf("WaitIdle: %v", err)
		}
	}

	bufDesc := &wgpu.BufferDescriptor{
		Label: "alloc-buffer", Size: 256,
		Usage: gputypes.BufferUsageVertex | gputypes.BufferUsageCopyDst,
	}
	tex, err := dev.CreateTexture(&wgpu.TextureDescriptor{
		Label:  "alloc-texture",
		Size:   wgpu.Extent3D{Width: 64, Height: 64, DepthOrArrayLayers: 1},
		Format: gputypes.TextureFormatRGBA8Unorm,
		Usage:  gputypes.TextureUsageTextureBinding | gputypes.TextureUsageRenderAttachment,
	})
	if err != nil {
		t.Fatalf("CreateTexture: %v", err)
	}
	t.Cleanup(tex.Release)
	layout, err := dev.CreateBindGroupLayout(&wgpu.BindGroupLayoutDescriptor{Label: "alloc-bgl"})
	if err != nil {
		t.Fatalf("CreateBindGroupLayout: %v", err)
	}
	t.Cleanup(layout.Release)

	const batch = 64
	check := func(name string, maxPerOp float64, fn func()) {
		t.Helper()
		got := testing.AllocsPerRun(3, func() {
			for i := 0; i < batch; i++ {
				fn()
				if i%batch == batch-1 {
					waitIdle()
				}
			}
		}) / batch
		if got > maxPerOp {
			t.Fatalf("%s allocations = %.2f/op, budget %.2f/op (per-op allocation regression)", name, got, maxPerOp)
		}
	}

	// Budgets are the baseline allocs/op plus 0.5 for the per-batch WaitIdle
	// drain: one per-entry allocation adds at least 1 alloc/op and fails.
	check("BufferCreateRelease", 19.5, func() {
		buf, err := dev.CreateBuffer(bufDesc)
		if err != nil {
			t.Fatalf("CreateBuffer: %v", err)
		}
		buf.Release()
	})
	viewDesc := &wgpu.TextureViewDescriptor{Label: "alloc-view"}
	check("TextureViewCreateRelease", 8.5, func() {
		view, err := dev.CreateTextureView(tex, viewDesc)
		if err != nil {
			t.Fatalf("CreateTextureView: %v", err)
		}
		view.Release()
	})
	bgDesc := &wgpu.BindGroupDescriptor{Label: "alloc-bg", Layout: layout}
	check("BindGroupCreateRelease", 11.5, func() {
		bg, err := dev.CreateBindGroup(bgDesc)
		if err != nil {
			t.Fatalf("CreateBindGroup: %v", err)
		}
		bg.Release()
	})

	buffers := [4]*wgpu.BufferDescriptor{
		{Label: "alloc-frame-vb", Size: 1024, Usage: gputypes.BufferUsageVertex | gputypes.BufferUsageCopyDst},
		{Label: "alloc-frame-ib", Size: 256, Usage: gputypes.BufferUsageIndex | gputypes.BufferUsageCopyDst},
		{Label: "alloc-frame-ub", Size: 64, Usage: gputypes.BufferUsageUniform | gputypes.BufferUsageCopyDst},
		{Label: "alloc-frame-sb", Size: 512, Usage: gputypes.BufferUsageStorage | gputypes.BufferUsageCopyDst},
	}
	const frames = 16
	frameAllocs := testing.AllocsPerRun(3, func() {
		for i := 0; i < frames; i++ {
			var created [4]*wgpu.Buffer
			for j, desc := range buffers {
				buf, err := dev.CreateBuffer(desc)
				if err != nil {
					t.Fatalf("CreateBuffer(%d): %v", j, err)
				}
				created[j] = buf
			}
			bg1, err := dev.CreateBindGroup(bgDesc)
			if err != nil {
				t.Fatalf("CreateBindGroup(1): %v", err)
			}
			bg2, err := dev.CreateBindGroup(bgDesc)
			if err != nil {
				t.Fatalf("CreateBindGroup(2): %v", err)
			}
			for _, buf := range created {
				buf.Release()
			}
			bg1.Release()
			bg2.Release()
		}
		waitIdle()
	}) / frames
	if frameAllocs > 98.5 {
		t.Fatalf("FrameBatch allocations = %.2f/frame, budget 98.5/frame", frameAllocs)
	}
}

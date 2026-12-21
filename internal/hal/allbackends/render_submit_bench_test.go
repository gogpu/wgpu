// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !android && !(js && wasm) && !rust

package allbackends_test

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
	"github.com/gogpu/wgpu/wgputest"
)

// Each pass samples the last target into the other texture. In particular,
// a texture read by one pass becomes a color attachment in the next.
type sampleChain struct {
	pipeline *wgpu.RenderPipeline
	textures [2]*wgpu.Texture
	groups   [2]*wgpu.BindGroup
	targets  [2]wgpu.RenderPassDescriptor
}

func newSampleChain(t testing.TB, d *wgpu.Device) *sampleChain {
	t.Helper()
	layout := newBindGroupLayout(t, d, gputypes.BindGroupLayoutEntry{
		Binding: 0, Visibility: wgpu.ShaderStageFragment,
		Texture: &gputypes.TextureBindingLayout{SampleType: gputypes.TextureSampleTypeFloat, ViewDimension: gputypes.TextureViewDimension2D},
	})
	c := &sampleChain{pipeline: newSamplePipeline(t, d, sampleWGSL, layout)}
	for i := range c.textures {
		tex, view := newUsageTexture(t, d, wgpu.TextureUsageRenderAttachment|wgpu.TextureUsageTextureBinding|wgpu.TextureUsageCopySrc)
		c.textures[i] = tex
		c.groups[i] = newBindGroup(t, d, layout, wgpu.BindGroupEntry{Binding: 0, TextureView: view})
		c.targets[i].ColorAttachments = []wgpu.RenderPassColorAttachment{{
			View: view, LoadOp: gputypes.LoadOpClear, StoreOp: gputypes.StoreOpStore,
		}}
	}
	return c
}

func (c *sampleChain) seed(t testing.TB, enc *wgpu.CommandEncoder, index int, color gputypes.Color) {
	t.Helper()
	desc := c.targets[index].ColorAttachments[0]
	desc.ClearValue = color
	pass, err := enc.BeginRenderPass(&wgpu.RenderPassDescriptor{ColorAttachments: []wgpu.RenderPassColorAttachment{desc}})
	if err != nil {
		t.Fatal(err)
	}
	if err = pass.End(); err != nil {
		t.Fatal(err)
	}
}

func (c *sampleChain) encode(t testing.TB, enc *wgpu.CommandEncoder, first, count int) int {
	src := first
	for range count {
		dst := 1 - src
		pass, err := enc.BeginRenderPass(&c.targets[dst])
		if err != nil {
			t.Fatalf("BeginRenderPass: %v", err)
		}
		pass.SetPipeline(c.pipeline)
		pass.SetBindGroup(0, c.groups[src], nil)
		pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
		if err = pass.End(); err != nil {
			t.Fatalf("End: %v", err)
		}
		src = dst
	}
	return src
}

// TestRenderSubmitReuse checks the same transitions as BenchmarkRenderSubmit.
// Alternate the initial color so reusing a stale attachment or binding fails.
func TestRenderSubmitReuse(t *testing.T) {
	forEachBackendAdapter(t, 0, func(t *testing.T, _ overrideBackend, d *wgpu.Device) {
		c := newSampleChain(t, d)
		staging := newPublicBuffer(t, d, 256*usageTargetSize, wgpu.BufferUsageCopyDst|wgpu.BufferUsageMapRead)
		for i := range 6 {
			color, want := gputypes.Color{R: 1, A: 1}, [4]byte{255, 0, 0, 255}
			if i%2 == 1 {
				color, want = gputypes.Color{G: 1, A: 1}, [4]byte{0, 255, 0, 255}
			}
			enc := newEncoder(t, d)
			c.seed(t, enc, i%2, color)
			dst := c.encode(t, enc, i%2, 1+i%3)
			copyUsageTarget(enc, c.textures[dst], staging)
			submit(t, d, enc)
			checkTargetPixel(t, d, c.textures[dst], staging, want)
		}
	})
}

// BenchmarkRenderSubmit measures one offscreen encode, submit and retirement.
// Four submissions share one GPU wait. Pipeline creation, readback and window
// presentation are excluded. Noop isolates the frontend without a GPU.
func BenchmarkRenderSubmit(b *testing.B) {
	benchmarkRenderBackends(b, benchmarkSampleChain)
}

// BenchmarkRenderRecord isolates three passes of command recording from
// queue submission and GPU waits. Release discards the finished commands.
func BenchmarkRenderRecord(b *testing.B) {
	benchmarkRenderBackends(b, func(b *testing.B, d *wgpu.Device) {
		c := newSampleChain(b, d)
		b.ReportAllocs()
		for b.Loop() {
			enc := newEncoder(b, d)
			c.encode(b, enc, 0, 3)
			cmd, err := enc.Finish()
			if err != nil {
				b.Fatal(err)
			}
			cmd.Release()
		}
	})
}

func benchmarkRenderBackends(b *testing.B, run func(*testing.B, *wgpu.Device)) {
	b.Run("noop", func(b *testing.B) {
		d, _, cleanup, err := wgputest.NewNoopDevice()
		if err != nil {
			b.Fatal(err)
		}
		b.Cleanup(cleanup)
		run(b, d)
	})
	for _, api := range []struct {
		name backendName
		mask gputypes.Backends
		kind gputypes.Backend
	}{
		{backendDX12, gputypes.BackendsDX12, gputypes.BackendDX12},
		{backendVulkan, gputypes.BackendsVulkan, gputypes.BackendVulkan},
	} {
		b.Run(string(api.name), func(b *testing.B) {
			inst, err := wgpu.CreateInstance(&wgpu.InstanceDescriptor{Backends: api.mask})
			if err != nil {
				b.Skipf("CreateInstance: %v", err)
			}
			b.Cleanup(inst.Release)
			a, err := inst.RequestAdapter(&wgpu.RequestAdapterOptions{PowerPreference: gputypes.PowerPreferenceHighPerformance})
			if err != nil {
				b.Skipf("RequestAdapter: %v", err)
			}
			b.Cleanup(a.Release)
			info := a.Info()
			if info.Backend != api.kind || info.DeviceType == gputypes.DeviceTypeCPU {
				b.Skipf("hardware adapter unavailable (got %s)", info.Name)
			}
			b.Logf("adapter: %s (%v)", info.Name, info.Backend)
			d, err := a.RequestDevice(nil)
			if err != nil {
				b.Fatal(err)
			}
			b.Cleanup(d.Release)
			run(b, d)
		})
	}
}

func benchmarkSampleChain(b *testing.B, d *wgpu.Device) {
	c := newSampleChain(b, d)
	for _, tc := range []struct {
		name  string
		count int
	}{{"one", 1}, {"three", 3}} {
		b.Run(tc.name, func(b *testing.B) {
			wait := func() {
				if err := d.WaitIdle(); err != nil {
					b.Fatal(err)
				}
			}
			enc := newEncoder(b, d)
			c.seed(b, enc, 0, gputypes.Color{G: 1, A: 1})
			submit(b, d, enc)
			wait()

			// Warm both directions and retire the first batch before timing.
			const batch = 4
			run := func(i int) {
				enc := newEncoder(b, d)
				c.encode(b, enc, i%2, tc.count)
				submit(b, d, enc)
				if i%batch == batch-1 {
					wait()
				}
			}
			for i := range batch {
				run(i)
			}
			b.ReportAllocs()
			n := 0
			for b.Loop() {
				run(n)
				n++
			}
			if n%batch != 0 {
				wait()
			}
		})
	}
}

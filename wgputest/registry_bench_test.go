//go:build !rust && !(js && wasm)

package wgputest

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
)

func benchNoopDevice(b *testing.B) *wgpu.Device {
	b.Helper()
	dev, _, cleanup, err := NewNoopDevice()
	if err != nil {
		b.Fatalf("NewNoopDevice: %v", err)
	}
	b.Cleanup(cleanup)
	return dev
}

func waitIdleBench(b *testing.B, dev *wgpu.Device) {
	b.Helper()
	if err := dev.WaitIdle(); err != nil {
		b.Fatalf("WaitIdle: %v", err)
	}
}

func BenchmarkRegistryBufferCreateRelease(b *testing.B) {
	dev := benchNoopDevice(b)
	desc := &wgpu.BufferDescriptor{
		Label: "bench-buffer", Size: 256,
		Usage: gputypes.BufferUsageVertex | gputypes.BufferUsageCopyDst,
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		buf, err := dev.CreateBuffer(desc)
		if err != nil {
			b.Fatalf("CreateBuffer: %v", err)
		}
		buf.Release()
	}
	b.StopTimer()
	waitIdleBench(b, dev)
}

func BenchmarkRegistryTextureViewCreateRelease(b *testing.B) {
	dev := benchNoopDevice(b)
	tex, err := dev.CreateTexture(&wgpu.TextureDescriptor{
		Label:  "bench-texture",
		Size:   wgpu.Extent3D{Width: 64, Height: 64, DepthOrArrayLayers: 1},
		Format: gputypes.TextureFormatRGBA8Unorm,
		Usage:  gputypes.TextureUsageTextureBinding | gputypes.TextureUsageRenderAttachment,
	})
	if err != nil {
		b.Fatalf("CreateTexture: %v", err)
	}
	b.Cleanup(tex.Release)
	viewDesc := &wgpu.TextureViewDescriptor{Label: "bench-view"}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		view, err := dev.CreateTextureView(tex, viewDesc)
		if err != nil {
			b.Fatalf("CreateTextureView: %v", err)
		}
		view.Release()
		if i%64 == 63 {
			waitIdleBench(b, dev)
		}
	}
	b.StopTimer()
	waitIdleBench(b, dev)
}

func BenchmarkRegistryBindGroupCreateRelease(b *testing.B) {
	dev := benchNoopDevice(b)
	layout, err := dev.CreateBindGroupLayout(&wgpu.BindGroupLayoutDescriptor{Label: "bench-bgl"})
	if err != nil {
		b.Fatalf("CreateBindGroupLayout: %v", err)
	}
	b.Cleanup(layout.Release)
	desc := &wgpu.BindGroupDescriptor{Label: "bench-bg", Layout: layout}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		bg, err := dev.CreateBindGroup(desc)
		if err != nil {
			b.Fatalf("CreateBindGroup: %v", err)
		}
		bg.Release()
		if i%64 == 63 {
			waitIdleBench(b, dev)
		}
	}
	b.StopTimer()
	waitIdleBench(b, dev)
}

func BenchmarkRegistryBufferCreateReleaseParallel(b *testing.B) {
	dev := benchNoopDevice(b)
	desc := &wgpu.BufferDescriptor{
		Label: "bench-buffer-parallel", Size: 256,
		Usage: gputypes.BufferUsageVertex | gputypes.BufferUsageCopyDst,
	}
	b.ReportAllocs()
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			buf, err := dev.CreateBuffer(desc)
			if err != nil {
				b.Fatalf("CreateBuffer: %v", err)
			}
			buf.Release()
		}
	})
	b.StopTimer()
	waitIdleBench(b, dev)
}

// BenchmarkRegistryFrameBatch models gg's per-frame transient resources
// (ADR-018): four stream/instance buffers and two bind groups created and
// released each frame, with the frame's WaitIdle every 64th iteration.
func BenchmarkRegistryFrameBatch(b *testing.B) {
	dev := benchNoopDevice(b)
	layout, err := dev.CreateBindGroupLayout(&wgpu.BindGroupLayoutDescriptor{Label: "bench-frame-bgl"})
	if err != nil {
		b.Fatalf("CreateBindGroupLayout: %v", err)
	}
	b.Cleanup(layout.Release)
	buffers := [4]*wgpu.BufferDescriptor{
		{Label: "bench-frame-vb", Size: 1024, Usage: gputypes.BufferUsageVertex | gputypes.BufferUsageCopyDst},
		{Label: "bench-frame-ib", Size: 256, Usage: gputypes.BufferUsageIndex | gputypes.BufferUsageCopyDst},
		{Label: "bench-frame-ub", Size: 64, Usage: gputypes.BufferUsageUniform | gputypes.BufferUsageCopyDst},
		{Label: "bench-frame-sb", Size: 512, Usage: gputypes.BufferUsageStorage | gputypes.BufferUsageCopyDst},
	}
	bgDesc := &wgpu.BindGroupDescriptor{Label: "bench-frame-bg", Layout: layout}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		var created [4]*wgpu.Buffer
		for j, desc := range buffers {
			buf, err := dev.CreateBuffer(desc)
			if err != nil {
				b.Fatalf("CreateBuffer(%d): %v", j, err)
			}
			created[j] = buf
		}
		bg1, err := dev.CreateBindGroup(bgDesc)
		if err != nil {
			b.Fatalf("CreateBindGroup(1): %v", err)
		}
		bg2, err := dev.CreateBindGroup(bgDesc)
		if err != nil {
			b.Fatalf("CreateBindGroup(2): %v", err)
		}
		for _, buf := range created {
			buf.Release()
		}
		bg1.Release()
		bg2.Release()
		if i%64 == 63 {
			waitIdleBench(b, dev)
		}
	}
	b.StopTimer()
	waitIdleBench(b, dev)
}

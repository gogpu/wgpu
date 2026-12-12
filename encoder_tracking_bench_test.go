//go:build !rust && !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package wgpu

import (
	"fmt"
	"runtime"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/core"
	"github.com/gogpu/wgpu/internal/device"
	"github.com/gogpu/wgpu/internal/encoder"
	"github.com/gogpu/wgpu/internal/hal"
	"github.com/gogpu/wgpu/internal/hal/noop"
	"github.com/gogpu/wgpu/internal/pendingwrites"
)

// benchDispatchesPerPass is how many dispatches one encoded compute pass of
// BenchmarkComputeDispatch records.
const benchDispatchesPerPass = 100

// benchComputeIndex keeps the submission index live so the compiler cannot
// discard the measured work.
var benchComputeIndex uint64

// BenchmarkComputeDispatch measures one frame of compute work through the
// public API on the noop backend: a command encoder, a compute pass of 100
// dispatches with a read-write storage buffer bound (so every dispatch after
// the first needs a barrier), Finish and Submit.
//
// Each dispatch is its own WebGPU usage scope, so the per-dispatch cost of
// building that scope and applying it to the command buffer's tracker is
// multiplied by 100 here. The oldBuffers variants keep that many buffers
// alive before the bound buffer is created, so its tracker index is high:
// work proportional to the largest tracker index rather than to the
// resources a dispatch uses shows up as a gap between the variants.
func BenchmarkComputeDispatch(b *testing.B) {
	for _, oldBuffers := range []int{0, 4096} {
		b.Run(fmt.Sprintf("oldBuffers=%d", oldBuffers), func(b *testing.B) {
			benchmarkComputeDispatch(b, oldBuffers)
		})
	}
}

func benchmarkComputeDispatch(b *testing.B, oldBuffers int) {
	b.ReportAllocs()

	dev := newNoopComputeDevice(b)

	var err error
	old := make([]*Buffer, oldBuffers)
	for i := range old {
		old[i], err = dev.CreateBuffer(&BufferDescriptor{Size: 16, Usage: gputypes.BufferUsageStorage})
		if err != nil {
			b.Fatalf("CreateBuffer(old %d): %v", i, err)
		}
	}
	defer func() {
		for _, buffer := range old {
			buffer.Release()
		}
	}()

	shader, err := dev.CreateShaderModule(&ShaderModuleDescriptor{WGSL: `
@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3<u32>) { out[id.x] = id.x; }`})
	if err != nil {
		b.Fatalf("CreateShaderModule: %v", err)
	}
	defer shader.Release()

	bgl, err := dev.CreateBindGroupLayout(&BindGroupLayoutDescriptor{
		Entries: []gputypes.BindGroupLayoutEntry{{
			Binding:    0,
			Visibility: gputypes.ShaderStageCompute,
			Buffer:     &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeStorage},
		}},
	})
	if err != nil {
		b.Fatalf("CreateBindGroupLayout: %v", err)
	}
	defer bgl.Release()

	layout, err := dev.CreatePipelineLayout(&PipelineLayoutDescriptor{
		BindGroupLayouts: []*BindGroupLayout{bgl},
	})
	if err != nil {
		b.Fatalf("CreatePipelineLayout: %v", err)
	}
	defer layout.Release()

	pipeline, err := dev.CreateComputePipeline(&ComputePipelineDescriptor{
		Layout: layout, Module: shader, EntryPoint: "main",
	})
	if err != nil {
		b.Fatalf("CreateComputePipeline: %v", err)
	}
	defer pipeline.Release()

	storage, err := dev.CreateBuffer(&BufferDescriptor{Size: 256, Usage: gputypes.BufferUsageStorage})
	if err != nil {
		b.Fatalf("CreateBuffer(storage): %v", err)
	}
	defer storage.Release()

	group, err := dev.CreateBindGroup(&BindGroupDescriptor{
		Layout:  bgl,
		Entries: []BindGroupEntry{{Binding: 0, Buffer: storage, Size: 256}},
	})
	if err != nil {
		b.Fatalf("CreateBindGroup: %v", err)
	}
	defer group.Release()

	queue := dev.Queue()

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		enc, err := dev.CreateCommandEncoder(nil)
		if err != nil {
			b.Fatalf("CreateCommandEncoder: %v", err)
		}
		pass, err := enc.BeginComputePass(nil)
		if err != nil {
			b.Fatalf("BeginComputePass: %v", err)
		}
		pass.SetPipeline(pipeline)
		pass.SetBindGroup(0, group, nil)
		for range benchDispatchesPerPass {
			pass.Dispatch(1, 1, 1)
		}
		if err := pass.End(); err != nil {
			b.Fatalf("End: %v", err)
		}
		cmd, err := enc.Finish()
		if err != nil {
			b.Fatalf("Finish: %v", err)
		}
		index, err := queue.Submit(cmd)
		if err != nil {
			b.Fatalf("Submit: %v", err)
		}
		benchComputeIndex = index
	}
	b.StopTimer()
	runtime.KeepAlive(old)
}

// newNoopComputeDevice builds a noop device the way newDeviceFromHAL does,
// but its core adapter carries the noop adapter's downlevel capabilities, so
// compute pipelines can be created (newDeviceFromHAL leaves them empty).
func newNoopComputeDevice(b *testing.B) *Device {
	b.Helper()
	instance, err := noop.NewBackend().CreateInstance(&hal.InstanceDescriptor{})
	if err != nil {
		b.Fatalf("CreateInstance(noop): %v", err)
	}
	adapters := instance.EnumerateAdapters(nil)
	if len(adapters) != 1 {
		instance.Destroy()
		b.Fatalf("noop adapters: got %d, want 1", len(adapters))
	}
	caps := adapters[0].Capabilities
	open, err := adapters[0].Adapter.Open(0, caps.Limits)
	if err != nil {
		instance.Destroy()
		b.Fatalf("Open(noop): %v", err)
	}
	coreAdapter := &core.Adapter{Limits: caps.Limits, DownlevelCapabilities: caps.DownlevelCapabilities}
	coreDevice := core.NewDevice(open.Device, coreAdapter, 0, caps.Limits, "bench-noop")
	pool := encoder.NewPool(open.Device)
	q := newQueue(open.Queue, pendingwrites.New(open.Device, open.Queue, pool, coreDevice.Tracker()))
	coreDevice.SetAssociatedQueue(&core.Queue{Label: "bench-noop Queue"})
	dev := &Device{impl: device.New(coreDevice, q.impl, pool), queue: q}
	q.impl.SetDevice(dev.impl)
	b.Cleanup(func() {
		dev.Release()
		adapters[0].Adapter.Destroy()
		instance.Destroy()
	})
	return dev
}

// benchTexture keeps a created texture live so the compiler cannot discard
// the measured work.
var benchTexture *Texture

// BenchmarkTextureCreateRelease measures creating a small texture and one
// view of it, then releasing both, on the noop backend. Release goes through
// the deferred destruction path (core.DestroyTextureDeferred), which frees
// the texture's tracker index with its HAL texture.
func BenchmarkTextureCreateRelease(b *testing.B) {
	b.ReportAllocs()
	dev := newNoopComputeDevice(b)
	queue := dev.Queue()
	desc := &TextureDescriptor{
		Size:          Extent3D{Width: 16, Height: 16, DepthOrArrayLayers: 1},
		MipLevelCount: 1,
		SampleCount:   1,
		Dimension:     gputypes.TextureDimension2D,
		Format:        gputypes.TextureFormatRGBA8Unorm,
		Usage:         gputypes.TextureUsageTextureBinding,
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		texture, err := dev.CreateTexture(desc)
		if err != nil {
			b.Fatalf("CreateTexture: %v", err)
		}
		view, err := dev.CreateTextureView(texture, nil)
		if err != nil {
			b.Fatalf("CreateTextureView: %v", err)
		}
		benchTexture = texture
		view.Release()
		texture.Release()
		if i%1024 == 1023 {
			// Release defers destruction to the next submission's triage;
			// drain it so the tracker indices are reused.
			b.StopTimer()
			if _, err := queue.Submit(); err != nil {
				b.Fatalf("Submit: %v", err)
			}
			b.StartTimer()
		}
	}
}

// BenchmarkEncoderSubmit measures the fixed cost of one empty frame through
// the public API on the noop backend: CreateCommandEncoder, Finish and
// Submit, so per-encoder setup (trackers, maps) shows in allocs/op.
func BenchmarkEncoderSubmit(b *testing.B) {
	b.ReportAllocs()
	dev := newNoopComputeDevice(b)
	queue := dev.Queue()

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		enc, err := dev.CreateCommandEncoder(nil)
		if err != nil {
			b.Fatalf("CreateCommandEncoder: %v", err)
		}
		cmd, err := enc.Finish()
		if err != nil {
			b.Fatalf("Finish: %v", err)
		}
		index, err := queue.Submit(cmd)
		if err != nil {
			b.Fatalf("Submit: %v", err)
		}
		benchComputeIndex = index
	}
}

// BenchmarkEncoderFinishParallel records a small command buffer (one buffer
// copy) and finishes it from GOMAXPROCS goroutines on one noop device, the
// shape of multi-threaded command recording. Locks taken on every Finish
// that other recording goroutines also take show up as contention here.
func BenchmarkEncoderFinishParallel(b *testing.B) {
	b.ReportAllocs()
	dev := newNoopComputeDevice(b)
	usage := gputypes.BufferUsageCopySrc | gputypes.BufferUsageCopyDst
	src, err := dev.CreateBuffer(&BufferDescriptor{Size: 256, Usage: usage})
	if err != nil {
		b.Fatalf("CreateBuffer: %v", err)
	}
	defer src.Release()
	dst, err := dev.CreateBuffer(&BufferDescriptor{Size: 256, Usage: usage})
	if err != nil {
		b.Fatalf("CreateBuffer: %v", err)
	}
	defer dst.Release()

	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			enc, err := dev.CreateCommandEncoder(nil)
			if err != nil {
				b.Errorf("CreateCommandEncoder: %v", err)
				return
			}
			enc.CopyBufferToBuffer(src, 0, dst, 0, 256)
			cmd, err := enc.Finish()
			if err != nil {
				b.Errorf("Finish: %v", err)
				return
			}
			_ = cmd
		}
	})
}

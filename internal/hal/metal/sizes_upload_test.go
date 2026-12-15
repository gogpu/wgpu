// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build darwin && !(js && wasm)

package metal

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/naga/ir"
	"github.com/gogpu/wgpu/internal/hal"
)

// sizesUploadTestWGSL puts two compute entry points in one module that share
// a pipeline layout: query reads the runtime-sized array's length (naga gives
// it `_buffer_sizes`), none touches only the fixed-size array. Only query may
// upload sizes (#484).
const sizesUploadTestWGSL = `
@group(0) @binding(0) var<storage, read_write> rt: array<u32>;
@group(0) @binding(1) var<storage, read_write> fixed: array<u32, 4>;

@compute @workgroup_size(1)
fn query() {
    fixed[0] = arrayLength(&rt);
}

@compute @workgroup_size(1)
fn none() {
    fixed[0] = 2u;
}
`

// newSizesUploadTestDevice opens the system Metal device with the shader
// compilation options the OS selects; compiling a pipeline needs them.
func newSizesUploadTestDevice(t *testing.T) (*Device, *Queue) {
	t.Helper()
	if err := Init(); err != nil {
		t.Fatalf("Init failed: %v", err)
	}
	rawDevice := CreateSystemDefaultDevice()
	if rawDevice == 0 {
		skipWithoutMetal(t, "no Metal device available")
	}
	t.Cleanup(func() { Release(rawDevice) })

	device, err := newDevice(&Adapter{raw: rawDevice, compileOptions: systemShaderCompileOptions()})
	if err != nil {
		t.Fatalf("newDevice failed: %v", err)
	}
	t.Cleanup(device.Destroy)
	queue := &Queue{device: device, commandQueue: device.commandQueue}
	device.queue = queue
	return device, queue
}

// TestMetalSizesUploadSkippedPerEntryPoint exercises #484 on a Metal device:
// two entry points share one module, the pipeline for the entry point that
// uses no runtime-sized array carries no sizes binding, its dispatch uploads
// nothing, and both dispatches produce the expected values. The query entry
// point reads arrayLength(&rt), so its sizes upload must still work: a 16-byte
// binding of u32 has 4 elements.
func TestMetalSizesUploadSkippedPerEntryPoint(t *testing.T) {
	device, queue := newSizesUploadTestDevice(t)

	bgl, err := device.CreateBindGroupLayout(&hal.BindGroupLayoutDescriptor{
		Entries: []gputypes.BindGroupLayoutEntry{
			{Binding: 0, Visibility: gputypes.ShaderStageCompute, Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeStorage}},
			{Binding: 1, Visibility: gputypes.ShaderStageCompute, Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeStorage}},
		},
	})
	if err != nil {
		t.Fatalf("CreateBindGroupLayout failed: %v", err)
	}
	t.Cleanup(bgl.Destroy)

	plRaw, err := device.CreatePipelineLayout(&hal.PipelineLayoutDescriptor{
		BindGroupLayouts: []hal.BindGroupLayout{bgl},
	})
	if err != nil {
		t.Fatalf("CreatePipelineLayout failed: %v", err)
	}
	t.Cleanup(plRaw.Destroy)
	layout := plRaw.(*PipelineLayout)

	module, err := device.CreateShaderModule(&hal.ShaderModuleDescriptor{
		Source: hal.ShaderSource{WGSL: sizesUploadTestWGSL},
	})
	if err != nil {
		t.Fatalf("CreateShaderModule failed: %v", err)
	}
	t.Cleanup(module.Destroy)

	newPipeline := func(entryPoint string) *ComputePipeline {
		t.Helper()
		raw, pipeErr := device.CreateComputePipeline(&hal.ComputePipelineDescriptor{
			Layout:  plRaw,
			Compute: hal.ComputeState{Module: module, EntryPoint: entryPoint},
		})
		if pipeErr != nil {
			t.Fatalf("CreateComputePipeline(%s) failed: %v", entryPoint, pipeErr)
		}
		t.Cleanup(raw.Destroy)
		return raw.(*ComputePipeline)
	}
	queryPipe := newPipeline("query")
	nonePipe := newPipeline("none")

	// Static contract: sizes only where the entry point uses them. Without
	// the per-entry-point guard, nonePipe would carry the module's list too.
	wantSlot := layout.stage(pipelineStage(ir.StageCompute)).SizesSlot
	if wantSlot < 0 {
		t.Fatal("pipeline layout reserved no sizes slot")
	}
	if len(queryPipe.sizesBindings) != 1 || queryPipe.sizesSlot != wantSlot {
		t.Errorf("query pipeline sizes = %v at slot %d, want one binding at slot %d",
			queryPipe.sizesBindings, queryPipe.sizesSlot, wantSlot)
	}
	if len(nonePipe.sizesBindings) != 0 || nonePipe.sizesSlot != 0 {
		t.Errorf("none pipeline sizes = %v at slot %d, want an empty list and slot 0",
			nonePipe.sizesBindings, nonePipe.sizesSlot)
	}

	createStorageBuffer := func(label string) *Buffer {
		t.Helper()
		raw, bufErr := device.CreateBuffer(&hal.BufferDescriptor{
			Label: label,
			Size:  16, // 4 x u32
			Usage: gputypes.BufferUsageStorage | gputypes.BufferUsageCopyDst | gputypes.BufferUsageCopySrc,
		})
		if bufErr != nil {
			t.Fatalf("CreateBuffer(%s) failed: %v", label, bufErr)
		}
		t.Cleanup(raw.Destroy)
		return raw.(*Buffer)
	}
	rtBuf := createStorageBuffer("sizes-rt")
	fixedBuf := createStorageBuffer("sizes-fixed")

	bg, err := device.CreateBindGroup(&hal.BindGroupDescriptor{
		Layout: bgl,
		Entries: []gputypes.BindGroupEntry{
			{Binding: 0, Resource: gputypes.BufferBinding{Buffer: rtBuf.NativeHandle()}},
			{Binding: 1, Resource: gputypes.BufferBinding{Buffer: fixedBuf.NativeHandle()}},
		},
	})
	if err != nil {
		t.Fatalf("CreateBindGroup failed: %v", err)
	}
	t.Cleanup(bg.Destroy)

	dispatch := func(pipeline hal.ComputePipeline) {
		t.Helper()
		encRaw, encErr := device.CreateCommandEncoder(&hal.CommandEncoderDescriptor{})
		if encErr != nil {
			t.Fatalf("CreateCommandEncoder failed: %v", encErr)
		}
		enc := encRaw.(*CommandEncoder)
		t.Cleanup(enc.Destroy)
		if err := enc.BeginEncoding("sizes-upload"); err != nil {
			t.Fatalf("BeginEncoding failed: %v", err)
		}
		pass := enc.BeginComputePass(nil)
		if pass == nil {
			enc.DiscardEncoding()
			t.Fatal("BeginComputePass returned nil")
		}
		pass.SetPipeline(pipeline)
		pass.SetBindGroup(0, bg, nil)
		pass.Dispatch(1, 1, 1)
		pass.End()
		cb, cbErr := enc.EndEncoding()
		if cbErr != nil {
			t.Fatalf("EndEncoding failed: %v", cbErr)
		}
		t.Cleanup(cb.Destroy)
		if _, subErr := queue.Submit([]hal.CommandBuffer{cb}); subErr != nil {
			t.Fatalf("Submit failed: %v", subErr)
		}
		if idleErr := device.WaitIdle(); idleErr != nil {
			t.Fatalf("WaitIdle failed: %v", idleErr)
		}
	}

	contents := fixedBuf.Contents()
	if contents == nil {
		t.Fatal("fixed buffer has no CPU-visible contents")
	}
	fixed0 := (*uint32)(contents)

	*fixed0 = 0
	dispatch(nonePipe)
	if got := *fixed0; got != 2 {
		t.Errorf("after dispatching none: fixed[0] = %d, want 2", got)
	}

	*fixed0 = 0
	dispatch(queryPipe)
	if got := *fixed0; got != 4 {
		t.Errorf("after dispatching query: fixed[0] = %d, want 4 (arrayLength of a 16-byte u32 binding)", got)
	}
}

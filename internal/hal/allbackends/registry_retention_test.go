//go:build !android && !(js && wasm) && !rust

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package allbackends_test

import (
	"runtime"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
)

// TestSoftwareBufferReleaseDoesNotRetainHeap is the end-to-end guard for
// P1-CORE-046 / #460 signature A. It reproduces the reporter's loop on the
// software backend through the public API: a fresh 4 KiB buffer per frame,
// released eight frames later in a ring, with an empty command encoder
// submitted every frame.
//
// Before the fix a released buffer stayed reachable from the software HAL
// device's registry, so live heap grew by the buffer's data plus its object
// (~4.1 KB/frame, no plateau). The per-frame growth must now stay near zero;
// the threshold is generous (1.5 KiB/frame) so allocator noise cannot flake
// the test while the old leak (4.1 KB/frame) still fails it by a wide margin.
func TestSoftwareBufferReleaseDoesNotRetainHeap(t *testing.T) {
	instance, err := wgpu.CreateInstance(&wgpu.InstanceDescriptor{Backends: gputypes.BackendsSoftware})
	if err != nil {
		t.Fatalf("CreateInstance(software): %v", err)
	}
	defer instance.Release()

	adapter, err := instance.RequestAdapter(nil)
	if err != nil {
		t.Fatalf("RequestAdapter: %v", err)
	}
	defer adapter.Release()

	device, err := adapter.RequestDevice(nil)
	if err != nil {
		t.Fatalf("RequestDevice: %v", err)
	}
	defer device.Release()
	queue := device.Queue()

	const (
		frames   = 1300
		warmup   = 300
		bufSize  = 4096
		ringSize = 8
	)
	var ring [ringSize]*wgpu.Buffer

	measure := func() uint64 {
		runtime.GC()
		runtime.GC()
		var m runtime.MemStats
		runtime.ReadMemStats(&m)
		return m.HeapAlloc
	}

	var warmHeap uint64
	for i := 1; i <= frames; i++ {
		b, err := device.CreateBuffer(&wgpu.BufferDescriptor{
			Size:  bufSize,
			Usage: wgpu.BufferUsageCopySrc | wgpu.BufferUsageCopyDst,
		})
		if err != nil {
			t.Fatalf("frame %d: CreateBuffer: %v", i, err)
		}
		if old := ring[i%ringSize]; old != nil {
			old.Release()
		}
		ring[i%ringSize] = b

		enc, err := device.CreateCommandEncoder(nil)
		if err != nil {
			t.Fatalf("frame %d: CreateCommandEncoder: %v", i, err)
		}
		cb, err := enc.Finish()
		if err != nil {
			t.Fatalf("frame %d: Finish: %v", i, err)
		}
		if _, err := queue.Submit(cb); err != nil {
			t.Fatalf("frame %d: Submit: %v", i, err)
		}

		if i == warmup {
			warmHeap = measure()
		}
	}

	endHeap := measure()
	growth := (float64(endHeap) - float64(warmHeap)) / float64(frames-warmup)
	t.Logf("heap growth %.0f B/frame over %d frames (warm=%d end=%d)", growth, frames-warmup, warmHeap, endHeap)

	const limit = 1536 // bytes/frame; the pre-fix leak measured ~4.1 KiB/frame
	if growth > limit {
		t.Fatalf("released buffers retain %.0f B/frame of live heap; want < %d B/frame "+
			"(P1-CORE-046: the software HAL device registry keeps destroyed buffers)", growth, limit)
	}
}

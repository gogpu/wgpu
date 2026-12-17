//go:build !rust && !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package wgpu_test

import (
	"sync"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
	"github.com/gogpu/wgpu/wgputest"
)

// TestConcurrentEncodersReuseTrackers records, finishes and submits command
// buffers from several goroutines at once on one device. Submitted command
// buffers return their usage trackers to a shared pool that the next
// encoders take from; under -race this checks the hand-off, and every
// submission must still validate (a tracker carrying another command
// buffer's uses would show up as a wrong barrier or a failed submit).
func TestConcurrentEncodersReuseTrackers(t *testing.T) {
	device, queue, cleanup, err := wgputest.NewNoopDevice()
	if err != nil {
		t.Skipf("noop device: %v", err)
	}
	defer cleanup()

	const goroutines, frames = 4, 50
	var wg sync.WaitGroup
	errs := make(chan error, goroutines)
	buffers := make([]*wgpu.Buffer, 0, 2*goroutines)
	defer func() {
		for _, buffer := range buffers {
			buffer.Release()
		}
	}()
	for g := range goroutines {
		src, err := device.CreateBuffer(&wgpu.BufferDescriptor{Size: 256, Usage: gputypes.BufferUsageCopySrc | gputypes.BufferUsageCopyDst})
		if err != nil {
			t.Fatalf("CreateBuffer: %v", err)
		}
		buffers = append(buffers, src)
		dst, err := device.CreateBuffer(&wgpu.BufferDescriptor{Size: 256, Usage: gputypes.BufferUsageCopySrc | gputypes.BufferUsageCopyDst})
		if err != nil {
			t.Fatalf("CreateBuffer: %v", err)
		}
		buffers = append(buffers, dst)
		wg.Add(1)
		go func() {
			defer wg.Done()
			for f := range frames {
				encoder, err := device.CreateCommandEncoder(nil)
				if err != nil {
					errs <- err
					return
				}
				// Alternate directions so each frame needs a barrier.
				if (f+g)%2 == 0 {
					encoder.CopyBufferToBuffer(src, 0, dst, 0, 256)
					encoder.CopyBufferToBuffer(dst, 0, src, 0, 256)
				} else {
					encoder.CopyBufferToBuffer(dst, 0, src, 0, 256)
				}
				cmd, err := encoder.Finish()
				if err != nil {
					errs <- err
					return
				}
				if _, err := queue.Submit(cmd); err != nil {
					errs <- err
					return
				}
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
}

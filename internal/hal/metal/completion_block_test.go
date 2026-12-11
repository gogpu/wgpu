// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build darwin && !(js && wasm)

package metal

import (
	"sync/atomic"
	"testing"
	"time"
)

// TestCompletionBlocksForgetTheirPointer attaches the three completed-handler
// blocks that Submit, WriteBuffer and WriteTexture create (staging release,
// frame completion, GPU completion tracking) to one command buffer, commits it,
// and checks that each block's blockPtrToID entry is gone once its callback has
// fired. Each submit creates these blocks, so an entry left behind is a leak
// that grows with every frame rendered (#470).
func TestCompletionBlocksForgetTheirPointer(t *testing.T) {
	if err := Init(); err != nil {
		t.Fatalf("Init failed: %v", err)
	}
	device := CreateSystemDefaultDevice()
	if device == 0 {
		skipWithoutMetal(t, "no Metal device available")
	}
	defer Release(device)

	pool := NewAutoreleasePool()
	defer pool.Drain()

	queue := MsgSend(device, Sel("newCommandQueue"))
	if queue == 0 {
		t.Fatal("newCommandQueue returned nil")
	}
	defer Release(queue)

	var completed atomic.Uint64
	semaphore := make(chan struct{}, 1)
	blocks := []struct {
		name string
		ptr  uintptr
	}{
		{"completed handler", newCompletedHandlerBlock(0)},
		{"frame completion", newFrameCompletionBlock(semaphore)},
		{"GPU completion tracking", newGPUCompletionBlock(&completed, 1)},
	}
	ids := make([]uint64, len(blocks))
	for i, b := range blocks {
		if b.ptr == 0 {
			t.Fatalf("%s: block support unavailable", b.name)
		}
		id, ok := blockPtrToID.Load(b.ptr)
		if !ok {
			t.Fatalf("%s: block pointer not registered", b.name)
		}
		ids[i] = id.(uint64)
	}

	cmdBuffer := MsgSend(queue, Sel("commandBuffer"))
	if cmdBuffer == 0 {
		t.Fatal("commandBuffer returned nil")
	}
	for _, b := range blocks {
		_ = MsgSend(cmdBuffer, Sel("addCompletedHandler:"), b.ptr)
	}
	_ = MsgSend(cmdBuffer, Sel("commit"))
	_ = MsgSend(cmdBuffer, Sel("waitUntilCompleted"))

	// The handlers run on a Metal thread and may still be running after
	// waitUntilCompleted returns. Each one unpins its block after it looks up
	// and forgets the block pointer, so an unpinned block has finished with it.
	deadline := time.Now().Add(5 * time.Second)
	for i, b := range blocks {
		for {
			if _, pinned := blockPinRegistry.Load(ids[i]); !pinned {
				break
			}
			if time.Now().After(deadline) {
				t.Fatalf("%s: callback did not fire within 5s", b.name)
			}
			time.Sleep(time.Millisecond)
		}
		if _, ok := blockPtrToID.Load(b.ptr); ok {
			t.Errorf("%s: blockPtrToID still holds the block pointer after the callback fired", b.name)
		}
	}

	// The callbacks did their work too. Both effects follow the unpin, so
	// wait for them as well.
	select {
	case <-semaphore:
	case <-time.After(time.Until(deadline)):
		t.Error("frame completion did not signal the semaphore")
	}
	for completed.Load() != 1 {
		if time.Now().After(deadline) {
			t.Fatalf("GPU completion tracking stored %d, want 1", completed.Load())
		}
		time.Sleep(time.Millisecond)
	}
}

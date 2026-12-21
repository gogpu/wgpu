//go:build !rust && !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package queue

import (
	"testing"

	"github.com/gogpu/wgpu/internal/encoder"
)

// TestPostSubmitReleasesCommandBufferTrackers pins the second half of the
// tracker hand-off: once Submit has merged a command buffer's usage trackers
// into the device trackers, the spent command buffer keeps none. A submitted
// command buffer cannot be resubmitted (VAL-A6), so nothing reads them again; a
// retained submitted handle must not pin the two per-frame trackers
// (P1-CORE-046).
func TestPostSubmitReleasesCommandBufferTrackers(t *testing.T) {
	_, device := newTestHost(t, false)
	enc, err := device.CreateCommandEncoder("trackers")
	if err != nil {
		t.Fatalf("CreateCommandEncoder: %v", err)
	}
	coreBuf, err := enc.Finish()
	if err != nil {
		t.Fatalf("Finish: %v", err)
	}
	if coreBuf.TextureScope() == nil || coreBuf.BufferScope() == nil {
		t.Fatal("precondition: the finished command buffer has no usage trackers")
	}

	// A nil device keeps MarkSubmitted from reaching a recordings registry;
	// postSubmit's destroy-queue lookup then answers nil, so the test exercises
	// exactly the tracker release.
	cb := encoder.NewTestCommandBuffer(coreBuf, nil)
	q := New(nil, nil)
	q.postSubmit(1, []*encoder.CommandBuffer{cb})

	if !cb.IsSubmitted() {
		t.Fatal("precondition: postSubmit did not mark the command buffer submitted")
	}
	if cb.Core().TextureScope() != nil || cb.Core().BufferScope() != nil {
		t.Fatal("postSubmit left the usage trackers attached: a retained submitted command buffer pins both trackers")
	}
}

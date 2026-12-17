//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package core

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/core/track"
)

// TestCoreCommandEncoderFinishReleasesMutable pins the tracker hand-off at
// Finish: the finished command buffer owns the encoding-time usage trackers (a
// command buffer needs them to inject submit-time barriers), and the finished
// encoder keeps none. A finished encoder can never record again — every entry
// point checks its status first — so a retained finished encoder must not pin
// the two trackers (P1-CORE-046).
func TestCoreCommandEncoderFinishReleasesMutable(t *testing.T) {
	halDevice := &mockHALDevice{}
	device := NewDevice(halDevice, &Adapter{}, gputypes.Features(0), gputypes.DefaultLimits(), "TestDevice")

	enc, err := device.CreateCommandEncoder("trackers")
	if err != nil {
		t.Fatalf("CreateCommandEncoder: %v", err)
	}
	if enc.Mutable() == nil {
		t.Fatal("precondition: the recording encoder has no mutable state")
	}

	cmdBuf, err := enc.Finish()
	if err != nil {
		t.Fatalf("Finish: %v", err)
	}

	if enc.Mutable() != nil {
		t.Fatal("Finish left the encoder's tracker state attached: a retained finished encoder pins both usage trackers")
	}
	if cmdBuf.TextureScope() == nil || cmdBuf.BufferScope() == nil {
		t.Fatal("the finished command buffer did not receive the trackers: Finish must move them, not drop them")
	}
}

// TestReleaseTrackersRecyclesEmptyTrackers pins the tracker pool: the
// trackers a submitted command buffer releases are emptied before a later
// encoder can receive them, ReleaseTrackers is idempotent, and the released
// command buffer answers nil for both trackers.
func TestReleaseTrackersRecyclesEmptyTrackers(t *testing.T) {
	halDevice := &mockHALDevice{}
	device := NewDevice(halDevice, &Adapter{}, gputypes.Features(0), gputypes.DefaultLimits(), "TestDevice")

	const high = 4096
	for range 4 {
		enc, err := device.CreateCommandEncoder("pooled")
		if err != nil {
			t.Fatalf("CreateCommandEncoder: %v", err)
		}
		textures, buffers := enc.Mutable().TextureScope(), enc.Mutable().BufferScope()
		if !textures.IsEmpty() || !buffers.IsEmpty() || buffers.IsUsed(high) || textures.IsUsed(high) {
			t.Fatal("a new encoder received a tracker holding an earlier command buffer's uses")
		}
		buffers.SetSingle(high, track.BufferUsesStorageWrite)
		textures.AppendSingle(nil, high, track.TextureSelector{}, track.TextureUsesColorTarget)

		cmdBuf, err := enc.Finish()
		if err != nil {
			t.Fatalf("Finish: %v", err)
		}
		cmdBuf.ReleaseTrackers()
		cmdBuf.ReleaseTrackers()
		if cmdBuf.TextureScope() != nil || cmdBuf.BufferScope() != nil {
			t.Fatal("a released command buffer still exposes its trackers")
		}
		if !textures.IsEmpty() || !buffers.IsEmpty() {
			t.Fatal("ReleaseTrackers returned trackers to the pool without emptying them")
		}
	}
}

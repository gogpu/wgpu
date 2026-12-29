//go:build !rust && !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package queue

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/core"
	"github.com/gogpu/wgpu/internal/encoder"
	"github.com/gogpu/wgpu/internal/hal"
)

// testHALBuffer is a HAL buffer the fixture never calls through.
type testHALBuffer struct {
	hal.Buffer
	id int
}

// destroyCountingDevice is the test HAL device, counting the buffers it
// destroys.
type destroyCountingDevice struct {
	testHALDevice
	destroyed *[]hal.Buffer
}

func (d destroyCountingDevice) DestroyBuffer(b hal.Buffer) {
	*d.destroyed = append(*d.destroyed, b)
}

// TestPostSubmitFreesTempBuffersAfterCompletion pins the release of an
// acceleration structure build's temporary buffers (its scratch and instance
// staging buffers): Submit defers them to the submission's completion, then
// they are destroyed. They live in the command buffer's encoding state, which
// postSubmit also drops with the trackers (P1-CORE-046); taken after that drop,
// they were never destroyed, and every build leaked its scratch buffer.
func TestPostSubmitFreesTempBuffersAfterCompletion(t *testing.T) {
	var destroyed []hal.Buffer
	raw := destroyCountingDevice{destroyed: &destroyed}
	device := core.NewDevice(raw, nil, 0, gputypes.Limits{}, "temp-buffers")
	t.Cleanup(device.Destroy)
	host := &testHost{core: device, raw: raw}

	coreEnc, err := device.CreateCommandEncoder("build")
	if err != nil {
		t.Fatalf("CreateCommandEncoder: %v", err)
	}
	coreCB, err := coreEnc.Finish()
	if err != nil {
		t.Fatalf("Finish: %v", err)
	}
	scratch, staging := testHALBuffer{id: 1}, testHALBuffer{id: 2}
	coreCB.AddTempBufferForTest(scratch)
	coreCB.AddTempBufferForTest(staging)
	cb := encoder.NewTestCommandBuffer(coreCB, nil)

	halQ := &testHALQueue{}
	q := New(halQ, nil)
	q.SetDevice(host)
	q.postSubmit(1, []*encoder.CommandBuffer{cb})
	if len(destroyed) != 0 {
		t.Fatalf("%d temporary buffers destroyed before the submission completed", len(destroyed))
	}

	halQ.completed = 1
	device.DestroyQueueRef().Triage(halQ.PollCompleted())
	if len(destroyed) != 2 || destroyed[0] != hal.Buffer(scratch) || destroyed[1] != hal.Buffer(staging) {
		t.Errorf("destroyed %v after the submission completed, want the scratch and staging buffers", destroyed)
	}
}

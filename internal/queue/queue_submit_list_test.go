//go:build !rust && !(js && wasm)

package queue

import (
	"testing"

	"github.com/gogpu/wgpu/internal/core"
	"github.com/gogpu/wgpu/internal/encoder"
	"github.com/gogpu/wgpu/internal/hal"
)

// recordingSubmitQueue is a HAL queue that copies each list Submit hands it,
// so a test can check what was submitted after the queue reused the list.
type recordingSubmitQueue struct {
	testHALQueue
	lists [][]hal.CommandBuffer
}

func (q *recordingSubmitQueue) Submit(list []hal.CommandBuffer) (uint64, error) {
	q.lists = append(q.lists, append([]hal.CommandBuffer(nil), list...))
	return q.testHALQueue.Submit(list)
}

// finishEmpty finishes an empty command buffer the queue under test can submit.
// It has no device host: the fixture host has no recordings registry for
// MarkSubmitted to leave.
func finishEmpty(t *testing.T, device *core.Device, label string) *encoder.CommandBuffer {
	t.Helper()
	coreEnc, err := device.CreateCommandEncoder(label)
	if err != nil {
		t.Fatalf("CreateCommandEncoder: %v", err)
	}
	coreCB, err := coreEnc.Finish()
	if err != nil {
		t.Fatalf("Finish: %v", err)
	}
	return encoder.NewTestCommandBuffer(coreCB, nil)
}

// TestSubmitReusesClearedList checks the HAL submit list the queue keeps
// between Submits: each Submit hands the HAL exactly its own command buffers,
// the list's backing array is reused, and no command buffer stays referenced
// from it once Submit returns.
func TestSubmitReusesClearedList(t *testing.T) {
	host, device := newTestHost(t, false)
	halQ := &recordingSubmitQueue{}
	q := New(halQ, nil)
	q.SetDevice(host)

	cb1 := finishEmpty(t, device, "cb1")
	cb2 := finishEmpty(t, device, "cb2")
	want1 := append(cb1.HALBufferList(), cb2.HALBufferList()...)
	if _, err := q.submitLocked([]*encoder.CommandBuffer{cb1, cb2}); err != nil {
		t.Fatalf("first submit: %v", err)
	}
	if len(q.submitList) != 0 {
		t.Fatalf("kept submit list has length %d after Submit, want 0", len(q.submitList))
	}
	backing := q.submitList[:cap(q.submitList)]
	for i, cb := range backing {
		if cb != nil {
			t.Errorf("kept submit list still references a command buffer at %d after Submit", i)
		}
	}

	cb3 := finishEmpty(t, device, "cb3")
	want2 := cb3.HALBufferList()
	if _, err := q.submitLocked([]*encoder.CommandBuffer{cb3}); err != nil {
		t.Fatalf("second submit: %v", err)
	}
	if &q.submitList[:1][0] != &backing[0] {
		t.Error("second Submit allocated a new list instead of reusing the kept one")
	}

	if len(halQ.lists) != 2 {
		t.Fatalf("HAL saw %d submits, want 2", len(halQ.lists))
	}
	for i, want := range [][]hal.CommandBuffer{want1, want2} {
		got := halQ.lists[i]
		if len(got) != len(want) {
			t.Fatalf("submit %d: HAL got %d command buffers, want %d", i+1, len(got), len(want))
		}
		for j := range want {
			if got[j] != want[j] {
				t.Errorf("submit %d: command buffer %d differs from the one submitted", i+1, j)
			}
		}
	}
}

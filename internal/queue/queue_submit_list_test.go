//go:build !rust && !(js && wasm)

package queue

import (
	"errors"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/core"
	"github.com/gogpu/wgpu/internal/core/track"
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

// errAcquireBarrierEncoder is what failingAcquirePool answers for every
// Acquire.
var errAcquireBarrierEncoder = errors.New("test pool: no barrier encoder")

// failingAcquirePool is an encoder pool that cannot hand out an encoder, so a
// command buffer that needs barriers fails barrier injection.
type failingAcquirePool struct{}

var _ core.HalEncoderPool = failingAcquirePool{}

func (failingAcquirePool) Acquire() (hal.CommandEncoder, error) { return nil, errAcquireBarrierEncoder }
func (failingAcquirePool) Release(hal.CommandEncoder)           {}
func (failingAcquirePool) Retire(hal.CommandEncoder)            {}

// TestSubmitBarrierInjectionErrorRecyclesList checks the barrier-injection
// error path of the kept submit list: Submit reports the error without
// reaching the HAL, the list it had begun filling is cleared, and the next
// Submit reuses it.
func TestSubmitBarrierInjectionErrorRecyclesList(t *testing.T) {
	raw := testHALDevice{}
	device := core.NewDevice(raw, nil, 0, gputypes.Limits{}, "submit-list-error")
	t.Cleanup(device.Destroy)
	host := &testHost{core: device, raw: raw, pool: failingAcquirePool{}}
	halQ := &recordingSubmitQueue{}
	q := New(halQ, nil)
	q.SetDevice(host)

	tex := newTestTrackedTexture(t, device, host, "submit-list-error")
	device.Tracker().InsertTexture(tex.CoreTexture().TrackingData().Index(), track.TextureUsesResource)

	// The first command buffer needs no barrier and lands in the list; the
	// second moves the texture to a color target, so injecting its barrier
	// asks the pool for an encoder and fails.
	clean := finishEmpty(t, device, "clean")
	needsBarrier := finishWithTextureUse(t, device, host, "needs-barrier", tex, track.TextureUsesColorTarget)

	_, err := q.submitLocked([]*encoder.CommandBuffer{clean, needsBarrier})
	if !errors.Is(err, errAcquireBarrierEncoder) {
		t.Fatalf("Submit = %v, want the barrier encoder error", err)
	}
	if len(halQ.lists) != 0 {
		t.Fatalf("HAL saw %d submits after a failed barrier injection, want 0", len(halQ.lists))
	}
	if len(q.submitList) != 0 {
		t.Fatalf("kept submit list has length %d after the failed Submit, want 0", len(q.submitList))
	}
	backing := q.submitList[:cap(q.submitList)]
	if len(backing) == 0 {
		t.Fatal("the failed Submit did not hand its list back for reuse")
	}
	for i, cb := range backing {
		if cb != nil {
			t.Errorf("kept submit list still references a command buffer at %d after the failed Submit", i)
		}
	}
	if len(q.transits) != 0 {
		t.Errorf("transits after the failed Submit = %d, want 0", len(q.transits))
	}

	next := finishEmpty(t, device, "next")
	if _, err := q.submitLocked([]*encoder.CommandBuffer{next}); err != nil {
		t.Fatalf("Submit after the failed one: %v", err)
	}
	if &q.submitList[:1][0] != &backing[0] {
		t.Error("the Submit after the failed one allocated a new list instead of reusing the kept one")
	}
	if len(halQ.lists) != 1 || len(halQ.lists[0]) != 1 || halQ.lists[0][0] != next.HALBufferList()[0] {
		t.Errorf("HAL submits after recovery = %v, want just the next command buffer", halQ.lists)
	}
}

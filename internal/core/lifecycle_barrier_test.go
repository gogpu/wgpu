//go:build !(js && wasm)

package core

import (
	"reflect"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gogpu/gputypes"
)

// barrierHALDevice records the HAL call order for the direct-core in-flight
// destroy barrier test.
type barrierHALDevice struct {
	mockHALDevice
	mu     sync.Mutex
	events []string
}

func (d *barrierHALDevice) record(event string) {
	d.mu.Lock()
	d.events = append(d.events, event)
	d.mu.Unlock()
}

func (d *barrierHALDevice) eventList() []string {
	d.mu.Lock()
	defer d.mu.Unlock()
	return append([]string(nil), d.events...)
}

func (d *barrierHALDevice) Destroy() { d.record("destroy-device") }

type blockingChildDestroyer struct {
	halDev  *barrierHALDevice
	entered chan struct{}
	release chan struct{}
	calls   atomic.Int32
}

func (b *blockingChildDestroyer) DestroyChildHAL() {
	b.calls.Add(1)
	close(b.entered)
	<-b.release
	b.halDev.record("destroy-child")
}

// TestDirectCoreDestroyWaitsForInFlightDestroy isolates the direct
// core.Device.Destroy barrier with a child claimed Destroying whose HAL call
// is still running: the sweep must wait for the child destroy to finish and
// destroy the HAL device only after it.
func TestDirectCoreDestroyWaitsForInFlightDestroy(t *testing.T) {
	halDev := &barrierHALDevice{}
	device := NewDevice(halDev, &Adapter{}, 0, gputypes.Limits{}, "direct-inflight")
	if !device.BeginChildCreation() {
		t.Fatal("BeginChildCreation = false on an open device")
	}
	destroyer := &blockingChildDestroyer{
		halDev:  halDev,
		entered: make(chan struct{}),
		release: make(chan struct{}),
	}
	settle := &atomic.Bool{}
	handle, ok := device.CommitChildCreation(ChildKindBuffer, "paused-child", settle, destroyer)
	if !ok || !handle.IsValid() {
		t.Fatalf("CommitChildCreation = (%v, %v), want a valid handle", handle, ok)
	}

	childDone := make(chan bool, 1)
	go func() {
		childDone <- device.DestroyChild(handle, false, 0, "Buffer")
	}()
	<-destroyer.entered

	sweepDone := make(chan struct{})
	go func() {
		defer close(sweepDone)
		device.Destroy()
	}()

	// Wait until Destroy entered Closing and reached the in-flight wait.
	deadline := time.Now().Add(5 * time.Second)
	for {
		device.lifecycle.mu.Lock()
		state := device.lifecycle.state
		device.lifecycle.mu.Unlock()
		if state == lifecycleClosing {
			break
		}
		if time.Now().After(deadline) {
			close(destroyer.release)
			t.Fatal("Device.Destroy never entered Closing")
		}
		time.Sleep(time.Millisecond)
	}
	select {
	case <-sweepDone:
		close(destroyer.release)
		t.Fatal("Device.Destroy completed while a claimed child destroy was still in flight")
	default:
	}
	if got := halDev.eventList(); len(got) != 0 {
		close(destroyer.release)
		t.Fatalf("HAL calls while the child destroy was in flight: %v", got)
	}

	close(destroyer.release)
	if claimed := <-childDone; !claimed {
		t.Error("DestroyChild did not claim the registered child")
	}
	<-sweepDone

	if got, want := destroyer.calls.Load(), int32(1); got != want {
		t.Fatalf("child destroy calls = %d, want %d", got, want)
	}
	want := []string{"destroy-child", "destroy-device"}
	if got := halDev.eventList(); !reflect.DeepEqual(got, want) {
		t.Fatalf("HAL events = %v, want %v", got, want)
	}
	if !settle.Load() {
		t.Fatal("claim did not settle the child released flag")
	}
}

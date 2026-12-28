//go:build !(js && wasm)

package core

import "sync"

// lifecycleState is the device's lifecycle for child creation and teardown.
type lifecycleState uint8

const (
	// lifecycleOpen accepts new child creations.
	lifecycleOpen lifecycleState = iota
	// lifecycleClosing rejects new creations and lets in-flight creations
	// finish rejecting their HAL objects before the device is torn down.
	lifecycleClosing
	// lifecycleClosed is set after the HAL device has been destroyed.
	lifecycleClosed
)

// deviceLifecycle coordinates child creation with device teardown. It lives
// behind a pointer on Device so value copies of the legacy ID-based API share
// it; nil means a device built by the legacy API with no HAL lifecycle.
//
// All state transitions happen under mu. cond broadcasts every change of
// creationInflight or state, so a closing device can wait for in-flight
// creations to finish without polling.
type deviceLifecycle struct {
	mu               sync.Mutex
	cond             *sync.Cond
	state            lifecycleState
	creationInflight int
}

func newDeviceLifecycle() *deviceLifecycle {
	l := &deviceLifecycle{}
	l.cond = sync.NewCond(&l.mu)
	return l
}

// BeginChildCreation enters the device's creation barrier before a child HAL
// creation. It returns false when the device is closing or closed and never
// increments the in-flight count in that case. Every successful call must be
// paired with either CommitChildCreation or EndChildCreation.
func (d *Device) BeginChildCreation() bool {
	l := d.lifecycle
	if l == nil {
		return true
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.state != lifecycleOpen {
		return false
	}
	l.creationInflight++
	return true
}

// CommitChildCreation completes a creation whose HAL object exists. When the
// device is still open it ends the creation and returns true. When the device
// is closing or closed it returns false and leaves the creation in flight:
// the caller must destroy the created object (the device stays alive until it
// does) and then call EndChildCreation.
func (d *Device) CommitChildCreation() bool {
	l := d.lifecycle
	if l == nil {
		return true
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.state != lifecycleOpen {
		return false
	}
	l.creationInflight--
	l.cond.Broadcast()
	return true
}

// EndChildCreation ends a creation that produced no accepted child: a HAL
// create failure, or a rejected CommitChildCreation after the caller
// destroyed the created object.
func (d *Device) EndChildCreation() {
	l := d.lifecycle
	if l == nil {
		return
	}
	l.mu.Lock()
	if l.creationInflight > 0 {
		l.creationInflight--
	}
	l.cond.Broadcast()
	l.mu.Unlock()
}

// markClosing moves the lifecycle to Closing so no new creation is accepted.
func (d *Device) markClosing() {
	l := d.lifecycle
	if l == nil {
		return
	}
	l.mu.Lock()
	if l.state == lifecycleOpen {
		l.state = lifecycleClosing
	}
	l.cond.Broadcast()
	l.mu.Unlock()
}

// markClosed moves the lifecycle to Closed once the HAL device is gone.
func (d *Device) markClosed() {
	l := d.lifecycle
	if l == nil {
		return
	}
	l.mu.Lock()
	l.state = lifecycleClosed
	l.cond.Broadcast()
	l.mu.Unlock()
}

// waitCreations waits until no creation is in flight.
func (d *Device) waitCreations() {
	l := d.lifecycle
	if l == nil {
		return
	}
	l.mu.Lock()
	for l.creationInflight > 0 {
		l.cond.Wait()
	}
	l.mu.Unlock()
}

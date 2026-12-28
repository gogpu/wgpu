//go:build !rust && !(js && wasm)

package device

import (
	"context"
	"errors"
	"log/slog"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/core"
	"github.com/gogpu/wgpu/internal/hal"
	"github.com/gogpu/wgpu/internal/queue"
	"github.com/gogpu/wgpu/internal/resource"
)

// raceHALSampler is the minimal hal.Sampler the race tests create and
// destroy.
type raceHALSampler struct{}

func (raceHALSampler) Destroy()              {}
func (raceHALSampler) NativeHandle() uintptr { return 0 }

// releaseRaceHALDevice is a lockable HAL device double for the creation-vs-
// release races. Unimplemented hal.Device methods panic through the nil
// embedded interface, naming any unexpected HAL call.
type releaseRaceHALDevice struct {
	hal.Device

	mu        sync.Mutex
	events    []string
	destroyed bool
	waitErr   error

	createSamplerEntered chan struct{}
	releaseCreateSampler chan struct{}
	cleanupEntered       chan struct{}
	releaseCleanup       chan struct{}
	waitIdleEntered      chan struct{}
	releaseWaitIdle      chan struct{}

	waitIdleOnce sync.Once
}

func (d *releaseRaceHALDevice) record(event string) {
	d.mu.Lock()
	d.events = append(d.events, event)
	d.mu.Unlock()
}

func (d *releaseRaceHALDevice) eventList() []string {
	d.mu.Lock()
	defer d.mu.Unlock()
	return append([]string(nil), d.events...)
}

func (d *releaseRaceHALDevice) CreateShaderModule(*hal.ShaderModuleDescriptor) (hal.ShaderModule, error) {
	return nil, errors.New("test double: no shader modules")
}

func (d *releaseRaceHALDevice) CreateSampler(*hal.SamplerDescriptor) (hal.Sampler, error) {
	if d.createSamplerEntered != nil {
		d.createSamplerEntered <- struct{}{}
	}
	if d.releaseCreateSampler != nil {
		<-d.releaseCreateSampler
	}
	d.record("create-sampler")
	return raceHALSampler{}, nil
}

func (d *releaseRaceHALDevice) DestroySampler(hal.Sampler) {
	if d.cleanupEntered != nil {
		d.cleanupEntered <- struct{}{}
	}
	if d.releaseCleanup != nil {
		<-d.releaseCleanup
	}
	d.mu.Lock()
	if d.destroyed {
		d.events = append(d.events, "destroy-sampler-after-device-destroy")
	}
	d.events = append(d.events, "destroy-sampler")
	d.mu.Unlock()
}

func (d *releaseRaceHALDevice) WaitIdle() error {
	d.waitIdleOnce.Do(func() {
		if d.waitIdleEntered != nil {
			d.waitIdleEntered <- struct{}{}
		}
		if d.releaseWaitIdle != nil {
			<-d.releaseWaitIdle
		}
		d.record("wait-idle")
	})
	return d.waitErr
}

func (d *releaseRaceHALDevice) Destroy() {
	d.mu.Lock()
	d.destroyed = true
	d.events = append(d.events, "destroy")
	d.mu.Unlock()
}

func newReleaseRaceDevice(halDevice hal.Device) *Device {
	coreDevice := core.NewDevice(halDevice, nil, 0, gputypes.DefaultLimits(), "race-device")
	q := queue.New(&testHALQueue{}, nil)
	d := New(coreDevice, q, nil)
	q.SetDevice(d)
	return d
}

// TestCreateSamplerRacingReleaseIsRejectedAndDestroyed proves that a creation
// that passed the initial released check and is in its HAL call when Release
// begins rejects the result: the just-created HAL object is destroyed on the
// live device and the creation returns ErrReleased.
func TestCreateSamplerRacingReleaseIsRejectedAndDestroyed(t *testing.T) {
	halDevice := &releaseRaceHALDevice{
		createSamplerEntered: make(chan struct{}),
		releaseCreateSampler: make(chan struct{}),
		waitIdleEntered:      make(chan struct{}),
		releaseWaitIdle:      make(chan struct{}),
	}
	d := newReleaseRaceDevice(halDevice)

	type createResult struct {
		sampler *resource.Sampler
		err     error
	}
	created := make(chan createResult, 1)
	go func() {
		s, err := d.CreateSampler(&hal.SamplerDescriptor{Label: "racing"})
		created <- createResult{sampler: s, err: err}
	}()
	<-halDevice.createSamplerEntered

	released := make(chan struct{})
	go func() {
		defer close(released)
		d.Release()
	}()
	<-halDevice.waitIdleEntered

	// Release has marked the device released and is draining; let the HAL
	// creation return now.
	close(halDevice.releaseCreateSampler)
	res := <-created
	close(halDevice.releaseWaitIdle)
	<-released

	if res.sampler != nil {
		t.Fatalf("CreateSampler returned a sampler racing Device.Release; want nil")
	}
	if !errors.Is(res.err, core.ErrReleased) {
		t.Fatalf("CreateSampler error = %v, want core.ErrReleased", res.err)
	}
	events := halDevice.eventList()
	if !containsOrder(events, "destroy-sampler", "destroy") {
		t.Fatalf("HAL events = %v, want the rejected sampler destroyed on the live device before device destroy", events)
	}
	if countEvent(events, "destroy-sampler") != 1 {
		t.Fatalf("destroy-sampler ran %d times, want exactly once (events %v)", countEvent(events, "destroy-sampler"), events)
	}
}

// TestCreateSamplerRejectedWhileCoreDestroyIsClosing covers the core destroy
// path: a creation in flight when core.Device.Destroy enters Closing is
// rejected, its HAL object is destroyed before the HAL device, and
// core.Destroy waits for that cleanup before destroying the device.
func TestCreateSamplerRejectedWhileCoreDestroyIsClosing(t *testing.T) {
	halDevice := &releaseRaceHALDevice{
		createSamplerEntered: make(chan struct{}),
		releaseCreateSampler: make(chan struct{}),
		cleanupEntered:       make(chan struct{}),
		releaseCleanup:       make(chan struct{}),
	}
	d := newReleaseRaceDevice(halDevice)

	type createResult struct {
		sampler *resource.Sampler
		err     error
	}
	created := make(chan createResult, 1)
	go func() {
		s, err := d.CreateSampler(&hal.SamplerDescriptor{Label: "closing"})
		created <- createResult{sampler: s, err: err}
	}()
	<-halDevice.createSamplerEntered

	destroyed := make(chan struct{})
	go func() {
		defer close(destroyed)
		d.core.Destroy()
	}()
	waitUntilInvalid(t, d.core)

	close(halDevice.releaseCreateSampler)
	select {
	case <-halDevice.cleanupEntered:
		// The rejected object's cleanup must complete before the HAL device
		// destroy starts.
		halDevice.mu.Lock()
		alreadyDestroyed := halDevice.destroyed
		halDevice.mu.Unlock()
		if alreadyDestroyed {
			t.Fatal("HAL device was destroyed before the rejected creation's HAL object cleanup completed")
		}
		close(halDevice.releaseCleanup)
	case res := <-created:
		t.Fatalf("CreateSampler returned %v/%v during device close, want ErrReleased after rejected-object cleanup", res.sampler, res.err)
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for the rejected creation cleanup")
	}

	res := <-created
	<-destroyed
	if res.sampler != nil {
		t.Fatalf("CreateSampler returned a sampler while the device was closing; want nil")
	}
	if !errors.Is(res.err, core.ErrReleased) {
		t.Fatalf("CreateSampler error = %v, want core.ErrReleased", res.err)
	}
	events := halDevice.eventList()
	if !containsOrder(events, "destroy-sampler", "destroy") {
		t.Fatalf("HAL events = %v, want rejected sampler destroyed before the device", events)
	}
}

func waitUntilInvalid(t *testing.T, d *core.Device) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for d.IsValid() {
		if time.Now().After(deadline) {
			t.Fatal("timed out waiting for core.Device.Destroy to enter Closing")
		}
		time.Sleep(time.Millisecond)
	}
}

func containsOrder(events []string, first, second string) bool {
	a, b := -1, -1
	for i, e := range events {
		if e == first && a < 0 {
			a = i
		}
		if e == second && b < 0 {
			b = i
		}
	}
	return a >= 0 && b >= 0 && a < b
}

func countEvent(events []string, want string) int {
	n := 0
	for _, e := range events {
		if e == want {
			n++
		}
	}
	return n
}

// releaseLogEntry is the compact form of one captured slog record.
type releaseLogEntry struct {
	level slog.Level
	text  string
}

// releaseLogCapture records every slog record in memory.
type releaseLogCapture struct {
	mu      sync.Mutex
	records []releaseLogEntry
}

func (c *releaseLogCapture) Enabled(context.Context, slog.Level) bool { return true }
func (c *releaseLogCapture) Handle(_ context.Context, r slog.Record) error { //nolint:gocritic // hugeParam: slog.Handler takes the Record by value
	c.mu.Lock()
	c.records = append(c.records, releaseLogEntry{level: r.Level, text: recordText(&r)})
	c.mu.Unlock()
	return nil
}
func (c *releaseLogCapture) WithAttrs([]slog.Attr) slog.Handler { return c }
func (c *releaseLogCapture) WithGroup(string) slog.Handler      { return c }

func (c *releaseLogCapture) snapshot() []releaseLogEntry {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]releaseLogEntry(nil), c.records...)
}

// TestReleaseLogsWaitIdleError proves Release does not swallow a WaitIdle
// failure: it logs it at error level and still tears the HAL device down.
func TestReleaseLogsWaitIdleError(t *testing.T) {
	waitErr := errors.New("vkDeviceWaitIdle: VK_ERROR_DEVICE_LOST")
	halDevice := &releaseRaceHALDevice{waitErr: waitErr}
	d := newReleaseRaceDevice(halDevice)

	capture := &releaseLogCapture{}
	prev := hal.Logger()
	hal.SetLogger(slog.New(capture))
	t.Cleanup(func() { hal.SetLogger(prev) })

	d.Release()

	var sawError bool
	records := capture.snapshot()
	for i := range records {
		if records[i].level >= slog.LevelError && strings.Contains(records[i].text, waitErr.Error()) {
			sawError = true
		}
	}
	if !sawError {
		t.Fatalf("Release logged no error-level record carrying the WaitIdle error %q; records: %v", waitErr, recordTexts(records))
	}
	events := halDevice.eventList()
	if !containsOrder(events, "wait-idle", "destroy") {
		t.Fatalf("HAL events = %v, want the device destroyed after the failed wait", events)
	}
}

func recordText(r *slog.Record) string {
	var b strings.Builder
	b.WriteString(r.Message)
	r.Attrs(func(a slog.Attr) bool {
		b.WriteByte(' ')
		b.WriteString(a.String())
		return true
	})
	return b.String()
}

func recordTexts(records []releaseLogEntry) []string {
	out := make([]string, 0, len(records))
	for i := range records {
		out = append(out, records[i].level.String()+": "+records[i].text)
	}
	return out
}

//go:build !(js && wasm)

package core

import (
	"context"
	"log/slog"
	"strings"
	"sync"
	"testing"

	"github.com/gogpu/wgpu/internal/hal"
)

// dqLogCapture records slog records in memory for the queue state tests.
type dqLogRecord struct {
	level slog.Level
	text  string
}

type dqLogCapture struct {
	mu      sync.Mutex
	records []dqLogRecord
}

func (c *dqLogCapture) Enabled(context.Context, slog.Level) bool { return true }
func (c *dqLogCapture) Handle(_ context.Context, r slog.Record) error { //nolint:gocritic // hugeParam: slog.Handler takes the Record by value
	c.mu.Lock()
	c.records = append(c.records, dqLogRecord{level: r.Level, text: dqRecordText(&r)})
	c.mu.Unlock()
	return nil
}
func (c *dqLogCapture) WithAttrs([]slog.Attr) slog.Handler { return c }
func (c *dqLogCapture) WithGroup(string) slog.Handler      { return c }
func (c *dqLogCapture) snapshot() []dqLogRecord {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]dqLogRecord(nil), c.records...)
}

func dqRecordText(r *slog.Record) string {
	var b strings.Builder
	b.WriteString(r.Message)
	r.Attrs(func(a slog.Attr) bool {
		b.WriteByte(' ')
		b.WriteString(a.String())
		return true
	})
	return b.String()
}

func TestDestroyQueueDrainingFixpointThenClosed(t *testing.T) {
	q := NewDestroyQueue()
	q.SetDraining()

	var order []string
	q.Defer(0, "outer", func() {
		order = append(order, "outer")
		q.Defer(0, "inner", func() { order = append(order, "inner") })
	})
	q.FlushAll()
	if got := len(order); got != 2 || order[0] != "outer" || order[1] != "inner" {
		t.Fatalf("draining fixpoint order = %v, want [outer inner]", order)
	}
	if !q.CloseIfEmpty() {
		t.Fatal("CloseIfEmpty = false after the draining fixpoint emptied the queue")
	}

	// A late Defer after Closed is a protocol violation: the callback never
	// runs and an error is logged (no live HAL object may be dropped).
	capture := &dqLogCapture{}
	prev := hal.Logger()
	hal.SetLogger(slog.New(capture))
	t.Cleanup(func() { hal.SetLogger(prev) })

	ran := false
	q.Defer(0, "late-live-object", func() { ran = true })
	q.FlushAll()
	if ran {
		t.Fatal("a Defer after Closed ran its callback")
	}
	records := capture.snapshot()
	if len(records) != 1 || records[0].level != slog.LevelError {
		t.Fatalf("late Defer logs = %v, want one error record", records)
	}
	if !strings.Contains(records[0].text, "late-live-object") {
		t.Fatalf("late Defer log %q does not name the label", records[0].text)
	}
}

func TestDestroyQueueCloseIfEmptyRequiresDrainingAndEmpty(t *testing.T) {
	q := NewDestroyQueue()
	if q.CloseIfEmpty() {
		t.Fatal("CloseIfEmpty = true on an Open queue")
	}
	q.Defer(0, "pending", func() {})
	q.SetDraining()
	if q.CloseIfEmpty() {
		t.Fatal("CloseIfEmpty = true with a pending destroy")
	}
	q.FlushAll()
	if !q.CloseIfEmpty() {
		t.Fatal("CloseIfEmpty = false once the Draining queue is empty")
	}
}

func TestDestroyQueueCloseIfEmptyWaitForActiveCallback(t *testing.T) {
	q := NewDestroyQueue()
	q.SetDraining()
	entered := make(chan struct{})
	release := make(chan struct{})
	q.Defer(0, "blocking", func() {
		close(entered)
		<-release
	})
	done := make(chan struct{})
	go func() {
		defer close(done)
		q.FlushAll()
	}()
	<-entered

	if q.CloseIfEmpty() {
		close(release)
		<-done
		t.Fatal("CloseIfEmpty = true while a callback is executing")
	}
	close(release)
	<-done
	q.WaitActiveEmpty()
	if !q.CloseIfEmpty() {
		t.Fatal("CloseIfEmpty = false after the callback finished and the queue is empty")
	}
}

// TestDestroyQueueCloseIfEmptyPausedBeforeReentrantDefer pauses the last active
// callback immediately before its re-entrant Defer while the final close is
// driven, then again while the re-entrant entry is pending: CloseIfEmpty must
// refuse both times, the inner callback must run in the draining fixpoint, and
// only then may the queue close.
func TestDestroyQueueCloseIfEmptyPausedBeforeReentrantDefer(t *testing.T) {
	q := NewDestroyQueue()
	q.SetDraining()
	entered := make(chan struct{})
	allowDefer := make(chan struct{})
	deferred := make(chan struct{})
	allowReturn := make(chan struct{})
	innerRan := make(chan struct{})
	q.Defer(0, "outer", func() {
		close(entered)
		<-allowDefer
		q.Defer(0, "inner", func() { close(innerRan) })
		close(deferred)
		<-allowReturn
	})
	flushDone := make(chan struct{})
	go func() {
		defer close(flushDone)
		q.FlushAll()
	}()
	<-entered
	if q.CloseIfEmpty() {
		close(allowDefer)
		close(allowReturn)
		t.Fatal("CloseIfEmpty = true while the last active callback is paused before its re-entrant Defer")
	}
	close(allowDefer)
	<-deferred
	if q.CloseIfEmpty() {
		close(allowReturn)
		t.Fatal("CloseIfEmpty = true while the active callback has queued a re-entrant destroy")
	}
	close(allowReturn)
	<-flushDone
	select {
	case <-innerRan:
	default:
		t.Fatal("re-entrant destroy did not run in the draining fixpoint")
	}
	if !q.CloseIfEmpty() {
		t.Fatal("CloseIfEmpty = false after the fixpoint drained the re-entrant destroy")
	}
}

func TestDestroyQueueTriageAfterCloseIsNoop(t *testing.T) {
	q := NewDestroyQueue()
	q.SetDraining()
	if !q.CloseIfEmpty() {
		t.Fatal("empty Draining queue did not close")
	}
	ran := false
	q.Defer(0, "late", func() { ran = true })
	q.Triage(^uint64(0))
	q.FlushAll()
	if ran {
		t.Fatal("Triage or FlushAll ran a callback after Closed")
	}
}

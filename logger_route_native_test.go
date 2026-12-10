//go:build ((windows && (386 || amd64 || arm64)) || (((linux && !android) || darwin) && (amd64 || arm64)) || (android && arm64)) && !rust && !(js && wasm) && !wgpu_nosoftware

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package wgpu_test

import (
	"bytes"
	"log"
	"log/slog"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
)

// syncBuffer is a bytes.Buffer safe for the cleanup goroutine to write while
// the test reads it.
type syncBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *syncBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *syncBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

// TestGCReleaseWarningUsesSetLogger checks that the warning for a buffer
// collected without Release goes to the logger given to SetLogger, not to
// slog.Default(): SetLogger documents that wgpu produces no log output by
// default, so an application must be able to silence and redirect every
// message through it (#474).
func TestGCReleaseWarningUsesSetLogger(t *testing.T) {
	var global, own syncBuffer
	prevDefault := slog.Default()
	prevLogger := wgpu.Logger()
	// slog.SetDefault with a custom handler also redirects the log package,
	// and setting the default logger back does not undo that, so restore
	// log's writer and flags as well.
	prevWriter, prevFlags := log.Writer(), log.Flags()
	slog.SetDefault(slog.New(slog.NewTextHandler(&global, nil)))
	wgpu.SetLogger(slog.New(slog.NewTextHandler(&own, nil)))
	t.Cleanup(func() {
		slog.SetDefault(prevDefault)
		log.SetOutput(prevWriter)
		log.SetFlags(prevFlags)
		wgpu.SetLogger(prevLogger)
	})

	inst, err := wgpu.CreateInstance(&wgpu.InstanceDescriptor{Backends: gputypes.BackendsSoftware})
	if err != nil {
		t.Fatalf("CreateInstance: %v", err)
	}
	defer inst.Release()
	adapter, err := inst.RequestAdapter(nil)
	if err != nil {
		t.Fatalf("RequestAdapter: %v", err)
	}
	defer adapter.Release()
	device, err := adapter.RequestDevice(nil)
	if err != nil {
		t.Fatalf("RequestDevice: %v", err)
	}
	defer device.Release()

	func() {
		buf, err := device.CreateBuffer(&wgpu.BufferDescriptor{Label: "leaked", Size: 64, Usage: wgpu.BufferUsageCopyDst})
		if err != nil {
			t.Fatalf("CreateBuffer: %v", err)
		}
		_ = buf // dropped without Release
	}()

	const want = "Buffer released by GC"
	deadline := time.Now().Add(5 * time.Second)
	for !strings.Contains(own.String(), want) {
		if time.Now().After(deadline) {
			t.Fatalf("no %q warning through SetLogger's logger within 5s; slog.Default() got %q", want, global.String())
		}
		runtime.GC()
		time.Sleep(10 * time.Millisecond)
	}
	if got := global.String(); strings.Contains(got, "wgpu") {
		t.Errorf("slog.Default() received wgpu output: %q", got)
	}
}

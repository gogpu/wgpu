// Copyright 2025 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build windows && !(js && wasm)

package gles

import (
	"fmt"
	"runtime"
	"sync"

	"github.com/gogpu/wgpu/internal/hal"
	"github.com/gogpu/wgpu/internal/hal/gles/gl"
	"github.com/gogpu/wgpu/internal/hal/gles/wgl"
)

// AdapterContext wraps a GL context with mutex-protected MakeCurrent switching.
// Shared by Instance → Adapter → Device → Queue (all hold *AdapterContext).
//
// The GL context is lazily created on the first Lock() call, ensuring it is
// born on the OS thread that will use it (the render thread). This avoids
// cross-thread WGL issues: creating the context on the main thread and using
// it on the render thread causes wglMakeCurrent failures because WGL binds
// the context to the creating thread.
//
// Follows Rust wgpu-hal/src/gles/wgl.rs AdapterContext (lines 40-94):
//   - lock()         → MakeCurrent to hidden DC
//   - lock_with_dc() → MakeCurrent to user DC
//   - Drop           → UnmakeCurrent
type AdapterContext struct {
	mu       sync.Mutex
	gl       *gl.Context
	hglrc    wgl.HGLRC
	hiddenDC wgl.HDC

	initOnce     sync.Once
	initErr      error
	robustAccess bool // the context has robust buffer access (wgl.CreateRobustContext)
}

// RobustAccess reports whether the GL context was created with robust buffer
// access. False until the context exists (the first Lock).
func (c *AdapterContext) RobustAccess() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.robustAccess
}

// NewAdapterContext creates an AdapterContext with a hidden window DC.
// The GL context is NOT created here — it will be created lazily on the
// first Lock() call, on whatever OS thread that call runs on.
func NewAdapterContext(hiddenDC wgl.HDC) *AdapterContext {
	return &AdapterContext{
		hiddenDC: hiddenDC,
	}
}

// ensureInit creates the GL context and loads GL functions on first call.
// Must be called with the mutex held and LockOSThread active.
func (c *AdapterContext) ensureInit() error {
	c.initOnce.Do(func() {
		hglrc, robust, err := wgl.CreateRobustContext(c.hiddenDC)
		if err != nil {
			c.initErr = fmt.Errorf("wglCreateContext: %w", err)
			return
		}
		c.robustAccess = robust
		hal.Logger().Debug("gles: WGL context", "robustAccess", robust)
		if err := wgl.MakeCurrent(c.hiddenDC, hglrc); err != nil {
			_ = wgl.DeleteContext(hglrc)
			c.initErr = fmt.Errorf("wglMakeCurrent: %w", err)
			return
		}

		glCtx := &gl.Context{}
		if err := glCtx.Load(wgl.GetGLProcAddress); err != nil {
			_ = wgl.MakeCurrent(0, 0)
			_ = wgl.DeleteContext(hglrc)
			c.initErr = fmt.Errorf("GL load: %w", err)
			return
		}

		c.hglrc = hglrc
		c.gl = glCtx

		hal.Logger().Info("gles: GL context created on render thread",
			"hiddenDC", fmt.Sprintf("0x%x", c.hiddenDC),
			"hglrc", fmt.Sprintf("0x%x", hglrc),
			"version", glCtx.GetString(gl.VERSION),
			"renderer", glCtx.GetString(gl.RENDERER))
	})
	return c.initErr
}

// Lock acquires the mutex, pins the goroutine to the current OS thread, and
// makes the GL context current on the hidden window DC.
//
// On first call, lazily creates the GL context on the calling OS thread.
// This ensures the context is born on the render thread — no cross-thread
// WGL issues.
//
// Mirrors Rust AdapterContext::lock() (wgl.rs:62-80).
func (c *AdapterContext) Lock() *gl.Context {
	c.mu.Lock()
	runtime.LockOSThread()

	if err := c.ensureInit(); err != nil {
		hal.Logger().Error("gles: AdapterContext.Lock init failed", "err", err)
		return c.gl
	}

	if err := wgl.MakeCurrent(c.hiddenDC, c.hglrc); err != nil {
		hal.Logger().Error("gles: AdapterContext.Lock MakeCurrent failed",
			"err", err,
			"hiddenDC", fmt.Sprintf("0x%x", c.hiddenDC),
			"hglrc", fmt.Sprintf("0x%x", c.hglrc))
	}
	return c.gl
}

// LockForDC acquires the mutex, pins the goroutine to the current OS thread,
// and makes the GL context current on the specified device context.
//
// Mirrors Rust AdapterContext::lock_with_dc() (wgl.rs:83-94).
func (c *AdapterContext) LockForDC(hdc wgl.HDC) *gl.Context {
	c.mu.Lock()
	runtime.LockOSThread()

	if err := c.ensureInit(); err != nil {
		hal.Logger().Error("gles: AdapterContext.LockForDC init failed", "err", err)
		return c.gl
	}

	if err := wgl.MakeCurrent(hdc, c.hglrc); err != nil {
		hal.Logger().Error("gles: AdapterContext.LockForDC MakeCurrent failed",
			"err", err,
			"hdc", fmt.Sprintf("0x%x", hdc),
			"hglrc", fmt.Sprintf("0x%x", c.hglrc))
	}
	return c.gl
}

// Unlock unmakes the GL context current, unpins the goroutine from the OS
// thread, and releases the mutex.
//
// Guards against double-unmake: only calls wglMakeCurrent(0, 0) if a
// context is actually current on this thread. Matches Rust wgpu-hal
// WglContext::unmake_current() which checks wglGetCurrentContext().is_invalid()
// before unmaking (wgl.rs:128-133).
func (c *AdapterContext) Unlock() {
	if wgl.GetCurrentContext() != 0 {
		if err := wgl.MakeCurrent(0, 0); err != nil {
			hal.Logger().Error("gles: AdapterContext.Unlock UnmakeCurrent failed", "err", err)
		}
	}
	runtime.UnlockOSThread()
	c.mu.Unlock()
}

// GL returns the GL function table.
// Safe to read without Lock; GL calls on the returned context require Lock.
func (c *AdapterContext) GL() *gl.Context {
	return c.gl
}

// HGLRC returns the GL rendering context handle. Zero if not yet initialized.
func (c *AdapterContext) HGLRC() wgl.HGLRC {
	return c.hglrc
}

// Destroy deletes the GL context if it was created.
// Takes the mutex so Destroy cannot race with Lock/Unlock on another goroutine.
//
// Destroy may run on any OS thread (typically the goroutine that calls
// Instance.Release), not the one that created the context. The context is
// therefore made current on the hidden window DC on the destroying thread,
// released, and only then deleted — all while pinned to one OS thread.
// This is the Rust wgpu-hal order: wgl.rs Inner::drop makes the context
// current, drops the GL state and unmakes it (CurrentGuard), then
// WglContext::drop calls wglDeleteContext.
//
// Observed with Intel's GL ICD (igxelpicd64.dll): wglDeleteContext on an OS
// thread other than the one that created the context, without first making
// it current there, crashed with an access violation inside the driver in
// about 30% of runs; with the make-current step it did not crash in 90 runs.
// The likely cause is per-thread driver state that exists only for threads
// that have made a context current. Either way the make-current step is
// required, not cosmetic.
// Must be called before the hidden window (and its DC) is destroyed.
func (c *AdapterContext) Destroy() {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.hglrc == 0 {
		return
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	if err := wgl.MakeCurrent(c.hiddenDC, c.hglrc); err != nil {
		hal.Logger().Warn("gles: AdapterContext.Destroy MakeCurrent failed", "err", err)
	}
	if err := wgl.MakeCurrent(0, 0); err != nil {
		hal.Logger().Warn("gles: AdapterContext.Destroy UnmakeCurrent failed", "err", err)
	}
	if err := wgl.DeleteContext(c.hglrc); err != nil {
		hal.Logger().Error("gles: AdapterContext.Destroy wglDeleteContext failed", "err", err)
	}
	c.hglrc = 0
}

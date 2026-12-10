// Copyright 2025 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build linux && !(js && wasm)

package egl

import (
	"fmt"
	"runtime"
	"strings"
	"unsafe"
)

// Context wraps an EGL rendering context with its display, config, and surface.
type Context struct {
	display      EGLDisplay
	config       EGLConfig
	context      EGLContext
	pbuffer      EGLSurface
	windowKind   WindowKind
	displayOwner *DisplayOwner // owns native display connection (X11); closed after eglTerminate
	robustAccess bool          // created with robust buffer access
}

// ContextConfig holds configuration options for creating an EGL context.
type ContextConfig struct {
	// GLVersionMajor is the major OpenGL version (e.g., 3 for OpenGL 3.3).
	GLVersionMajor int
	// GLVersionMinor is the minor OpenGL version (e.g., 3 for OpenGL 3.3).
	GLVersionMinor int
	// CoreProfile requests a core profile context (vs compatibility).
	CoreProfile bool
	// Debug enables debug context with validation.
	Debug bool
	// GLES requests OpenGL ES instead of desktop OpenGL.
	GLES bool
	// Surfaceless creates a context without a surface (headless rendering).
	Surfaceless bool
	// NativeDisplay is the native display handle to use for EGL display creation.
	// On Wayland: must be the app's wl_display* — passing 0 causes EGL to open
	// a second connection, which makes wl_surface proxies mismatched on configure.
	// On X11: the X11 Display*. Zero uses the default display.
	NativeDisplay uintptr
	// WindowKind selects the native window system explicitly. Nil preserves
	// automatic environment-based detection and keeps ContextConfig's zero value
	// independent of WindowKind's numeric constants.
	WindowKind *WindowKind
}

// DefaultContextConfig returns a sensible default context configuration:
// an OpenGL core profile context of at least 3.3, the newest the driver
// makes (contextVersions).
func DefaultContextConfig() ContextConfig {
	return ContextConfig{
		GLVersionMajor: 3,
		GLVersionMinor: 3,
		CoreProfile:    true,
		Debug:          false,
		GLES:           false,
		Surfaceless:    false,
	}
}

// NewContext creates a new EGL context. An explicit WindowKind selects that
// platform directly; otherwise it detects X11, Wayland, or Surfaceless.
func NewContext(config ContextConfig) (*Context, error) {
	// Get an EGL display for the explicit or detected platform.
	// displayOwner (non-nil for X11) keeps the native display connection alive.
	windowKind := selectWindowKind(config.WindowKind, DetectWindowKind)
	display, windowKind, displayOwner, err := getEGLDisplayForKind(config.NativeDisplay, windowKind)
	if err != nil {
		return nil, fmt.Errorf("failed to get EGL display: %w", err)
	}

	// closeOwner is a helper to close the display owner on error paths.
	closeOwner := func() {
		if displayOwner != nil {
			displayOwner.Close()
		}
	}

	// Initialize EGL. The display registry counts this context as one more
	// user of the EGLDisplay, which other contexts may share; every error
	// path below releases that count instead of terminating the display.
	major, minor, err := acquireDisplay(display)
	if err != nil {
		closeOwner()
		return nil, err
	}
	release := func() {
		releaseDisplay(display)
		closeOwner()
	}

	// Bind OpenGL or OpenGL ES API
	api := OpenGLAPI
	if config.GLES {
		api = OpenGLESAPI
	}
	if BindAPI(api) == False {
		code := GetError()
		release()
		return nil, fmt.Errorf("eglBindAPI failed: error 0x%x", code)
	}

	// Choose EGL frame buffer configuration
	eglConfig, err := chooseEGLConfig(display, config)
	if err != nil {
		release()
		return nil, fmt.Errorf("failed to choose EGL config: %w", err)
	}

	// Create EGL context
	displayExts := QueryString(display, Extensions)
	var eglContext EGLContext
	var robust robustness
	var ctxErr EGLInt
	for _, v := range contextVersions(config) {
		cfg := config
		cfg.GLVersionMajor, cfg.GLVersionMinor = v[0], v[1]
		eglContext, robust, ctxErr = createEGLContext(display, eglConfig, cfg, initialRobustness(major, minor, displayExts), displayExts)
		if eglContext != NoContext {
			break
		}
	}
	if eglContext == NoContext {
		release()
		return nil, fmt.Errorf("eglCreateContext failed: error 0x%x", ctxErr)
	}

	// Surfaceless context: EGL 1.5+ or EGL_KHR_surfaceless_context allows
	// MakeCurrent with EGL_NO_SURFACE. Skip pbuffer creation in that case.
	// Fallback to 1×1 pbuffer for older drivers.
	// Matches Rust wgpu-hal egl.rs:735-758.
	hasSurfaceless := (major > 1 || (major == 1 && minor >= 5))
	if !hasSurfaceless {
		hasSurfaceless = strings.Contains(displayExts, "EGL_KHR_surfaceless_context")
	}

	var pbuffer EGLSurface
	if hasSurfaceless {
		pbuffer = NoSurface
	} else {
		pbuffer = createPbufferSurface(display, eglConfig)
		if pbuffer == NoSurface {
			code := GetError()
			DestroyContext(display, eglContext)
			release()
			return nil, fmt.Errorf("eglCreatePbufferSurface failed and no surfaceless support: error 0x%x", code)
		}
	}

	return &Context{
		display:      display,
		config:       eglConfig,
		context:      eglContext,
		pbuffer:      pbuffer,
		windowKind:   windowKind,
		displayOwner: displayOwner,
		robustAccess: robust != robustnessNone,
	}, nil
}

func selectWindowKind(requested *WindowKind, detect func() WindowKind) WindowKind {
	if requested != nil {
		return *requested
	}
	return detect()
}

// chooseEGLConfig selects an appropriate EGL frame buffer configuration.
func chooseEGLConfig(display EGLDisplay, config ContextConfig) (EGLConfig, error) {
	// Determine renderable type
	var renderableType EGLInt
	if config.GLES {
		switch {
		case config.GLVersionMajor >= 3:
			renderableType = OpenGLES3Bit
		case config.GLVersionMajor >= 2:
			renderableType = OpenGLES2Bit
		default:
			renderableType = OpenGLESBit
		}
	} else {
		renderableType = OpenGLBit
	}

	// Tiered config selection (Rust wgpu-hal egl.rs:218-293).
	// Rust's top tier = WindowBit alone (never combined with PbufferBit).
	// Mesa Wayland EGL does NOT support PbufferBit — any tier requiring it
	// returns 0 configs. WindowBit alone = 48 configs on Mesa Wayland.
	tiers := []EGLInt{
		WindowBit | PbufferBit, // Tier 2: X11/headless (window + pbuffer)
		WindowBit,              // Tier 1: Wayland (no pbuffer support in Mesa)
		PbufferBit,             // Tier 0: surfaceless/CI fallback
	}

	baseAttribs := []EGLInt{
		RenderableType, renderableType,
		RedSize, 8,
		GreenSize, 8,
		BlueSize, 8,
		AlphaSize, 8,
		DepthSize, 24,
		StencilSize, 8,
	}

	for _, surfaceType := range tiers {
		attribs := make([]EGLInt, 0, len(baseAttribs)+3)
		attribs = append(attribs, SurfaceType, surfaceType)
		attribs = append(attribs, baseAttribs...)
		attribs = append(attribs, None)

		var eglConfig EGLConfig
		var numConfigs EGLInt
		if ChooseConfig(display, &attribs[0], &eglConfig, 1, &numConfigs) == False {
			continue
		}
		if numConfigs > 0 {
			return eglConfig, nil
		}
	}

	return 0, fmt.Errorf("no suitable EGL configs found (tried window+pbuffer and pbuffer-only)")
}

// newerCoreVersions are the desktop GL core versions asked for before the
// configured one, newest first: 4.3 is the first with compute shaders and
// storage buffers, which WebGPU needs.
var newerCoreVersions = [][2]int{{4, 6}, {4, 5}, {4, 3}}

// contextVersions returns the GL versions to request, in order. For a desktop
// core profile it starts with the newest versions above the configured one:
// EGL lets a driver return any version compatible with the request, and Mesa
// returns its newest, but NVIDIA returns exactly the version asked for, so a
// 3.3 request got a 3.3 context with GLSL 3.30 and no compute shaders. A
// driver that cannot make a version refuses it (EGL_BAD_MATCH), and the next
// one is tried; the configured version stays the last resort. GLES and
// compatibility requests are made as configured.
func contextVersions(cfg ContextConfig) [][2]int {
	want := [2]int{cfg.GLVersionMajor, cfg.GLVersionMinor}
	if cfg.GLES || !cfg.CoreProfile {
		return [][2]int{want}
	}
	var versions [][2]int
	for _, v := range newerCoreVersions {
		if v[0] > want[0] || v[0] == want[0] && v[1] > want[1] {
			versions = append(versions, v)
		}
	}
	return append(versions, want)
}

// robustness is the robust buffer access request in a context's attributes.
type robustness int

const (
	robustnessNone robustness = iota // no request
	robustnessCore                   // EGL 1.5 EGL_CONTEXT_OPENGL_ROBUST_ACCESS
	robustnessExt                    // EGL_EXT_create_context_robustness
)

// extCreateContextRobustness is the display extension of robustnessExt.
const extCreateContextRobustness = "EGL_EXT_create_context_robustness"

// initialRobustness picks the robust access request to try first: the core
// attribute on EGL 1.5+, else the extension's when the display has it (Rust
// wgpu-hal src/gles/egl.rs, context creation).
func initialRobustness(major, minor EGLInt, displayExts string) robustness {
	switch {
	case major > 1 || major == 1 && minor >= 5:
		return robustnessCore
	case strings.Contains(displayExts, extCreateContextRobustness):
		return robustnessExt
	default:
		return robustnessNone
	}
}

// nextRobustness is the request to retry with after r was refused: the
// extension's attribute when the display has it, else none. Robust context
// creation fails with different errors on different EGL paths, so this runs
// only after EGL_BAD_ATTRIBUTE, EGL_BAD_MATCH or EGL_BAD_CONFIG, as in Rust.
func nextRobustness(r robustness, displayExts string) robustness {
	if r == robustnessCore && strings.Contains(displayExts, extCreateContextRobustness) {
		return robustnessExt
	}
	return robustnessNone
}

// isRobustnessRefusal reports whether an eglCreateContext error may come from
// the robust access request.
func isRobustnessRefusal(code EGLInt) bool {
	return code == BadAttribute || code == BadMatch || code == BadConfig
}

// createEGLContext creates an EGL rendering context with robust buffer access
// where the driver grants it, lowering the request on refusal, and returns the
// request the context was created with, or the EGL error of the last attempt.
// WebGPU requires out-of-bounds buffer accesses to be contained, and naga's
// GLSL output leaves buffer accesses unchecked (as Rust's does), so robust
// access is what contains them.
func createEGLContext(display EGLDisplay, config EGLConfig, cfg ContextConfig, r robustness, displayExts string) (EGLContext, robustness, EGLInt) {
	for {
		attribs := contextAttribs(cfg, r)
		ctx := CreateContext(display, config, NoContext, &attribs[0])
		if ctx != NoContext {
			return ctx, r, Success
		}
		code := GetError()
		if r == robustnessNone || !isRobustnessRefusal(code) {
			return NoContext, r, code
		}
		r = nextRobustness(r, displayExts)
	}
}

// contextAttribs returns the eglCreateContext attribute list for cfg with
// robust access request r, terminated by EGL_NONE.
func contextAttribs(cfg ContextConfig, r robustness) []EGLInt {
	var attribs []EGLInt

	// Set OpenGL version
	attribs = append(attribs,
		ContextMajorVersion, EGLInt(cfg.GLVersionMajor),
		ContextMinorVersion, EGLInt(cfg.GLVersionMinor),
	)

	// Set profile (core vs compatibility) — desktop OpenGL only.
	// EGL_CONTEXT_OPENGL_PROFILE_MASK is invalid for GLES; some drivers reject it.
	if cfg.CoreProfile && !cfg.GLES {
		attribs = append(attribs,
			ContextOpenGLProfileMask, ContextOpenGLCoreProfileBit,
		)
	}

	// Enable debug context if requested
	if cfg.Debug {
		attribs = append(attribs,
			ContextFlagsKHR, ContextOpenGLDebugBitKHR,
		)
	}

	switch r {
	case robustnessCore:
		attribs = append(attribs, ContextOpenGLRobustAccess, EGLInt(True))
	case robustnessExt:
		attribs = append(attribs, ContextOpenGLRobustAccessExt, EGLInt(True))
	}

	// Terminate attribute list
	return append(attribs, None)
}

// RobustAccess reports whether the context was created with robust buffer
// access.
func (c *Context) RobustAccess() bool { return c.robustAccess }

// createPbufferSurface creates a minimal pbuffer surface for the context.
func createPbufferSurface(display EGLDisplay, config EGLConfig) EGLSurface {
	attribs := []EGLInt{
		Width, 16,
		Height, 16,
		None,
	}
	return CreatePbufferSurface(display, config, &attribs[0])
}

// MakeCurrent makes this context current on the pbuffer (headless rendering).
func (c *Context) MakeCurrent() error {
	if MakeCurrent(c.display, c.pbuffer, c.pbuffer, c.context) == False {
		return fmt.Errorf("eglMakeCurrent failed: error 0x%x", GetError())
	}
	return nil
}

// ReleaseCurrent makes no context current on the calling thread. A context
// may be current on one thread only, so one left current on a thread makes
// eglMakeCurrent on any other thread fail with EGL_BAD_ACCESS.
func (c *Context) ReleaseCurrent() error {
	if MakeCurrent(c.display, NoSurface, NoSurface, NoContext) == False {
		return fmt.Errorf("eglMakeCurrent(EGL_NO_CONTEXT) failed: error 0x%x", GetError())
	}
	return nil
}

// MakeCurrentSurface makes this context current on a window surface (for Present).
func (c *Context) MakeCurrentSurface(surface EGLSurface) error {
	if MakeCurrent(c.display, surface, surface, c.context) == False {
		return fmt.Errorf("eglMakeCurrent(surface) failed: error 0x%x", GetError())
	}
	return nil
}

// CreateWindowSurface creates an EGL window surface for presentation.
// The surface shares this context's display and config.
func (c *Context) CreateWindowSurface(nativeWindow uintptr) (EGLSurface, error) {
	attribs := []EGLInt{None}
	surface := CreateWindowSurface(c.display, c.config, EGLNativeWindowType(nativeWindow), &attribs[0])
	if surface == NoSurface {
		return NoSurface, fmt.Errorf("eglCreateWindowSurface failed: error 0x%x", GetError())
	}
	return surface, nil
}

// Display returns the EGL display handle.
func (c *Context) Display() EGLDisplay { return c.display }

// Config returns the EGL config handle.
func (c *Context) Config() EGLConfig { return c.config }

// Destroy releases the context and its associated resources.
// Order matters: the EGL context and pbuffer first, then this context's use of
// the EGLDisplay (terminated with its last user, ADR-077), then the native
// display connection. Closing the native display (e.g. XCloseDisplay) before
// eglTerminate would cause EGL to access a freed connection.
//
// It runs pinned to one OS thread: the unbind and the destroy are calls about
// the calling thread's current context.
func (c *Context) Destroy() {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	if c.context != NoContext {
		// Unbind context first
		_ = MakeCurrent(c.display, NoSurface, NoSurface, NoContext)
		DestroyContext(c.display, c.context)
		c.context = NoContext
	}
	if c.pbuffer != NoSurface {
		DestroySurface(c.display, c.pbuffer)
		c.pbuffer = NoSurface
	}
	if c.display != NoDisplay {
		releaseDisplay(c.display)
		c.display = NoDisplay
	}
	// Close native display connection AFTER eglTerminate.
	// For X11 this calls XCloseDisplay; for other platforms displayOwner is nil.
	if c.displayOwner != nil {
		c.displayOwner.Close()
		c.displayOwner = nil
	}
}

// EGLContext returns the EGL context handle.
func (c *Context) EGLContext() EGLContext {
	return c.context
}

// Pbuffer returns the pbuffer surface.
func (c *Context) Pbuffer() EGLSurface {
	return c.pbuffer
}

// WindowKind returns the detected window system type.
func (c *Context) WindowKind() WindowKind {
	return c.windowKind
}

// GetGLProcAddress returns the address of an OpenGL function.
// It uses eglGetProcAddress to load both core and extension functions.
// Returns unsafe.Pointer for compatibility with goffi-based GL context.
func GetGLProcAddress(name string) unsafe.Pointer {
	//nolint:govet // Converting uintptr (function address) to unsafe.Pointer is required for FFI
	return unsafe.Pointer(GetProcAddress(name))
}

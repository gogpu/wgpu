// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !android && !(js && wasm) && !rust

package allbackends_test

import (
	"reflect"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/core"
	"github.com/gogpu/wgpu/internal/hal"
)

// TestAdapterLimitsSet checks that no adapter leaves a limit at 0 that
// gputypes.DefaultLimits() sets above 0. A backend that writes its adapter
// limits as a literal and misses a field reports 0 for it, and
// Adapter.RequestDevice then refuses every request for that limit's default.
// The Metal adapter missed MaxNonSamplerBindings and refused DefaultLimits()
// on every Mac (#471).
//
// Real hardware may report a limit below the WebGPU default, so this checks
// only for fields left unset. GL adapters are exempt from that check: GLES
// reports 0 on purpose for the compute and storage limits of a context
// without compute shaders or storage buffers (gles/capabilities.go), as Rust
// wgpu-gles does. A WebGPU-compliant adapter of any backend must also accept
// the defaults in full, through the check RequestDevice runs.
func TestAdapterLimitsSet(t *testing.T) {
	defaults := reflect.ValueOf(gputypes.DefaultLimits())
	forEachHALAdapter(t, func(t *testing.T, _ backendName, a *hal.ExposedAdapter, _ *vvlCapture) {
		limits := reflect.ValueOf(a.Capabilities.Limits)
		for i := range defaults.NumField() {
			if a.Info.Backend == gputypes.BackendGL {
				break
			}
			if defaults.Field(i).Uint() != 0 && limits.Field(i).Uint() == 0 {
				t.Errorf("%s (%v) leaves %s at 0 (default %d)",
					a.Info.Name, a.Info.Backend, defaults.Type().Field(i).Name, defaults.Field(i).Uint())
			}
		}
		if a.Capabilities.DownlevelCapabilities.IsWebGPUCompliant() {
			err := core.ValidateDeviceRequest(0, gputypes.DefaultLimits(), a.Features, a.Capabilities.Limits)
			if err != nil {
				t.Errorf("%s (%v) is WebGPU compliant but refuses gputypes.DefaultLimits(): %v",
					a.Info.Name, a.Info.Backend, err)
			}
		}
	})
}

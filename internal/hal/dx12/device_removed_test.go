// Copyright 2025 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build windows && !(js && wasm)

package dx12

import (
	"errors"
	"strings"
	"testing"

	"github.com/gogpu/wgpu/internal/hal"
	"github.com/gogpu/wgpu/internal/hal/dx12/dxgi"
)

// TestDeviceRemovedErrorWrapsBoth checks the error built on device removal:
// errors.Is matches the backend reason and hal.ErrDeviceLost, and the text
// stays one line (errors.Join would insert a newline).
func TestDeviceRemovedErrorWrapsBoth(t *testing.T) {
	reason := errors.New("DXGI_ERROR_DEVICE_REMOVED (0x887A0005)")
	err := deviceRemovedError(42, "CreateRenderPipeline(Grid)", reason)

	if !errors.Is(err, hal.ErrDeviceLost) {
		t.Errorf("errors.Is(err, hal.ErrDeviceLost) = false; err = %v", err)
	}
	if !errors.Is(err, reason) {
		t.Errorf("errors.Is(err, reason) = false; err = %v", err)
	}
	if !strings.Contains(err.Error(), "CreateRenderPipeline(Grid)") {
		t.Errorf("error does not name the operation: %v", err)
	}
	if strings.Contains(err.Error(), "\n") {
		t.Errorf("error text spans lines: %q", err.Error())
	}
}

// TestPresentErrorWrapsDeviceLoss checks a failed present's error: each
// HRESULT dxgi.IsDeviceRemovedError judges a lost device matches
// hal.ErrDeviceLost beside the HRESULT, and any other failure matches its
// HRESULT alone.
func TestPresentErrorWrapsDeviceLoss(t *testing.T) {
	for _, hresult := range []error{
		dxgi.DXGI_ERROR_DEVICE_REMOVED,
		dxgi.DXGI_ERROR_DEVICE_HUNG,
		dxgi.DXGI_ERROR_DEVICE_RESET,
		dxgi.DXGI_ERROR_DRIVER_INTERNAL_ERROR,
	} {
		err := presentError(7, "Present", hresult)
		if !errors.Is(err, hal.ErrDeviceLost) || !errors.Is(err, hresult) {
			t.Errorf("presentError(%v) = %v, not hal.ErrDeviceLost wrapping it", hresult, err)
		}
	}

	err := presentError(7, "Present1", dxgi.DXGI_ERROR_INVALID_CALL)
	if errors.Is(err, hal.ErrDeviceLost) {
		t.Errorf("presentError(DXGI_ERROR_INVALID_CALL) = %v, a device loss", err)
	}
	if !errors.Is(err, dxgi.DXGI_ERROR_INVALID_CALL) || !strings.Contains(err.Error(), "Present1") {
		t.Errorf("presentError(DXGI_ERROR_INVALID_CALL) = %v, not naming the call and wrapping the HRESULT", err)
	}
}

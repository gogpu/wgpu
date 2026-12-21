//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package vulkan

import (
	"testing"

	"github.com/gogpu/wgpu/internal/hal/vulkan/vk"
)

func driverProps(name, info string) vk.PhysicalDeviceDriverProperties {
	var d vk.PhysicalDeviceDriverProperties
	copy(d.DriverName[:], name)
	copy(d.DriverInfo[:], info)
	return d
}

func TestDriverStrings(t *testing.T) {
	v14 := vkMakeVersion(1, 4, 312)
	for _, tc := range []struct {
		name     string
		props    vk.PhysicalDeviceDriverProperties
		ok       bool
		wantName string
		wantInfo string
	}{
		{"nvidia", driverProps("NVIDIA", "580.95.05"), true, "NVIDIA", "580.95.05"},
		{"mesa", driverProps("llvmpipe", "Mesa 26.2.8 (LLVM 21.1.8)"), true, "llvmpipe", "Mesa 26.2.8 (LLVM 21.1.8)"},
		{"not reported", driverProps("ignored", "ignored"), false, "Vulkan", "Vulkan 1.4.312"},
		{"empty strings", driverProps("", ""), true, "Vulkan", "Vulkan 1.4.312"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			name, info := driverStrings(&tc.props, tc.ok, v14)
			if name != tc.wantName || info != tc.wantInfo {
				t.Errorf("driverStrings = %q, %q; want %q, %q", name, info, tc.wantName, tc.wantInfo)
			}
		})
	}
}

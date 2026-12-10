// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !android && !(js && wasm) && !rust

package allbackends_test

import (
	"os"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
)

// TestDrawIndirectCount checks MultiDrawIndirectCount and
// MultiDrawIndexedIndirectCount: each may draw three records but its count
// buffer says two, so the third record (band 0) must not be drawn. Bands 2
// and 3 come from the non-indexed records, 4 and 5 from the indexed ones.
// The Vulkan backend called vkCmdDrawIndirectCount through a Go function
// value made from the driver's code address, which faulted on the first
// call, and passed no stride.
func TestDrawIndirectCount(t *testing.T) {
	required := gputypes.DownlevelFlagsIndirectExecution | gputypes.DownlevelFlagsBaseVertex
	feature := gputypes.Features(gputypes.FeatureMultiDrawIndirectCount)
	// No Test leg of CI has a Vulkan driver, so the Vulkan path runs in the
	// lavapipe job, which sets WGPU_REQUIRE. Every skip below (no adapter, no
	// feature) would let that job pass without a single indirect-count draw,
	// so a run that requires Vulkan fails unless one was checked.
	vulkanChecked := false
	defer func() {
		if !vulkanChecked && (requireSwitch("vulkan") || requireSwitch("vvl")) {
			t.Errorf("no Vulkan device ran the indirect-count draws, but WGPU_REQUIRE=%q requires Vulkan",
				os.Getenv("WGPU_REQUIRE"))
		}
	}()
	forEachBackendAdapterFeatures(t, required, feature, func(t *testing.T, backend backendName, device *wgpu.Device) {
		if !device.Features().ContainsAll(feature) {
			t.Skip("device lacks MultiDrawIndirectCount")
		}
		indirect := newDrawArgsBuffer(t, device, wgpu.BufferUsageIndirect, []uint32{
			// DrawIndirectArgs from byte 0: vertexCount, instanceCount, firstVertex, firstInstance.
			6, 1, 12, 0, // byte 0: band 2
			6, 1, 18, 0, // byte 16: band 3
			6, 1, 0, 0, // byte 32: band 0, past the count
			// DrawIndexedIndirectArgs from byte 48: indexCount, instanceCount, firstIndex, baseVertex, firstInstance.
			6, 1, 2, 24, 0, // byte 48: band 4
			6, 1, 2, 30, 0, // byte 68: band 5
			6, 1, 2, 0, 0, // byte 88: band 0, past the count
		})
		count := newDrawArgsBuffer(t, device, wgpu.BufferUsageIndirect, []uint32{0xFFFF, 2})
		got := drawArgsScene(t, device, func(s *drawArgsResources, pass *wgpu.RenderPassEncoder) {
			pass.MultiDrawIndirectCount(indirect, 0, count, 4, 3)
			pass.SetIndexBuffer(s.index, gputypes.IndexFormatUint32, 0)
			pass.MultiDrawIndexedIndirectCount(indirect, 48, count, 4, 3)
		})
		checkDrawArgsBands(t, got, [drawArgsBands]uint32{drawArgsClear, drawArgsClear,
			drawArgsRed, drawArgsRed, drawArgsRed, drawArgsRed, drawArgsClear, drawArgsClear})
		if backend == backendVulkan {
			vulkanChecked = true
		}
	})
}

// forEachBackendAdapterFeatures is forEachBackendAdapter with the device
// also enabling those of the optional features its adapter supports: every
// backend, on each adapter the two power preferences select.
func forEachBackendAdapterFeatures(t *testing.T, required gputypes.DownlevelFlags, optional gputypes.Features,
	fn func(t *testing.T, backend backendName, device *wgpu.Device)) {
	t.Helper()
	for _, b := range overrideBackends {
		t.Run(string(b.name), func(t *testing.T) {
			if b.dxil {
				t.Setenv("GOGPU_DX12_DXIL", "1")
			} else {
				t.Setenv("GOGPU_DX12_DXIL", "0")
			}
			seen := map[string]bool{}
			for _, p := range []struct {
				name string
				pref gputypes.PowerPreference
			}{
				{"low-power", gputypes.PowerPreferenceLowPower},
				{"high-performance", gputypes.PowerPreferenceHighPerformance},
			} {
				t.Run(p.name, func(t *testing.T) {
					device, adapter := openBackendDeviceFeatures(t, b, required, optional, p.pref)
					if seen[adapter] {
						t.Skipf("%s already checked", adapter)
					}
					seen[adapter] = true
					fn(t, b.name, device)
				})
			}
		})
	}
}

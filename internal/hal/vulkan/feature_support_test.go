//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package vulkan

import (
	"testing"
	"unsafe"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/hal/vulkan/vk"
)

func float16Int8(shaderFloat16 bool) *vk.PhysicalDeviceShaderFloat16Int8Features {
	f := &vk.PhysicalDeviceShaderFloat16Int8Features{}
	if shaderFloat16 {
		f.ShaderFloat16 = vk.Bool32(vk.True)
	}
	return f
}

func storage16(storageBuffer, uniformAndStorage bool) *vk.PhysicalDevice16BitStorageFeatures {
	f := &vk.PhysicalDevice16BitStorageFeatures{}
	if storageBuffer {
		f.StorageBuffer16BitAccess = vk.Bool32(vk.True)
	}
	if uniformAndStorage {
		f.UniformAndStorageBuffer16BitAccess = vk.Bool32(vk.True)
	}
	return f
}

// TestExtendedFeatureSupportShaderF16 checks the f16 decision of Rust
// wgpu-hal (vulkan/adapter.rs, PhysicalDeviceFeatures::to_wgpu): shaderFloat16
// and both 16-bit buffer access features, each struct reported by the device.
func TestExtendedFeatureSupportShaderF16(t *testing.T) {
	tests := []struct {
		name string
		s    extendedFeatureSupport
		want bool
	}{
		{"all three", extendedFeatureSupport{float16Int8: float16Int8(true), storage16: storage16(true, true)}, true},
		{"no shaderFloat16", extendedFeatureSupport{float16Int8: float16Int8(false), storage16: storage16(true, true)}, false},
		{"no storageBuffer16BitAccess", extendedFeatureSupport{float16Int8: float16Int8(true), storage16: storage16(false, true)}, false},
		{"no uniformAndStorageBuffer16BitAccess", extendedFeatureSupport{float16Int8: float16Int8(true), storage16: storage16(true, false)}, false},
		{"float16_int8 struct not reportable", extendedFeatureSupport{storage16: storage16(true, true)}, false},
		{"16bit_storage struct not reportable", extendedFeatureSupport{float16Int8: float16Int8(true)}, false},
		{"nothing reportable", extendedFeatureSupport{}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := tt.s.webGPUFeatures(vk.QueueFamilyProperties{}).Contains(gputypes.FeatureShaderF16)
			if got != tt.want {
				t.Errorf("ShaderF16 advertised = %v, want %v", got, tt.want)
			}
		})
	}
}

// TestExtendedFeatureSupportTimestampQuery checks the timestamp decision of
// Rust wgpu-hal (vulkan/adapter.rs, PhysicalDeviceFeatures::to_wgpu): the
// queue family must write timestamps, which Vulkan reports as 36 to 64 valid
// bits, or 0.
func TestExtendedFeatureSupportTimestampQuery(t *testing.T) {
	tests := []struct {
		validBits uint32
		want      bool
	}{
		{0, false},
		{35, false},
		{36, true},
		{48, true},
		{64, true},
	}
	for _, tt := range tests {
		var s extendedFeatureSupport
		got := s.webGPUFeatures(vk.QueueFamilyProperties{TimestampValidBits: tt.validBits}).Contains(gputypes.FeatureTimestampQuery)
		if got != tt.want {
			t.Errorf("timestampValidBits %d: TimestampQuery advertised = %v, want %v", tt.validBits, got, tt.want)
		}
	}
}

// TestExtendedFeatureSupportMultiDrawIndirectCount checks that the adapter
// offers FeatureMultiDrawIndirectCount from the Vulkan 1.2 drawIndirectCount
// feature and not from the API version: vkCmdDrawIndirectCount is core in
// 1.2 but may only be called with that feature enabled
// (VUID-vkCmdDrawIndirectCount-None-04445).
func TestExtendedFeatureSupportMultiDrawIndirectCount(t *testing.T) {
	tests := []struct {
		name string
		s    extendedFeatureSupport
		want bool
	}{
		{"Vulkan 1.2 with drawIndirectCount", extendedFeatureSupport{apiVersion: vkMakeVersion(1, 2, 0), drawIndirectCount: true}, true},
		{"Vulkan 1.2 without it", extendedFeatureSupport{apiVersion: vkMakeVersion(1, 2, 0)}, false},
		{"Vulkan 1.3 without it", extendedFeatureSupport{apiVersion: vkMakeVersion(1, 3, 0)}, false},
		{"Vulkan 1.1", extendedFeatureSupport{apiVersion: vkMakeVersion(1, 1, 0)}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := tt.s.webGPUFeatures(vk.QueueFamilyProperties{}).Contains(gputypes.FeatureMultiDrawIndirectCount)
			if got != tt.want {
				t.Errorf("MultiDrawIndirectCount advertised = %v, want %v", got, tt.want)
			}
		})
	}
	// The core feature struct alone never grants it, whatever the version.
	if featuresFromPhysicalDevice(&vk.PhysicalDeviceFeatures{}).Contains(gputypes.FeatureMultiDrawIndirectCount) {
		t.Error("featuresFromPhysicalDevice offers MultiDrawIndirectCount without the Vulkan 1.2 feature")
	}
}

// TestEnableDrawIndirectCount checks that the device create info enables
// drawIndirectCount in VkPhysicalDeviceVulkan12Features, and chains that
// struct, exactly when FeatureMultiDrawIndirectCount is requested on a
// device that supports it.
func TestEnableDrawIndirectCount(t *testing.T) {
	requested := gputypes.Features(gputypes.FeatureMultiDrawIndirectCount)
	tests := []struct {
		name      string
		s         extendedFeatureSupport
		requested gputypes.Features
		want      bool
	}{
		{"requested and supported", extendedFeatureSupport{apiVersion: vkMakeVersion(1, 2, 0), drawIndirectCount: true}, requested, true},
		{"supported, not requested", extendedFeatureSupport{apiVersion: vkMakeVersion(1, 2, 0), drawIndirectCount: true}, 0, false},
		{"requested, not supported", extendedFeatureSupport{apiVersion: vkMakeVersion(1, 2, 0)}, requested, false},
		{"requested on Vulkan 1.1", extendedFeatureSupport{apiVersion: vkMakeVersion(1, 1, 0), drawIndirectCount: true}, requested, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var c deviceFeatureChain
			pNext, _ := tt.s.enable(&c, tt.requested, false)
			if got := c.vulkan12.DrawIndirectCount != 0; got != tt.want {
				t.Errorf("drawIndirectCount enabled = %v, want %v", got, tt.want)
			}
			// Counted, not just found: Vulkan allows each structure type once
			// in a pNext chain, so a second link would be as wrong as none.
			links := 0
			for p := pNext; p != nil; {
				header := (*struct {
					SType vk.StructureType
					PNext *uintptr
				})(unsafe.Pointer(p))
				if header.SType == vk.StructureTypePhysicalDeviceVulkan12Features {
					links++
				}
				p = header.PNext
			}
			wantLinks := 0
			if tt.want {
				wantLinks = 1
			}
			if links != wantLinks {
				t.Errorf("Vulkan 1.2 feature struct linked %d times, want %d", links, wantLinks)
			}
		})
	}
}

// TestShaderF16Extensions checks the device extensions enabled for f16 at
// each API version, as Rust wgpu-hal requires them (vulkan/adapter.rs,
// PhysicalDeviceProperties::get_required_extensions).
func TestShaderF16Extensions(t *testing.T) {
	tests := []struct {
		apiVersion uint32
		want       []string
	}{
		{vkMakeVersion(1, 0, 0), []string{ext16BitStorage, extStorageBufferStorageClass, extShaderFloat16Int8}},
		{vkMakeVersion(1, 1, 0), []string{extShaderFloat16Int8}},
		{vkMakeVersion(1, 2, 0), nil},
		{vkMakeVersion(1, 3, 0), nil},
	}
	for _, tt := range tests {
		s := extendedFeatureSupport{apiVersion: tt.apiVersion}
		got := s.shaderF16Extensions()
		if len(got) != len(tt.want) {
			t.Fatalf("API %#x: extensions %q, want %q", tt.apiVersion, got, tt.want)
		}
		for i := range got {
			if got[i] != tt.want[i]+"\x00" {
				t.Errorf("API %#x: extension %d = %q, want %q", tt.apiVersion, i, got[i], tt.want[i]+"\x00")
			}
		}
	}
}

// Depth is clamped to the viewport's range in every pipeline only where
// clipping can stay on: the core depthClamp feature and
// VK_EXT_depth_clip_enable's depthClipEnable. Both are then enabled at
// device creation.
func TestDepthClipControl(t *testing.T) {
	supported := vk.PhysicalDeviceDepthClipEnableFeaturesEXT{DepthClipEnable: vk.Bool32(vk.True)}
	for _, tc := range []struct {
		name      string
		clamp     bool
		depthClip *vk.PhysicalDeviceDepthClipEnableFeaturesEXT
		want      bool
	}{
		{"both", true, &supported, true},
		{"no extension", true, nil, false},
		{"extension without the feature", true, &vk.PhysicalDeviceDepthClipEnableFeaturesEXT{}, false},
		{"no depthClamp", false, &supported, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := &extendedFeatureSupport{apiVersion: vkMakeVersion(1, 2, 0), depthClip: tc.depthClip}
			s.core.DepthClamp = boolToVk(tc.clamp)
			if got := s.depthClipControl(); got != tc.want {
				t.Fatalf("depthClipControl = %v, want %v", got, tc.want)
			}
			var chain deviceFeatureChain
			_, exts := s.enable(&chain, 0, false)
			enabled := false
			for _, e := range exts {
				enabled = enabled || e == extDepthClipEnable+"\x00"
			}
			if enabled != tc.want || (chain.depthClip.DepthClipEnable != 0) != tc.want {
				t.Errorf("extension enabled %v, feature %d, want %v", enabled, chain.depthClip.DepthClipEnable, tc.want)
			}
		})
	}
}

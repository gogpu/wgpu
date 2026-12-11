// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build (windows || linux) && !(js && wasm)

package gles

import "testing"

func TestDepthBiasUnitScale(t *testing.T) {
	tests := []struct {
		name        string
		base, moved float32
		want        float32
	}{
		{"WebGPU's unit (Mesa)", 0.5, 0.5625, 1},
		{"twice the unit (NVIDIA)", 0.5, 0.625, 0.5},
		{"half the unit", 0.5, 0.53125, 2},
		{"four times the unit", 0.5, 0.75, 0.25},
		{"a quarter of the unit", 0.5, 0.515625, 4},
		{"within tolerance of twice", 0.5, 0.6251, 0.5},
		{"not a power of two", 0.5, 0.59, 1},
		{"too large to trust", 0.5, 1.0, 1},
		{"too small to trust", 0.5, 0.5078125, 1},
		{"no offset", 0.5, 0.5, 1},
		{"negative offset", 0.5, 0.4, 1},
		{"draw did not land at 0.5", 0.25, 0.3125, 1},
		{"nothing read back", -1, -1, 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := depthBiasUnitScale(tt.base, tt.moved); got != tt.want {
				t.Errorf("depthBiasUnitScale(%v, %v) = %v, want %v", tt.base, tt.moved, got, tt.want)
			}
		})
	}
}

func TestDepthBiasProbeWanted(t *testing.T) {
	tests := []struct {
		name         string
		isES         bool
		major, minor int
		renderer     string
		want         bool
	}{
		{"desktop GL 4.6 on a GPU", false, 4, 6, "NVIDIA GeForce RTX 3070 Ti/PCIe/SSE2", true},
		{"desktop GL 3.3", false, 3, 3, "Mesa Intel(R) UHD Graphics 770 (ADL-S GT1)", true},
		{"desktop GL 3.2", false, 3, 2, "GeForce 9400M", false},
		{"GLES 3.2", true, 3, 2, "Mali-G78", false},
		{"llvmpipe", false, 4, 5, "llvmpipe (LLVM 22.1.8, 256 bits)", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := depthBiasProbeWanted(tt.isES, tt.major, tt.minor, tt.renderer); got != tt.want {
				t.Errorf("depthBiasProbeWanted = %v, want %v", got, tt.want)
			}
		})
	}
}

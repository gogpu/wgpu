// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build (windows || linux) && !(js && wasm)

package gles

import "testing"

func TestSeamlessCubeMapsNeedEnable(t *testing.T) {
	tests := []struct {
		name         string
		isES         bool
		major, minor int
		want         bool
	}{
		{"GL 4.6", false, 4, 6, true},
		{"GL 3.2", false, 3, 2, true},
		{"GL 3.1", false, 3, 1, false},
		{"GLES 3.2", true, 3, 2, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := seamlessCubeMapsNeedEnable(tt.isES, tt.major, tt.minor); got != tt.want {
				t.Errorf("seamlessCubeMapsNeedEnable = %v, want %v", got, tt.want)
			}
		})
	}
}

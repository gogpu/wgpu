// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build windows && !(js && wasm)

package dx12

import (
	"testing"

	"github.com/gogpu/wgpu/internal/hal/dx12/d3d12"
)

// Record the same resources in consecutive command lists. The snapshots
// must outlive the next encoder reset, as they do until Queue.Submit.
func BenchmarkCommandStateSummary(b *testing.B) {
	for _, tc := range []struct {
		name   string
		layers uint32
	}{{"single", 1}, {"array", 16}} {
		b.Run(tc.name, func(b *testing.B) {
			var textures [8]Texture
			tracker := newCommandStateTracker()
			var previous []commandStateSummary
			b.ReportAllocs()
			for b.Loop() {
				tracker.reset()
				for i := range textures {
					for layer := range tc.layers {
						tracker.transition(&textures[i], layer, d3d12.D3D12_RESOURCE_STATE_COMMON, d3d12.D3D12_RESOURCE_STATE_RENDER_TARGET)
						tracker.transition(&textures[i], layer, d3d12.D3D12_RESOURCE_STATE_COMMON, d3d12.D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)
					}
				}
				previous = tracker.summary()
			}
			if len(previous) != len(textures) || len(previous[0].states) != int(tc.layers) {
				b.Fatal("incomplete command state summary")
			}
		})
	}
}

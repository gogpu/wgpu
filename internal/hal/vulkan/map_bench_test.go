// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !(js && wasm)

package vulkan

import (
	"runtime"
	"testing"
	"unsafe"

	"github.com/gogpu/wgpu/internal/hal/vulkan/memory"
)

// BenchmarkMapCoherentBuffer isolates the persistent mapping fast path.
// A pinned host buffer stands in for mapped memory. No driver is required.
func BenchmarkMapCoherentBuffer(b *testing.B) {
	const size = 4096
	var host [size]byte
	var pin runtime.Pinner
	pin.Pin(&host[0])
	defer pin.Unpin()
	buf := &Buffer{size: size, memory: &memory.MemoryBlock{
		MappedPtr: uintptr(unsafe.Pointer(&host[0])), Size: size, IsCoherent: true,
	}}
	var d Device
	b.ReportAllocs()
	for b.Loop() {
		mapping, err := d.MapBuffer(buf, 256, 1024)
		if err != nil || !mapping.IsCoherent || mapping.Ptr != unsafe.Pointer(&host[256]) {
			b.Fatalf("unexpected mapping: %v, %v", mapping, err)
		}
	}
}

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build (linux || windows) && !(js && wasm)

package gles

import (
	"slices"
	"testing"

	"github.com/gogpu/wgpu/internal/hal"
)

// TestSetBindGroupCopiesOffsets pins the HAL contract on the backend that
// keeps the offsets: GLES records SetBindGroup and plays it back at Submit,
// while the caller (the core Binder) reuses its offsets array for the next
// SetBindGroup. The recorded command must hold its own copy, in both passes.
func TestSetBindGroupCopiesOffsets(t *testing.T) {
	passes := map[string]func(enc *CommandEncoder) func(index uint32, group hal.BindGroup, offsets []uint32){
		"render": func(enc *CommandEncoder) func(uint32, hal.BindGroup, []uint32) {
			return enc.BeginRenderPass(&hal.RenderPassDescriptor{ColorAttachments: []hal.RenderPassColorAttachment{}}).SetBindGroup
		},
		"compute": func(enc *CommandEncoder) func(uint32, hal.BindGroup, []uint32) {
			return enc.BeginComputePass(nil).SetBindGroup
		},
	}
	for name, begin := range passes {
		t.Run(name, func(t *testing.T) {
			enc := &CommandEncoder{}
			_ = enc.BeginEncoding("offsets")
			setBindGroup := begin(enc)
			start := len(enc.commands)

			offsets := []uint32{256}
			setBindGroup(0, &BindGroup{}, offsets)
			offsets[0] = 512 // the caller reuses its array for the next call
			setBindGroup(0, &BindGroup{}, offsets)

			var got [][]uint32
			for _, c := range enc.commands[start:] {
				if cmd, ok := c.(*SetBindGroupCommand); ok {
					got = append(got, cmd.dynamicOffsets)
				}
			}
			want := [][]uint32{{256}, {512}}
			if !slices.EqualFunc(got, want, slices.Equal) {
				t.Fatalf("recorded offsets = %v, want %v: a recorded SetBindGroup kept the caller's slice", got, want)
			}
		})
	}
}

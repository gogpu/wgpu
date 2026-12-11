// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package vulkan

import (
	"testing"

	"github.com/gogpu/naga/ir"

	"github.com/gogpu/wgpu/internal/hal/vulkan/vk"
)

// TestSubgroupsOutsideSupportedStages checks which modules are compiled per
// stage: those that declare a subgroup capability and have an entry point of
// a stage the device does not run subgroup operations in.
func TestSubgroupsOutsideSupportedStages(t *testing.T) {
	header := []uint32{0x07230203, 0x00010300, 0, 1, 0}
	capability := func(c uint32) []uint32 { return []uint32{2<<16 | 17, c} }
	memoryModel := []uint32{3<<16 | 14, 0, 1}
	module := func(caps ...uint32) []uint32 {
		words := append([]uint32{}, header...)
		for _, c := range caps {
			words = append(words, capability(c)...)
		}
		return append(words, memoryModel...)
	}
	vertexFragment := &ir.Module{EntryPoints: []ir.EntryPoint{{Stage: ir.StageVertex}, {Stage: ir.StageFragment}}}
	fragmentOnly := &ir.Module{EntryPoints: []ir.EntryPoint{{Stage: ir.StageFragment}}}
	fragmentCompute := vk.ShaderStageFlags(vk.ShaderStageFragmentBit | vk.ShaderStageComputeBit)
	all := fragmentCompute | vk.ShaderStageFlags(vk.ShaderStageVertexBit)

	tests := []struct {
		name   string
		words  []uint32
		module *ir.Module
		stages vk.ShaderStageFlags
		want   bool
	}{
		{"no subgroups", module(1), vertexFragment, fragmentCompute, false},
		{"subgroups, vertex unsupported", module(1, 61, 63), vertexFragment, fragmentCompute, true},
		{"quad capability", module(1, 68), vertexFragment, fragmentCompute, true},
		{"subgroups, every stage supported", module(1, 61), vertexFragment, all, false},
		{"subgroups, fragment module only", module(1, 61), fragmentOnly, fragmentCompute, false},
		{"capability after the capability section is not read", append(module(1), capability(61)...), vertexFragment, fragmentCompute, false},
		{"truncated", header, vertexFragment, fragmentCompute, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			d := &Device{subgroupStages: tt.stages}
			if got := d.subgroupsOutsideSupportedStages(tt.words, tt.module); got != tt.want {
				t.Errorf("got %v, want %v", got, tt.want)
			}
		})
	}
}

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package shaderir

import (
	"strings"
	"testing"

	"github.com/gogpu/naga/ir"
	"github.com/gogpu/naga/spirv"
	"github.com/gogpu/wgpu/internal/hal"
)

func TestIsSPIRV(t *testing.T) {
	for _, c := range []struct {
		words []uint32
		want  bool
	}{
		{nil, false},
		{[]uint32{spirvMagic}, true},
		{[]uint32{0x43425844}, false}, // "DXBC"
	} {
		if got := IsSPIRV(c.words); got != c.want {
			t.Errorf("IsSPIRV(%#x) = %v, want %v", c.words, got, c.want)
		}
	}
}

// TestLowerDescriptorSPIRV lowers SPIR-V that naga writes from WGSL and
// gets the module's entry points back, validated.
func TestLowerDescriptorSPIRV(t *testing.T) {
	m, err := Lower(`
@group(0) @binding(0) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    out[id.x] = id.x;
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i), 0.0, 0.0, 1.0);
}
`)
	if err != nil {
		t.Fatal(err)
	}
	words, err := SPIRV(m.IR, spirv.Options{})
	if err != nil {
		t.Fatal(err)
	}
	got, err := LowerDescriptor(&hal.ShaderModuleDescriptor{Source: hal.ShaderSource{SPIRV: words}})
	if err != nil {
		t.Fatalf("LowerDescriptor: %v", err)
	}
	if len(got.Info.EntryPoints) != len(got.IR.EntryPoints) {
		t.Fatalf("%d entry point infos for %d entry points", len(got.Info.EntryPoints), len(got.IR.EntryPoints))
	}
	stages := map[string]ir.ShaderStage{}
	for _, ep := range got.IR.EntryPoints {
		stages[ep.Name] = ep.Stage
		if ep.Name == "main" && ep.Workgroup != [3]uint32{4, 1, 1} {
			t.Errorf("main workgroup size %v, want [4 1 1]", ep.Workgroup)
		}
	}
	if stages["main"] != ir.StageCompute || stages["vs"] != ir.StageVertex || len(stages) != 2 {
		t.Errorf("entry points %v, want main (compute) and vs (vertex)", stages)
	}
}

func TestLowerSPIRVMalformed(t *testing.T) {
	_, err := LowerSPIRV([]uint32{spirvMagic, 0x00010000})
	if err == nil || !strings.Contains(err.Error(), "SPIR-V parse error") {
		t.Errorf("LowerSPIRV of a truncated module: err = %v, want a SPIR-V parse error", err)
	}
}

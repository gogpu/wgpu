// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package mslmap_test

import (
	"strings"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/naga/ir"
	"github.com/gogpu/naga/msl"
	"github.com/gogpu/naga/valid"
	"github.com/gogpu/wgpu/internal/hal/metal/mslmap"
)

// wgslSharedSizes has several compute entry points in one module, which one
// pipeline stage can compile any of. Only some use the runtime-sized array.
const wgslSharedSizes = `
@group(0) @binding(0) var<storage, read_write> rt: array<u32>;
@group(0) @binding(1) var<storage, read_write> fixed: array<u32, 4>;

fn readRT() -> u32 { return rt[0]; }

@compute @workgroup_size(1)
fn direct() { rt[0] = 1u; }

@compute @workgroup_size(1)
fn query() { fixed[0] = arrayLength(&rt); }

@compute @workgroup_size(1)
fn helper() { fixed[0] = readRT(); }

@compute @workgroup_size(1)
fn none() { fixed[0] = 2u; }
`

// TestEntryPointUsesRuntimeArray checks that only an entry point that uses a
// runtime-sized array, itself or through a function it calls, needs the
// sizes (#484), and that the answer matches the MSL naga writes: the
// `_buffer_sizes` argument is declared exactly when the sizes are needed.
func TestEntryPointUsesRuntimeArray(t *testing.T) {
	t.Parallel()

	module := lower(t, wgslSharedSizes)
	info, err := valid.Validate(module, valid.Options{Capabilities: valid.CapAll})
	if err != nil {
		t.Fatalf("valid.Validate: %v", err)
	}
	layout := stageLayout(t, gputypes.ShaderStageCompute, []gputypes.BindGroupLayoutEntry{
		bufferEntry(0, gputypes.ShaderStageCompute, gputypes.BufferBindingTypeStorage),
		bufferEntry(1, gputypes.ShaderStageCompute, gputypes.BufferBindingTypeStorage),
	})
	if layout.SizesSlot < 0 {
		t.Fatal("layout reserved no sizes slot")
	}

	for _, tt := range []struct {
		entryPoint string
		want       bool
	}{
		{"direct", true},
		{"query", true},
		{"helper", true},
		{"none", false},
	} {
		t.Run(tt.entryPoint, func(t *testing.T) {
			t.Parallel()
			got := mslmap.EntryPointUsesRuntimeArray(module, info, ir.StageCompute, tt.entryPoint)
			if got != tt.want {
				t.Errorf("EntryPointUsesRuntimeArray = %v, want %v", got, tt.want)
			}
			out, _, err := msl.Compile(module, layout.Options(ir.StageCompute, tt.entryPoint))
			if err != nil {
				t.Fatalf("msl.Compile: %v", err)
			}
			if declared := strings.Contains(out, "_buffer_sizes [[buffer("); declared != got {
				t.Errorf("MSL declares _buffer_sizes = %v, but EntryPointUsesRuntimeArray = %v\n%s", declared, got, out)
			}
		})
	}
}

// TestEntryPointUsesRuntimeArrayUnknown checks that the sizes are kept when
// the answer is not known: an upload nobody reads is cheap, a missing one
// leaves an argument unbound.
func TestEntryPointUsesRuntimeArrayUnknown(t *testing.T) {
	t.Parallel()

	module := lower(t, wgslSharedSizes)
	info, err := valid.Validate(module, valid.Options{Capabilities: valid.CapAll})
	if err != nil {
		t.Fatalf("valid.Validate: %v", err)
	}
	short := valid.ModuleInfo{EntryPoints: make([]valid.FunctionInfo, len(module.EntryPoints))}
	for _, tt := range []struct {
		name       string
		module     *ir.Module
		info       valid.ModuleInfo
		stage      ir.ShaderStage
		entryPoint string
	}{
		{"no info", module, valid.ModuleInfo{}, ir.StageCompute, "none"},
		{"no global uses", module, short, ir.StageCompute, "none"},
		{"other stage", module, info, ir.StageFragment, "none"},
		{"no such entry point", module, info, ir.StageCompute, "missing"},
		{"no module", nil, info, ir.StageCompute, "none"},
	} {
		if !mslmap.EntryPointUsesRuntimeArray(tt.module, tt.info, tt.stage, tt.entryPoint) {
			t.Errorf("%s: EntryPointUsesRuntimeArray = false, want true", tt.name)
		}
	}
}

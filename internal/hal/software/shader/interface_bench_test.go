//go:build !(js && wasm)

package shader

import (
	"encoding/binary"
	"errors"
	"testing"

	"github.com/gogpu/naga"
	"github.com/gogpu/naga/spirv"
)

// interfaceWGSL is a vertex shader with the interface of a typical mesh
// draw: four @location inputs passed through to four @location outputs and
// the position, so an invocation's cost is mostly its interface setup.
const interfaceWGSL = `
struct VOut {
    @builtin(position) pos: vec4f,
    @location(0) a: vec4f,
    @location(1) b: vec3f,
    @location(2) c: vec2f,
    @location(3) d: f32,
}
@vertex
fn vs_main(@location(0) a: vec4f, @location(1) b: vec3f, @location(2) c: vec2f, @location(3) d: f32) -> VOut {
    return VOut(a, a, b, c, d);
}
`

// BenchmarkExecuteInterface runs one vertex invocation of interfaceWGSL per
// op, its inputs in a map reused across ops.
func BenchmarkExecuteInterface(b *testing.B) {
	m := compileNaga(b, interfaceWGSL)
	inputs := make(map[uint32]Value)
	for _, varID := range m.EntryPoints["vs_main"].InterfaceIDs {
		if vi := m.Variables[varID]; vi != nil && vi.StorageClass == StorageClassInput {
			inputs[varID] = m.InterfaceValue(varID, []float32{1, 2, 3, 4})
		}
	}
	ctx := &ExecutionContext{Inputs: inputs}
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if _, err := m.ExecuteWithContext("vs_main", ctx); err != nil {
			b.Fatal(err)
		}
	}
}

// TestExecuteIntoMatchesExecute checks that ExecuteInto stores the same
// outputs ExecuteWithContext returns, drops what the map held before, and
// leaves it empty when the invocation is discarded.
func TestExecuteIntoMatchesExecute(t *testing.T) {
	m := compileNaga(t, interfaceWGSL)
	inputs := make(map[uint32]Value)
	for i, varID := range m.EntryPoints["vs_main"].InterfaceIDs {
		if vi := m.Variables[varID]; vi != nil && vi.StorageClass == StorageClassInput {
			inputs[varID] = m.InterfaceValue(varID, []float32{float32(i), 2, 3, 4})
		}
	}
	ctx := &ExecutionContext{Inputs: inputs}
	want, err := m.ExecuteWithContext("vs_main", ctx)
	if err != nil {
		t.Fatal(err)
	}
	outputs := map[uint32]Value{0xFFFF: ValUint(7)}
	if err := m.ExecuteInto("vs_main", ctx, outputs); err != nil {
		t.Fatal(err)
	}
	if len(outputs) != len(want) {
		t.Fatalf("ExecuteInto stored %d outputs, want %d (a stale entry kept?)", len(outputs), len(want))
	}
	for id, w := range want {
		if got, ok := outputs[id]; !ok || !valueApproxEqual(got, w, 0) {
			t.Errorf("output %d = %v, want %v", id, got, w)
		}
	}

	discard := compileNaga(t, discardWGSL)
	outputs[0xFFFF] = ValUint(7)
	err = discard.ExecuteInto("fs_main", &ExecutionContext{}, outputs)
	if !errors.Is(err, ErrDiscarded) {
		t.Fatalf("ExecuteInto = %v, want ErrDiscarded", err)
	}
	if len(outputs) != 0 {
		t.Fatalf("a discarded invocation left %d outputs, want none", len(outputs))
	}

	// WGSL discard as the software device compiles it: the invocation is
	// demoted to a helper and runs to its end, then reports ErrDiscarded.
	spirvBytes, err := naga.CompileWithOptions(discardWGSL, naga.CompileOptions{
		SPIRV: spirv.Options{Version: spirv.Version1_3, DemoteToHelperInvocation: true},
	})
	if err != nil {
		t.Fatalf("naga.CompileWithOptions: %v", err)
	}
	words := make([]uint32, len(spirvBytes)/4)
	for i := range words {
		words[i] = binary.LittleEndian.Uint32(spirvBytes[i*4:])
	}
	demote, err := ParseModule(words)
	if err != nil {
		t.Fatalf("ParseModule: %v", err)
	}
	outputs[0xFFFF] = ValUint(7)
	if err := demote.ExecuteInto("fs_main", &ExecutionContext{}, outputs); !errors.Is(err, ErrDiscarded) {
		t.Fatalf("ExecuteInto (demote) = %v, want ErrDiscarded", err)
	}
	if len(outputs) != 0 {
		t.Fatalf("a demoted invocation left %d outputs, want none", len(outputs))
	}
}

// discardWGSL discards every fragment.
const discardWGSL = `
@fragment
fn fs_main(@builtin(position) p: vec4f) -> @location(0) vec4f {
    if p.x >= 0.0 { discard; }
    return vec4f(1.0);
}
`

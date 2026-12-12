//go:build !(js && wasm)

package shader

import "testing"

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

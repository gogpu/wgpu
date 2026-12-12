//go:build !(js && wasm)

package shader

import "testing"

// TestStructMembersMatchDecorations pins the prepared struct layouts against
// the decorations they cache: each member's type, Offset and MatrixStride,
// for a struct known when the module is prepared and for one added after
// (hand-built test modules do that), which is computed on the spot.
func TestStructMembersMatchDecorations(t *testing.T) {
	f32 := &TypeInfo{Kind: TypeFloat, Width: 32}
	vec4 := &TypeInfo{Kind: TypeVector, ElemType: 1, Components: 4}
	mat4 := &TypeInfo{Kind: TypeMatrix, ElemType: 2, Components: 4}
	st := &TypeInfo{Kind: TypeStruct, MemberIDs: []uint32{1, 3, 2, 99}}
	m := &Module{
		Types: map[uint32]*TypeInfo{1: f32, 2: vec4, 3: mat4, 10: st},
		MemberDecorations: map[memberDecorationKey]uint32{
			{StructTypeID: 10, MemberIndex: 1, Decoration: DecorationOffset}:       16,
			{StructTypeID: 10, MemberIndex: 1, Decoration: DecorationMatrixStride}: 16,
			{StructTypeID: 10, MemberIndex: 2, Decoration: DecorationOffset}:       80,
			{StructTypeID: 10, MemberIndex: 3, Decoration: DecorationOffset}:       96,
			{StructTypeID: 20, MemberIndex: 0, Decoration: DecorationOffset}:       8,
		},
	}
	check := func(id uint32, ti *TypeInfo) {
		t.Helper()
		got := m.structMembers(ti)
		if len(got) != len(ti.MemberIDs) {
			t.Fatalf("struct %d: %d members, want %d", id, len(got), len(ti.MemberIDs))
		}
		for i, ml := range got {
			want := memberLayout{
				typ:       m.Types[ti.MemberIDs[i]],
				offset:    m.GetMemberOffset(id, uint32(i)),
				matStride: m.memberMatrixStride(id, uint32(i)),
			}
			if ml != want {
				t.Errorf("struct %d member %d = %+v, want %+v", id, i, ml, want)
			}
		}
	}
	check(10, st)

	late := &TypeInfo{Kind: TypeStruct, MemberIDs: []uint32{2}}
	m.Types[20] = late
	check(20, late)
}

// TestEntryPrepInterface pins the prepared interface of an entry point: its
// Input and Output variables in interface order with their BuiltIn and zero
// value, unknown IDs skipped, an entry point added after the module was
// prepared computed on the spot, and a zero value that a store into the
// copy an invocation starts from cannot change.
func TestEntryPrepInterface(t *testing.T) {
	m := &Module{
		Types: map[uint32]*TypeInfo{
			1: {Kind: TypeFloat, Width: 32},
			2: {Kind: TypeArray, ElemType: 1, Length: 2},
			3: {Kind: TypePointer, ElemType: 2, Storage: StorageClassOutput},
			4: {Kind: TypePointer, ElemType: 1, Storage: StorageClassInput},
		},
		Variables: map[uint32]*VariableInfo{
			10: {TypeID: 3, StorageClass: StorageClassOutput},
			11: {TypeID: 4, StorageClass: StorageClassInput},
		},
		Decorations: map[decorationKey]uint32{
			{TargetID: 11, Decoration: DecorationBuiltIn}: BuiltInVertexIndex,
		},
		EntryPoints: map[string]*EntryPoint{"main": {InterfaceIDs: []uint32{10, 11, 99}}},
	}
	e := m.entry(m.EntryPoints["main"])
	if len(e.inputs) != 1 || e.inputs[0].id != 11 || e.inputs[0].builtIn != BuiltInVertexIndex {
		t.Fatalf("inputs = %+v, want variable 11 with BuiltIn VertexIndex", e.inputs)
	}
	if len(e.outputs) != 1 || e.outputs[0].id != 10 || e.outputs[0].builtIn != -1 {
		t.Fatalf("outputs = %+v, want variable 10 without a BuiltIn", e.outputs)
	}

	v := cloneValue(e.outputs[0].zero)
	v.AsArray()[0] = ValFloat(5)
	if got := e.outputs[0].zero.AsArray()[0]; got.AsFloat32() != 0 {
		t.Fatalf("a store into an invocation's copy changed the zero value: %v", got)
	}

	m.EntryPoints["late"] = &EntryPoint{InterfaceIDs: []uint32{11}}
	if late := m.entry(m.EntryPoints["late"]); len(late.inputs) != 1 || len(late.outputs) != 0 {
		t.Fatalf("late entry point = %+v, want one input", late)
	}
}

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

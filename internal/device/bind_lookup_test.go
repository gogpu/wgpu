//go:build !rust && !(js && wasm)

package device

import (
	"fmt"
	"testing"

	"github.com/gogpu/gputypes"
)

// TestBindGroupEntryFinder: the linear search and the map agree, the last
// entry of a repeated binding winning in both.
func TestBindGroupEntryFinder(t *testing.T) {
	for _, n := range []int{4, linearBindingSearchMax + 4} {
		entries := make([]BindGroupEntry, n)
		for i := range entries {
			entries[i].Binding = uint32(i % (n - 1))
		}
		f := newBindGroupEntryFinder(entries)
		if got := f.find(0); got != &entries[n-1] {
			t.Fatalf("%d entries: find(0) = %p, want the last entry of binding 0 (%p)", n, got, &entries[n-1])
		}
		if got := f.find(1); got != &entries[1] {
			t.Fatalf("%d entries: find(1) = %p, want entry 1", n, got)
		}
		if got := f.find(uint32(n)); got != nil {
			t.Fatalf("%d entries: find(%d) = %p, want nil", n, n, got)
		}
	}
}

// TestBindGroupBuildersLookupSizes: the late-sized, dynamic and usage
// builders find every entry of a group listed out of layout order, whether
// the group is searched linearly or through a map.
func TestBindGroupBuildersLookupSizes(t *testing.T) {
	for _, n := range []int{6, linearBindingSearchMax + 6} {
		t.Run(fmt.Sprintf("%d entries", n), func(t *testing.T) {
			layout := make([]gputypes.BindGroupLayoutEntry, n)
			entries := make([]BindGroupEntry, n)
			for i := range layout {
				layout[i] = gputypes.BindGroupLayoutEntry{Binding: uint32(i), Buffer: &gputypes.BufferBindingLayout{
					Type:             gputypes.BufferBindingTypeUniform,
					HasDynamicOffset: i%2 == 0,
				}}
				binding := uint32(n - 1 - i)
				entries[i] = BindGroupEntry{
					Binding: binding,
					Buffer:  testBuffer(1024, gputypes.BufferUsageUniform, "b"),
					Size:    uint64(binding+1) * 4,
				}
			}
			late := buildLateBufferBindingInfos(layout, entries)
			if len(late) != n {
				t.Fatalf("late infos = %d, want %d", len(late), n)
			}
			for _, info := range late {
				if want := uint64(info.BindingIndex+1) * 4; info.Size != want {
					t.Fatalf("late info of binding %d size = %d, want %d", info.BindingIndex, info.Size, want)
				}
			}
			dynamic := buildDynamicBindings(layout, entries)
			if len(dynamic) != n/2 {
				t.Fatalf("dynamic bindings = %d, want %d", len(dynamic), n/2)
			}
			for i, d := range dynamic {
				if d.Binding != uint32(2*i) || d.BindingEnd != uint64(d.Binding+1)*4 {
					t.Fatalf("dynamic binding %d = %+v", i, d)
				}
			}
			if got := len(buildBindGroupUsages(layout, entries).Buffers); got != n {
				t.Fatalf("buffer usages = %d, want %d", got, n)
			}
		})
	}
}

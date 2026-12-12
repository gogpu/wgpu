//go:build !(js && wasm)

package core

import (
	"errors"
	"fmt"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/hal"
)

// TestValidateBindGroupDescriptorLookupSizes runs the binding checks of
// ValidateBindGroupDescriptor on a group small enough for the linear search
// and on one large enough for the map: both report the same errors.
func TestValidateBindGroupDescriptorLookupSizes(t *testing.T) {
	for _, n := range []int{3, linearBindingSearchMax, linearBindingSearchMax + 1, 3 * linearBindingSearchMax} {
		layout := make([]gputypes.BindGroupLayoutEntry, n)
		entries := make([]gputypes.BindGroupEntry, n)
		for i := range layout {
			// Out of binding order, so the lookup cannot rely on position.
			layout[i].Binding = uint32(n - 1 - i)
			entries[i].Binding = uint32(i)
		}
		validate := func(entries []gputypes.BindGroupEntry) error {
			desc := &hal.BindGroupDescriptor{Label: "lookup", Layout: mockBindGroupLayout{}, Entries: entries}
			return ValidateBindGroupDescriptor(desc, layout, nil, nil, nil, gputypes.Limits{}, gputypes.Features(0))
		}
		t.Run(fmt.Sprintf("%d entries", n), func(t *testing.T) {
			if err := validate(entries); err != nil {
				t.Fatalf("valid group: %v", err)
			}
			duplicate := append([]gputypes.BindGroupEntry(nil), entries...)
			duplicate[n-1].Binding = duplicate[n-2].Binding
			requireBindGroupError(t, validate(duplicate), CreateBindGroupErrorDuplicateBinding, duplicate[n-1].Binding)
			missing := append([]gputypes.BindGroupEntry(nil), entries...)
			missing[n/2].Binding = uint32(n + 7)
			requireBindGroupError(t, validate(missing), CreateBindGroupErrorMissingBindingDeclaration, uint32(n+7))
		})
	}
}

func requireBindGroupError(t *testing.T, err error, kind CreateBindGroupErrorKind, binding uint32) {
	t.Helper()
	var cbge *CreateBindGroupError
	if !errors.As(err, &cbge) {
		t.Fatalf("error = %v, want a CreateBindGroupError", err)
	}
	if cbge.Kind != kind || cbge.Binding != binding {
		t.Fatalf("error kind %v binding %d, want kind %v binding %d", cbge.Kind, cbge.Binding, kind, binding)
	}
}

// TestLayoutEntryFinder: the linear search and the map agree, the last entry
// of a repeated binding winning in both.
func TestLayoutEntryFinder(t *testing.T) {
	for _, n := range []int{4, linearBindingSearchMax + 4} {
		entries := make([]gputypes.BindGroupLayoutEntry, n)
		for i := range entries {
			entries[i] = gputypes.BindGroupLayoutEntry{Binding: uint32(i % (n - 1))}
		}
		f := newLayoutEntryFinder(entries)
		if got := f.find(0); got != &entries[n-1] {
			t.Fatalf("%d entries: find(0) = %+v, want the last entry of binding 0", n, got)
		}
		if got := f.find(1); got != &entries[1] {
			t.Fatalf("%d entries: find(1) = %+v, want entry 1", n, got)
		}
		if got := f.find(uint32(n)); got != nil {
			t.Fatalf("%d entries: find(%d) = %+v, want nil", n, n, got)
		}
	}
}

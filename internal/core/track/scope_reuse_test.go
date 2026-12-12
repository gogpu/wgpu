//go:build !(js && wasm)

package track

import "testing"

// TestGrowZeroed checks that growZeroed grows to the requested length in
// one step, leaves the existing elements alone and zeroes the new ones even
// when it reuses capacity holding stale values.
func TestGrowZeroed(t *testing.T) {
	s := []BufferUses{BufferUsesCopySrc, BufferUsesVertex}
	if got := growZeroed(s, 1); len(got) != 2 {
		t.Fatalf("shrinking request: len %d, want 2", len(got))
	}
	s = growZeroed(s, 4097)
	if len(s) != 4097 {
		t.Fatalf("len %d, want 4097", len(s))
	}
	if s[0] != BufferUsesCopySrc || s[1] != BufferUsesVertex {
		t.Fatalf("existing elements changed: %v %v", s[0], s[1])
	}
	for i, u := range s[2:] {
		if u != BufferUsesNone {
			t.Fatalf("element %d = %v, want None", i+2, u)
		}
	}

	stale := []BufferUses{BufferUsesStorageWrite, BufferUsesStorageWrite, BufferUsesStorageWrite}[:1]
	stale = growZeroed(stale, 3)
	if stale[1] != BufferUsesNone || stale[2] != BufferUsesNone {
		t.Fatalf("reused capacity kept stale values: %v", stale)
	}
}

// TestUsageScopes_ReuseAtHighIndex reuses one buffer and one texture usage
// scope across clears the way a compute pass reuses its dispatch scope, with
// a high tracker index: nothing a cleared scope held may leak into the next
// use, and consumers see only the current use.
func TestUsageScopes_ReuseAtHighIndex(t *testing.T) {
	const high TrackerIndex = 4096

	buffers := NewBufferUsageScope()
	textures := NewTextureUsageScope()
	encBuffers := NewEncoderBufferTracker()
	encTextures := NewEncoderTextureTracker()

	if err := buffers.SetUsage(high, BufferUsesStorageWrite); err != nil {
		t.Fatalf("SetUsage: %v", err)
	}
	if err := buffers.SetUsage(3, BufferUsesUniform); err != nil {
		t.Fatalf("SetUsage: %v", err)
	}
	if err := textures.SetSubresourceUsage(high, selectMipLevel(1), TextureUsesStorageWrite); err != nil {
		t.Fatalf("SetSubresourceUsage: %v", err)
	}
	encBuffers.SetFromScope(buffers)
	encTextures.SetFromScope(textures)

	buffers.Clear()
	textures.Clear()
	if buffers.IsUsed(high) || buffers.IsUsed(3) || textures.IsUsed(high) || !textures.IsEmpty() {
		t.Fatal("a cleared scope still reports a use")
	}

	// A usage that would conflict with the cleared one must be accepted.
	if err := buffers.SetUsage(high, BufferUsesUniform); err != nil {
		t.Fatalf("SetUsage after Clear: %v", err)
	}
	if got := buffers.GetUsage(high); got != BufferUsesUniform {
		t.Fatalf("usage after Clear = %v, want Uniform", got)
	}
	if err := textures.SetUsage(high, TextureUsesResource); err != nil {
		t.Fatalf("SetUsage after Clear: %v", err)
	}
	if got := textures.GetUsage(high); got != TextureUsesResource {
		t.Fatalf("texture usage after Clear = %v, want Resource", got)
	}

	// Only the buffer used now moves; index 3 is not in this scope.
	transitions := encBuffers.SetFromScope(buffers)
	if len(transitions) != 1 || transitions[0].Index != high ||
		transitions[0].Usage.From != BufferUsesStorageWrite || transitions[0].Usage.To != BufferUsesUniform {
		t.Fatalf("buffer transitions = %+v", transitions)
	}
	if got := encBuffers.EndUsage(3); got != BufferUsesUniform {
		t.Fatalf("index 3 end usage = %v, want Uniform (untouched)", got)
	}
	textureTransitions := encTextures.SetFromScope(textures)
	if len(textureTransitions) == 0 {
		t.Fatal("no texture transition from the storage-written level")
	}
	for _, transition := range textureTransitions {
		if transition.Index != high || transition.Usage.To != TextureUsesResource {
			t.Fatalf("texture transition = %+v", transition)
		}
	}
}

// TestUsageScopes_TransitionsInIndexOrder checks that a scope's usages reach
// the trackers in ascending index order whatever order they were added in.
func TestUsageScopes_TransitionsInIndexOrder(t *testing.T) {
	buffers := NewBufferUsageScope()
	device := NewBufferTracker()
	for _, index := range []TrackerIndex{9, 2, 5} {
		device.InsertSingle(index, BufferUsesCopyDst)
		if err := buffers.SetUsage(index, BufferUsesUniform); err != nil {
			t.Fatalf("SetUsage: %v", err)
		}
	}
	transitions := device.Merge(buffers)
	if len(transitions) != 3 || transitions[0].Index != 2 || transitions[1].Index != 5 || transitions[2].Index != 9 {
		t.Fatalf("transitions = %+v, want indices 2, 5, 9", transitions)
	}
}

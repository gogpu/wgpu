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

// TestEncoderTrackers_Reset reuses command-buffer trackers the way the core
// tracker pool does: after Reset nothing of the previous command buffer may
// be visible, and the next command buffer's first uses start fresh.
func TestEncoderTrackers_Reset(t *testing.T) {
	const high TrackerIndex = 4096

	buffers := NewEncoderBufferTracker()
	buffers.SetSingle(high, BufferUsesStorageWrite)
	buffers.SetSingle(high, BufferUsesCopySrc)
	buffers.SetSingle(2, BufferUsesVertex)
	textures := NewEncoderTextureTracker()
	textures.AppendSingle(nil, high, selectMipLevel(1), TextureUsesColorTarget)

	buffers.Reset()
	textures.Reset()
	if !buffers.IsEmpty() || buffers.IsUsed(high) || buffers.IsUsed(2) {
		t.Fatal("reset buffer tracker still reports a use")
	}
	if !textures.IsEmpty() || textures.IsUsed(high) {
		t.Fatal("reset texture tracker still reports a use")
	}

	// First uses again: no transition, start and end are the new usage.
	if _, needed := buffers.SetSingle(high, BufferUsesUniform); needed {
		t.Fatal("first use after Reset produced a transition")
	}
	if buffers.StartUsage(high) != BufferUsesUniform || buffers.EndUsage(high) != BufferUsesUniform {
		t.Fatalf("start/end after Reset = %v/%v, want Uniform", buffers.StartUsage(high), buffers.EndUsage(high))
	}
	if got := textures.AppendSingle(nil, high, TextureSelector{}, TextureUsesResource); len(got) != 0 {
		t.Fatalf("first texture use after Reset produced transitions %+v", got)
	}
	if textures.StartUsage(high) != TextureUsesResource || textures.EndUsage(high) != TextureUsesResource {
		t.Fatalf("texture start/end after Reset = %v/%v, want Resource (whole)", textures.StartUsage(high), textures.EndUsage(high))
	}

	// The device merge sees only the current command buffer's uses.
	device := NewBufferTracker()
	device.InsertSingle(2, BufferUsesCopyDst)
	device.InsertSingle(high, BufferUsesCopyDst)
	transitions := device.MergeEncoder(buffers)
	if len(transitions) != 1 || transitions[0].Index != high {
		t.Fatalf("merge after Reset = %+v, want only index %d", transitions, high)
	}
	if got := device.GetUsage(2); got != BufferUsesCopyDst {
		t.Fatalf("index 2 after merge = %v, want CopyDst (not in this command buffer)", got)
	}
}

// TestUsageScopes_ReplaceUsageOwnsIndex checks that ReplaceUsage on an index
// the scope does not own yet puts it on the used list: the trackers that
// consume the scope see it, and Clear forgets it. Replacing an owned index
// must not list it twice.
func TestUsageScopes_ReplaceUsageOwnsIndex(t *testing.T) {
	const high TrackerIndex = 4096

	buffers := NewBufferUsageScope()
	buffers.ReplaceUsage(high, BufferUsesCopyDst)
	buffers.ReplaceUsage(high, BufferUsesCopySrc)
	if len(buffers.used) != 1 {
		t.Fatalf("used = %v, want one entry for index %d", buffers.used, high)
	}
	encBuffers := NewEncoderBufferTracker()
	encBuffers.SetSingle(high, BufferUsesCopyDst)
	transitions := encBuffers.SetFromScope(buffers)
	if len(transitions) != 1 || transitions[0].Index != high || transitions[0].Usage.To != BufferUsesCopySrc {
		t.Fatalf("buffer transitions = %+v, want CopyDst -> CopySrc on %d", transitions, high)
	}
	buffers.Clear()
	if buffers.IsUsed(high) || len(buffers.used) != 0 {
		t.Fatal("Clear left the replaced buffer usage in the scope")
	}
	if got := encBuffers.SetFromScope(buffers); len(got) != 0 {
		t.Fatalf("cleared scope produced transitions %+v", got)
	}

	textures := NewTextureUsageScope()
	textures.ReplaceUsage(high, TextureUsesCopyDst)
	textures.ReplaceUsage(high, TextureUsesResource)
	if len(textures.used) != 1 {
		t.Fatalf("used = %v, want one entry for index %d", textures.used, high)
	}
	encTextures := NewEncoderTextureTracker()
	encTextures.AppendSingle(nil, high, TextureSelector{}, TextureUsesCopyDst)
	textureTransitions := encTextures.SetFromScope(textures)
	if len(textureTransitions) != 1 || textureTransitions[0].Index != high ||
		textureTransitions[0].Usage.From != TextureUsesCopyDst || textureTransitions[0].Usage.To != TextureUsesResource {
		t.Fatalf("texture transitions = %+v, want CopyDst -> Resource on %d", textureTransitions, high)
	}
	device := NewTextureTracker()
	device.InsertSingle(high, TextureUsesCopyDst)
	if got := device.Merge(textures); len(got) != 1 || got[0].Usage.To != TextureUsesResource {
		t.Fatalf("device merge = %+v, want one transition to Resource", got)
	}
	textures.Clear()
	if textures.IsUsed(high) || !textures.IsEmpty() || len(textures.used) != 0 {
		t.Fatal("Clear left the replaced texture usage in the scope")
	}
	if got := encTextures.SetFromScope(textures); len(got) != 0 {
		t.Fatalf("cleared scope produced transitions %+v", got)
	}
}

// TestEncoderTrackers_AppendFromNilScope checks that applying no scope
// leaves the caller's list as it is.
func TestEncoderTrackers_AppendFromNilScope(t *testing.T) {
	bufferList := []PendingTransition{{Index: 1}}
	if got := NewEncoderBufferTracker().AppendFromScope(bufferList, nil); len(got) != 1 || got[0].Index != 1 {
		t.Fatalf("buffer AppendFromScope(nil) = %+v, want the list unchanged", got)
	}
	textureList := []TexturePendingTransition{{Index: 2}}
	if got := NewEncoderTextureTracker().AppendFromScope(textureList, nil); len(got) != 1 || got[0].Index != 2 {
		t.Fatalf("texture AppendFromScope(nil) = %+v, want the list unchanged", got)
	}
}

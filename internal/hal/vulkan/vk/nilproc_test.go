//go:build !(js && wasm)

package vk

import "testing"

// TestCreateAccelerationStructureKHRNilProcGuard locks in the generated wrapper's refusal when
// the driver procedure is not loaded. The guard is binding-level defense: on the pinned goffi
// (v0.6.8) CallFunction already rejects a nil function pointer (ffi.go:325), so the pre-guard
// wrapper also failed closed through the Tier-1 transport-error check — the historical
// silent-zero behavior (gogpu#119) no longer exists at the FFI layer, and this test exists so it
// cannot come back unnoticed at the binding either.
func TestCreateAccelerationStructureKHRNilProcGuard(t *testing.T) {
	var c Commands // every proc pointer is nil

	if got := c.CreateAccelerationStructureKHR(0, nil, nil, nil); got != ErrorInitializationFailed {
		t.Fatalf("CreateAccelerationStructureKHR with a nil proc = %d, want ErrorInitializationFailed", got)
	}
}

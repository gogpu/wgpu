//go:build !(js && wasm)

package hal

import (
	"maps"
	"testing"
)

// RestoreBackendsAfter saves the backend registry and puts it back when tb
// ends, so a test that registers mock backends does not leak them into the
// tests after it (or into the next run under -count).
func RestoreBackendsAfter(tb testing.TB) {
	tb.Helper()
	backendsMu.Lock()
	saved := maps.Clone(backends)
	backendsMu.Unlock()
	tb.Cleanup(func() {
		backendsMu.Lock()
		backends = saved
		backendsMu.Unlock()
	})
}

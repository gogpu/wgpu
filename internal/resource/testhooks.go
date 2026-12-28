//go:build !rust && !(js && wasm)

package resource

// testHookAfterBeginMap is a package test seam called by Buffer.MapAsync after
// BeginMap succeeded and before RegisterPendingMap. Tests pause there to run
// Device.Release in the window. It is nil outside tests.
var testHookAfterBeginMap func()

// SetTestHookAfterBeginMap installs or clears the MapAsync pause seam. It is
// test-only and not safe for concurrent use with MapAsync.
func SetTestHookAfterBeginMap(fn func()) {
	testHookAfterBeginMap = fn
}

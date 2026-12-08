// Package gofilinked exists only for the temporary Windows race diagnostic
// (branch diag/windows-race-stress, PR #466). It links goffi into the test
// binary and executes zero FFI, so the stress loop can tell a link-time
// co-location apart from a goffi call-path trigger.
package gofilinked

import (
	_ "github.com/go-webgpu/goffi/ffi"
)

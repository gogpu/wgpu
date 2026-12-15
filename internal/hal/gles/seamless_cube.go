// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build (windows || linux) && !(js && wasm)

package gles

// seamlessCubeMapsNeedEnable reports whether the context filters each cube
// face on its own until GL_TEXTURE_CUBE_MAP_SEAMLESS is enabled. WebGPU
// filters across cube edges. Desktop GL has the switch from 3.2 and starts
// with it off; GLES 3.0 and later always filter across edges and have no
// such switch.
func seamlessCubeMapsNeedEnable(isES bool, glMajor, glMinor int) bool {
	return !isES && glVersionAtLeast(glMajor, glMinor, isES, [2]int{0, 0}, [2]int{3, 2})
}

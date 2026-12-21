//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package vk

import (
	"errors"
	"unsafe"

	"github.com/go-webgpu/goffi/ffi"
	"github.com/go-webgpu/goffi/types"
)

// Allocation-free FFI calls for the generated wrappers (commands_gen.go).
//
// goffi's convention passes every argument by address: avalue[i] points to
// the value of argument i. ffi.CallFunction leaks avalue (it reaches the
// architecture code through an interface call), so in a wrapper written as
//
//	args := [2]unsafe.Pointer{unsafe.Pointer(&device), unsafe.Pointer(&pInfo)}
//	ffi.CallFunction(&sig, fn, unsafe.Pointer(&result), args[:])
//
// the compiler moves args, every parameter and the result to the heap: one
// allocation each, on every call. goffi wants that escape for one reason
// only. Its call path copies the value of each pointer argument into an
// integer register word before the C call, and Go memory reached through
// such a word must not move: the goroutine stack moves when it grows, which
// can happen in the Go code between that copy and the switch to the system
// stack, or in a Go callback the C function makes (a validation-layer
// debug messenger, for instance).
//
// Only the pointer arguments need that. The argument block, the scalar
// arguments and the result are read and written by Go code, through
// unsafe.Pointer values, which the runtime updates when it moves a stack;
// none of their own addresses reaches C. So the generated wrappers split
// the two, the way cgo-generated calls do:
//
//   - ffiCall hides avalue and rvalue from escape analysis, so the argument
//     block, the scalars and the result stay on the wrapper's stack;
//   - each pointer argument (a *T parameter, or the decayed pointer of a C
//     array parameter) is passed to ffiEscape under ffiAlwaysFalse, which
//     keeps its target on the heap exactly as before. This is cgo's
//     "if _Cgo_always_false { _Cgo_use(p) }", and like cgo the generator
//     emits it after the call, so the pointers are live until it returns.
//
// char* and T** parameters are uintptr in the wrappers: ffiEscape cannot
// see them, so their memory is the caller's to keep alive and in place
// (see the package documentation of internal/hal/vulkan).
//
// The memory a pointer argument reaches is therefore heap (or C, or global)
// memory, as it was when avalue itself escaped, and Vulkan reads it only
// during the call; nothing changes for callers.

// ffiAlwaysFalse is never set; it guards the ffiEscape calls so they never
// run, while the compiler still has to assume they might.
var ffiAlwaysFalse bool

// ffiEscapeSink is a function escape analysis cannot see into: it is a
// variable, so ffiEscape's argument leaks to the heap.
var ffiEscapeSink = func(unsafe.Pointer) {}

// ffiEscape makes p escape: whatever p points to, and everything reachable
// from it, is allocated on the heap. Generated code calls it only under
// ffiAlwaysFalse.
func ffiEscape(p unsafe.Pointer) {
	ffiEscapeSink(p)
}

// errFFIStructResult is returned by ffiCall for a signature whose result is
// a struct, which it does not support (see ffiCall).
var errFFIStructResult = errors.New("vk: ffiCall does not support struct results")

// ffiCall is ffi.CallFunction for the generated wrappers, without the C
// errno, which Vulkan does not use (VkResult is the API error). Unlike
// ffi.CallFunction it does not make avalue or rvalue escape; see the comment
// at the top of this file for why that is safe. Callers must keep every
// pointer argument escaping (ffiEscape).
//
// The result must be a scalar: a struct result may be returned through a
// hidden pointer that C writes during the call, so rvalue would have to stay
// in place, and ffiCall refuses it. No Vulkan command returns a struct.
func ffiCall(cif *types.CallInterface, fn, rvalue unsafe.Pointer, avalue []unsafe.Pointer) error {
	if cif != nil && cif.ReturnType != nil && cif.ReturnType.Kind == types.StructType {
		return errFFIStructResult
	}
	args := unsafe.Slice((*unsafe.Pointer)(noescape(unsafe.Pointer(unsafe.SliceData(avalue)))), len(avalue))
	_, err := ffi.CallFunction(cif, fn, noescape(rvalue), args)
	return err
}

// noescape hides a pointer from escape analysis. It is the identity
// function: p goes through a uintptr variable, which escape analysis does not
// follow, and is read back as the same pointer. It does what runtime.noescape
// (internal/abi.NoEscape) does, which code outside the standard library
// cannot call; reading the word back instead of converting the uintptr keeps
// go vet's unsafeptr check quiet.
//
// It must not call anything: a call could grow the goroutine stack and move
// it while the address is held as a uintptr, which the runtime does not
// update, and noescape would return the old address. Under -race (or
// -d=checkptr) the compiler inserts a checkptr call into the conversion
// below, so checkptr is turned off here; nosplit keeps the prologue from
// growing the stack.
//
//go:nosplit
//go:nocheckptr
func noescape(p unsafe.Pointer) unsafe.Pointer {
	x := uintptr(p)
	return *(*unsafe.Pointer)(unsafe.Pointer(&x))
}

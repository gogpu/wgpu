//go:build !(js && wasm)

// Copyright 2025 The GoGPU Authors
// SPDX-License-Identifier: MIT

// Package vulkan provides Pure Go Vulkan backend for the HAL.
//
// This backend uses goffi for cross-platform Vulkan API calls, requiring no CGO.
// Function pointers are loaded dynamically from vulkan-1.dll (Windows),
// libvulkan.so.1 (Linux), MoltenVK (macOS), or libvulkan.so (Android).
//
// Caller contract: the vk wrappers take char* and T** parameters (names,
// arrays of pointers such as ppEnabledExtensionNames, and the same fields in
// create-info structs) as uintptr, which neither the compiler nor ffiEscape
// tracks, so the caller keeps that memory alive and in place (heap, C or
// global memory, runtime.KeepAlive past the call) for as long as Vulkan reads it.
//
// # Architecture
//
// The backend follows wgpu-hal patterns:
//   - Instance: VkInstance wrapper with extension loading
//   - Adapter: VkPhysicalDevice enumeration and capabilities
//   - Device: VkDevice with queues and memory allocator
//   - Queue: Command submission and synchronization
//   - Resources: Buffers, textures, pipelines with Vulkan objects
//
// # Memory Management
//
// Unlike OpenGL, Vulkan requires explicit memory allocation. This backend
// implements a pool-based memory allocator similar to gpu-allocator.
//
// # Platform Support
//
//   - Windows: vulkan-1.dll + VK_KHR_win32_surface
//   - Linux: libvulkan.so.1 + VK_KHR_xlib_surface/VK_KHR_wayland_surface
//   - macOS: MoltenVK + VK_EXT_metal_surface
//   - Android/arm64 preview: libvulkan.so + VK_KHR_android_surface (API 29+)
package vulkan

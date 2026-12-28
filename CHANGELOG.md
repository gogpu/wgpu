# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Experimental public ray-query API** (#452, by @ahmedtd). Behind `FeatureRayQuery`: `Blas` and `Tlas`
  resources, `Device.CreateBlas`/`CreateTlas`, `CommandEncoder.BuildAccelerationStructures` and
  `BindGroupEntry.AccelerationStructure`. Builds validate resources, sizes and device rules, share a scratch
  buffer, stage TLAS instances and check BLAS-before-TLAS use at submit; `Tlas` stores instance slots by value,
  compacts empty slots at build, retains BLAS references on `SetInstance`/`SetAll` and reads one slot without
  allocating through `InstanceAt`. The Rust FFI and browser backends return `ErrUnsupported` for the
  acceleration-structure calls. Examples: `ray-traced-triangle` and `ray-scene`. Requires a backend/device that
  exposes `FeatureRayQuery`; no real-hardware Metal ray-tracing evidence exists yet.

- **`wgputest.Survivors` survivor diagnostic** (#473). `wgputest.Survivors(*wgpu.Device) []Survivor` returns,
  after `Device.Release`, the live child resources the teardown sweep had to destroy — typed `SurvivorKind` and
  descriptor label, in sweep order — and nil before Release or after a clean Release. The result is a copy, a nil
  device is safe, and rust/browser builds return nil.

### Fixed

- **Metal: build TLASes with the indirect 72-byte instance layout** (#456, by @janearc). The default 64-byte
  `MTLAccelerationStructureInstanceDescriptor` indexes BLASes through a descriptor array the HAL never fills, so a
  TLAS built empty and every ray missed. TLAS builds now use
  `MTLAccelerationStructureInstanceDescriptorTypeIndirect` and pack the 72-byte
  `MTLIndirectAccelerationStructureInstanceDescriptor` (column-major transform, mask, userID from `CustomData`,
  and the BLAS's `gpuResourceID` at offset 64); the adapter reports `RawTlasInstanceSize` 72.

- **Metal: ray tracing is offered only on devices that support it; a TLAS build with a zero BLAS address is
  refused** (#531). The Metal adapter now queries `supportsRaytracing` and `supportsRaytracingFromRender` (macOS 15+ /
  iOS 18+) and advertises `FeatureRayQuery` only when the device reports ray tracing; opening a device that
  requests the feature on an unsupported adapter fails instead of reaching a driver that aborts. Core's
  `BuildAccelerationStructures` rejects a TLAS instance whose BLAS has device address 0 with a clear error (on
  Metal, a zero `gpuResourceID`) rather than handing it to the driver.

- **Core: `Queue.WriteTexture` writes larger than one staging buffer no longer corrupt the texture or the next
  buffer write** (#534, by @RaahilRussell). A write whose staged size exceeded `MaxStagingBufferSize` (64 MiB by
  default) was staged in several buffers but recorded one copy from the first, so the copy read past the end of
  that buffer for the remaining rows, and the leftover staging chunk list was then taken by the next
  `Queue.WriteBuffer`, which copied the texture's chunks into its destination and crashed in `vkCmdCopyBuffer`
  once they had been destroyed (#528). Such a write is now split into bands — whole images when they fit, block
  rows of one image otherwise — each with its own staging buffer and copy; a single aligned row larger than a
  staging buffer returns an error instead of copying short.

- **Device: a resource creation racing `Device.Release` is rejected and its HAL object destroyed on the live
  device** (#473). Resource creations now enter a per-device creation barrier before their HAL call and commit
  atomically with the device's close state; a creation that loses the race returns the released error instead of a
  live handle, and the device waits for its cleanup before destroying the HAL device. Core child destroys also
  look up the HAL device under the exclusive snatch lock, closing the window in which `Device.Destroy` could
  destroy the device between a child's read check and its HAL destroy. `Device.Release` logs a failed `WaitIdle` at
  error level instead of discarding it.

- **Device: `Device.Release` tears down every remaining live child resource before destroying the backend device**
  (#473). A per-device registry tracks every resource created through the device — buffers, textures and their
  views (including views of acquired surface textures), samplers, bind groups and layouts, shader modules,
  render/compute pipelines, query sets, fences and ray-query acceleration structures — and `Release` destroys the
  ones the application left alive in dependency order while the backend device is still alive. Each child is
  destroyed exactly once: a later child `Release` or GC cleanup is a no-op, the destroy queue drains and closes
  before the device destroy, pending buffer maps wake with `ErrBufferDestroyed` and mapped ranges detach, and
  pending-map registration is atomic with the device lifecycle so a `MapAsync` racing `Release` cannot re-add a
  destroyed buffer after the final abort. Reconfiguring, unconfiguring or releasing a surface destroys its
  registered texture views before the old swapchain is unconfigured, replaced or destroyed. Direct `core.Device.Destroy`
  callers run the same sweep. A debug log line reports torn-down survivors when logging is enabled, and
  `wgputest.Survivors` exposes the report to tests.

## [0.35.15] - 2026-12-20

### Changed

- **HAL: fewer allocations in DX12 and Vulkan render recording and submission** (#524, by @Uzer007-admin). DX12
  keeps the first subresource inline per resource, snapshots a command list into two owned slices, reads
  scheduled states on first use while planning a submission, commits touched texture states under the owner lock
  after execution, and grows the idle barrier list pool with demand up to four pairs per in-flight frame (only
  fence-completed pairs return). Partial texture state vectors grow to the subresource count, filling missing
  entries from subresource zero's original state before applying updates. Vulkan reuses render pass arguments in
  the encoder pool and submit arguments under the queue lock — inline arrays fit three swapchains plus relay and
  timeline semaphores with dynamic overflow, and Reset drops borrowed pointers on success and failure — reuses
  the swapchain's presentation descriptor and skips coherent-map formatting when debug logging is off. Allocation
  counts: DX12 submit 147/322 → 101/221 and record 243 → 174; Vulkan submit 85/179 → 74/160 and record 154 → 142;
  DX12 state summary 55 → 2 for 8 single-layer textures and 223 → 58 for 8×16 layers; coherent `MapBuffer` 6 → 0.
  No public API change.

### Fixed

- **Metal: no CPU writes into textures the GPU has written** (#527, by @samyfodil). On the Apple Paravirtual GPU
  of virtualized macOS (GitHub's macOS runners), a `Queue.WriteTexture` into a Metal Shared texture through
  `replaceRegion:` wiped what the GPU had drawn into the texture's other images, even after the GPU work had
  completed: clearing the six layers of an array texture in render passes and writing mip 1 read back all six
  layers of mip 0 as zero. A Metal texture now records when the GPU may write it — a copy destination in
  `CopyBufferToTexture`/`CopyTextureToTexture`, a color, resolve or depth/stencil attachment of a render pass, or
  created with `StorageBinding` — and `IsHostWritable` becomes false from then on, so `WriteTexture` takes the
  staging blit; CPU-only Shared textures keep the `replaceRegion:` fast path. `TestWriteTextureKeepsDrawnImages`
  covers it on every backend and fails on `macos-26` runners without the fix.

## [0.35.14] - 2026-12-20

### Changed

- **Dependencies: naga v0.22.11 and webgpu v0.6.3** (dependency updates, PATCH; no public API change). naga
  v0.22.11 makes WGSL `f64` and the `lf` literal suffix require `enable wgpu_f64;`, matching Rust naga's
  `wgpu_f64` enable extension: a shader that used `f64` or `lf` with no enable was accepted before and is now
  rejected, and a shader that enabled `wgpu_f64` was rejected as an unknown extension before and now compiles.
  **Migration:** add `enable wgpu_f64;` at the top of any WGSL shader that uses `f64` or `lf`. webgpu v0.6.3
  raises its `golang.org/x/sys` requirement to v0.51.0 (used by its Windows examples); through module graph
  selection wgpu's own `golang.org/x/sys` pin moves from v0.47.0 to v0.51.0 for every build (not only `-tags
  rust`), and x/sys v0.51.0's `go.mod` requires Go 1.26.0, covered by wgpu's Go 1.27 floor; the Go floor stays
  1.27.

## [0.35.13] - 2026-12-17

### Added

- **SPIR-V shader modules on Metal, GLES and DX12** (#523, by @samyfodil). Metal, GLES and DX12 compile from
  naga IR, which core gave them for a WGSL module only, so a SPIR-V module failed at pipeline creation: Metal
  reported "shader module has no WGSL source", GLES "shader source has no WGSL code", and DX12 stored the words
  as pre-compiled bytecode. `shaderir.LowerDescriptor` now lowers a SPIR-V source with `shaderir.LowerSPIRV` —
  `spirv.Parse` keeping the coordinate space, then validation: Metal and GLES lower any SPIR-V source, DX12 those
  that start with the SPIR-V magic number and keeps taking other words as pre-compiled bytecode; on the DXIL path
  a SPIR-V module's shader cache source is its bytes. Vulkan and the software backend keep running the words.
  Tests cover Vulkan, Metal, DirectX 12 (FXC and DXIL), OpenGL ES and Software — `TestSPIRVModuleRender` (uniform
  visible to both stages and to the vertex stage alone) and `TestSPIRVModuleCompute` — plus GPU-less `shaderir`
  tests.

### Changed

- **Dependency: naga v0.22.10** (bumped in #523). Brings the MSL fixes of gogpu/naga#290, gogpu/naga#291 and gogpu/naga#292 — an MSL entry
  point takes only the globals it names or refers to (needed for a module whose uniform only the vertex stage
  sees), scalar `distance`/`length` written as `metal::abs`, and fixed-size array elements padded to the array's
  stride.

### Fixed

- **Metal: keep queue order for writes into host-writable textures** (#522, by @samyfodil). A write into a
  host-writable texture (Metal Shared storage on Apple Silicon) went straight to the texture through
  `replaceRegion`, ahead of the work submitted before it, so a render pass that cleared the texture, as its first
  use often does, ran after the write and left it zero; a copy already waiting in the staging belt landed after
  it too. The direct write is now taken only when nothing before it can still reach the texture: no copy waits in
  the belt and the GPU has completed every submission; otherwise the write goes through the belt like any other,
  ordered as WebGPU orders queue operations. The Metal completion tracking is fail-closed for this path: the
  completion handler is registered before any command buffer is committed, and if its block cannot be created
  `Submit` commits nothing and returns an error — the frame slot goes back, the submission index is not spent,
  and each command buffer keeps its budget unit until it is destroyed.

## [0.35.12] - 2026-12-16

### Changed

- **Dependencies: goffi v0.6.10 and webgpu v0.6.2** (dependency updates, PATCH; no API change). goffi v0.6.10 aligns
  small composite and HFA arguments per target ABI on arm64, uses no vector registers for Windows arm64 variadic
  calls, pools by-reference struct copies on Windows amd64/arm64 (up to the 512-byte inline buffer), and keeps
  System V amd64 refilled argument blocks in inline stack words; errno, callbacks and the Linux/Windows call slots
  are unchanged since v0.6.9. webgpu v0.6.2 bumps its goffi requirement to v0.6.10 (the `-tags rust` build only);
  Go floor stays 1.27.

### Fixed

- **GLES: CopyTextureToBuffer writes the GL buffer, not only its shadow** (#518, by @samyfodil). The readback landed
  in the destination's CPU shadow alone: `MapBuffer` read the shadow, so copying into a mappable buffer worked, but a
  buffer-to-buffer copy, vertex fetch or shader read the GL buffer the copy never wrote and got zeros. The copied
  rows are now written into the GL buffer as well — per row at `base + row * stride` when `bytesPerRow` leaves
  padding between them, one contiguous `glBufferSubData` when the stride equals the row length; the padding between
  rows and images stays untouched.
- **Metal: point-list pipelines draw points at one pixel** (#521, by @samyfodil). Such a pipeline drew its points at
  a size Metal leaves undefined — nothing at all on an Apple M4, large squares elsewhere — because Metal takes a
  point's size only from a vertex function that writes `[[point_size]]`, which WGSL cannot write. The vertex stage
  of a point-list pipeline is now built with naga's `AllowAndForcePointSize`, which outputs 1.0, as Rust
  wgpu-hal's Metal backend does for a pipeline of the point primitive class.

## [0.35.11] - 2026-12-15

### Fixed

- **Metal: release the present command buffer after commit.** `Queue.Present` created its empty present command
  buffer with `newBudgetedCommandBuffer`, which retains it past the scoped autorelease pool drain, and never
  released that reference — one `MTLCommandBuffer` leaked per presented frame. It is now released after commit
  (after `waitUntilScheduled` and `present` on the transaction path), as the staging writes and `WaitIdle`
  already do. Reported in #460 by @Inmovilizame.
- **Software: run the fragment shader of vertex-buffer draws and fill missing vertex components** (#517, by
  @samyfodil). A pipeline whose vertex shader writes no `@location` output never ran its fragment shader — the
  draw took its colour from the first uniform buffer or white; it now runs per pixel when the shader reads any
  per-fragment input and once for the draw when it reads none, as the no-vertex-buffer path does. A vertex input
  wider than its attribute's format took 0 for the missing components instead of WebGPU's `(0, 0, 0, 1)`: a
  `vec4<f32>` position fed by a `Float32x2` attribute had `w = 0` and the primitive was lost.

## [0.35.10] - 2026-12-15

### Changed

- **Dependency: gpucontext v0.32.3** (dependency update, PATCH). Adds `KeyEvent.LayoutText` and changes
  `EventSource.OnKeyPress`/`OnKeyRelease` to take `KeyEvent` (breaking, pre-1.0); wgpu uses neither `KeyEvent` nor
  `EventSource`, and the module's gputypes requirement rises to v0.9.3, already the version wgpu pins. No
  public-surface change and no go-line change.

### Fixed

- **Metal: upload `_buffer_sizes` only for an entry point that reads it** (#484, by @cssbruno). The sizes list was
  built from the whole module's runtime-sized arrays for every entry point of a stage, while naga declares the
  `_buffer_sizes` argument only on an entry point that uses one. An entry point that uses no runtime-sized array now
  carries no sizes bindings and reads no sizes upload; one that uses any keeps the module-wide list, as naga numbers
  the fields over the module. The `RequiresSizesBuffer` check still reads the module-wide list, so a module that
  needs sizes with no slot is still refused.

## [0.35.9] - 2026-12-14

### Fixed

- **DX12: stage texture writes at the backend's copy offset alignment** (#510, by @samyfodil). A `Queue.WriteTexture`
  in a pending-writes batch could be silently dropped when its staging offset was not a multiple of 512
  (`D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`, the adapter's `hal.Alignments.BufferCopyOffset`): after a 15×465 RGBA8
  write, the next write started at offset 119040 (256 mod 512), `planBufferTextureCopies` could not represent the
  footprint and recorded no copy and no error. Texture writes now stage at `max(256, BufferCopyOffset)` through
  `staging.Belt.AllocateAligned`, which aligns the allocation's start offset (Rust wgpu's `StagingBelt::allocate`
  takes an alignment per call; Rust wgpu-core avoids the case by giving each `write_texture` its own staging buffer
  at offset 0); buffer writes keep their 8-byte packing, and a failed write's rollback restores the offset including
  the padding.

## [0.35.8] - 2026-12-14

### Fixed

- **Metal: completion blocks forget their block pointer when they fire** (#475, by @cssbruno). The three
  `addCompletedHandler:` callbacks (staging release, frame completion, GPU completion tracking) dropped their other
  registry entries but never their own `blockPtrToID` entry, so every Submit, `WriteBuffer` and `WriteTexture` left
  one entry behind: a loop rendering and submitting frames for 5 minutes on GitHub's macOS runners grew the live heap
  from 1.3 to 6.4 MB (about 120,000 objects kept) on Intel and from 1.4 to 4.5 MB on Apple Silicon; now the heap
  stays flat.
- **Metal: report `MaxNonSamplerBindings` in the adapter limits** (#476, by @cssbruno). The adapter's limits literal
  left the field at 0, so `RequestDevice` refused `gputypes.DefaultLimits()` on every Mac ("limit MaxNonSamplerBindings
  = 1000000 is better than the adapter's 0"); it is now `math.MaxUint32`, as Rust wgpu-hal reports it.
- **Metal: require the sizes buffer only for a stage that has a sizes slot** (#477, by @cssbruno). A vertex entry
  point sharing a module with a fragment-only runtime-sized array failed pipeline creation with "shader requires a
  buffer sizes argument but no runtime-sized array binding was found", although its MSL takes no sizes argument; the
  check is `stageLayout.SizesSlot >= 0` again, as it was before v0.34.7.
- **Logging goes through `hal.Logger` instead of `slog.Default()`** (#478, by @cssbruno). 94 package-level `slog`
  calls bypassed `SetLogger`: an application could neither silence nor redirect them, and messages at Info and above
  printed to stderr by default. All of them now use the wgpu logger. Applications that relied on those messages
  without calling `SetLogger` need `wgpu.SetLogger(slog.Default())`, as the documentation already says.
- **Vulkan: per-dimension compute dispatch limit, and tests fixed for real drivers** (#487, by @cssbruno).
  `maxComputeWorkgroupsPerDimension` took Vulkan's X count alone; NVIDIA and Intel ANV report 2147483647 in X but
  65535 in Y and Z, so a dispatch like (1, 100000, 1) passed validation and tripped VUID-vkCmdDispatch-groupCountY-00387.
  It is now the minimum of the three, as in Rust wgpu-hal. The foreign-display test creates its instance on the
  software backend (it segfaulted where libEGL loads), and the `internal/hal` tests restore the backend registry they
  register mocks in, so `go test ./...` passes on machines with real drivers and with `-count=2` (takes over #486
  and #490).
- **GLES on NVIDIA's EGL, and pixel unpack buffer offsets out of pointer slots** (#488, by @cssbruno). EGL was asked
  for a 3.3 core context, which NVIDIA returns exactly (Mesa returns its newest, 4.6), so shaders compiled as GLSL
  3.30 with no compute or storage buffers and 148 GLES tests failed on NVIDIA's EGL; the backend now asks for the
  newest desktop core context. Timestamp query sets are created on Linux (the stub returned
  `ErrTimestampsNotSupported`), the ES MSAA test clears to a value without a rounding tie, and `CopyBufferToTexture`
  passes the `PIXEL_UNPACK_BUFFER` offset as a `uintptr` through new `TexSubImage*FromBuffer` wrappers instead of keeping
  `unsafe.Pointer(uintptr(offset))` alive across the goffi call; `go vet` is clean on Linux and Windows (takes over
  #489).
- **Vulkan: `MultiDrawIndirectCount` segfault and the missing `drawIndirectCount` feature** (#493, by @cssbruno).
  `vkCmdDrawIndirectCount` and `vkCmdDrawIndexedIndirectCount` are loaded with the other device commands and called
  through the FFI (the hand-written function-pointer cast is gone), `FeatureMultiDrawIndirectCount` is offered only
  when the device reports `drawIndirectCount` and is enabled on `Open`, and `TestDrawIndirectCount` draws through a
  count buffer on every backend and adapter that offers the feature; with `WGPU_REQUIRE` naming `vulkan` or `vvl`
  the test fails unless a Vulkan device ran the draws, and the lavapipe job runs it.
- **Vulkan: per-stage subgroup shader modules, and spec decode bounds in the compressed-texture test** (#495, by
  @cssbruno). A module declaring a subgroup capability with an entry point in a stage outside the device's
  `subgroupSupportedStages` (lavapipe excludes vertex) is compiled per stage, as Rust wgpu-hal does for every module;
  the compressed-texture test allows the D3D11.3 3% endpoint term for interpolated BC1–BC5 entries and one float
  rounding of the 8-bit code for BC7, ETC2 and EAC (one 16-bit code for EAC).
- **Vulkan: report the driver name and version in `AdapterInfo`** (#497, by @cssbruno). The adapter reads
  `VkPhysicalDeviceDriverProperties` and reports the driver name and version as `Driver`/`DriverInfo` (for example
  `NVIDIA`, `620.73.04`) instead of `"Vulkan"` and the API version, as Rust wgpu-hal does; a device that cannot
  report them keeps the old values. This changes what `Driver` holds on Vulkan: code that matched `Driver == "Vulkan"`
  to recognize the backend should look at `Backend`.

### Performance

- **Vulkan: the generated FFI wrappers stop allocating per call** (#482, by @cssbruno). Every generated wrapper moved
  its pointer arguments to the heap (3–6 allocations per `vkCmd*` call); `ffiCall` now hides the argument block and
  result from escape analysis, and the generator marks pointer parameters with cgo's `_Cgo_always_false` escape
  pattern so what a pointer argument points to still escapes as before. `commands_gen.go` is regenerated first (it
  had drifted from `cmd/vk-gen`). Arguments moved to heap in `commands_gen.go`: 2,635 → 3; `CmdDraw` 187 ns,
  3 allocs → 150 ns, 0 allocs; `CmdBindDescriptorSets` 290 ns, 6 allocs → 237 ns, 0 allocs; a 10,000-draw frame
  110,221 → 20,128 allocations, 6.98 → 5.83 ms CPU (Fedora 44 x86_64, i7-12700, RTX 3070 Ti, NVIDIA 620.73.04,
  Go 1.27.0, goffi v0.6.8).
- **Two per-draw allocations removed: texture labels and binders' dynamic offsets** (#480, by @cssbruno).
  `withTextureLabel` returns early when there is no error (the `errors.As` call sent its target to the heap on every
  texture usage merge), `Binder.SetGroup` reuses its dynamic-offsets backing array, and GLES clones the slice it
  keeps until playback — the HAL contract now says a backend that keeps offsets past `SetBindGroup` must copy them.
  `BenchmarkDrawTexturedQuadsSharedFrameEncoder` (noop HAL, Linux, i7-12700, Go 1.27.0), allocs/op: 217 → 178 at
  20 draws/frame, 659 → 460 at 100 (about two per draw; wall time within noise).
- **Queue: stop allocating per `Submit` and `WriteTexture`** (#504, by @cssbruno; items 1–3 of #502). The barrier
  trackers' resolver maps are built only after the no-transitions early return; `HalBufferList` returns a slice of
  a `[1]hal.CommandBuffer` held by the command buffer and the queue reuses its submit list under its lock, cleared
  on both the success and error paths; `WriteTexture` converts its descriptors into scratch kept on the queue.
  `QueueSubmit` 461 → 364 ns, 232 → 72 B/op, 6 → 2 allocs/op; `WriteTextureAllocs` 119 → 92 ns, 80 → 0 B/op, 3 → 0
  (noop HAL, Linux, i7-12700, Go 1.27.0).

### Changed

- **Go 1.27 floor.** Requires Go 1.27 or newer (was Go 1.25). Go 1.25 is out of support since 1.27 shipped, 1.26
  leaves the support window when 1.28 ships (~Feb 2027), and one supported version keeps the CI matrix honest.
  `go.mod` moves to `go 1.27.0` (the `tools/` module follows in the same change), and the README requirements line
  follows. CI pins `GOTOOLCHAIN: local`: the build and tool legs read `go-version-file: go.mod` (the Android preview
  included), the test suite runs on the `stable` alias plus a `test-minimum` job on the `go.mod` floor, and
  `readme-parity` keeps `go.mod` and the README line in agreement. PATCH-level: the public interface is unchanged.
- **Dependency: naga v0.22.9** (dependency update, PATCH). The Go 1.27-floor release of the shader compiler (the
  floor raise plus HLSL and SPIR-V codegen allocation cuts).
- **Dependency: gputypes v0.9.3** (dependency update, PATCH). The Go 1.27-floor release of the shared type
  definitions; public API unchanged.
- **Dependency: gpucontext v0.32.2** (dependency update, PATCH). The Go 1.27-floor release of the shared
  interfaces; public API unchanged.
- **Dependency: go-webgpu/goffi v0.6.9** (dependency update, PATCH). The Go 1.27-floor release of the FFI layer:
  the opt-in `goffi_cgo_dl` Linux cgo bridge, NetBSD amd64/arm64, descriptor validation, Windows `GetLastError`
  as errno (42 argument slots), the fakecgo spill slots, the System V scalar fast path, a variadic AL fix,
  no per-call allocation in the arm64 layout, and `ErrNoCgoRuntime`.
- **Dependency: go-webgpu/webgpu v0.6.1** (dependency update, PATCH; the `-tags rust` build only — the default build
  does not import the binding). The Go 1.27-floor release of the binding: `go.mod` `go 1.27.0`, goffi v0.6.9; public
  API unchanged.
- **Dependency: go-webgpu/webgpu v0.6.0** (dependency update, PATCH; the `-tags rust` build only — the default build
  does not import the binding). The binding's device-scoped error scopes and device-lost API: `PushErrorScope`
  returns an error, `PopErrorScope() (*GPUError, error)` replaces `PopErrorScopeAsync`, `ErrErrorScopeEmpty` names
  the live empty-stack answer, `ErrorFilter` is renumbered 0/1/2 (wire by name), and the device-lost callback
  carries `DeviceLostInfo`/`DeviceLostReason`. The rust leg passes `PushErrorScope` failures through, maps
  `ErrErrorScopeEmpty` to the same-named sentinel and keeps the lost-first pop contract; the removed async pop and
  the deprecated panicking pop are gone from the binding.
- **Dependency: go-webgpu/webgpu v0.5.6** (dependency update, PATCH). The v29 boundary fixes: by-value struct ABI
  (the Linux amd64 and Intel macOS `RequestAdapter` abort), pinning, wire layouts, enum converters, map state,
  `InstanceExtras`, the surface/present fix (go-webgpu/webgpu#32), a SPIR-V layout fix and mapped-range validation.
  The README caveat that `-tags rust` was not usable for real rendering on v0.5.5 is removed with this pin. The
  device-scoped `PopErrorScope` and the device-lost/uncaptured-error callbacks stay with go-webgpu/webgpu v0.6.0;
  the rust-leg error-source gap stays tracked as P1-API-044.

## [0.35.7] - 2026-12-09

### Changed

- **Dependency: naga v0.22.8** (dependency update, PATCH). Bug-fix release of the shader compiler, built and tested
  against the full wgpu suite and the GPU readback corpus on the release commit; no public-surface change and no
  go-line change (wgpu stays `go 1.25.0`, x/sys stays v0.47.0).

### Fixed

- **Vulkan `CopyTextureToTexture` copies array layers other than 0** (#461, by @dvoyni). The layer was placed in the
  copy's z offset with the subresource left at base layer 0, which for a 2D image Vulkan rejects, so nothing above
  layer 0 was copied; the layer now goes in `baseArrayLayer` with a z offset of 0, and a 3D side keeps its slice in
  the z offset. A texture array grown by copying its layers into a larger texture no longer loses them.
- **DX12 answers a lost device at submit and present as `ErrDeviceLost`** (#462, by @dvoyni). A device removal at
  `Queue.Submit` or `Queue.Present` now returns the typed error and marks the device lost, as `checkHealth` already
  did; before, those two calls neither matched `errors.Is(err, wgpu.ErrDeviceLost)` nor latched the lost state.
- **Software backend: destroyed resources are released from the device registry** (#460). The HAL's destroy calls
  were no-ops and its per-device registry kept every buffer, texture view and sampler for the device's lifetime, so
  a released buffer's data — and a view's entire parent texture — stayed reachable (about 4 KB leaked per destroyed
  buffer; present since v0.21.3). Destroy now removes the registry entry, and `Device.Destroy` clears the registry.
- **Finished and submitted encoders release their usage trackers** (#460). `Finish` hands the trackers to the
  command buffer and drops the encoder's reference; submit drops the command buffer's reference after merging them
  into the device trackers — a retained finished encoder or submitted handle can no longer pin them (the shape of
  Rust wgpu's consumed command buffer).

## [0.35.6] - 2026-11-25

### Added

- **Software backend: 4-sample multisampled color** (#453, by @dvoyni). Coverage is tested at the standard sample
  positions, a pixel is shaded once at its center, the fragment is blended into each sample it covers under the
  pipeline's sample mask, and the resolve averages a texel's samples in linear (sRGB decoded and re-encoded).
  Multisampled depth/stencil, alpha to coverage and sampling a multisampled texture are refused with an error.
- **`ErrSurfaceZeroArea`** (#454, by @dvoyni). `Surface.Configure` returns it when the surface's width or height is
  zero, or when the backend sees the window at zero size, as Vulkan can while a window is minimized — so a caller
  can tell it from a failed configure with `errors.Is`.

### Changed

- **Dependency: gpucontext v0.32.1** (#458). Carries gputypes v0.9.2; no public-surface change and no go-line change
  (wgpu stays `go 1.25.0`, x/sys stays v0.47.0).
- **Contributors no longer edit `CHANGELOG.md`** (#457). The maintainer writes the entry under `[Unreleased]` with the
  author's credit at merge — the recurring conflict on the shared section is gone.

### Fixed

- **Metal applies render-pipeline depth bias** (#455, by @janearc). The constant bias, slope scale and clamp are
  passed to the render command encoder as floating-point arguments; they were sent as integers and ignored.

## [0.35.5] - 2026-11-23

### Added

- **Adapter hardware identity** (`Adapter.Identity()`, ADR-084). Every adapter reports what its backend can say about
  the physical device, as a value separate from `AdapterInfo` (which is unchanged): `DeviceUUID` — the Vulkan 16-byte
  device UUID, persistent per device and immutable across instances, processes and driver versions;
  `PCIBusID` — the PCI slot locator from `VK_EXT_pci_bus_info`, persistent while the card stays in its slot and per
  slot, so it distinguishes otherwise-identical cards; `AdapterLUID` — the session-local Windows LUID, the same
  value Vulkan reports as `deviceLUID` and equal to the DXGI LUID, changing on reboot, driver update, or adapter
  disable; `MetalRegistryID` — the instance-local Metal registry ID. The zero value means "not reported" and is
  never an error. A caller matching adapters treats an all-zero UUID as unknown, falls back to the PCI locator on
  collisions, and uses the enumeration index only as a tie-breaker. `DeviceUUID.NVMLString()` renders exactly the
  string `nvidia-smi` prints on NVIDIA hardware — verified on a CMP 30HX host, where the Vulkan UUID equals the NVML
  UUID byte for byte and `PCIBusID.NVMLString()` equals `pci.bus_id`. With `-tags rust` every field is zero
  indefinitely: the wgpu-native binding exposes no identity data and upstream has no plan to add it (wgpu-types
  carries only a PCI-bus string, and wgpu-native does not forward even that). The browser, GLES and the software
  backend report zeroes as well.

## [0.35.4] - 2026-11-22

### Added

- **Public adapter enumeration** (#360). `Instance.EnumerateAdapters() []*Adapter` lists every adapter the
  instance knows, in backend registration order — `RequestAdapter` ranks the same candidates by power preference
  and may pick a different one — and each element is a live adapter: read `Info`, `Features`, `Limits` and
  `DownlevelCapabilities`, or call `RequestDevice` on the chosen one, so a program can select a specific GPU
  instead of accepting the power-preference pick — the multi-GPU case behind the request. The list is a snapshot
  of what the instance registered (the set is fixed at creation and grows only through the first `RequestAdapter`
  call's lazy backend enumeration; GPUs added later do not appear); an empty result is a normal answer, never an
  error; the adapters are owned by the instance, so `Release` on a returned handle marks only that wrapper; and
  the GLES backend's non-openable placeholder — which exists so a surface-less request keeps failing at `Open`
  with its descriptive error — is never enumerated. `RequestAdapter`'s behaviour and selection are unchanged.
  Per-build limit with `-tags rust`: the pinned binding (webgpu v0.5.5) exposes no adapter enumeration, so there
  the method returns no adapters and logs the gap once; the browser build returns at most one adapter — the
  browser's default pick — matching Rust wgpu's web backend.

### Fixed

- **Software linear filtering at the texture edge** (#438, thanks @dvoyni). The linear filter wrapped the
  sample coordinate once and then clamped its 2×2 footprint to the image, so under `repeat` a tiled texture
  showed a seam where it should blend across the edge; each texel of the footprint is now wrapped on its own,
  as `compareLevel` already did, matching the address-mode model the spec describes and the hardware backends
  already follow. Clamped and mirrored modes read the edge texel as before; 3D sampling is unchanged.

## [0.35.3] - 2026-11-21

### Added

- **Device-lost and uncaptured-error callbacks** (#417). `Device.SetLostCallback(func(DeviceLostInfo))`
  reports a lost device — `DeviceLostReasonUnknown` for a driver loss observed on submit, poll, acquire or present,
  `DeviceLostReasonDestroyed` for `(*Device).Release()` — and `Device.SetUncapturedErrorCallback(func(*GPUError))`
  receives every error no error scope captured, with the same `*GPUError` the scopes return, so
  `errors.Is` against `ErrValidation`, `ErrOutOfMemory` or `ErrInternal` classifies both identically. Both callbacks are
  safe from any goroutine, run on the goroutine of the call that observes the event (a concurrent call may deliver a
  pending event first; they never run on a background thread) with no internal device,
  queue or encoder lock held, and may read `LostInfo()` and other read-only accessors. `Device.LostInfo()` answers
  for a late subscriber: setting a callback on an already-lost device delivers the stored info exactly once, and a
  replaced registration never receives a past event again; the first loss observed wins, so a release after a
  driver loss keeps the driver's reason. A command-buffer budget overflow stays an `Internal` error and is never
  reported as a device loss. `PopErrorScope` gains the spec's fourth case: on a lost device it resolves with
  `(nil, nil)` whatever the scope stack holds, and a scope pushed after the loss captures nothing.
  Per-build limit with `-tags rust`: the pinned binding (webgpu v0.5.5) exposes no lost or uncaptured-error source,
  so there the only loss reported is `DeviceLostReasonDestroyed` after `Release()`; the driver and uncaptured
  sources land with webgpu v0.6.0.

### Performance

- **Software interpreter: per-invocation arena (part of #419).** Every fragment built its SubPointer index paths,
  composite backings and sampled-image boxes on the heap — 11.02 allocations per pixel on the fullscreen-texture
  path. One scratch arena now lives for an entry-point invocation and is shared by its whole call tree (fixed
  capacities with a heap fallback past them, never recycled within the invocation; the one value that outlives an
  invocation, an array output such as clip distances, is deep-copied). A/B on the harness the change was gated
  with, 1280×720, software backend on the Intel Iris Xe host (i7-1255U), naga v0.22.7: fullscreen textured draw
  **10,159,491 → 186 allocations/op, 347.5 MB → 61.9 KB bytes/op**; the 512-small-quads harness **bytes per draw
  −86%** (140,205 → 19,746); `ExecuteQuad` **40 → 0 allocs/op**. The first lever — lazy per-draw targets and one
  raster pipeline per pass — shipped in v0.35.2.

### Changed

- **naga v0.22.7** (from v0.22.6). The parser now resolves dependencies in the right order, so a shader that failed
  with an unresolved identifier or unknown type can compile — the output of anything that compiled before cannot
  change (`@size`/`@align` with a non-literal const-expr moves layout only for such arguments; no shader in this
  module or gg has one). The new type-size bound refuses the shapes that previously overflowed with a clear error;
  the GLSL writer treats prior byte-delta cases as identity and the GLSL frontend cannot reach the output writers;
  the DXIL view-id predicate fix (P2-DXIL-116) is internal to the `dxil` package. Downstream gate: full suite green,
  writer-diff against v0.22.6 with zero byte and zero status deltas across the 310-file corpus (1240 comparisons);
  the only output change in the candidate's own corpus is its updated `blend.wgsl` testdata, which three compilers
  now accept and GLSL still refuses.
- **CI: the naga readback corpus now runs on real devices in CI** — lavapipe with the Khronos validation layer
  (which also proves itself: a deliberately invalid case must fail), WARP and llvmpipe GLES. `WGPU_REQUIRE` now
  covers the corpus: a listed backend that is missing, or a validation layer that never loaded, fails the job
  instead of skipping it, so a GPU-less runner cannot pass for "tested".

## [0.35.2] - 2026-11-19

### Fixed

- **Concurrent `Release()` could double-destroy a resource**: `Sampler`, `Texture`, `TextureView`, `QuerySet`,
  `ShaderModule`, `Fence`, `Buffer`, `BindGroup`, `BindGroupLayout`, `PipelineLayout`, `RenderPipeline`,
  `ComputePipeline`, and the pooled `MappedRange` and `MapPending` handles guarded their destroy (or their return
  to the pool) with a check-then-set plain bool — or, for the pooled handles, had no guard at all — so two
  goroutines calling `Release()` at the same time could both run it: a HAL object destroyed twice, a reference
  dropped twice, or one pooled handle put into the pool twice and handed to two owners. Every one of these types
  now uses the heap-allocated `atomic.Bool` compare-and-swap `Buffer` already used, on every build where the type
  exists (native, rust, browser; `QuerySet` is native-only); the pinned zero-value contract is unchanged (a no-op
  for most wrappers, a panic for Sampler, BindGroupLayout, PipelineLayout, ShaderModule and Fence).
  Each type is proven by a concurrent-release test that counts HAL destroys, reference drops or pool returns, and
  each has its own mutation probe that makes its test fail with the double-destroy signature. The `Device`
  error-scope manager is documented as constructor-initialized (the nil-safe lazy path remains only for
  zero-value devices).

### Changed

- **naga v0.22.6** (from v0.22.5). The subgroup-IR track: ballot-bit ops, clustered collective forms (with the
  `ClusterSize` field), five ballot-mask builtin values, and the ballot-mask synthesis now written in MSL, HLSL and
  DXIL, plus the elect `MissingCapabilities` fix. Additive IR only — nothing in wgpu constructs the new forms. The
  downstream gate proved the writers byte-identical for every existing shader (310-file corpus × four targets:
  1240 comparisons, zero byte and zero acceptance deltas), so no shader compiles differently.

### Performance

- **The software backend allocates its render targets lazily and reuses one raster pipeline per pass.** Every draw
  built a fresh `raster.NewPipeline` and allocated a full-size color and depth buffer — 7,372,800 B per draw at
  720p — although both targets are dead when the draw routes a real color attachment and the pipeline has no depth
  state; a 512-draw frame allocated 3.84 GB for nothing. One raster pipeline now belongs to the render pass and is
  reset per draw, and each target is allocated only when something reads or writes it: the standalone color path,
  a depth test or write, or a caller's depth attachment — and a caller's depth attachment is never dropped by the
  reuse. Measured on the text-rendering shape (512 draws of 16×16 quads into 1280×720): per-draw bytes
  7,510,088 → 134,180 (−98.21%) and 3.44× faster; the fullscreen textured blit drops 7.31 MB per draw. The
  per-pixel interpreter allocations are unchanged — they are the next lever, not addressed here.

## [0.35.1] - 2026-11-17

### Added

- **CI: the darwin build is a cross-compile on a Linux runner** — both Apple architectures, the whole module, on
  the same ubuntu pool as every other target. The module is Pure Go, so the cross-compiled build is what the macOS
  toolchain produced; the hosted macOS pool's capacity crunch (since the macOS 14 image retirement on 2026-11-02)
  no longer holds the build check hostage. The macOS **runtime** signal — the test suite on Apple's paravirtual
  Metal device — stays on `macos-latest`, where it belongs.
- **Error scopes work on every backend**: `Device.PopErrorScope()` returns the captured error, `(nil, nil)` when the
  scope captured nothing (the common path), or `(nil, ErrErrorScopeEmpty)` on an empty stack — the WebGPU spec's
  OperationError case, no longer a panic. New sentinels `ErrValidation`, `ErrInternal` and `ErrErrorScopeEmpty`;
  `GPUError` gains `Unwrap`, so `errors.Is(err, wgpu.ErrValidation)` (and `ErrOutOfMemory` / `ErrInternal`) classifies
  a captured error. Native scopes capture the validation errors raised while recording commands (still surfaced by
  `Finish` as before) and by `Submit`; the browser build drives the JS device's own `pushErrorScope`/`popErrorScope`;
  the rust build keeps its delegation to wgpu-native.
- **One public `GPUError` shape on every build**: the js/wasm declaration gains the `Type ErrorFilter` field (it had
  only `Message`), so code that inspects `e.Type` compiles on wasm too; the js/wasm API golden carries this field as
  its named delta.

### Changed

- **`(*Device).PopErrorScope()` changed signature**: it returns `(*GPUError, error)` where it returned `*GPUError`.
  An empty-stack pop no longer panics. On the rust build an empty stack arrives as the binding's own error, wrapped
  (`errors.As` reaches its value); the per-build sentinels keep `errors.Is` identity within each build.
- **naga v0.22.5** (from v0.22.4). A fixes-only PATCH with no public API change and no consumer action: the DXIL and
  GLSL writers refuse a subgroup scan (`subgroupMin`/`Max`/`And`/`Or`/`Xor`) on a shape they cannot expand instead
  of emitting invalid code, and DXIL expands a vector subgroup operand per component. The downstream gate compared
  the writer output of the release code with v0.22.4 — 1240 cases across the four targets (SPIR-V, MSL, HLSL, GLSL),
  identical or rejected by both, zero deltas — so no shader compiles differently.
- **Why this is a PATCH**: the error scopes were a claimed-but-unimplemented feature — the native path captured
  nothing and the browser path panicked — and there are **zero call sites** of the method in the ecosystem
  (measured 2026-11-17 across all GoGPU repositories and go-webgpu). The compile-breaking signature change is the
  documented exception the 0.x version rules allow, stated here so nobody discovers it through a compiler error;
  the migration section says what to change.

### Fixed

- **A failed `Poll(PollWait)` wait is no longer swallowed.** `Device.Poll` discarded the HAL wait's error and then
  drained the pending maps as if everything had completed, so a device-loss class failure resolved every pending map
  and left no trace. The failure now reaches the error-scope stack as an internal error, and the poll claims no
  completion. The lost-device class becomes first-class with the uncaptured-error idiom (P1-API-039).
- **The software backend no longer writes depth for pipelines without a depth-stencil state.** The raster pipeline
  defaulted depth writes on, and a pipeline with no `DepthStencil` keeps the defaults, so every 2D draw paid a
  per-fragment write into a depth buffer nothing tested against. Depth writes now match WebGPU — enabled only by a
  `depthWriteEnabled` depth-stencil state. Rendered output is unchanged; the per-fragment work is gone.
- **A render pass may sample one mip level or array layer of a texture while drawing into another.** Such a pass,
  as mipmap generation draws a level at a time, was refused with a usage conflict when it set the bind group. Render
  pass attachments, bind group views and explicit barriers now pass the subresources they cover to the tracker, so
  a usage scope conflicts only where two usages meet on one subresource and each barrier moves a subresource from
  its own state. A bound view of a texture that is also an attachment of the pass now gets its barrier; it used to
  be dropped. A usage conflict's error names the texture's label, the mip levels and layers the usages meet on, and
  the usages. New readback tests draw one level, or layer, from another and the next from it in one command buffer,
  with the Vulkan validation layer and the DX12 debug layer silent: levels on every backend, layers on every backend
  but GLES, which has no texture views to sample one layer alone.
- **`CommandEncoder.TransitionTextures` refuses a barrier whose `Range` selects a mip level or array layer its
  texture does not have.** Such a range reached the backend's barrier as it was; `Finish` now returns a validation
  error, and none of the call's barriers is recorded.
- **Metal: an encoder with many render passes no longer deadlocks.** Since v0.34.7 the encoder split one Metal
  command buffer per render pass, and one more for every pass whose barriers needed a transit pass; a Metal queue
  allows 64 uncompleted command buffers, so a frame recording roughly 30 barrier-needing passes (or 60 of any kind)
  blocked forever inside Metal with no error. Backends whose encoders record no transitions — Metal and software —
  now record the whole encoder into one command buffer, the shape Dawn uses; Metal's queue is created with a larger
  command-buffer budget, and an exhausted budget fails the encoder with a clear error instead of blocking. Issue
  #428.
- **Metal: the Objective-C runtime resolves lazily and a zero selector is never cached.** A selector first used
  before `Init` had no resolved symbol — the FFI layer answers zeros for a nil symbol — and that zero was cached
  for the life of the process, so every later message carrying that selector went out with a nil selector. The
  accessors now resolve the runtime first and cache only a non-zero result, so the order of initialization no
  longer matters and a late init cannot leave a poisoned cache behind.

### Migration

- `gpuErr := device.PopErrorScope()` → `gpuErr, err := device.PopErrorScope()`. An empty stack is now the spec's
  OperationError case (`errors.Is(err, wgpu.ErrErrorScopeEmpty)`); a captured error is classified with
  `errors.Is(gpuErr, wgpu.ErrValidation)` (or `ErrOutOfMemory` / `ErrInternal`). The captured `GPUError` still
  carries its `Type` and `Message`, so code that inspected the struct keeps working; the rust binding's rejection
  value is inspectable through the wrapped error.

### Known limits

- The browser scope implementation is exercised by the contract and mapping tests under node (CI runs them); a live
  WebGPU device in a real browser is not part of CI.

## [0.35.0] - 2026-11-17

The internal-layout release (ADR-070): the implementation moves into `internal/`, and the public package set becomes
three packages — the root module, a thin `hal` (`BackendKind` and `Handles`: 16 names, no functions, no imports) and
`wgputest`. Outside the names and the backend imports listed below, public consumers need no source changes;
behaviour is unchanged, and the signature-level API golden (windows, rust and wasm) records an empty delta beyond
this list. The window's final verification sweep adds nothing user-visible: it is behaviour-identical platform moves,
tests, fuzz corpora and the lint/waiver tooling.

### Added

- **Thin `hal`** (ADR-070): `BackendKind` with nine typed `Kind*` constants and `Handles` with five nested
  per-backend `uintptr` handle structs — 16 public names, no functions, no methods, no imports. `KindUnknown` (0)
  is the zero value, and a released object or one without a HAL object reports it; `KindVulkan` (1), `KindMetal`
  (2), `KindDX12` (3), `KindGLES` (4), `KindBrowser` (5) and `KindSoftware` (6) coincide with the corresponding
  `gputypes.Backend` values, with `KindGLES` being gputypes' `GL` ("OpenGL/OpenGL ES"); `KindNoop` (7) and
  `KindWebGPU` (8) have no gputypes counterpart, and `KindWebGPU` names the wgpu-native binding of the rust build.
  `Handles` carries `Kind` and the matching `VulkanHandles`, `DX12Handles`, `MetalHandles`, `GLESHandles` or
  `WebGPUHandles` struct.
- **Four HAL accessors on every build tag**: `(*Instance).HAL()`, `(*Adapter).HAL()`, `(*Device).HAL()` and
  `(*Surface).HAL()`, all returning `hal.Handles`. A nil or released object answers the zero `Handles`
  (`KindUnknown`); the handles are borrowed and valid only while the wgpu object they came from lives.
- **`ErrNoBackendRegistered`, `ErrNoHardwareAdapter` and `ErrNoFallbackAdapter`** (ADR-083), each wired so it
  fires: a mask that selects no registered backend, registered backends that produce no adapter, and a requested
  fallback with no CPU adapter.
- **CI: a `wasm test (root + encoder, node)` job**, so the js/wasm tests of the root and encoder packages execute
  instead of only compiling.
- **`wgputest.(*Recorder).Counts`** returns the number of records of each kind — encoders, buffers, textures,
  views, vertex and index binds, bind groups, passes, draws, indexed draws, submits — computed from the trace's
  slice lengths under the recorder's lock. A test that only compares totals (a submit counter, a benchmark's
  encoders per frame) reads it per iteration without cloning the growing `Trace`, which would be O(n²) in a timed
  loop.
- **`wgputest.NewDetachedTexture`** returns a `*wgpu.Texture` that carries its descriptor's metadata (format and
  view formats) and no device and no backend object, for logic that only inspects the handle. An operation that
  needs the GPU reports `wgpu.ErrReleased`, the error wgpu reports for a texture without a HAL handle, and never
  panics; `Release` is a no-op. It replaces the hand-written `hal.Texture` stubs that consumers built through
  `NewTextureFromHAL`, which leaves the public API when `hal` becomes internal (ADR-070).

### Changed

- **`(*Surface).HAL` now returns `hal.Handles`** on the native build (was `hal.Surface`); on the rust and js/wasm
  builds it is new, so those two contexts gain all four accessors.
- **`QueryType`, `GPUError` and `ErrorFilter` are defined types in the root package** (they were aliases; the
  shapes are unchanged — `QueryType` uint32, `ErrorFilter` int, `GPUError` a struct with `Type` and `Message` and
  an `Error()` method), and `QueryTypeOcclusion`, `QueryTypeTimestamp`, `ErrorFilterValidation`,
  `ErrorFilterOutOfMemory` and `ErrorFilterInternal` are defined in the root package with the same values. The
  rust and browser builds already defined `GPUError` and `ErrorFilter` themselves.
- **The seven error sentinels keep their names, values and `errors.Is` identity**: `ErrDeviceLost`,
  `ErrOutOfMemory`, `ErrSurfaceLost`, `ErrSurfaceOutdated`, `ErrTimeout`, `ErrContextReleased` and
  `ErrWorkgroupBarrierUnsupported` are bound to the internal HAL package on native builds, and the rust and
  browser builds keep their own values. An `errors.Is` test pins the identity.
- **`Device.Release()` on a zero-value `Device` no longer panics.** A zero-value device holds nothing to
  release; the call was an accidental nil dereference before the internal reorganisation. It is one of the
  move's intentional behaviour changes, in the safe direction (the remaining zero-value normalisations are
  tracked in P2-CORE-034).
- **On the rust build (`-tags rust`), zero-value handles answer `wgpu.ErrReleased`**: `Instance.RequestAdapter`
  and `Adapter.RequestDevice` return it, so `errors.Is(err, wgpu.ErrReleased)` is true where the rust binding
  previously produced its own nil-or-released error. The first is a defined answer the move had degraded into
  a panic, now fixed; the second is a declared defined→defined deviation of the moves-only window, carded
  P2-CORE-034 and stated here rather than silently.
- **Adapter selection: the default backends mask is hardware-only** (ADR-083). The Pure Go software backend
  registers by default, but it is not in the default mask, normal enumeration or Auto selection: a machine without
  a hardware adapter reports `wgpu.ErrNoHardwareAdapter` from a plain `RequestAdapter`, and `gogpu` retries with the
  software mask on that sentinel. Select it explicitly with `Backends: gputypes.BackendsSoftware` (normal
  enumeration) or with `RequestAdapterOptions.ForceFallbackAdapter`, which reaches the software backend under the
  default mask, requests with a compatible surface included, and prefers it over other CPU adapters (ADR-079).
- **gputypes v0.9.1** (from v0.8.2): `Backends` is a 32-bit mask, and the Pure Go software renderer has its own
  `BackendSoftware` (6) and `BackendsSoftware` flag; `DefaultInstanceDescriptor().Backends` is now `BackendsAll` —
  every hardware backend, never software. Source-compatible for code that uses the named constants; only an
  explicit `uint8` conversion of a mask breaks.
- **naga v0.22.1** (from v0.21.12). v0.22.0 and v0.22.1 are the SPIR-V input frontend's Phase 3 work — row-major
  matrix members on read and a spec-correct store, projected samples of arrayed images, the storage-expression
  budget, positioned post-parse errors, `nagac --from-spirv` — plus the IR's name-presence model and the
  memory-decoration capability model. This module parses WGSL and writes SPIR-V/MSL/HLSL and never calls
  `spirv.Parse`. Gate: the v0.22.1 gate on this machine — 33/33 packages, the readback corpus under
  `VK_LAYER_KHRONOS_validation` 695 PASS / 0 FAIL / 5 SKIP with 0 validation messages, SPIR-V 69/69 and MSL 69/69
  byte-identical against v0.22.0 — and this branch's full suite; the release tag adds only the release-prep docs
  over the gated candidate.
- **naga v0.22.2** (from v0.22.1). A PATCH carrying the GLSL subgroup work and two WGSL-visible validator changes:
  store and initializer types plus entry-point varying types are now validated (stricter — a module it newly
  refuses was ill-typed), and function and struct member names may repeat (relaxed, matching the Rust validator).
  Gate: the v0.22.2 downstream gate on this machine — full suite through a private gate workspace (36 packages ok;
  the one refusal, `internal/layoutcheck`, is an artifact of the git-less snapshot and runs green in a real
  worktree at the gated commit), the readback corpus under `VK_LAYER_KHRONOS_validation` 685 PASS / 0 FAIL / 5 SKIP
  (the `shader-f16` skips) with 0 validation messages, and the full `hal/allbackends` suite under VVL ok.
- **naga v0.22.3** (from v0.22.2). A PATCH: the `textureQueryLod` wiring (`ir.ImageQueryLod` — GLSL-input-produced
  only; wgpu holds no `ExpressionKind` switches to extend), the MSL subgroup-scan refusal (SPIR-V-authored IR only),
  the GLSL declaration batch, two MSL writer fixes and a DXIL image-query operand-counting fix. Gate: the v0.22.3
  downstream gate — full suite through a private gate workspace (36 packages ok; the `internal/layoutcheck`
  git-less-snapshot artifact as before, green on the real tree), the readback corpus under
  `VK_LAYER_KHRONOS_validation` 685 PASS / 0 FAIL / 5 SKIP with 0 validation messages, `internal/hal/allbackends`
  under VVL ok, and the writer diff v0.22.2 → v0.22.3 of **0/69 shaders in SPIR-V and in MSL** — the zero-diff
  expectation was stated before the run.
- **naga v0.22.4** (from v0.22.3). A PATCH: subgroup elect and all-equal across the stack — additive IR forms
  (`ir.StmtSubgroupElect`, `ir.SubgroupOperationAllEqual`, no renumbering), both frontends and all five writers.
  One WGSL-visible change: `subgroupElect` now lowers instead of falling through as an unknown function, so WGSL
  modules using `enable subgroups;` with it compile; output for every existing shader is unchanged by construction.
  Gate: the v0.22.4 downstream gate on the candidate `c7f160d7` (tag v0.22.4 → `7ea4de2f`, docs-only delta
  verified) — full suite through a private gate workspace (36 packages ok; the `internal/layoutcheck` snapshot
  artifact as before, green on the real tree), the readback corpus under `VK_LAYER_KHRONOS_validation` 685 PASS /
  0 FAIL / 5 SKIP with 0 validation messages, `internal/hal/allbackends` under VVL ok (337.913 s), and the writer
  diff v0.22.3 → v0.22.4 of **0/69 shaders in SPIR-V and in MSL** — the zero-diff expectation was stated before
  the run and held; gg's leg of the gate PASS (25/25 byte-identical) with a positive control proving the gate sees
  the `subgroupElect` change class.
- **Tooling, no public API change:** the signature-level API golden (`tools/apigolden`, one golden per build
  context), the symbol-keyed public-layer waiver gate (`internal/layoutcheck`) with its CI growth and expiry audit
  (`tools/waiveraudit`), the descriptor projection drift test with its fuzz roundtrips, and
  `BenchmarkEncoderFinish`.

### Removed

- **`NewDeviceFromHAL`, `NewSurfaceFromHAL`, `NewTextureFromHAL`, `NewTextureViewFromHAL` and
  `NewSamplerFromHAL`** leave the root API; construct through the public device path or `wgputest`
  (`NewSoftwareDevice`, `NewNoopDevice`).
- **`(*Device).HalDevice`**; the native objects behind a device are `(*Device).HAL()`.
- **`(*Surface).SetPrepareFrame`** leaves the public API with the internal-layout change (ADR-070). No consumer
  used it — a grep over the ecosystem with wgpu excluded found zero hits (2026-11-15) — and with the setter gone
  there was no production path to register the hook, so the internal mechanism went with it: `internal/core`'s
  `SetPrepareFrame`, `PrepareFrameFunc`, the `prepareFrame` field and `applyPrepareFrame`, and the two core tests
  that covered them.
- **`hal.RegisterBackend`, `hal.RegisterBackendFactory`, `core.RegisterBackendProvider` and
  `core.RegisterHALBackends`**; the backends register by default, and the registry functions are internal.
- **`ErrNoAdapters` and `ErrNoBackends`**, replaced by the ADR-083 trio above. Neither was returned by any path,
  and no consumer referenced either name.
- **Every `hal/**` and `core/**` package leaves the public package set**: the backends and the validation layer
  live under `internal/` now, and three public packages remain — the root module, the thin `hal` and `wgputest`.

### Fixed

- **`Texture.Release` on a texture without a device and a HAL object no longer panics.** The wrapper reached
  `Device.destroyTextureDeferred` through the nil device; a detached texture from `wgputest.NewDetachedTexture`
  now releases cleanly, twice if asked. A root test pins it, and its negative control fails without the guard.
- **Concurrent first map operations on one `Device` no longer race.** The map tracker's lazy slot was a plain
  field, so two concurrent first registrations could both see nil, install two trackers, and leave a buffer
  registered in the tracker nobody polls: its map never resolved. The slot is now published through an atomic
  compare-and-swap, so a concurrently registered buffer always lands in the tracker the device polls. This is a
  pre-existing defect, found while moving the domain; a concurrent first-use test reproduces it under `-race`.
- **Vulkan: a barrier over a 3D texture covers it whatever layer range it names** (#412, by @dvoyni). A 3D image
  has one layer, and Vulkan reads an explicit layer count of a 3D image created 2D-array compatible as a count of
  depth slices once `maintenance9` is enabled; the validation layer warned about a
  `CommandEncoder.TransitionTextures` barrier that named one layer of a 3D texture.

### Migration

- Public consumers: no source changes outside the names and imports above; behaviour is unchanged.
- Code that imported `hal/vulkan`, `hal/dx12`, `hal/gles`, `hal/software` or `hal/allbackends` to register a
  backend: all five backends register by default now — delete the blank imports.
- Code that used `hal.Device`, `hal.Queue`, `hal.Buffer` or another HAL implementation type: use
  `(*Instance|Adapter|Device|Surface).HAL()` and the `hal.Handles` structs.
- `wgpu.NewDeviceFromHAL` users: construct through `wgputest` (`NewSoftwareDevice` or `NewNoopDevice`) or the
  public device path.
- `ErrNoAdapters` and `ErrNoBackends` users: use `ErrNoBackendRegistered`, `ErrNoHardwareAdapter` or
  `ErrNoFallbackAdapter` (ADR-083).

## [0.34.15] - 2026-11-14

A Vulkan present and device-loss patch: the present barrier is tracked like every other submission, every acquired
surface presents, a lost device's window takes another device's, and DX12 clears actually clear. Seven of the fixes
are @dvoyni's.

### Changed

- **naga v0.21.12** (from v0.21.10). v0.21.11 stops the SPIR-V writer dropping the code after a `switch` whose every case ends in `break` — a silent Vulkan miscompile since v0.15.0, pinned by the `flow/switch-all-break-rt` corpus case. v0.21.12 brings the MSL/HLSL writers closer to Rust naga for existing WGSL input: an entry point's input aliases are emitted after the private-global block, a barrier that names several memories emits its calls in storage → workgroup → subgroup → texture order, an anonymous entry-point result struct takes Rust's `VertexOutput`/`FragmentOutput`/`ComputeOutput` fallback name, and HLSL names anonymous types, functions and globals, writes no implicit void `return;` and numbers `SV_GroupIndex` per entry point. The SPIR-V input frontend does not reach this module, which uses naga's WGSL frontend and SPIR-V writer and never calls `spirv.Parse`. The MSL written for all 69 readback corpus shaders is byte-identical to v0.21.11, so the writer fixes move none of them. Gate: the corpus passes on every local adapter under `VK_LAYER_KHRONOS_validation` (69 cases × 10 adapter configurations; 5 skips where the adapter lacks `shader-f16`) and the full suite is green.

### Fixed

- **Vulkan configures a surface only on a device whose queue family can present to it** (#396, by @dvoyni). `Surface.Configure` asks `vkGetPhysicalDeviceSurfaceSupportKHR` for the device's queue family and returns `wgpu.ErrSurfaceDeviceMismatch` instead of creating a swapchain the family cannot present to, which Vulkan makes invalid usage.
- **Vulkan presents an acquired image that nothing was submitted for** (#393, by @dvoyni). `Queue.Present` submits the `PRESENT_SRC_KHR` barrier as the submission that waits on the acquire semaphore when no submit consumed it, instead of failing and breaking the swapchain. The barrier's command pool is not reset until that submit has completed (`VUID-vkResetCommandPool-commandPool-00040`).
- **Vulkan presents every surface a frame acquired** (#395, by @dvoyni). The queue tracked one active swapchain, so acquiring from a second surface replaced the first: its present failed with "no successful swapchain submission is ready for presentation", and its swapchain was marked broken. Every swapchain with an acquired, unpresented image is tracked now, and each submit waits on all of them.
- **A device lost at submit or wait-idle answers `wgpu.ErrDeviceLost`** (#398, by @dvoyni). `vkQueueSubmit`, `vkDeviceWaitIdle` and the present barrier's submit map through `mapVulkanResult`, so `errors.Is(err, wgpu.ErrDeviceLost)` holds for a loss there; other error codes keep their message.
- **Vulkan destroys a lost device's swapchain, so its window can take another device's** (#399, by @dvoyni). Unconfiguring a surface on a lost device first waited for the device to go idle, and a lost device answers `VK_ERROR_DEVICE_LOST`, so the swapchain was left alive and kept the native window: every swapchain the replacement device made for that window failed with `VK_ERROR_NATIVE_WINDOW_IN_USE_KHR`. The wait now counts a lost device as idle, as Rust wgpu-hal does, and the swapchain, its views and its semaphores are destroyed; any other failed wait still keeps them.
- **DX12 `ClearBuffer` clears the range — before this, every DX12 clear was a no-op** (#400, by @dvoyni). `CommandEncoder.ClearBuffer` recorded nothing on DX12, so a cleared buffer kept its old contents. D3D12 has no fill command; the range is now copied from a 256 KiB zero buffer in chunks, as wgpu-hal does, for buffers with and without Storage usage.
- **Vulkan answers a surface's capabilities from an adapter requested with another surface** (#401, by @dvoyni). Such an adapter answered nil for any surface but its own, so a second window was configured without capabilities and could pick a present mode the surface does not support (gogpu's multiwindow failed to configure its second window on WSLg). The adapter now answers for any surface, as an adapter requested without one already did.
- **Vulkan waits for the present layout barrier's submission before resetting its command pool** (P2-VK-019). A frame that submitted work but never rendered into the swapchain image (blit-only, offscreen-only) presents through `ensurePresentLayout`, whose barrier was submitted outside the queue's tracked submissions. The next acquire reset the command pool while that command buffer was still pending (`VUID-vkResetCommandPool-commandPool-00040`), voiding the transition and leaving the image `UNDEFINED` at present (`VUID-VkPresentInfoKHR-pImageIndices-01430`). The barrier now goes through the same tracked submission helper as every other present barrier, and its fence value is waited for before the deferred reset.
- **A failed Vulkan submission no longer leaves a present semaphore that nothing signals** (found by the release's deep review). When `vkQueueSubmit` failed after a swapchain's present semaphore had been taken from its per-image pool, or allocating the semaphore of a later surface failed, the semaphore stayed reserved and unsignaled: the next present of that image waited on it forever, and every later acquire timed out until the surface was reconfigured. Any failure from the first present-semaphore allocation on now breaks every swapchain of that submission, so the surfaces fail closed and reconfigure instead of hanging. The acquire semaphores are validated before any of them is marked consumed, and `SubmitForPresent` records its swapchain on the queue only after a successful submit.

## [0.34.14] - 2026-11-12

A registration patch: the platform hardware backends register by default, the `wgputest` test seam and
`Device.CheckHealth` are new, and DX12 device-removal errors match `wgpu.ErrDeviceLost`.

### Added

- **The platform hardware backends register by default** (LEAD-007, ADR-083 Phase 0). Importing `github.com/gogpu/wgpu` registers Vulkan, DX12 and OpenGL ES on Windows (386, amd64, arm64), Vulkan and OpenGL ES on Linux (amd64, arm64), Metal on macOS (amd64, arm64; MoltenVK only with `-tags wgpu_moltenvk`), and Vulkan and OpenGL ES on Android (arm64). Other GOOS/GOARCH combinations are outside the default set and register no backends, as before; some of them cannot build the Pure Go backends at all because goffi has no syscall files there. The blank import of `hal/allbackends` is no longer required for the hardware backends; it stays valid until `hal` moves under `internal/` in v0.35.0. Opt out per backend with `wgpu_novulkan`, `wgpu_nodx12`, `wgpu_nometal` and `wgpu_nogles`.

  **The Pure Go software backend is not registered by default in this release.** It stays an explicit import (`hal/software` or `hal/allbackends`) until v0.35.0, where the software bit and the removal of the BackendEmpty mask bypass make it default-registered outside the default adapter mask. Keeping it explicit is what makes this release invariant for every existing program: a program that imported one backend, or one that is absent on the machine, keeps the same adapters and the same no-adapter result. `wgpu_nosoftware` now compiles the software backend out of `wgputest`'s software constructor; from v0.35.0 it also removes it from the default registration.
- **`wgputest`**, a public test seam. `NewSoftwareDevice` and `NewNoopDevice` return a device, its queue and a cleanup. The noop device records encoder, buffer, texture, pass, bind (with the buffer's label and size), draw and submit calls (a global `Seq`, the enclosing pass and the creating encoder) and injects faults on `CreateCommandEncoder` and `WriteBuffer`. It never skips: a backend missing from the build is reported as `wgputest.ErrUnavailable`.
- **`Device.CheckHealth()`** reports a lost or unhealthy device. A lost-device error satisfies `errors.Is(err, wgpu.ErrDeviceLost)`. DX12 implements the check today; other backends return nil.

### Changed

- **A program that imported a single backend (or none) now sees every platform hardware backend**, so a plain `RequestAdapter` picks hardware first. That is the one intended behaviour change of this release. With `hal/software` imported, `RequestAdapterOptions.ForceFallbackAdapter` still forces the software backend until `BackendsSoftware` lands in v0.35.0.
- **On macOS, dropping the `hal/allbackends` import loses Vulkan (MoltenVK).** Default registration on darwin is Metal only; MoltenVK Vulkan is opt-in with `-tags wgpu_moltenvk`. `GOOS=ios` satisfies the darwin build tag, so iOS builds in the default set register Metal.
- **Consumer CI matrices change**: tests that skipped for lack of a registered backend now run. Request the backend a test needs through the `Backends` mask — the software backend is not registered by default in this release, so in a program that does not import it a mask names exactly the hardware backends in it — and let its absence fail through the repository's require switch. A test binary that imports `wgputest` is the exception: the package imports `hal/software`, which registers software for the whole binary even when only `NewNoopDevice` is called, and until v0.35.0 the `BackendEmpty` rule admits software whatever mask is requested. Mask-and-skip tests that adopt `wgputest` must account for that.
- **`hal/noop` no longer registers itself in `init`.** It shares the `BackendEmpty` variant with the Pure Go software backend, which registers when imported (and by default from v0.35.0), so an automatic registration could replace software depending on package initialization order. Call `noop.Register()` explicitly where the global HAL registry needs the noop backend; `wgputest.NewNoopDevice` uses a private instance and needs no registration.

### Fixed

- **A DX12 device-removal error satisfies `errors.Is(err, wgpu.ErrDeviceLost)`**: the removal reason and the device-lost sentinel are joined.

## [0.34.13] - 2026-11-11

A Metal shader patch: naga v0.21.10.

### Changed

- **naga v0.21.10** (from v0.21.9). Only Metal shaders change. A store to a run-time-indexed component of a workgroup vector or matrix column now goes through a scalar pointer: the readback corpus case `vars/workgroup-split-rt` failed on the Apple Paravirtual Metal device and passes with this release. `workgroupUniformLoad` of an atomic emits `atomic_load_explicit`, a packed `vec3` struct member is unpacked before `as_type`, and the entry point's return temporary gets a unique name.

## [0.34.12] - 2026-11-09

A Vulkan shader-feature patch: shaders use only what the device enabled, `discard` follows WGSL, and naga's GPU
readback corpus runs on every adapter in the test suite.

### Fixed

- **Vulkan: WGSL `dot4I8Packed` and `dot4U8Packed` no longer emit instructions the device never enabled** (P2-VK-014). naga got no capability set, treated every capability as available and wrote the native packed dot product, which needs `shaderIntegerDotProduct`; the validation layer reported `VUID-VkShaderModuleCreateInfo-pCode-08740` on Intel and NVIDIA. The device now gives naga its SPIR-V capabilities as Rust wgpu-hal does, so naga polyfills the dot product where the feature is missing, and `VK_KHR_shader_integer_dot_product` is enabled wherever it is supported.
- **Software: a discarded fragment stays a helper for its quad, as on the GPU backends** (P3-SW-035). The interpreter ended the lane at `discard`, so a fine derivative taken afterwards in its row or column came from the other row instead — wrong for any value that is not linear in the other coordinate. WGSL `discard` now compiles to `OpDemoteToHelperInvocation` on the software backend, and the interpreter runs the lane on as a helper (no storage, atomic or color writes) to the end of the shader, including when the `discard` sits in a called function. The README's known gap is gone.
- **`hal/software` and its `shader` and `raster` packages are consistently excluded from js/wasm builds.** Nineteen files had no build constraint, so a wasm build of these packages failed to compile instead of reporting them as not built for wasm, as `hal/allbackends` does; in a browser, wgpu uses the browser's WebGPU.

### Changed

- **Vulkan: `discard` now demotes the fragment to a helper invocation instead of terminating it** (P2-VK-018). On Vulkan devices with `VK_EXT_shader_demote_to_helper_invocation` (promoted to Vulkan 1.3), `discard` follows WGSL's semantics: **a discarded fragment keeps running until the end of the shader**, writing nothing to storage or to its color targets, so derivatives in the rest of its quad stay defined. A shader that does heavy work after a `discard` now pays for it on the discarded fragments too. It used to be lowered to `OpKill`, which ends the invocation and leaves the quad's later derivatives undefined. Devices without the extension keep `OpKill`; the choice matches Dawn on Vulkan. New readback tests pin, on every backend, that a store before `discard` lands while one after it does not (also when the `discard` is in a called function), and that the quad's fine derivatives stay exact after a lane discards, including for a value that depends on both coordinates.
- **naga v0.21.9** (from v0.21.7). WGSL now rejects what the spec never allowed: a function-scope `var` outside the function address space (`var<workgroup>` in a function body was silently lowered to a function variable), and an integer division, remainder or shift by a const-expression zero or past the bit width. No shader in this module was affected. DXIL reads a 32-bit storage element of more than four components with `dx.op.bufferLoad`, as DXC does, so it no longer needs shader model 6.2. naga's `spirv` package now names every capability the Vulkan backend passes it, so wgpu no longer keeps its own copies of those values.
- **gpucontext v0.32.0** (the new IME contract, ADR-045). wgpu uses none of the changed types; hosts that implement `IMEController` follow gpucontext's migration notes.

### Added

- **`TestReadbackCorpus` runs naga's GPU readback corpus on every adapter of every backend** (P1-INFRA-001). The corpus holds compute shaders and the exact words a GPU must write; static validators accept miscompiles that only a readback catches. The test finds the corpus through the naga version the module resolves (its `testdata/readback`), reads the corpus format strictly, opens each adapter with the features its cases require, and reports each case as PASS, FAIL, an expected failure with its card, an unexpected pass (which fails the test) or a skip. On Vulkan a validation-layer message during a case fails that case. The hand copy of `flow/short-circuit-or-rt` is gone: the corpus has the case.

## [0.34.11] - 2026-11-08

A lifetime and validation patch: resources released after recording stay alive through the work that uses them,
pass input is validated as the spec requires, and the module builds on 32-bit.

### Fixed

- **A query set released after recording stays alive until that work completes** (P1-CORE-021, closes the v0.34.10 known issue). `QuerySet.Release` destroyed the HAL query pool at the previous submission index, so a set released after timestamp writes or a `ResolveQuerySet` were recorded went away under the submitted command buffer: `VUID-vkDestroyQueryPool-queryPool-00793` on Vulkan, zero timestamps on DX12. Query sets are reference counted as samplers are; the command encoder holds the set's reference until the submission completes, and `Submit` refuses only a set whose HAL resource is gone (`ErrSubmitQuerySetDestroyed`).
- **A render or compute pipeline keeps its pipeline layout alive** (P2-CORE-022, closes the second v0.34.10 known issue). A `PipelineLayout` released after the pipeline was created was destroyed while later `SetBindGroup` calls still named it — an invalid `VkPipelineLayout` at `vkCmdBindDescriptorSets`. Pipelines now hold their layout's reference and drop it when their own resource is destroyed.
- **A released bind group layout cannot back a new bind group or pipeline layout** (P2-CORE-023). `CreateBindGroup` and `CreatePipelineLayout` now return `ErrReleased`, as `CreateBindGroup` already did for a released sampler. Before, the released layout's HAL handle reached `vkAllocateDescriptorSets` and crashed inside the driver.
- **`SetViewport` is validated as the spec requires** (P2-CORE-019). Non-finite or negative sizes, an origin outside the viewport range, or a depth range outside `[0, 1]` is a `RenderPassValidationError` on the encoder instead of invalid values reaching the driver. Where the spec and Rust wgpu differ, the spec decides.
- **A vertex format gputypes does not define is a pipeline-creation error** (P2-CORE-019, `CreateRenderPipelineErrorInvalidVertexFormat`). Each backend used to substitute a format of its own (float32x4 on Vulkan and GLES, an invalid Metal format, an unknown DXGI format).
- **The module builds on GOARCH=386** (P1-INFRA-008). Four comparisons against `TrackerIndex` and `math.MaxUint32` were written as `int` constants and overflowed a 32-bit `int`, so every 386 build of wgpu failed to compile. Comparison is done in `uint64` now; behaviour on 64-bit targets is unchanged. Build only — there is no GPU on 386, and ecosystem CI needs goffi's own 386 support before the other repositories can run the leg. Two test files that did not type-check for 32-bit are fixed with it.
- **GLES: MSAA, buffer mapping and storage textures work on an OpenGL ES context** (P1-GLES-025, items 1 and 3). Multisampled render targets were created with `glTexImage2DMultisample`, which ES does not have, so every MSAA texture failed with `GL_INVALID_OPERATION`; they are renderbuffers now (`glRenderbufferStorageMultisample`), as in Rust wgpu-hal. `MapBuffer` used `glMapBuffer`, absent from ES, so every buffer readback of GPU-written data returned zeros while rendering was correct; it maps with `glMapBufferRange`. And `glBindImageTexture` rejects a texture with mutable storage on ES, so compute storage textures wrote nothing; textures are allocated with immutable storage (`glTexStorage2D`/`glTexStorage3D`) where the context offers it.
- **GLES: BC textures are detected from core GL versions and ARB names** (P2-GLES-024). Detection required only the `EXT_texture_compression_*` names, so a driver that lists `GL_ARB_texture_compression_rgtc` (Intel on Windows) advertised no BC formats at all. RGTC from desktop GL 3.0, BPTC from 4.2 and the `ARB` names are accepted now; the compressed-format readback compares all 24 formats against the software backend on that adapter.

### Changed

- **naga v0.21.7.** The DX12 fragment `@builtin(position).w` is now WGSL's `1/w` (naga P1-HLSL-037): the perspective readback asserts it on both DX12 legs instead of excluding them. DXIL `mem2reg` promotes bool locals as `i32` (naga P2-DXIL-107/092): a short-circuit `||` chain's local used to be a `phi i1` or an `alloca i1`, and WARP, the D3D12 software adapter, ran neither arm's stores on the first shape while D3D12's GPU-based validation dropped them on the second. The new readback case `flow/short-circuit-or-rt` pins the values on every backend; the discriminating WARP + GPU-based-validation run is kept in the gate harness. Also in the release: the streaming WGSL lexer (behaviour-neutral), a DXIL built-in used as a runtime array index, a DXIL refusal of workgroup storage above the model's limit instead of a bad module, HLSL storage stores nested past 20, and an opt-in SPIR-V demote-to-helper (`spirv.Options.DemoteToHelperInvocation`, off by default). No IR change.
- **`Device.PushErrorScope` returns an error for a filter outside the three WebGPU filters** (P3-API-025). It used to map an unknown value to `Validation` silently, pushing a scope that could never capture what the caller asked for. The native build validates in core, `-tags rust` rejects the value before it reaches wgpu-native, which panics on an unknown filter and whose panic would abort the process across the FFI boundary. Calls written as statements are unaffected.

### Infrastructure

- CI lints windows/amd64 and darwin/arm64 in addition to the host, pins every action by SHA, installs the pinned golangci-lint from the ecosystem action, adds a dependabot configuration, and builds windows/386 (P2-INFRA-007, P1-INFRA-008). The ruleset still requires the `Test` gate; switching it to `Required checks` is a separate, coordinated step.

### Known issues

- Scissor rects are not validated yet; they go to the HAL unvalidated, as viewports did before this release (P2-CORE-024, next patch).

## [0.34.10] - 2026-11-08

A patch for frame-batching consumers and a security update of naga.

### Fixed

- **`Queue.Submit` accepts resources released after recording** (P1-CORE-020, gogpu#461). `Release()` on a texture, texture view, bind group or buffer is a drop, not WebGPU's `destroy()`: the command buffer that recorded the resource holds a reference and keeps it alive until its work completes, as Rust wgpu does. Submit rejected such a command buffer with `ErrSubmitTextureDestroyed`, `ErrSubmitBufferDestroyed` or `ErrSubmitBindGroupDestroyed`, so an application that records a frame into one encoder and releases resources before the frame's submit got an error and an empty frame. Submit now rejects only work that can no longer run (a lost device, an ended surface acquisition); a texture released after a `Queue.WriteTexture` still receives the write, and still gets its barriers.
- **A sampler stays alive while a bind group that binds it can still be used.** `Sampler.Release` destroyed the sampler after the last submitted work, even while a recorded but not yet submitted bind group named it (a use-after-free on Vulkan, `VUID-vkDestroySampler-sampler-01082`). Samplers are now reference counted, and a bind group holds its samplers as it holds its texture views. `CreateBindGroup` rejects a released sampler with `ErrReleased`.
- **A texture view keeps its texture alive**, as in Rust wgpu. A texture released while a view of it was still in use was destroyed under work recorded through the view afterwards (`VUID-vkDestroyImage-image-01000`).
- **Device release destroys every deferred resource**, including the textures, views and samplers that a destroyed bind group or view was the last to hold.
- **Vulkan: bind groups with dynamic-offset buffers allocate from valid descriptor pools** (P2-VK-016, found in gogpu#461). A layout with a dynamic uniform or storage buffer could get its descriptor set from a pool created without that descriptor type: the validation layer reported `WARNING-CoreValidation-AllocateDescriptorSets-WrongType`, and drivers that follow `VK_KHR_maintenance1` fail the allocation. Every pool now holds both dynamic buffer types.

### Security

- **naga v0.21.5**: fixes an out-of-memory denial of service where a ~200-byte WGSL swizzle chain made the shader parser allocate without bound (naga P1-WGSL-109; in every naga since v0.15.0).

### Known issues

- A `QuerySet` and a `PipelineLayout` released while submitted work still uses them can be destroyed before that work completes (the query set after `ResolveQuerySet` or timestamp writes; the layout under later `SetBindGroup` calls on a pipeline created from it). Until the next patch, keep both alive until the submissions that use them have completed.

## [0.34.9] - 2026-11-08

A software backend correctness release: the CPU backend now renders and samples the way the GPU backends do, checked by readback against Vulkan, DX12 and GLES.

### Fixed

- **Software backend: encoder commands run at `Queue.Submit`**, as on the GPU backends (P1-SW-031). They ran when recorded, so a command buffer that was never submitted still took effect, and a `Queue.WriteBuffer`/`WriteTexture` made between recording a copy and submitting it was overwritten in the wrong order.
- **Software backend: derivatives and implicit-LOD sampling work** (P2-SW-020). Fragment shaders that take derivatives or sample with an implicit level of detail run in 2x2 quads with helper invocations. `dpdx`, `dpdy` and `fwidth` (fine, coarse and plain) return real differences instead of 0, and `textureSample`, `textureSampleBias` and `textureSampleCompare` pick the mip level from the coordinate's screen-space derivatives instead of always the base level. A discarded invocation stops instead of becoming a helper (see Known issues).
- **Software backend: perspective-correct interpolation** (P1-SW-037). Varyings and texture coordinates were interpolated linearly in screen space; they now interpolate perspective-correctly, `@interpolate(linear)` is honoured, depth is linear in screen space, and the fragment position's w is 1/w as WGSL defines it.
- **Software backend: primitives are clipped in clip space** before the perspective divide (P1-SW-027). A triangle with a vertex behind the eye no longer mirrors through the center of projection, and a triangle with a far-off vertex no longer vanishes.
- **Software backend: `SetViewport` applies to every draw**, x, y, size and depth range (P1-SW-036). Every draw used the whole render target and depth 0..1.
- **Software backend: back-facing triangles use the back stencil face state**, and the stencil test runs when either face differs from the default (P2-SW-030).
- **Software backend: integer and bool vectors are exact 32-bit values** (P1-SW-019). The SPIR-V interpreter held integer vector lanes as float32, so values above 2^24 lost their low bits and bit operations, shuffles and composites on integer vectors gave wrong lanes. Integers in uniforms, storage buffers, integer vertex formats, flat varyings and textures now read, compute and store bit-exact.
- **Software backend: missing shader operations execute.** `all()`, `any()`, vector-times-matrix, `isnan`/`isinf`, `quantizeToF16`, packed `dot4`, `textureGather`, `textureGatherCompare`, `textureSampleCompare(Level)` and the remaining atomics returned zeros before. Integer vertex formats (`uint32`/`sint32` x1-x4) read as zero before.
- **Software backend: unsupported SPIR-V fails pipeline creation with an error naming it** (the opcode, f16 or ray query), where it was skipped silently. Shader compile and parse errors are returned from `CreateRenderPipeline` and `CreateComputePipeline`.
- **Software backend: image loads are clamped in the shader**, as on Vulkan (naga Restrict). An out-of-bounds `textureLoad` reads an in-bounds texel; a negative coordinate reads the last texel, as on Vulkan.
- **Software backend: BC1-BC7 and ETC2/EAC textures can be sampled and loaded** (P1-SW-029), decoded per texel as GPUs decode them (checked bit for bit against the Intel Iris Xe readback on Vulkan, DX12 and GLES; other GPUs round interpolated BC1-BC5 palette entries differently, by one 8-bit code). The software adapter now offers `texture-compression-bc` and `texture-compression-etc2`. ASTC is not offered yet.
- **Software backend: `RowsPerImage` of an upload or buffer copy counts texel block rows**, as WebGPU defines it. Copies of several layers of a block-compressed texture put every layer after the first at the wrong offset.
- **Software backend no longer advertises `FeatureRayQuery`**: its interpreter does not execute ray queries (P1-SW-028). Executing them is planned (#369).
- **GLES: integer vertex formats reach the shader as integers** (P1-GLES-026). Every attribute went through `glVertexAttribPointer`, which converts to float, so `uint`/`sint` vertex inputs read the float's bits. They now use `glVertexAttribIPointer`, as Rust wgpu-hal does. `float16x2`, `float16x4` and `unorm10-10-10-2` vertex formats were read as `float32x4` and are now mapped.
- **GLES: flat varyings take the first vertex of a primitive**, as WGSL's `@interpolate(flat)` requires (`glProvokingVertex` on desktop GL; on OpenGL ES only with `GL_ANGLE_provoking_vertex`). GL's default is the last vertex.
- **Metal: every draw ignored the pipeline's primitive topology.** Draw, DrawIndexed and the indirect draws always passed a triangle list to Metal, so a triangle strip drew every other triangle and line and point pipelines drew triangles. The pipeline's topology now reaches every draw, as in Rust wgpu-hal.
- **Software backend: raw SPIR-V modules are checked before they run** (P1-SW-039, P1-SW-040). A module given as `ShaderModuleDescriptor.SPIRV` whose result or operand IDs fall outside its header bound or name nothing, whose types use types declared after them, or whose types, constants and variables exceed the limits below, now fails pipeline creation with an error naming the problem. Before, such a module could panic with an index out of range at the first draw or dispatch, or ask for more memory than exists while it was parsed. A type may be at most the device's `maxBufferSize`; a module's Private variables 64 KiB, the Function variables of one function 64 KiB, its Workgroup variables 1 MiB in all, its composite and null constants 1 MiB; what one invocation holds live 256 MiB, a compute workgroup 1 GiB. WebGPU sets no limit there; these are eight times the WGSL guarantees for Private and Function storage. A result ID defined twice, two entry points of one name and recursion are rejected, as SPIR-V requires; Workgroup memory counts as laid out, ArrayStride and Offset decorations included. The software backend runs raw SPIR-V within these documented limits; it is not a sandbox for hostile SPIR-V. For untrusted shaders, use WGSL, which naga validates; WGSL modules are not affected by this change.
- **The workgroup size of a compute module given as SPIR-V is checked against the device limits** at `CreateComputePipeline`, on every backend, as it is for WGSL: zero, each dimension and the total invocations. Nothing read it before; on the software backend a large `LocalSize` started one invocation per element and ran out of memory.
- **Software backend: clipping gives the same geometry on every architecture.** The Go compiler fuses multiply-adds on arm64 and not on amd64, so a vertex the near plane created landed a hair outside it on arm64. The clipper now rounds each product.
- **Compressed textures that are not 2D or not block-aligned are refused** at `CreateTexture`, as WebGPU and Rust wgpu-core require (P2-VAL-017): a width or height that is not a multiple of the block, a 1D compressed texture, a 3D compressed texture (the sliced-3D features are not offered yet). Before, such input reached the driver on Vulkan.

### Changed

- **deps: naga v0.21.3 → v0.21.4.** GLES no longer fails to compile a `textureLoad`, `textureDimensions` or `textureNumLevels` with a u32 level on desktop GL 4.3+; `primitive_index` compiles on OpenGL ES; compound assignment through a pointer parameter (`*p += x`) is accepted.
- `CreateTextureErrorInvalidCompressedDimension` and `CreateTextureErrorNotMultipleOfBlockSize` (new `core.CreateTextureErrorKind` values) and `CreateTextureError.Dimension`.
- `hal/software`: `Queue.Submit` returns an error for a nil command buffer or one not created by the software backend, before running any of the batch.
- `hal/software/shader`: `ParseModuleLimits`, `Limits`, `LimitsFor` and the constants `MaxPrivateBytes`, `MaxFunctionBytes`, `MaxWorkgroupBytes`, `MaxConstantBytes`, `MaxInvocationBytes`, `MaxWorkgroupLiveBytes` and `Module.WorkgroupLiveBytes`; `ParseModule` applies the limits of a device with the WebGPU default limits.
- `hal/software/shader`: `Module.Execute` reads an integer input given as a float Value as its bits, no longer by value. Pass integer inputs as integer Values, as its documentation says.

### Known issues

- Software backend: after a non-uniform `discard`, the discarded invocation ends instead of becoming a helper (naga emits `OpKill`), so a non-linear derivative such as `dpdxFine(x*y)` in that quad differs from the GPU backends, and an alpha test followed by a perspective-warped `textureSample` can pick a slightly different mip level.
- DX12: the fragment `@builtin(position).w` reads w instead of 1/w (a naga HLSL/DXIL issue, to be fixed in naga).
- OpenGL ES contexts without `GL_ANGLE_provoking_vertex` (Mesa ES, most Android) still give flat varyings the last vertex.
- `-tags rust` with go-webgpu/webgpu v0.5.5 remains unusable for real rendering (0.34.6 known issues); in addition, programs abort at adapter request on Linux amd64 and Intel macOS. These are fixed in go-webgpu/webgpu's next release.

## [0.34.8] - 2026-11-07

### Added

- **`InstanceDescriptor.Display`** (`DisplayHandle`, `DisplayHandleFromXlib`, `DisplayHandleFromWayland`), the native display connection to build the instance on, as Rust wgpu's `InstanceDescriptor.display`. On Linux GLES the EGL context is built on it at instance creation, Wayland included. The caller keeps the display open until `Instance.Release` returns. With it set, every Xlib or Wayland surface must use that display, or surface creation fails with `ErrMismatchingDisplayHandle`; a handle of a nil pointer fails `CreateInstance` with `ErrInvalidDisplayHandle`. The other backends ignore it, and so does `-tags rust` until go-webgpu maps it. The legacy `CreateSurface(display, window)` picks Xlib or Wayland by the set Display instead of `WAYLAND_DISPLAY`.
- **`ErrSurfaceDeviceMismatch`**, returned by `Surface.Configure` for a Device that cannot present to the surface. On GLES, a Device opened through one window's adapter configuring a window of another `wl_display` now gets this error instead of libwayland aborting with "proxy and queue point to different wl_displays".
- **`RenderPassColorAttachment.DepthSlice`** (`*uint32`), the WebGPU `depthSlice`: render into one depth slice of a 3D texture, on Vulkan, DX12, Metal, GLES and the software backend. Core validates it as Rust wgpu-core does: required for a 3D view, below the depth at the view's mip level, and not allowed on any other view; a non-nil `0xFFFFFFFF` is an error, never "undefined". Metal is built and linted only; it has not run on a Mac. Under `-tags rust` a non-nil `DepthSlice` returns an error, because go-webgpu does not map `depthSlice` yet.
- **`VertexState.Constants` and `FragmentState.Constants`**, the WebGPU `GPUProgrammableStage.constants` of the render stages (P1-API-021). Before, render pipelines were always built with the shader's override defaults. Every backend now specializes each render stage with its own map, as it already did for compute: Vulkan, DX12 (FXC and DXIL), Metal, GLES and software. An unknown key, an out-of-range value or a missing value for an override without a default is a `CreateRenderPipelineError` of kind `PipelineConstants` naming the stage.
- **`ErrContextReleased`**, returned by `Adapter.RequestDevice` when the backend's native context is gone: on GLES on Linux, a Wayland window's Surface released before `RequestDevice` ends the EGL context built on the app's display. It also matches `ErrDeviceLost`, as WebGPU's `requestDevice` on an expired adapter yields a lost device; request a new adapter. Declared in every build, returned only by the native GLES backend.

### Fixed

- **GLES on Linux: segfault on exit on Wayland** (#379, reported by @kjkrol). Since v0.34.6 the EGL context a surface builds on the app's `wl_display` belonged to the Instance, so `eglTerminate` ran in `Instance.Release`, after the app had closed its display, and crashed inside Mesa. Every gogpu app on Wayland hit it when its window closed, whether GLES or Vulkan was selected. The context now belongs to the surfaces and devices built on it and dies with the last of them, while the display is still open, as the documented order (native objects outlive the Surface and, on GLES, the Devices opened through it) guarantees. The same applied to an Xlib window while `WAYLAND_DISPLAY` is set.
- **GLES on Linux: destroying one Instance broke the others.** Mesa hands every user of one native display the same EGLDisplay, and each EGL context terminated it on destroy, so the remaining contexts failed with `EGL_BAD_DISPLAY`. wgpu now counts its users of each EGLDisplay and terminates it with the last one, as Rust wgpu-hal does.
- **GLES on Linux: a window closed and reopened in the same Instance got an adapter on the closed window's context.** The adapter is now requalified for the new surface, and an adapter whose context is gone makes `RequestDevice` return an error matching `ErrContextReleased`.
- **GLES on Linux: native displays opened and closed at changing addresses kept one dead EGL context each** (with its GL function table) until `Instance.Release`. Dead contexts are now dropped when a new one is recorded.
- **Software backend: compute shaders that share workgroup memory across `workgroupBarrier` run correctly** (P1-SW-025). Tree reductions, shared tiles and workgroup atomics gave wrong results before v0.34.7 and were refused with `ErrWorkgroupBarrierUnsupported` in v0.34.7. Workgroup memory is now one buffer shared by the invocations of a workgroup, and a barrier suspends each invocation until the whole workgroup reaches it. `CreateComputePipeline` no longer returns `ErrWorkgroupBarrierUnsupported`; the error stays declared so code that checks it still builds. Helper functions now see `var<private>` and `var<workgroup>` globals, and workgroup structs without member offsets get a natural layout. A 100000-element sum through a 256-invocation reduction is now exact.
- **Software backend: `OpVectorExtractDynamic`, `OpVectorInsertDynamic` and `OpCompositeInsert` were skipped**, so indexing a vector value by a runtime index (`v[i]`) and inserting into a composite produced nothing. The interpreter now runs them.
- **Software backend: textures have every mip level, array layer, cube face and 3D slice** (P1-SW-026). Before, only mip 0 had storage and views ignored their subresource, so a layer-N or mip-N view used layer 0 of mip 0, and transfers above mip 0 wrote nothing. Now `WriteTexture`, the buffer and texture copies, render attachments (color, depth-stencil, resolve) and storage textures reach the level and layer they name. `textureSampleLevel` and `textureSampleGrad` pick the mip level with the sampler's mipmap filter, `LodMinClamp`, `LodMaxClamp` and bias; 2D-array, cube, cube-array and 3D views sample their layer, face or slice; `textureLoad`, `textureDimensions`, `textureNumLevels` and `textureNumLayers` answer for the view. Implicit-LOD `textureSample` still uses the view's base level, since the CPU backend shades fragments one at a time and has no derivatives. Cube sampling is not seamless across faces. The software adapter now reports `DownlevelFlagsCubeArrayTextures`.
- **Samplers: a zero `LodMaxClamp` gave different results per backend** (P2-API-020). DX12 passed 0 as MaxLOD, so a zero-value `SamplerDescriptor` sampled only the base mip level, on GPUs and on WARP; validation compared `LodMinClamp` with the raw 0, so any `LodMinClamp > 0` with the default `LodMaxClamp` was rejected. Under `-tags rust`, a nil `SamplerDescriptor` failed in go-webgpu; it now means the defaults.
- **Metal: samplers ignored `LodMinClamp` and `LodMaxClamp`.** They were never set on `MTLSamplerDescriptor`.
- **Zero sampler filters and address modes gave different results per backend.** Metal read only the base mip level with a zero `MipmapFilter` (it mapped it to not-mipmapped), and the software backend repeated with a zero `AddressMode`. A zero filter now means `nearest` and a zero address mode `clamp-to-edge`, the WebGPU defaults, on every backend and build, as Vulkan, DX12 and GLES already did.
- **Metal: `CreateTexture` aborted the process (SIGABRT) on a texture format it did not map**, such as `RGB10A2Uint`: Metal got an invalid pixel format. `RGB10A2Uint` now maps as in Rust wgpu-hal, and an unmapped format is an error. BC, ETC2/EAC and ASTC formats now have their Metal pixel formats (BC is offered on Metal; it had no mapping).
- **Metal: depth or stencil copies of `Depth24PlusStencil8` and `Depth32FloatStencil8` moved the wrong plane.** Copies and `WriteTexture` of one aspect now copy only that plane, sized by it, with the Metal blit options for depth or stencil; writing stencil leaves depth intact, and a stencil readback reads the stencil. A copy region outside the texture now fails the command buffer instead of being dropped.
- **Metal: a stencil-only view of a combined depth/stencil texture sampled the depth plane.** It now uses the stencil view format (X24_Stencil8 / X32_Stencil8), as Rust wgpu-hal does.
- **Render pass validation, as the WebGPU spec defines it.** Color attachments and resolve targets that overlap (the same texture, mip level and layer, or the same slice of a 3D texture) are rejected, as in Rust wgpu-core; two slices of one 3D texture are allowed. Attachment sizes are compared at each view's mip level; before, mip-0 sizes were compared, so valid passes on mip levels above 0 were rejected and mismatched ones accepted.
- **`WriteTexture` on Vulkan and DX12 dropped the last row** when the data ended where the WebGPU spec allows, at the last row's bytes instead of a full padded row, and ignored the layout's `Offset` when the row pitch was already aligned. That path also staged the whole data length, so longer data could spill into the next pending write's staging space.
- **Vulkan: framebuffers and render areas used mip-0 sizes**, so a render pass on a view of mip level 1 or above was invalid usage. 2D-array and cube textures were created with a depth equal to their layer count as well as that many layers (VUID-VkImageCreateInfo-imageType-00957).
- **DX12: a 2D view of array layer k above 0 used layer 0** for rendering, depth, and sampling (RTV, DSV and SRV descriptors), and cube and cube-array views above layer 0 read the wrong layers. The descriptors now address the view's layers, as Rust wgpu-hal does.
- **GLES: 3D and 2D-array textures had no storage**, so they held no texels and uploads to them failed; every 2D-array texture was unusable. They now get storage for every mip level, and uploads, copies and render passes reach the level and layer they name. Render passes on a view above mip 0 rendered into mip 0, and `CopyTextureToBuffer` always read mip 0, layer 0. A 2D `WriteTexture` ignored its origin and row pitch.
- **Software backend: color attachments were written as RGBA8 whatever their format, and texture views ignored their own format** (P1-SW-021). Any color format other than `RGBA8Unorm` and `BGRA8Unorm` stored RGBA8 bytes, and the 8- and 16-bit formats panicked. Attachments are now written in their view's format, with the output merge of Vulkan and D3D12: sRGB views encode on write and blend in linear, unorm and snorm clamp, float formats blend unclamped, integer formats never blend, and the write mask keeps the masked-out channels. Sampling goes through the view's format and decodes sRGB before filtering, so an `RGBA8UnormSrgb` view of an `RGBA8Unorm` texture now matches Vulkan and D3D12, and the software adapter reports `DownlevelFlagsViewFormats`. An `R32Uint` or `R32Sint` output stores exactly above 2^24; integer vectors above 2^24 stay inexact until P1-SW-019.
- **Software backend: depth-only render passes drew nothing**, so a shadow map kept its clear value. A pass without a color attachment now rasterizes with the depth/stencil attachment's render area.
- **Software backend: the stencil aspect of `Stencil8`, `Depth24PlusStencil8` and `Depth32FloatStencil8` was lost.** The pass never loaded or stored it, and a stencil copy read the depth bytes. The pass now loads and stores the stencil by its ops, and copies and `WriteTexture` move only the aspect they name.
- **Vulkan: rendering through a view whose format differs from its texture's** (an `RGBA8UnormSrgb` view of an `RGBA8Unorm` texture listed in `ViewFormats`) built the render pass and framebuffer with the texture's format, which is incompatible with the pipeline (VUID-vkCmdDraw-renderPass-02684). Every view now keeps its own Vulkan format (P1-VK-015).
- **Vulkan: depth/stencil copies of several array layers into a mip level above 0 landed in the wrong layers on Intel's Windows driver** (101.7092, Iris Xe): layers 1..3 came out as 0 3 1 2, with the validation layer silent. Every depth/stencil copy of an array texture now uses one region per layer, in both directions, on every driver: the result is the same, and every run tests the one path.
- **GLES: a render pipeline without a fragment stage failed to link on OpenGL ES 3.0** ("program lacks a fragment shader"); desktop GL hid it. An empty fragment shader is linked in, as Rust wgpu-hal does.
- **GLES: every texture format without a table row was created as RGBA8**, so `R8Uint` read back four bytes a texel, `RG32Uint` and `RGBA32Uint` read zeros, and integer render targets had float storage. The format table is now Rust wgpu-hal's for every uncompressed format, and a format without a row is an `UnsupportedTextureFormatError` from `CreateTexture`, `WriteTexture` and the swapchain, never a silent RGBA8. A texture-to-buffer copy whose source cannot be read through a framebuffer is logged at Error instead of dropped without a word; `RGB9E5Ufloat` is such a source on Intel and Mesa (its readback needs a compute blit, P2-GLES-023).
- **A zero `StencilFaceState` or `BlendComponent` gave different results per backend** (P1-API-022). DX12 enabled the stencil test with an undefined compare that it mapped to Never, so a pipeline on a stencil format with zero stencil faces drew nothing; Vulkan did the same, and every backend blended a zero component with dstFactor one. A zero face now means the WebGPU default (compare always, ops keep) and a zero component (one, zero, add), on every build. Only the `Undefined` members are mapped; every explicit value is kept. A missing `DepthCompare` where the spec requires one is now a validation error (`MissingDepthCompare`), as in Rust wgpu-core.
- **Vulkan: the stencil test was skipped when both stencil masks were zero**, so fragments a "not-equal" test must discard were drawn. The test now runs whenever a stencil face is set, and the masks are applied as given, following the WebGPU spec and Dawn, as DX12, GLES, Metal and the software backend already did. Core likewise rejects a stencil face on a format without a stencil aspect whatever the masks. Rust wgpu gates both on the masks (`StencilState::is_enabled`); we follow the spec there.
- **Metal: a partial `ColorTargetState.WriteMask` wrote the wrong channels**, red swapped with alpha and green with blue: the gputypes bits were passed to `MTLColorWriteMask`, whose bit order is reversed. Each channel is now mapped, as in Rust wgpu-hal. Built, linted and unit-tested; not run on a Mac.
- **`-tags rust`: stencil operations reached wgpu-native shifted by one** (Replace arrived as Zero, Keep as undefined), and `PushErrorScope` sent the wrong error filter. The rust build had its own `StencilOperation` type numbered from Keep = 0; `StencilFaceState` now uses `gputypes.StencilOperation`, as the other builds do, and the rust-only type is removed. A test pins every public enum constant of the rust build to its gputypes value.
- **js/wasm: zero values were dropped on the way to the browser.** An empty copy or texture write (zero height or depth) copied one row or layer, a zero `WriteMask` wrote every channel, and zero stencil masks became 0xFFFFFFFF. They are now sent as given.
- **DX12: `RGB9E5Ufloat` textures could not be created** ("unsupported texture format"). It maps to `DXGI_FORMAT_R9G9B9E5_SHAREDEXP`, as in Rust wgpu-hal.
- **Render pass attachments are validated as the WebGPU spec says.** Every attachment view must be renderable (`RenderAttachment` usage; 2d, 2d-array or 3d; one mip level; one array layer; all aspects), a color view needs a color-renderable format and the depth/stencil view a depth-or-stencil format, and resolve targets are checked too. Before, such views reached the backends, which rendered into the wrong subresource or failed in the driver. Mismatch errors name the attachment as Rust wgpu-core does ("color attachment at index N's texture view"), not "color attachment [-1]".
- **A copy, `ClearBuffer` or `ResolveQuerySet` recorded on an encoder while one of its passes is open now invalidates the encoder**, as WebGPU and Rust wgpu-core require. Before, it was recorded into the open pass, where a Vulkan transfer command is invalid.
- **Texture view defaults are resolved before the backends see them**, as the spec's "resolving GPUTextureViewDescriptor defaults" says. A default view of a 2D texture with several layers became a single-layer 2d view on DX12 and Vulkan, and a 2d view without a layer count covered every remaining layer.
- **Integer color targets were cleared to the float's bit pattern** on Vulkan and GLES, so an `RG32Sint` clear to 5 read back 0x40a00000 on Vulkan and undefined values on GLES. Vulkan now fills the integer member of the clear value and GLES calls `glClearBufferuiv`/`glClearBufferiv`, by the format's sample type, as Rust wgpu-hal does; the float-to-integer conversion follows Rust (truncation, saturation, NaN as 0).
- **Depth and stencil copies between buffers and textures**:
  - Vulkan named the color aspect for every buffer-texture copy of a depth format or of `Stencil8` (VUID-vkCmdCopyBufferToImage-imageSubresource-09105);
  - DX12 used the resource format for a depth or stencil plane, so a `Stencil8` copy failed with `E_INVALIDARG` and the stencil plane of the combined formats moved nothing;
  - GLES read every source as a color attachment, so a depth or stencil readback returned nothing, and every stencil clear wrote 0 (there was no `glClearStencil` binding).

  Each now copies the plane the aspect names, as Rust wgpu-hal does; GLES reads depth and stencil through their own attachment (Rust does not offer these copies on GL; we do on desktop GL).
- **Vulkan: depth/stencil formats the device does not support were used anyway.** `Stencil8` always became S8_UINT, which Intel Iris Xe lacks (`VK_ERROR_FORMAT_NOT_SUPPORTED`), and AMD lacks both 24-bit depth formats. The device now falls back as Rust wgpu-hal does (`Depth24Plus` to D32_SFLOAT, `Depth24PlusStencil8` to D32_SFLOAT_S8_UINT, `Stencil8` to D24_UNORM_S8_UINT, then D32_SFLOAT_S8_UINT).
- **Vulkan: a texture with only copy usages got a `VkImageView`**, which VUID-VkImageViewCreateInfo-image-04441 forbids. Such views keep their metadata with no handle; every use of one is refused before the backend.
- **DX12: compressed buffer-to-texture copies were dropped.** `RowsPerImage` counts rows of blocks, as WebGPU and core say, but DX12 read it as texel rows, so a tight BC1 8×8 copy recorded nothing (the debug layer stays silent), and a texel-row value gave a four times smaller layer stride. The HAL documents the unit, and DX12 takes block sizes from gputypes.
- **DX12: a stencil-only view of a depth-stencil texture sampled 0**: the stencil SRV formats keep the value in green. The view now maps (G, 0, 0, 1), as Rust wgpu-hal does.
- **GLES: depth-only render passes (shadow maps) drew into whatever framebuffer was bound before**, and a depth view of another mip level or an array layer was never attached in a pass with color attachments, so depth tests did nothing. Both now attach the view's level and layer and set the viewport, as Rust wgpu-hal does.
- **GLES: a render pass was clipped to an attachment left over from an earlier pass** on the reused framebuffer (Mesa). Each pass now detaches the earlier attachments first, as Rust wgpu-hal's ResetFramebuffer does.
- **GLES: cube textures received no uploads**, and readbacks of them failed: faces are now addressed one by one.
- **GLES: compressed textures (BC, ETC2, ASTC) had no storage**, so every upload failed. They now get immutable storage and `glCompressedTexSubImage` uploads in WebGPU's block-row layout. A compression feature is offered only where the context has both; on ES the BC feature also needs `GL_EXT_texture_compression_s3tc`.
- **GLES: sampled views read the wrong texels in three cases.** A view of one mip level sampled level 0, a cube-array view had no cube-array target, and a depth or stencil aspect view sampled the other aspect. Views now bind their mip range and aspect, and cube-compatible textures get cube targets, as Rust wgpu-hal does. A sampled view GL cannot bind (a dimension the texture's GL target does not allow, or a subset of its layers) is refused at bind group creation with `CreateBindGroupErrorTextureViewNotSampleable`; Rust binds it and only logs.
- **GLES: sRGB color targets stored linear values on desktop GL.** `GL_FRAMEBUFFER_SRGB` is now on for every desktop context (off around the present blit), so sRGB targets encode and blend in linear space as on Vulkan and DX12. Rust enables it only with sRGB window surfaces; offscreen sRGB targets need it too.
- **GLES: stencil uploads into `Depth24PlusStencil8` and `Depth32FloatStencil8` wrote wrong data**: GL cannot upload the stencil of a packed depth-stencil texture from a buffer. Such a `CopyBufferToTexture` or `WriteTexture` is now lowered, after the full copy validation, to an upload into an R8Uint texture and per-bit stencil draws, as Dawn's GL backend does. The order with other queue writes and submits is kept.
- **Software backend: sampled texels were decoded by their size, not their format**, so depth formats, 16- and 32-bit formats and every integer format sampled wrong.

### Changed

- **GLES on Linux: on a context a surface built on the app's display (Wayland), releasing the Surface before `RequestDevice` now makes `RequestDevice` fail** with an error matching `ErrContextReleased`, which also matches `ErrDeviceLost`; v0.34.7 succeeded. Request the device while the surface exists. A surface on the instance context (X11 without `WAYLAND_DISPLAY` set, headless, or `InstanceDescriptor.Display`) is not affected.
- **GLES on Linux: `Surface.Configure` with a Device opened on another EGL context now returns `ErrSurfaceDeviceMismatch`** instead of configuring. On Wayland that is a window of another `wl_display`; GL objects are not shared between contexts, and libwayland used to abort on it. Open the Device through the adapter of a surface on the same display.
- **DX12: WARP is listed as an adapter of `DeviceType` CPU**, as in Rust wgpu-hal. Every Windows machine now lists "Microsoft Basic Render Driver" (Backend DX12, CPU) after its hardware adapters. On a GPU-less machine, such as a CI runner, the DX12 adapter is the same WARP as before, now typed CPU instead of integrated GPU. The unflagged copy Windows adds there for programs that skip software adapters is dropped. Through gogpu's adapter mapping a CPU adapter is reported as a software adapter, so a consumer that picks a CPU path for software adapters now does so on GPU-less Windows machines. Intel Haswell iGPUs are no longer listed on DX12, as in Rust: Intel withdrew their D3D12 support, and they lose the device after creation.
- **Adapter selection ranks hardware adapters first, then CPU adapters such as WARP, lavapipe or llvmpipe, then the software backend.** `ForceFallbackAdapter` returns the software backend when it is a candidate; before, it took the first CPU adapter in provider order, which on Linux could be lavapipe. Without the software backend it returns the first other CPU adapter. With `Backends` set to DX12 only the software backend is still a candidate, so DX12 plus `ForceFallbackAdapter` reaching WARP waits for a Backends bit of the software backend.
- **A zero `SamplerDescriptor.LodMaxClamp` means the WebGPU default, 32, on every backend and build** (P2-API-020). To sample only the base level, bind a view with `MipLevelCount: 1`. This deviates from the spec and Rust, where an explicit 0 is honoured; the HAL keeps the literal value. Code that leaves the field at zero and samples a texture with several mip levels now gets mipmapped sampling on DX12 too, so its DX12 output can change.
- **`-tags rust`: the stage descriptors now have `Constants`, and a non-empty map returns an explicit error.** The field did not exist there before, so code that set compute constants did not compile under `-tags rust`. go-webgpu v0.5.5 maps no constants for any stage. Mapping them is planned for go-webgpu's next minor release, and wgpu will pass them through once it requires that release.
- **js/wasm: compute constants were silently dropped.** `ComputeState.Constants` existed in the browser build, but was never passed to the browser's WebGPU, so the shader used its defaults. Constants now reach the browser for every stage.
- **GLES no longer offers `DownlevelFlagsViewFormats`.** A view in another format of the same texture (an sRGB view of a unorm texture) needs GL texture views, which the backend does not create, so such views rendered and sampled the texture's own format. They are now refused with the missing-downlevel-flag error, as in Rust wgpu, which offers view formats on Vulkan only.
- **GLES: a square 2D texture with a multiple of 6 layers is a cube texture** (cube-array where supported), as in Rust wgpu-hal. Binding it as a 2d-array view is refused at bind group creation; before, a cube target needed an undocumented `ViewFormats` hint. WebGPU compatibility mode's `textureBindingViewDimension`, which lets the app choose, is not implemented yet.
- **A zero `MultisampleState.Mask` means every sample (0xFFFFFFFF) on every build.** Before, `-tags rust` drew nothing with it. On js/wasm the mask is truncated to the 32 bits of WebGPU's `GPUSampleMask`, as on the other builds; a wider value used to make the browser throw.
- **`TextureDescriptor`: a zero `MipLevelCount`, `SampleCount`, `Dimension`, `Size.Height` or `Size.DepthOrArrayLayers` takes the WebGPU default** (1, 1, 2d, 1, 1). An explicit zero is never valid there. Before, the native build rejected such a descriptor and `-tags rust` sent the zeros to wgpu-native; the browser already used the defaults. `Size.Width` is still required.
- **`ColorTargetState.WriteMask` and the stencil read and write masks are documented as literal**: zero (`gputypes.ColorWriteMaskNone`) writes nothing, and zero stencil masks compare and write nothing. Set `gputypes.ColorWriteMaskAll` or 0xFFFFFFFF explicitly. Every backend now behaves this way.
- **Pipeline constants: an empty key, or a NaN or infinite value, is an error on every stage, compute included.** WebGPU's constants are WebIDL doubles, which exclude NaN and infinities; pipeline creation now rejects them in every build.
- **Vulkan: adapters without Vulkan 1.1 or `VK_KHR_maintenance1` are hidden**, as in Rust wgpu-hal, with an Info log naming the device. Every render pass flips Y with a negative viewport height, which is invalid usage without either, so such a device could not render correctly.
- **naga v0.21.3** (from v0.21.2), which includes security fixes for untrusted shader input; see the [naga v0.21.3 release](https://github.com/gogpu/naga/releases/tag/v0.21.3). Applications that compile WGSL they did not write should update. For wgpu it also means:
  - DX12 with DXIL (`GOGPU_DX12_DXIL=1`): `exp`/`log`, packed `dot4I8Packed`/`dot4U8Packed`, shifts with `abs`, and initialized local arrays, vectors and structs (nested, indexed, zero-valued, inlined from a helper) gave wrong results or failed to compile. They now read back correctly on Intel and NVIDIA, and on WARP, where v0.21.2 also crashed the driver on one of these shaders.
  - A shader that needs a capability its backend cannot write (f32 atomics on GLES and DX12 FXC, early depth test on DX12 and Metal, binding arrays on GLES) is now refused at shader module or pipeline creation with an error naming the capability. wgpu does not offer the matching features on those backends, so a valid request is not affected.

### Removed

- **`hal/software/shader`: `(*Module).SharesWorkgroupMemoryAcrossBarrier`**, which existed only for v0.34.7's refusal of such shaders.

### Documentation

- **Ray tracing status corrected.** The README, `docs/RAY-TRACING.md`, AGENTS.md and the roadmap described inline ray queries as working on Vulkan, DX12, Metal and the software backend since v0.32.0. They aren't. The code exists only in the HAL. The public API has no acceleration structures. No GPU adapter offers `FeatureRayQuery`, so the Vulkan, DX12 and Metal paths have never run. The software backend offers the feature, but its SPIR-V interpreter does not execute ray queries. The docs now say so. The public API is planned, Vulkan first (#369).

## [0.34.7] - 2026-11-03

### Added

- **Timestamp queries on Vulkan and DX12.** Both backends implemented timestamp queries but never offered `FeatureTimestampQuery`, so every timestamp query set was refused. Vulkan now offers the feature when the queue family reports at least 36 `timestampValidBits`, and DX12 always offers it, as Rust wgpu-hal does.
- **`ComputePassDescriptor.TimestampWrites`** (`ComputePassTimestampWrites`, WebGPU `GPUComputePassTimestampWrites`) and **`Queue.GetTimestampPeriod`** (nanoseconds per tick, Rust `Queue::get_timestamp_period`). Both are in the default build.
- **Vulkan: `FeatureShaderF16`.** Offered when the device supports `shaderFloat16`, `storageBuffer16BitAccess` and `uniformAndStorageBuffer16BitAccess`, as in Rust wgpu-hal, and enabled only when requested. WGSL `f16` shaders now run on Vulkan.
- **Shader capability features, offered where a readback test proves them** (gputypes v0.8.1):
  - Vulkan, from the device feature each one comes from, as in Rust wgpu-hal:
    - `PrimitiveIndex` (geometryShader);
    - `ClipDistances` (shaderClipDistance);
    - `ShaderInt64`, `ShaderInt64AtomicMinMax` and `ShaderInt64AtomicAllOps` (64-bit buffer and workgroup atomics);
    - `ShaderFloat32Atomic` (VK_EXT_shader_atomic_float);
    - `ShaderBarycentrics` and `ShaderPerVertex` (VK_KHR_fragment_shader_barycentric);
    - `ShaderDrawIndex` (shaderDrawParameters);
    - `ShaderEarlyDepthTest`;
    - `SubgroupOperations`, `SubgroupVertex` and `SubgroupBarrier` (VkPhysicalDeviceSubgroupProperties with Rust's stage and operation conditions; `VK_EXT_subgroup_size_control` is enabled and stages may vary their subgroup size when subgroups are requested). Proven by Rust's own `subgroup_operations` GPU test, ported verbatim, plus value, fragment and vertex readbacks. Requested subgroup features used to be accepted on every backend and then ignored.

    Tested on Intel and NVIDIA under the validation layer.
  - GLES: `PrimitiveIndex` and `ShaderEarlyDepthTest` with Rust wgpu-hal's conditions, and `ShaderDrawIndex` (desktop GL 4.6, or `GL_ARB_shader_draw_parameters`; shaders are then compiled with naga's `DrawParameters`). `MultiDrawIndirect` on GL 4.3 or the multi-draw-indirect extensions goes through real `glMultiDraw*Indirect` calls, so `draw_index` counts the records. Rust offers neither `ShaderDrawIndex` nor multi-draw indirect on GLES.
  - DX12 on the HLSL/FXC path: `PrimitiveIndex` and `ClipDistances`. `ClipDistances` is a deviation from Rust wgpu-hal, which does not offer it on DX12; Dawn enables it on every D3D12 device (SV_ClipDistance is shader model 4+).

### Fixed

- **Software backend: `discard` wrote zeros, and fragment shaders without `@location` inputs ignored the fragment position and the bound resources** — the SPIR-V interpreter treated `OpKill` as a normal return of the current function. The fragment's unwritten color output (zero) was then written, and a `discard` inside a helper function did not even end the invocation. A fragment shader without `@location` inputs ran once per draw, with `@builtin(position)` left at zero and no bind groups, and that one color was used for every pixel. A shader that discards by position therefore cleared the whole covered area to transparent black. Now `OpKill` and `OpTerminateInvocation` end the invocation, and a discarded fragment writes no color, depth or stencil; a shader that may discard runs before the depth and stencil tests. A fragment shader that reads any input, a `@location` or a builtin, runs per pixel. `@builtin(position)` is the pixel center in framebuffer coordinates, the depth, and 1/w. The one-invocation path, for shaders with no input, reads the bound resources. Covered by a new cross-backend readback test of `discard` (constant and uniform conditions on `@builtin(position)`). The test passes on Vulkan, DX12 FXC, GLES and Software; DX12 DXIL needs naga's `dx.op.discard` (naga v0.21.0).
- **`hal/vulkan/vk`: `FlagBits` parameters were passed as 64-bit handles** — vk-gen classified single-bit enum types such as `VkExternalMemoryHandleTypeFlagBits` as handles, so `GetMemoryHostPointerPropertiesEXT`, `GetMemoryMetalHandlePropertiesEXT`, `GetMemoryFdPropertiesKHR` and `SubmitDebugUtilsMessageEXT` read 8 bytes from a 4-byte argument. They are 32-bit now, and `GetSwapchainCounterEXT`, which the generator skipped for the same reason, is generated.
- **Vulkan: descriptor writes could point into a replaced array** (#356, reported by @darkliquid). `updateDescriptorSet` grew the buffer and image info slices with `append`, so with several entries an earlier `VkWriteDescriptorSet` pointed into an older backing array. The GC kept that array alive and the values were the same, so no wrong binding was observed. The slices are now allocated for every entry up front, so every pointer refers to the final array, and they stay reachable until `vkUpdateDescriptorSets` returns. A unit test checks each write against the final arrays.
- **Vulkan render passes ignored `TimestampWrites`.** Begin and end timestamps are now written around the pass, as in Rust wgpu-hal.
- **Vulkan query sets broke two validation rules.** `CreateQuerySet` reset the pool from the CPU without the `hostQueryReset` feature; queries are now reset in the command buffer. A `QueryResolve` buffer lacked `TRANSFER_DST` usage for `vkCmdCopyQueryPoolResults`.
- **`ResolveQuerySet` was not ordered with later uses of its destination.** The buffer is now tracked as a copy destination, so a following copy or map waits for the resolve.
- **Metal wrote shaders for MSL 2.1 and compiled them at Metal's default version.** The MSL version now comes from the OS version, as Rust wgpu-hal picks it (macOS 15 → 3.2, macOS 26 → 4.0, ...). It is used both for naga's output and for `MTLCompileOptions.languageVersion`, and `preserveInvariance` is set from macOS 11 / iOS 13. Without this, naga v0.21.0 refused every Metal shader that needs a newer MSL, such as ray queries. Not yet run on a Mac.
- **Metal offered `FeatureTimestampQuery` but could not create timestamp query sets.** It is no longer offered until Metal query sets are implemented.
- **GLES (Linux): the EGL context stayed current on the thread that created it.** Instance and surface creation made the context current and never released it, so a later `Lock` from another OS thread could fail with `EGL_BAD_ACCESS`. Creation now pins the thread, loads GL and releases the context, as Rust wgpu-hal pairs every make-current with an unbind. A test reproduces the cross-thread failure on Mesa.
- **GLES (Linux): headless adapters reported no capabilities.** The adapter of the X11, headless and surfaceless EGL context skipped the capability probe. It reported no features, no downlevel flags (so no compute, even on GL 4.5 drivers such as Mesa llvmpipe), default limits and an unset GLSL version. It now probes like the surface path and Windows do.
- **Vulkan: storage textures were bound as sampled images.** The bind group wrote every texture view as `SAMPLED_IMAGE` in `SHADER_READ_ONLY_OPTIMAL`, while the layout declared `STORAGE_IMAGE`, which the validation layer reports (VUID-VkWriteDescriptorSet-descriptorType-00319). The descriptor type now comes from the layout entry, as Rust wgpu-hal does: a storage texture is a `STORAGE_IMAGE` in `GENERAL`, the layout its barriers use.
- **Vertex buffers with `arrayStride: 0` (broadcast)** (#364): every vertex or instance now reads element 0, as WebGPU specifies, instead of being rejected at pipeline creation.
  - Vulkan and DX12 take the zero stride natively.
  - Metal uses the constant step function.
  - GLES uses an instance divisor of `0xFFFFFFFF`, as Dawn does.
  - The software backend reads element 0.

  `CreateRenderPipelineErrorVertexStrideZero` is deprecated and no longer returned. A GPU readback test covers every backend.
- **DX12, GLES: vertex buffers bound before the pipeline drew nothing.** WebGPU allows `SetVertexBuffer` before `SetPipeline`, but DX12 took a zero stride and GLES set up no attributes. Both backends now keep the vertex buffer bindings in the render pass and apply them before each draw with the current pipeline's layout, as Rust wgpu-hal does. A readback test covers both call orders on every backend.
- **Out-of-bounds storage buffer access is contained** (#370, reported by @TimLai666).
  - Vulkan enables `VK_EXT_robustness2` (`robustBufferAccess2`, `robustImageAccess2`) and `VK_EXT_image_robustness` wherever supported, next to the core `robustBufferAccess`, as Rust wgpu-hal does. Shaders skip naga's buffer and image-load checks only where the driver performs them: an out-of-bounds write is then discarded and a read returns zero. Elsewhere naga's Restrict policy clamps the access to the last element. Index checks stay on. `VK_EXT_robustness2` stays off on Intel integrated GPUs with a Windows driver older than 31.0.101.2115, as in Rust.
  - GLES on EGL now requests a robust-buffer-access context (`EGL_CONTEXT_OPENGL_ROBUST_ACCESS` on EGL 1.5+, the `EGL_EXT_create_context_robustness` attribute otherwise, with a fallback when the driver refuses), as Rust wgpu-hal does.
  - GLES on WGL requests it too, through `WGL_ARB_create_context_robustness`, with a fallback to a plain context. This is a deliberate deviation from Rust, whose WGL path does not ask: containment must not depend on the driver.
  - A GPU readback test checks that a read or write past a storage binding never reaches memory outside it, on every backend and adapter, and the exact Vulkan outcome for each mode.
- **DX12: a shader module shared by pipelines with different layouts read and wrote the wrong resources** in every pipeline after the first. The module was compiled once with the first pipeline's layout, while DX12 numbers registers across the whole layout. Every stage is now compiled with its own pipeline's layout, as Rust wgpu-hal does, and the DXIL shader cache key holds the binding options.
- **Command buffers of abandoned encoders leaked at device release.** An encoder left without `Finish` (for example after an error), or a command buffer that was never submitted or released, kept its Vulkan command pool or DX12 command allocator, and the Vulkan validation layer reported VUID-vkDestroyDevice-device-05137. `Device.Release` now frees them.
- **Vulkan: `ComputePipelineDescriptor.ZeroInitializeWorkgroupMemory` set to false had no effect.** A compute stage that turns zeroing off now leaves workgroup memory as it is, as in Rust.
- **Direct `Draw` and `DrawIndexed` refused a nonzero `firstInstance` without `FeatureIndirectFirstInstance`.** That feature governs only the `firstInstance` field of indirect draw arguments (WebGPU spec, Rust wgpu-core), so direct draws now accept any value. A readback test of first instance, base vertex and index buffer offset covers every backend.
- **Buffer copies and clears reached the backend unvalidated.** `CopyBufferToBuffer` now checks, as Rust wgpu-core and the WebGPU spec do: the same buffer on both sides, `CopySrc` and `CopyDst` usage, 4-byte size and offsets, and both ranges (overflow-safe). Failures come from `Finish` as `*core.TransferError`. `ClearBuffer` checks `CopyDst` usage, 4-byte offset and size and the range, with failures as the new `*core.ClearError`; a nil buffer is an encoder error and a released one `ErrReleased` (a nil HAL buffer used to reach the backend), and a zero size is a no-op. `ClearBuffer` was also untracked: it is now a `CopyDst` use, ordered after earlier uses of the buffer and keeping it alive until the submission completes.
- **Texture copies were missing WebGPU checks.** `CopyTextureToBuffer`, `CopyBufferToTexture` and `CopyTextureToTexture` now reject: missing `CopySrc`/`CopyDst` usage on the texture or the buffer; a mip level or aspect the texture does not have; copies from `Depth24Plus`, or to `Depth24Plus` or `Depth32Float` (and to the depth aspect of combined formats); a buffer-texture copy that does not name a single aspect; a texture-to-texture copy that does not cover all aspects; different sample counts; overlapping subresources of one texture. As in Rust wgpu-core, they also check the copy range (inside the physical mip level; depth/stencil and multisampled textures copied whole in x and y; origin and size on the texel block of compressed formats), the buffer layout (`bytesPerRow` holds a row, `rowsPerImage` an image, both given when the copy spans several, no overflow, the copy inside the buffer), copy-compatible formats for texture-to-texture copies (equal except for the sRGB suffix: `RGBA8Unorm` to `BGRA8Unorm` used to reach the backend), and the `DEPTH_TEXTURE_AND_BUFFER_COPIES` downlevel flag for depth/stencil buffer copies. Failures are `*core.TransferError`. `CopyTextureToTexture` with a region that has no texture records an error instead of crashing.
- **`Queue.WriteTexture` reached the backend unchecked.** It now validates as Rust wgpu-core's `write_texture` does: `CopyDst` usage, the mip level and aspect, the region inside the mip level, a single-sampled texture, a format that may be copied, and a data layout (`bytesPerRow`, `rowsPerImage`, offset) that fits the data. Failures are `*core.TransferError`.
- **Texture view formats were not validated.** `CreateTexture` checks `ViewFormats` as Rust wgpu-core does: each must equal the texture format except for the sRGB suffix (`InvalidViewFormat`), and a list that reinterprets the format needs the `VIEW_FORMATS` downlevel flag. `CreateTextureView` refuses a format that is neither the texture's nor in its view formats. Views of a single aspect are not format-checked yet.
- **Zero-size copies reached the backend**, and Vulkan refuses a zero extent. After validation they are dropped, as in Rust wgpu-core, for the four copy commands and `Queue.WriteTexture`.
- **`CopyBufferToTexture` dropped the region's texture aspect**, so an upload to the stencil or depth aspect of a depth/stencil texture was recorded for the color aspect.
- **Vulkan: buffer-texture copies of compressed formats and stencil used a wrong row length.** `bufferRowLength` and `bufferImageHeight` are now in texels as Rust wgpu-hal computes them, from the block size of the copied aspect: BC, ETC2 and ASTC copies were a block width short per row, and stencil copies assumed 4-byte texels.
- **`SurfaceTexture.AsTexture()` reported `TextureFormatUndefined`**; textures derived from a surface texture now report the surface format.
- **`ComputePass.DispatchIndirect` failed on DX12 and miscounted elsewhere.** Core now creates every `INDIRECT` buffer with internal storage usage, because the indirect validation shader reads it as a storage buffer, as Rust wgpu-core's `create_buffer` does (`Buffer.Usage` still reports what was asked for). Before, DX12 failed the submit with `E_INVALIDARG` and ran nothing, and Vulkan reported VUID-VkWriteDescriptorSet-descriptorType-00331. The validation pass also wrote the argument offset into one shared buffer at record time, so every `DispatchIndirect` recorded before a submit used the last offset (two dispatches gave 8 workgroups instead of 5 on DX12 and GLES), and it destroyed a bind group the recorded commands still used. Each validation dispatch now binds groups built ahead of recording: the arguments buffer at the aligned offset, cached per buffer and released with it, plus an entry of a constant index table for the remainder, giving the values of Rust's `indirect_validation/dispatch.rs`. The table is created on a device's first `DispatchIndirect`. A readback test covers offsets, several dispatches per pass and several encoders per submit on every backend and adapter.
- **`CreateBuffer` accepted `INDIRECT` usage on adapters that cannot execute indirect commands.** It now fails with `CreateBufferError` kind `CreateBufferErrorMissingDownlevelFlags`, as Rust wgpu-core does.
- **Software: indirect draws and dispatches did nothing.** `DrawIndirect`, `DrawIndexedIndirect` and `DispatchIndirect` read their records when they run, in recording order, and the software adapter reports `DownlevelFlagsIndirectExecution`. Atomic operations on a storage buffer now write the buffer (they read 0 and changed nothing), and a draw with an instance count of 0 draws nothing (it drew one instance).
- **GLES: dynamic offsets were applied in bind group entry order**, not binding order as WebGPU specifies, so a layout listing its entries in another order bound buffers at each other's offsets.
- **Bind groups set before `SetPipeline`, or kept across a pipeline change, were lost or crashed.** Render and compute passes now keep the bind groups and their dynamic offsets and bind them at the next draw or dispatch, from the first group whose layout changed, as Rust wgpu-core's binder does. A group set before the pipeline crashed the Vulkan render pass (nil pipeline), was never bound on Vulkan compute (VUID-vkCmdDispatch-None-08600) and was lost on GLES. `SetBindGroup` no longer rejects an index the current pipeline does not use (WebGPU allows it for a later pipeline); the index is checked against `maxBindGroups`. `ExecuteBundles` now clears the pass's pipeline, bind groups, vertex and index buffers, as WebGPU requires.
- **Resources recorded by an unsubmitted encoder or a queue write could be destroyed too early (use after free).** Textures and texture views had no reference count: their destruction depended only on the last submission, so an encoder, command buffer or bind group that recorded a texture did not keep it alive. Queue writes kept only the backend handle of their destination buffer. Releasing a resource after recording or writing it, then submitting something else, destroyed it under an open recording. On DX12 the debug layer reported "An ID3D12Resource ... was deleted prior to closing the command list", and an abandoned encoder crashed with an access violation on NVIDIA. As in Rust wgpu, textures and texture views are now reference counted, and encoders, command buffers, bind groups and queue writes keep what they use alive until the GPU is done. An encoder that fails `Finish` or is discarded closes its recording before it drops its references, and DX12 no longer leaks the command list of a discarded encoding. A texture view does not by itself keep its texture alive (a deliberate difference from Rust: Go has no drop, so a forgotten view would pin the texture's memory); everything that uses a view holds the texture too.
- **Vulkan: a render target that is also sampled reported layout validation errors.** A texture with `RenderAttachment | TextureBinding` was left in `GENERAL` after a render pass (an old workaround) while the barriers assumed `COLOR_ATTACHMENT_OPTIMAL`, so a copy or a sampling draw afterwards reported VUID-VkImageMemoryBarrier-oldLayout-01197 or VUID-vkCmdDraw-None-09600. Every color attachment and resolve target now begins and ends its pass in `COLOR_ATTACHMENT_OPTIMAL`, as Rust wgpu-hal does.
- **Render bundles worked on no backend.** Vulkan crashed in `vkBeginCommandBuffer` (a secondary command buffer begun without a render pass), and DX12, GLES, Metal and software returned "render bundles not supported". Core now records a bundle as a command list, validates it in `RenderBundleEncoder.Finish` and replays it into the render pass in `ExecuteBundles`, as Rust wgpu-core does (`command/bundle.rs`), so bundles work on every backend. A bundle may set bind groups before its pipeline. `Finish` checks each pipeline against the bundle's attachment formats, sample count and read-only depth/stencil. `ExecuteBundles` checks the bundle against the pass, keeps its resources alive until the submission completes, and merges its buffer and texture usages into the pass's usage scope, so a texture a bundle samples that is also an attachment of the pass is a usage conflict now. Invalid, released or foreign-device bundles are validation errors instead of being skipped.
- **`SetBindGroup` dynamic offsets were not fully validated.** The offset count must match the bind group's dynamic bindings, each offset must be a multiple of `minUniformBufferOffsetAlignment` or `minStorageBufferOffsetAlignment` by binding type (it was a fixed 256), and it must keep the binding inside its buffer, as WebGPU and Rust wgpu-core require.
- **GLES: samplers did not follow the pipeline.** A bind group kept across a pipeline change now reaches the new shader's combined samplers, a sampler shared by two textures reaches both, and compute pipelines pair samplers with their textures too.
- **`Device.Release` left what unfinished encoders referenced alive.** An encoder left in its error state, or a command buffer never submitted, kept its pipelines and buffers past the device (Vulkan VUID-vkDestroyDevice-device-05137).
- **Vulkan: `SetBindGroup` on a render pass without a pipeline panicked** for callers of the HAL directly.
- **DX12: bind group dynamic offsets were ignored.** Every buffer with `HasDynamicOffset` read its binding at offset 0. Dynamic uniform buffers are now root CBVs, and dynamic storage buffers read their offset (and binding size, so `arrayLength()` counts the binding) from root constants, as in Rust wgpu-hal, on the FXC and DXIL paths. Bind groups are bound at the next draw or dispatch, so a group set before the pipeline, or kept across a pipeline change, works; setting one before the pipeline used to crash.
- **DX12: the debug layer's clear-value warnings (#820, #821) are dropped**, as Rust wgpu-hal does. WebGPU has no optimized clear values, so they fired on every clear and buried real messages.
- **GLES: indirect draws recorded nothing.** `DrawIndirect` and `DrawIndexedIndirect` now draw through `glDrawArraysIndirect` / `glDrawElementsIndirect`. Direct draws honour the first instance (base-instance draws on desktop GL 4.2 with `GL_ARB_shader_draw_parameters`, otherwise naga's first-instance uniform and instance-stepped buffer offsets, as Rust wgpu-hal does), `DrawIndexed` honours the base vertex, and the `SetIndexBuffer` offset is applied. `IndirectFirstInstance` is offered only where the first instance of an indirect record reaches GL.
- **GLES: the index buffer offset was lost in indexed indirect draws.** `glDrawElementsIndirect` has no index offset parameter (Rust wgpu-hal has the same gap). The draw now binds a GPU copy of the index buffer from that offset and restores the binding afterwards.
- **GLES: storage textures were bound as sampled textures**, never with `glBindImageTexture`, so `textureStore` wrote nothing. They now bind to their image unit with the view's mip level and layer and the layout's access and format, as Rust wgpu-hal does. Sampled textures bind to their own target instead of always `GL_TEXTURE_2D`.
- **GLES (Linux): depth clear and depth range on desktop GL contexts.** `glClearDepth` and `glDepthRange` take doubles and were called with floats, so the depth buffer was cleared to about 0 and every depth-tested draw failed on desktop GL under EGL (seen on Mesa's d3d12 driver in WSL). The float entry points are used where they exist, as in Rust wgpu-hal, and the double ones are called with doubles otherwise.
- **Software: storage texture writes from compute shaders had no effect.** Compute dispatches bound no textures, the interpreter skipped `OpImageWrite`/`OpImageRead`, and shuffles of integer vectors such as `global_invocation_id.xy` read zeros. All three are fixed, with format-aware texel encoding.
- **Software: depth did not persist across draws and passes** (fixes the v0.34.6 known issue). A render pass now loads or clears the depth attachment once, shares it across its draws and stores it at the end.
- **Software: SPIR-V interpreter gaps.** `var<private>` globals and function variable initializers are set up, `matCxR * vecC` works for every size, struct zero values are composites, and `OpArrayLength`, the image size, level and sample queries, the bit field instructions, `OpBitCount`, `OpBitReverse` and the logical and unordered comparisons are executed instead of skipped.
- **DX12: `@builtin(vertex_index)` and `@builtin(instance_index)` ignored `firstVertex`, `baseVertex` and `firstInstance`, and `@builtin(num_workgroups)` was wrong.** D3D12's `SV_VertexID` and `SV_InstanceID` do not include the draw's offsets. Every pipeline layout now carries naga's special constants as three root constants, written before each draw and dispatch, as Rust wgpu-hal does. FXC and DXIL paths, tested on Intel and NVIDIA.
- **Bind group resources were outside the pass usage scopes** (fixes the v0.34.6 known issue that a texture used through a bind group got no barrier from its previous use). Bind group buffers and textures now take part in the usage scope of each render pass and each dispatch, as in Rust wgpu-core. Their barriers go in a command buffer before a render pass, and before each dispatch in a compute pass. A resource used as an attachment and bound in the same render pass is a usage conflict. Indirect draw buffers are tracked as `INDIRECT`. Queue writes no longer end with an eager `COPY_DST` → read barrier: the next submission moves a written resource into the usage its first pass gives it. Based on the design in @ahmedtd's d9e2c1b (#369).
- **WGSL was parsed and validated twice.** Core now parses and validates a WGSL module once, with the capabilities of the device's features, and hands the IR and module info to the backend (`hal.ShaderModuleDescriptor.IR` and `Info`). The backends compile that IR, and lower the source themselves only when used without core. Parse and validation errors are typed: `core.CreateShaderModuleError` with kinds `Parsing` and `Validation`.
- **Late buffer-binding size validation used the shader's sizes from every entry point.** The minimum binding sizes are now read per entry point, as Rust wgpu-core's `check_stage` does.
- **`RequestDevice` accepted features the adapter does not expose and limits better than the adapter's.** It now fails with `core.RequestDeviceError` (`UnsupportedFeature`, `LimitsExceeded`), as the WebGPU spec and Rust wgpu-core require. Nil or zero limits still mean the adapter's limits.
- **Compute pipelines were not checked against the workgroup limits after pipeline constants.** `CreateComputePipeline` checks workgroup storage against `maxComputeWorkgroupStorageSize`, and the workgroup size after the pipeline constants are applied. New `CreateComputePipelineError` kinds `WorkgroupStorageExceeded` and `PipelineConstants`.
- **Vertex layouts were missing WebGPU checks** (#364): the number of vertex buffers, attribute offset alignment, the 2^28 bound, the `shaderLocation` range and duplicate locations are now checked at pipeline creation.
- **A depth-only render pipeline with a fragment stage and no color targets was refused.** WebGPU requires a color target or a depth-stencil state, not both, so it is now accepted.
- **Buffer-texture copies were not validated against the buffer layout.** `CopyTextureToBuffer` and `CopyBufferToTexture` now require `bytesPerRow` to be a multiple of 256, an offset aligned to the texel block size and a single-sampled texture. Failures are `core.TransferError`.
- **Metal: resources were bound at the wrong slots in some layouts.** Metal slots came from the bindings a shader declares, and the encoder bound bind group entries, and applied dynamic offsets, in the order the caller listed them. Dynamic offsets were then lost (compute wrote nothing, render drew nothing), and a shader module shared by pipelines with different layouts read the wrong resources. Slots now come from the pipeline layout in binding order, per stage, as in Rust wgpu-hal. Confirmed on the macOS CI runner.
- **DX12: D3D12 structs that hold a C union had the wrong alignment or size.** Eleven structs were checked against `d3d12.h`, and eight were wrong. Unions modelled as byte arrays left the Go struct 4-byte aligned where C needs 8, so building a resource barrier could cast a misaligned pointer. `D3D12_RAYTRACING_GEOMETRY_DESC` was 72 bytes instead of 56, so in a bottom-level acceleration structure with more than one geometry, every geometry after the first was misread. A layout test now pins each struct's size, alignment and union offset.
- **DX12, GLES: binding handles carried Go pointers through `uintptr`.** The DX12 `Buffer`, `TextureView` and `Sampler` and the GLES `TextureView` returned a Go heap pointer as their `NativeHandle`, and bind group creation turned it back into a pointer. That is invalid by Go's `unsafe.Pointer` rules, and Go's checkptr (part of `go test -race`) rejects it. `NativeHandle` is now an opaque per-device id resolved through a table. An unknown or destroyed handle is an error instead of a crash.
- **DX12: destroying a sampler twice freed its descriptor heap slots twice**, so two later samplers could share a slot. `Destroy` is now idempotent for every DX12 resource.
- **DX12: render targets in 3D textures used an invalid view.** The view-time RTV spanned the whole depth, which is invalid at a mip level above 0. As in Rust wgpu-hal, a 3D color attachment now gets a one-slice render target view per render pass, through the new `hal.RenderPassColorAttachment.DepthSlice`. The public `RenderPassColorAttachment.DepthSlice` (WebGPU `depthSlice`) follows in v0.34.8; until then a 3D attachment renders to slice 0.
- **Software backend: arrays of `vec3` and matrices with `vec3` columns in buffers were laid out wrong.** The SPIR-V interpreter stepped through buffer arrays and matrix columns by the element size (12 bytes for a `vec3`) instead of the `ArrayStride` and `MatrixStride` decorations (16). Element 1 of an `array<vec3<T>>` was read and written at byte 12, and `arrayLength` of a 28-byte `array<vec3<u32>>` binding was 2 instead of WGSL's 1.
- **Software backend: integers written to a buffer were stored as float bits**, and a `vec4<u32>` uniform member read back as the bits of the float (41 became `0x42240000`). Integer components now stay integer, `bitcast` reinterprets bits by its operand and result types, and the `OpConvert*` instructions convert vectors component by component (they returned 0 for a vector).
- **Software backend: textured draws without a vertex buffer skipped the pipeline's shaders.** Any such draw was turned into a copy of the texture over the whole target, ignoring the vertex and fragment shaders, the quad position, the UV mapping, the alpha and the blend state. These draws now run the pipeline's shaders. They are correct, and much slower than the old shortcut until the software backend runs compiled shaders (P1-SW-023). Normal gg and ui frames are not affected: they present their pixels to the software surface directly.
- **Software backend: texture-to-texture copies ignored origins and layers, and dropped a surface texture.** A copy went from byte 0 of the source to byte 0 of the destination, whatever the origins, the layers and the two textures' widths; a copy into the surface texture did nothing. Copies now follow WebGPU, row by row at each texture's own width, and `CopyTextureToBuffer` and `CopyBufferToTexture` too. The software backend stores only mip level 0, so a transfer to or from a level above 0 now writes nothing (before, it overwrote level 0; see Known issues).
- **Software backend: compute shaders that share workgroup memory across a barrier computed wrong results.** The interpreter gives each invocation a private copy of workgroup memory and runs the invocations one after another, so `workgroupBarrier` synchronises nothing, and reductions, prefix sums and tiled kernels gave wrong values without an error. `CreateComputePipeline` now refuses such a shader on the software backend with `wgpu.ErrWorkgroupBarrierUnsupported`, so the caller can fall back. Workgroups of a single invocation share nothing and still run. The full fix is planned for v0.34.8 (P1-SW-025).
- **DX12: storage textures were bound as sampled textures.** A storage texture got an SRV descriptor in a UAV slot, so a compute shader's `textureStore` reached nothing and reads returned zeros, and a texture with `StorageBinding` but no `TextureBinding` usage failed `CreateBindGroup` on every adapter. Storage textures now get an unordered-access view of the view's mip and layers, as Rust wgpu-hal creates.
- **DX12: buffers were created and tracked in `COPY_DEST`.** D3D12 creates every buffer in the `COMMON` state whatever initial state is asked for, so the state tracker started from a state the buffer was not in. Buffers are now created and tracked in `COMMON`, as in Rust wgpu-hal.
- **DX12: mappable buffers always used write-combined pages.** The CPU page property of upload and readback heaps now comes from the adapter (`GetCustomHeapProperties`), so integrated GPUs and WARP get the write-back pages they need.
  These three were found by running the DX12 tests on WARP, the D3D12 software rasterizer and the only DX12 adapter on GitHub's Windows runners, after @lkmavi's work on the Windows CI job; the earlier WARP skip is removed.
- **Software backend: pixels on an edge shared by two triangles were drawn twice.** The top-left fill rule was applied the wrong way round: a pixel centre exactly on a shared edge was given to both triangles, so a translucent quad drawn as two triangles blended its diagonal twice. Coverage is now computed on vertices snapped to 8 bits of sub-pixel precision, as D3D's rasterization rules specify, and a pixel centre on an edge belongs only to the triangle for which that edge is a top or left edge, for both windings. Reported by the gogpu project.
- **Software backend: float color writes to unorm and snorm targets truncated instead of rounding.** They now follow D3D11 §3.2.3.6 and §3.2.3.4: NaN is 0, the value is clamped, scaled by 2^n−1 (or 2^(n−1)−1 for snorm), and rounded to nearest with halves away from zero. The readback tests now give the same values as the hardware backends.

### Changed

- **Vulkan: workgroup memory is zeroed by the driver** where the device supports `shaderZeroInitializeWorkgroupMemory` (`VK_KHR_zero_initialize_workgroup_memory`), instead of zero stores in every compute shader, as Rust wgpu-hal does. Other devices keep naga's zero stores.
- **New core validation API** for the copy checks above: `core.ValidateBufferToBufferCopy`, `core.ValidateBufferClear`, `core.ValidateBufferTextureCopyTexture`, `core.ValidateTextureToTextureCopy`, `core.ValidateTextureCopyRange`, `core.ValidateLinearTextureData`, the types `core.BufferCopyEndpoint`, `core.TextureCopyView`, `core.TexelCopyBufferLayout`, `core.TextureErrorDimension`, `core.CopySide` and `core.ClearError`, the constant `core.CopyBufferAlignment`, and new `core.TransferErrorKind` values.
- **gputypes v0.8.2** (from v0.8.1): texture format helpers from Rust wgpu-types (block dimensions, aspect-aware copy size, sRGB suffix), used by the copy validation.
- **Render and compute pass `TimestampWrites` are validated as in Rust wgpu-core.** The feature must be enabled, the query set must be a live timestamp set of the same device, the indices must be in range and different, and at least one must be given. A missing or released query set is now an error instead of being dropped silently.
- **Vulkan enables the shader capability features only when requested.** `geometryShader`, `shaderClipDistance`, `shaderInt64` and `shaderInt16` used to be enabled whenever supported. A shader that uses primitive_index, clip distances or 64-bit integers must request the matching feature (core requires that for naga v0.21.0 anyway). Requesting one the adapter does not offer fails device creation.
- **Metal tests run in CI.** `TestMain` no longer exits early under CI. Tests that need a device skip one by one, and fail when `WGPU_REQUIRE` lists `metal`.
- **DX12: the DXIL path targets shader model 6.5 at most.** The DXIL validator on GitHub's Windows runners rejects naga's DXIL for shader model 6.6 and above: naga still writes `CreateHandle` there, where 6.6 needs `CreateHandleFromBinding` and `AnnotateHandle`. The cap rises when naga writes the 6.6 handles (naga P1-DXIL-090). The default HLSL path through FXC is not affected. Found by @lkmavi.
- **CI runs the tests with Go's standard race detector** (`go test -race`, cgo at test time only; the library stays cgo-free). It also turns on checkptr, which found the DX12 and GLES pointer defects above. A failure on one OS no longer cancels the other OSes' test jobs. The `hal/allbackends` readback tests were made smaller so each OS finishes in minutes.
- **Software backend: shader resources are set up once per draw**, not once per vertex or fragment invocation, and type lookups in the interpreter no longer scan the whole module. This roughly halves the cost of a shaded draw.
- **New tests:** out-of-bounds containment on Metal checks the clamp exactly, a `vec3` case checks `arrayLength` against the WGSL definition and containment on every backend, and `vec3` and `mat3x3` buffer layout is read back on every backend. Three software "known defect" skips are removed, with their defects fixed.
- **Shader capability features** (gputypes v0.8.1). `CreateShaderModule` grants the naga capabilities of 12 more device features, by Rust's `features_to_naga_capabilities`:
  - `FeaturePrimitiveIndex`, `FeatureClipDistances`, `FeatureShaderEarlyDepthTest`, `FeatureShaderInt64`, `FeatureShaderInt64AtomicMinMax`, `FeatureShaderInt64AtomicAllOps`, `FeatureShaderFloat32Atomic`, `FeatureShaderI16`, `FeatureShaderBarycentrics`, `FeatureShaderPerVertex`, `FeatureSubgroupVertex`, `FeatureShaderDrawIndex`.
  - `FeatureShaderInt64AtomicAllOps` also grants the min/max capability, and `FeatureSubgroupVertex` also grants subgroups, as in Rust.
  - Shaders that use these capabilities compiled unchecked with naga v0.20, and naga v0.21.0 refuses them without the feature. Request the feature where the adapter offers it.
  - naga v0.21.0 has no WGSL `i16`/`u16` type names yet, so `FeatureShaderI16` reaches only SPIR-V input.
- **`hal/software/raster`**: `FragmentShaderFunc` and `MRTFragmentShaderFunc` now receive the whole `*Fragment` and return a discard flag. `DrawTrianglesWithFragmentShader` and `DrawTrianglesWithMRTShader` take a `mayDiscard` argument, and `Fragment` has a new `InvW` field. `hal/software/shader` has a new `ErrDiscarded` sentinel and `Module.MayDiscard`.
- **naga v0.21.2** (from v0.20.5). v0.21.2 clamps every index into a runtime-sized array on Metal, bounded by the stride as the WGSL spec defines the array length, and makes MSL `arrayLength` follow the spec for `vec3` arrays. It also fixes two silent DXIL miscompiles (a constant-initialized local array read by index lost its initializer; a loop-carried local was folded to its pre-loop value) and emits a `subgroupBarrier` that Vulkan validation accepts. WGSL is now checked by the WGSL spec and Rust naga, so shaders that compiled before may be refused:
  - An optional feature needs its `enable` directive: `enable f16;`, `enable subgroups;` (subgroup and quad built-ins), `enable clip_distances;`, `enable primitive_index;`, `enable dual_source_blending;`, `enable wgpu_ray_query;` and the other Rust extensions. An unknown directive is an error. `subgroupBarrier` needs no directive.
  - Operations a stage cannot run are refused, also through called functions: `discard` outside fragment shaders, barriers and `workgroupUniformLoad` outside compute shaders, implicit-LOD sampling and derivatives outside fragment shaders.
  - Operand types are checked: negating a matrix or a `u32`, `~` on floats, binary operators on mismatched types (`f32 & f32`, `u32 + i32`, ...), a `select()` whose condition is not `bool`. `var<immediate>` follows Rust's rules.
  - DX12 FXC: a `return` inside a `switch` inside a loop of a helper function compiled as the case's `break` and gave wrong results without an error. Fixed.
  - A backend refuses a shader its target version cannot express, with naga's `backend.VersionError` (wrapping `backend.ErrUnsupported`) naming the version needed (naga's MSL output used to raise the version silently). DX12 DXIL compiles for the device's shader model, and Metal for the MSL version of the OS (see Fixed).
- **naga v0.21.0 options: every backend sets them explicitly**, as each Rust wgpu-hal backend does, since naga's zero values now mean Restrict on every bounds check and SPIR-V 1.0. Vulkan compiles for the highest SPIR-V version the device accepts at the instance's Vulkan 1.2 (1.0, 1.3 or 1.5), writes `PointSize`, and checks indices (Restrict; binding arrays unchecked), and buffers and image loads where the driver's robust access does not (see Fixed). GLES checks image loads only on desktop GL 4.3+ (GLSL ES has no level and sample queries). DX12 DXIL compiles for the adapter's highest shader model, and HLSL for FXC's 5.1. Metal checks indices, buffers and image loads. Software keeps SPIR-V 1.3 and leaves image loads unchecked until the interpreter has the image query instructions.
- **Shader capabilities come from the device features, as in Rust** (naga v0.21.0 gates every optional shader feature). `CreateShaderModule` grants naga capabilities by Rust's `features_to_naga_capabilities`: `ShaderF16` → f16, `ShaderFloat64` → f64, `SubgroupOperations` / `SubgroupBarrier` → subgroups, `RayQuery` → ray queries, `ASBindingArray` → acceleration structure binding arrays. A shader that needs one of them without the feature fails with a `FeatureError` naming it. `ShaderFloat64` no longer allows 64-bit integers: as in Rust, they need `FeatureShaderInt64` (above). Shader features that Rust gates on a feature wgpu does not have yet (dual-source blending, binding arrays, texture atomics, ...) are refused, where naga v0.20 compiled them unchecked. The backends no longer gate capabilities themselves, so Vulkan and Software stop rejecting f16 and f64 shaders on devices that have the features. The subgroup features are checked by naga too, replacing a scan of the source text that refused any shader with "subgroup" in a comment or an identifier.

### Upgrade notes

This release fixes validation that was missing, so code that ran before may now get an error. Each case is a bug in the calling code by the WebGPU spec and Rust wgpu:

- **Shader validation is stricter (naga v0.21.0).** Missing `enable` directives, stage-only operations used in the wrong stage, and mismatched operand types are refused (see Changed). Fix the shader; the error names the problem.
- **Optional shader features must be requested.** A shader that uses f16, f64, 64-bit integers, subgroups, primitive index, clip distances, ray queries and the other capabilities above needs the matching feature in `DeviceDescriptor.RequiredFeatures`. Vulkan no longer enables `geometryShader`, `shaderClipDistance`, `shaderInt64` and `shaderInt16` unless they are requested.
- **`RequestDevice` refuses what the adapter cannot do.** Request only features the adapter lists, and limits no better than the adapter's. Nil or zero limits keep working and mean the adapter's limits.
- **New usage conflicts inside a pass.** A texture or buffer used as a render attachment and bound through a bind group in the same pass is now a usage conflict, as in WebGPU.
- **`TimestampWrites` are validated.** The timestamp feature must be enabled, and a missing or released query set is an error instead of being dropped.
- **Copies and clears are validated.** Buffer-texture copies need a `bytesPerRow` that is a multiple of 256 and a buffer offset aligned to the texel block size. A buffer-texture copy of a combined depth/stencil format (`Depth24PlusStencil8`, `Depth32FloatStencil8`) must name `DepthOnly` or `StencilOnly`, and `Depth24Plus` cannot be copied at all, as WebGPU specifies. `CopyBufferToBuffer` and `ClearBuffer` need 4-byte aligned offsets and sizes and the matching `CopySrc`/`CopyDst` usage. Copies that run past the end of the buffer or the texture, a `bytesPerRow` shorter than a row, a missing `bytesPerRow`/`rowsPerImage` for a multi-row copy, partial copies of depth/stencil or multisampled textures, and texture-to-texture copies between formats that differ by more than the sRGB suffix are errors now. Check copy code paths at run time: the errors surface at `Finish`. `Queue.WriteTexture` applies the same layout rules, and `TextureDescriptor.ViewFormats` must list only the texture format's sRGB or non-sRGB pair.
- **Software backend: compute pipelines that share workgroup memory across a barrier now fail** with `wgpu.ErrWorkgroupBarrierUnsupported` instead of computing wrong values. Check for it with `errors.Is` and fall back where your code can run on the software adapter.
- **`NativeHandle` of DX12 buffers, texture views and samplers and of GLES texture views is now an opaque id**, not a pointer. It was never a D3D12 or GL object, so no code outside wgpu could use it. DX12 textures and the other backends' handles are unchanged.
- **`hal/vulkan/vk`:** about 50 generated constants had wrong values and are corrected, and the external-memory `Fd` fields are `int32` (the C `int`). **`hal/software/raster`:** the fragment shader callback signatures changed (see Changed), and the edge functions are now fixed point: `IncrementalEdge.A`, `.B`, `Value()` and `IncrementalTriangle.EdgeValues()` are `int64`, `TileTriangleTest` takes the `Triangle`, and `NewIncrementalEdge`, `EdgeFunction.IsTopLeft`, `IncrementalEdge.C` and `IncrementalTriangle.InvArea` are gone (use `NewIncrementalEdgeFromPoints` and `IncrementalEdge.IsTopLeft`). **`core.IndirectValidation`:** `CreateSrcBindGroup`, `DstBindGroup` and `ParamsBuffer` are gone with the new per-dispatch binding scheme. **`hal/dx12`:** `ShaderModule.IsDeferred` is gone (every stage now compiles per pipeline layout). These are low-level packages that no known consumer imports; the public `wgpu` API has compatible additions only (checked with apidiff against v0.34.6).

### Known issues

- **Not offered yet:** `FeatureShaderF16` on Metal (not yet run on a Mac), `FeatureShaderI16` on every backend (naga's WGSL has no `i16` type yet), the subgroup features on DX12 (naga's DXIL wave operations fail the DXIL validator in three cases) and Metal, `FeatureClipDistances` on GLES (needs a naga GLSL change), the new shader capability features on the DX12 DXIL path and on Metal, and on the software backend. A feature that is not offered is refused by `RequestDevice`; nothing runs unchecked.
- **`-tags rust`** (wgpu-native through go-webgpu/webgpu v0.5.5) still has the ABI mismatches listed for v0.34.6. The default Pure Go build is not affected.
- **Metal:** the changes in this release run in CI on GitHub's macOS runner (the binding fixes and the readback tests pass there), but not on Apple GPU hardware beyond it.
- **No `RenderPassColorAttachment.DepthSlice` yet** (WebGPU `depthSlice`): rendering into a 3D texture reaches slice 0 only. Planned for v0.34.8 (P1-API-019) with core validation and every backend.
- **DX12: `@builtin(vertex_index)`, `@builtin(instance_index)` and `@builtin(num_workgroups)` miss the first vertex, first instance and workgroup count in indirect draws and dispatches.** Direct calls are correct. The fix needs wgpu-core's rewriting of indirect arguments (P1-CORE-014), planned for v0.35.0.
- **Software backend: no sRGB conversion.** Sampling an `*Srgb` texture does not decode it, and rendering to one does not encode, and texture views do not carry their own format. The software adapter therefore does not report `DownlevelFlagsViewFormats`, so a texture whose `ViewFormats` reinterpret the sRGB pair is refused there. Planned with the software fixes of v0.35.0 (P1-SW-021).
- **Software backend: the SPIR-V interpreter holds integer values as floats in places**, so integer values above 2^24 can lose exactness, and `all()`/`any()` are skipped. Unknown opcodes are skipped rather than reported. Derivatives return zero (no 2x2 quad execution). The proper fix is a typed value model for the interpreter, planned for v0.35.0 (P1-SW-019). The hardware backends are not affected.
- **Software backend: compute shaders that share workgroup memory across a barrier are refused** (`wgpu.ErrWorkgroupBarrierUnsupported`, see Fixed) until the interpreter runs a workgroup's invocations together. Planned for v0.34.8 (P1-SW-025).
- **Software backend: textures have only mip level 0, and texture views select no subresource.** A view of an array layer or a mip level renders to and samples layer 0 and level 0, array, cube and 3D views sample as a 2D texture, and sampling ignores the level of detail. Transfers to or from a level above 0 write nothing. Planned for a later patch (P1-SW-026).
- **Software backend: no clipping in clip space.** Vertices are divided by w without clipping first, so a triangle crossing the w = 0 plane (part of it behind the camera) is drawn wrong, and one with a vertex beyond about ±2^21 pixels is not drawn. Planned for a later patch (P1-SW-027).
- **Software backend: shaded draws are slow.** The interpreter runs every vertex and fragment invocation, about 1.8 s for a full-screen 1280x720 textured draw. The fix is compiled shaders (P1-SW-023).

## [0.34.6] - 2026-11-02

### Fixed

- **Pipeline-overridable constants were ignored; `@workgroup_size(<override>)` compiled as 1** — every backend compiled shaders without processing WGSL `override` declarations, so `ComputePipelineDescriptor.Constants` had no effect and an override-sized workgroup ran with size 1 (a `@workgroup_size(n, 2)` shader with `n = 4` ran 2 invocations instead of 8, on Vulkan, DX12 and GLES). Each backend now specializes the module per pipeline stage with `naga.ProcessOverrides` before the shader backend, as Rust wgpu-hal does; modules without overrides keep the compile-once path. Vulkan, DX12 (FXC and DXIL; constants are part of the DXIL cache key), GLES and Software are tested on Intel and NVIDIA; Metal has the same change and is covered by unit tests, not yet by a run on a Mac.
- **GLES fence polling without the GL context** — `Queue.PollCompleted`, `Device.Wait` and `Device.GetFenceStatus` called `glGetSynciv` / `glClientWaitSync` without taking the adapter context, so the call ran on whatever OS thread the caller was on, with no GL context current; with Intel's Windows GL driver `Device.Poll` (e.g. from `Buffer.Map`) could crash with an access violation. They now take the context first, as Rust wgpu-hal does. Windows (WGL) and Linux (EGL).
- **GLES texture readback came back mirrored, with R and B swapped** — `CopyTextureToBuffer` read with a hard-coded `GL_BGRA`, flipped the rows (shaders already use naga's `ADJUST_COORDINATE_SPACE`, so texture row 0 is the image top) and ignored `bytesPerRow`, so `examples/triangle-headless` on GLES returned a blue, upside-down triangle and 256-byte-pitch readbacks were sheared. A copy that did not fill the whole destination buffer read back zeros. It now reads in the texture's own transfer format and type, keeps memory row order, writes rows at `bytesPerRow`, and keeps the rest of the buffer, as Rust wgpu-hal does. `CopyBufferToTexture` now honours `bytesPerRow` (`GL_UNPACK_ROW_LENGTH`). Windows (WGL) and Linux (EGL).
- **GLES (Linux) `CreateTexture` failed on an earlier call's GL error** — a GL error left by a previous call was reported as the texture allocation's failure; on Mesa's d3d12 driver in WSL the first texture after device creation failed with `GL_INVALID_ENUM`. Stale errors are now drained and logged before the allocation.
- **A texture or buffer created after another was released inherited its synchronization state** (#365) — the device tracker kept the last usage of a freed tracker index, and resources entered the tracker only on their first submit. A new texture that reused a freed index got a barrier from the dead texture's state (on Vulkan e.g. `TRANSFER_SRC → TRANSFER_DST` on an image still in `UNDEFINED`, a validation error), and a fresh index got no barrier at all on first use. Buffers never returned their index on destroy (the index space only grew; the fix in closed #361 by @arturonaredo is included). As in Rust wgpu-core, every buffer and texture now enters the device tracker when it is created (textures as uninitialized), a destroyed buffer returns its index, a texture returns its index together with its GPU memory after the GPU is done with it, and the device tracker is guarded by a mutex (it was written from `Queue.Submit` and resource creation/destruction on any goroutine without one).
- **`Queue.WriteBuffer`/`WriteTexture` were not ordered with GPU work around them** (#371, reported by @TimLai666) — on Vulkan a `WriteBuffer` into a storage buffer and a copy reading it in the next submit had no memory dependency, so the readback could still show the old contents (about a quarter of the runs on an NVIDIA GT 1030; the Vulkan validation layer's synchronization check reports `SYNC-HAZARD-READ-AFTER-WRITE`). Queue writes bypassed the device tracker: no barrier before the staging copy, on Vulkan a texture copy started from `UNDEFINED` (which may discard earlier contents, e.g. on a partial atlas update), and every written texture was moved to `SHADER_READ_ONLY_OPTIMAL` even without `TextureBinding` usage (a validation error). The submit-time barriers of all command buffers were also recorded into one command buffer placed before the queue writes. Now, as in Rust wgpu-core, each write moves its destination to `COPY_DST` in the device tracker and records the barrier from its real state before the copy; a submit runs the queue writes first, then each command buffer preceded by its own barrier command buffer. Written buffers with vertex/index/uniform/indirect usage and textures with `TextureBinding` usage are still moved to that read state after the writes, because bind-group usages are not tracked per pass yet; the device tracker now records that state.
- **Vulkan buffer creation failed at random with "vkMapMemory returned null pointer", and FFI calls could write into freed stack memory** — the Vulkan backend passed the address of a stack variable to `vkMapMemory` as a `uintptr`. A `uintptr` is invisible to the garbage collector and the stack copier, so when the goroutine stack grew during the call, the driver wrote the mapped pointer into the old stack: the map returned NULL with `VK_SUCCESS`, and the next map of the same memory failed validation (`VUID-vkMapMemory-memory-00678`). About one in two full GPU test runs with the validation layer hit it on an Intel Iris Xe. The same pattern, a Go address carried as a `uintptr` outside a `syscall` call, was in Vulkan instance/device/pipeline creation and debug names, Metal (`NSError` out-parameters, `newBufferWithBytes`, `setBytes`, `replaceRegion`, class and selector names), the software backend's X11 and Wayland blits (an `XImage` on the stack that `XInitImage` fills) and EGL. These objects are now pinned with `runtime.Pinner` for the call, or passed as `unsafe.Pointer`. A new test fails the build when a Go address is converted to `uintptr` without pinning, or passed through a `Call` that is not a direct call on a standard-library `syscall` proc; the Windows example programs now make their DLL calls through `syscall` procs so the test covers them. Tested at run time on Windows (Vulkan, DX12, GLES, software) and Linux (GLES/EGL and software unit tests); the Metal changes compile and lint for macOS but have not been run on a Mac yet.
- **DX12 submit failed with `E_INVALIDARG` for a depth texture with only `RenderAttachment` usage; read-only depth attachments discarded the depth** (reported by g3d) — since the device tracker records every texture (above), submit-time barriers also reach depth attachments, and the backends mapped the tracker's depth states to their color/sampled states. DX12 moved a depth texture to `RENDER_TARGET` (for a `RenderAttachment`-only texture, which has `DENY_SHADER_RESOURCE`, the debug layer reports id 524 and `Close` fails, so the first submit of a 3D scene failed); Vulkan moved depth images to `COLOR_ATTACHMENT_OPTIMAL` (`VUID-VkImageMemoryBarrier-oldLayout-01208`). Read-only depth attachments (`DepthReadOnly` and `StencilReadOnly`) reached the backends with no load op, so DX12, Vulkan and Software did not keep the depth (this part predates the release). As in Rust wgpu, a read-only aspect now loads and stores its contents, a depth write maps to `DEPTH_WRITE` / `DEPTH_STENCIL_ATTACHMENT_OPTIMAL`, a read-only attachment to `DEPTH_READ` (plus the shader-resource states when the texture may be sampled) / `DEPTH_STENCIL_READ_ONLY_OPTIMAL`, and the Vulkan render pass uses the read-only layout for a read-only attachment. A new cross-backend test covers depth writes, read-only passes and sampling after a depth pass on Vulkan (with the validation layer), DX12 (FXC and DXIL), GLES and Software. Known gaps, tracked separately: the Software backend tests each draw against a fresh depth buffer, so depth does not persist across draws or passes there; on Vulkan a texture sampled through a bind group gets no barrier from its previous use.
- **Metal render pipelines with an `override` failed to compile when a stage uses a runtime-sized storage array** — naga v0.20.5 (Rust parity) refuses an entry point that needs naga's `_buffer_sizes` argument when the binding map gives it no slot, and the Metal backend gave render stages no slot (compute stages had one). Render stages now get the slot after the layout's buffers, as in Rust wgpu-hal, and the render encoder fills it with the bound buffer sizes before every draw, so `arrayLength()` and naga's bounds checks see the real sizes in vertex and fragment shaders too (before, the argument was unbound and read whatever the slot held). Checked by a test of the MSL options that runs on every platform; the Metal encoder changes compile and lint for macOS but have not been run on a Mac yet.
- **GLES accepted contexts below OpenGL 3.3 / OpenGL ES 3.0 and crashed opening them** — the GLES backend exposed an adapter for any GL context; an unparseable `GL_VERSION` was even treated as 3.3. On a machine whose GL is older (the GPU-less GitHub `windows-latest` runner), opening the device crashed with an access violation in `glGenVertexArrays`, because missing entry points were called through nil pointers. As in Rust wgpu-hal, an adapter is now exposed only for OpenGL ES 3.0+ or desktop OpenGL 3.3+ (version parsed as Rust does, no default), and loading a GL context fails when one of the 28 entry points the backend calls unchecked is missing. Windows (WGL) and Linux (EGL).
- **Software backend ignored `CullMode` and `FrontFace`** — `PrimitiveState.CullMode`/`FrontFace` never reached the rasterizer, so every triangle was drawn (inside-out meshes such as a sphere seen from inside rendered both faces). The rasterizer's winding test also had the sign of the WebGPU spec area inverted (the y-up reading of the y-down framebuffer), so wiring the setting alone would have culled the wrong face. Facing now follows the spec formula in framebuffer coordinates, culling applies to pipelines with and without depth/stencil, and the fullscreen-blit fast path is not taken when culling is on. A new cross-backend test checks Vulkan, DX12, GLES and Software against the spec rule.
- **DX12 advertised `ShaderF16` that its default shader compiler cannot build** — the adapter offered the feature on any device with shader model 6.0, also on the default FXC path, which compiles for shader model 5.1 and has no 16-bit types. A device opened with `ShaderF16` then failed to create any pipeline using f16. The feature is now offered only on the DXIL path (`GOGPU_DX12_DXIL=1`), on devices with shader model 6.2 and native 16-bit shader operations, as in Rust wgpu and Dawn. Checked by a GPU readback of f16 arithmetic: it passes on DXIL on Intel and NVIDIA, and FXC no longer offers the feature.
- **DX12 DXIL validation dump went to a fixed path of one development machine** — with `GOGPU_DX12_DXIL_VALIDATE=1`, a blob that `dxil.Validate` rejected was written to an absolute path hard-coded for one development machine and the write error was ignored, so on any other machine the dump went nowhere. It is now written to a new file in the system temp directory, and its path (or the write failure) is logged.
- **Vulkan discarded a multisampled color attachment stored with a resolve target** — when a color attachment had a `ResolveTarget`, the render pass forced the multisampled attachment's store op to `DONT_CARE`, whatever `StoreOp` the caller set. WebGPU keeps the samples on `StoreOpStore`, so a later pass that loads the same multisampled view could read undefined contents. Intel and NVIDIA drivers keep `DONT_CARE` contents in practice; tile-based GPUs discard them. The caller's store op is now used, as in Rust wgpu-hal; the resolve target still clears and stores. Checked by a test of the render pass attachment descriptions, and by a new cross-backend readback test (store, then load, with and without MSAA) on Vulkan with the validation layer, DX12 (FXC and DXIL) and GLES.
- **GLES lost the first MSAA resolve into each new resolve texture** — the resolve texture's framebuffer was created on `GL_FRAMEBUFFER`, which also replaced the read binding set to the multisampled source, so the first blit copied the resolve texture onto itself (no GL error). Each new offscreen resolve target (at startup, after a resize) showed one frame of zeros or stale memory. The framebuffer is now created on `GL_DRAW_FRAMEBUFFER` only. Resolves into the surface were not affected. Windows (WGL) and Linux (EGL).
- **Software `CopyBufferToTexture` ignored `bytesPerRow`, `rowsPerImage` and the origin** — it copied one tight block to the start of the texture, so padded uploads were sheared. Rows are now copied one by one into the region at the texture origin.
- **GLES Linux surface context lifetime** (#362, @admin-else) — a Surface that had to create its own
  EGL context (Wayland, or when the detected window kind did not match the real
  window) owned that context and freed it in `Surface.Destroy`. The Adapter,
  Device and Queue share the same `*AdapterContext` and outlive the Surface, so
  closing the window freed the EGL context first and the later `Device.Destroy`
  locked a nil EGL context and dereferenced nil `*gl.Context` in
  `DeleteVertexArrays`, panicking on shutdown. `CreateSurface` now adopts the
  context on the Instance, which is released after the Device and Surface.
- **Vertex buffer layout validation** (#359, @dvoyni) — `CreateRenderPipeline` now rejects an `arrayStride` that is not a multiple of 4 or exceeds `maxVertexBufferArrayStride`, and an attribute whose offset plus format size does not fit in the stride (or in `maxVertexBufferArrayStride` when the stride is 0). These layouts previously reached the backends, which disagreed about them. `arrayStride: 0` (broadcast) is rejected with a clear error until a native backend emulates it. New `CreateRenderPipelineError` kinds and fields name the buffer, attribute, stride and limit.
- **`examples/triangle-headless` output path** — the PNG is written through `os.Root` opened on the target directory, so the file name given on the command line cannot leave that directory through `..` or a symlink. Same paths as before; this also clears gosec G703, which the latest golangci-lint reports and which failed the Lint job for every PR.
- **DX12 storage buffer bindings** — `CreateBindGroup` wrote a CBV for every buffer binding, so storage buffers reached shaders as constant-buffer descriptors in SRV/UAV slots: compute writes were dropped (`examples/compute-sum` read back zeros on NVIDIA) and the debug layer reported `CreateConstantBufferView` range errors. The view kind now follows the layout entry type, as in Rust wgpu-hal `create_bind_group`: uniform → CBV, read-only storage → raw SRV, storage → raw UAV (`R32_TYPELESS`, `*_FLAG_RAW`). Descriptors are written in layout order (the root signature's range order) instead of the caller's entry order. `D3D12_UNORDERED_ACCESS_VIEW_DESC` is now 40 bytes, matching `d3d12.h`; it used to be too small for a buffer UAV. The indirect-dispatch validation buffer (storage, bound by core) is bound correctly as a side effect.
- **GLES `CopyBufferToBuffer` copied nothing** — `CopyBufferCommand` bound `COPY_READ_BUFFER`/`COPY_WRITE_BUFFER` but never called `glCopyBufferSubData` (a placeholder since the GLES backend was added), so every buffer-to-buffer copy, including compute readback into a staging buffer, left the destination zero-filled (`examples/compute-sum` read back 0). It now performs the copy as in Rust wgpu-hal `gles/queue.rs` `CopyBufferToBuffer`. Affects Windows (WGL) and Linux (EGL).
- **GLES (Windows) access violation in `wglDeleteContext` on `Instance.Release`** — `AdapterContext.Destroy` deleted the WGL context on whatever OS thread `Release` ran on, without making the context current there. With Intel's GL ICD this crashed intermittently (about 30% of runs, e.g. with `BackendsAll` and a Vulkan/DX12 device in use) when that thread was not the one that created the context. Destroy now pins one OS thread and makes the context current on the hidden window DC, unmakes it, then deletes it — the Rust wgpu-hal `wgl.rs` `Inner::drop` → `WglContext::drop` order.
- **False "texture usage conflict" across commands of one encoder** — a render pass followed by `CopyTextureToBuffer` of its target in the same encoder (the readback pattern of `examples/triangle-headless`) failed `Finish` with `texture usage conflict: existing 32 incompatible with 4`; so did uploading into a texture or vertex buffer and then rendering with it. Since v0.31.6 copy usages were merged into one encoder-wide scope with conflict checks. WebGPU only defines conflicts inside one usage scope (one render pass, one dispatch, one copy command). Usage tracking now follows Rust wgpu-core:
  - Each render pass and each copy command is its own usage scope; conflicts are checked only inside it (same texture as color and depth/stencil attachment, a texture or buffer copied onto itself).
  - The command buffer keeps a tracker with the first and last usage of every resource. Copy commands and render pass attachments record the transition from the previous usage before they execute (e.g. `ColorTarget → CopySrc` before a readback copy).
  - Submit-time barriers go from the device state into the command buffer's first usage, and the device then adopts its last usage. Previously one OR-ed usage was used for both.
  - `CommandEncoder.TransitionTextures` updates the tracker, so explicit barriers are not repeated by the next command.

### Changed

- **`core.DeviceTracker.Textures()` and `Buffers()` removed** — they returned the device's internal trackers, which callers then read and wrote without the tracker's new mutex (part of the #365 fix). Use the synchronized accessors `TextureUsage`, `BufferUsage`, `IsTextureTracked`, `IsBufferTracked`, `TextureCount` and `BufferCount`; queue writes use the new `SetSingleTexture`/`SetSingleBuffer` (and `track.TextureTracker.SetSingle`/`track.BufferTracker.SetSingle`), as Rust wgpu-core's `set_single`.
- **`hal/gles` `Surface.GetAdapterInfo` returns `(hal.ExposedAdapter, bool)`** — `false` when the surface's GL context is below OpenGL 3.3 / OpenGL ES 3.0 or its version string cannot be parsed, so no adapter is created for it (the GLES version gate above).
- **Unknown pipeline-constant keys are an error** — `CreateComputePipeline` with a `Constants` key that names no override in the shader now fails with naga's `*PipelineConstantError` instead of being ignored. Per the WebGPU spec the key of `@id(N) override x` is `"N"`; the name `x` is not accepted for it.
- **Dependencies** — naga v0.19.0 → v0.20.5 (`naga.ProcessOverrides` since v0.20.3; v0.20.4 fixes shader translation: `%` on negative operands, `countLeadingZeros`/`countTrailingZeros`, zero-initialization of variables without an initializer, DXIL integer division by zero; v0.20.5 fixes silent DXIL miscompiles (buffer offsets, local structs and arrays, depth textures, bindings), two-row matrices in uniform buffers, HLSL `sign()` of a float, GLSL depth textures read without a comparison (they did not compile), and `arrayLength()` with a dynamic offset; see naga's changelog). With v0.20.5 the DX12 DXIL path (`GOGPU_DX12_DXIL=1`) zero-initializes workgroup memory, as WebGPU requires and as the FXC path already did; before, workgroup variables started undefined there. Metal now needs the `_buffer_sizes` slot described above. goffi v0.6.3 → v0.6.8. goffi v0.6.6+ refuses calls whose argument count differs from the call interface; all `ffi.CallFunction` sites in wgpu were checked and match. goffi v0.6.8 fixes calls on System V amd64 (Linux, Intel macOS, FreeBSD) that pass more than 72 bytes on the stack: Metal's texture-to-texture copy passes 88 on Intel Macs and overran goffi v0.6.7's fixed stack area. It also fixes 9–16 byte structs split between a register and the stack, nested float structs passed in integer registers, and a crash when a goroutine exits locked to its thread after a call. macOS/Metal on the new goffi has not been run on hardware yet.

### Known issues

- **DX12: `@builtin(vertex_index)` and `@builtin(instance_index)` ignore `firstVertex`, `baseVertex` and `firstInstance`, and `@builtin(num_workgroups)` is wrong** — D3D12's `SV_VertexID`/`SV_InstanceID` do not include the draw's offsets, and the DX12 backend does not pass them to the shader yet (Rust wgpu-hal uses root constants). Vertex buffers, including per-instance ones, are not affected; only these built-ins are. Both the FXC and DXIL paths. Fix planned for the next release.
- **Vulkan: a texture used through a bind group gets no barrier from its previous use** — bind-group texture usages are not yet merged into the pass's usage scope, so e.g. a depth texture sampled right after a depth pass stays in the attachment layout. Fix planned for the next release.
- **Software: depth does not persist across draws or passes** — each draw is tested against a fresh depth buffer and depth is never written back to the depth texture, so a read-only depth pass or sampling the depth afterwards sees no earlier depth. Fix planned for the next release.
- **Timestamp queries are offered where they do not work, and not offered where they do** — Metal offers `FeatureTimestampQuery` on Metal 3 GPUs, but its query sets are not implemented, so `CreateQuerySet` returns `ErrTimestampsNotSupported`. Vulkan and DX12 implement timestamp queries but do not offer the feature, so the public API refuses timestamp query sets there. Windows GLES works. Fix planned for the next release.
- **`-tags rust` (wgpu-native through go-webgpu/webgpu v0.5.5) is not usable for real rendering** — pipelines with a vertex buffer abort in wgpu-native, render passes with a depth attachment crash, explicit bind group layouts and `Buffer.MapState`/`MappedRange` abort, and cull mode, front face and topology reach wgpu-native with the wrong values. These are ABI mismatches in go-webgpu/webgpu, fixed there for its next release; wgpu will move to that release once it is out. The default Pure Go build is not affected.

## [0.34.5] - 2026-09-07

### Fixed

- **Vulkan depth-only render passes** (#353, @dvoyni) — BeginRenderPass derives render area and sample count from the depth/stencil attachment when there are no usable color attachments (shadow maps), and End calls `vkCmdEndRenderPass` only if Begin actually ran. Previously depth-only passes skipped Begin and End faulted inside the driver (`vkCmdEndRenderPass` without a matching begin).

### Changed

- **CI Dependencies job** (#354, @lkmavi) — pin `go-mod-outdated@v0.9.0`, retry install up to 3 times, and `continue-on-error` so transient `proxy.golang.org` flakes no longer fail the advisory check.

## [0.34.4] - 2026-09-07

### Added

- **RenderBundle public API** (#330, #337, @gusevgrishaem1) — reusable render command recording.
  - `Device.CreateRenderBundleEncoder(desc)` / `RenderBundleEncoder` with `SetPipeline`, `SetBindGroup`, `SetVertexBuffer`, `SetIndexBuffer`, `Draw(DrawArgs)`, `DrawIndexed(DrawIndexedArgs)`, `Finish(desc)`.
  - `RenderBundle` with DestroyQueue-deferred `Release()` (ADR-056).
  - `RenderPassEncoder.ExecuteBundles(bundles...)` — execute pre-recorded bundles in a render pass.
  - Post-Finish encoder guards on all methods (W3C encoder state machine compliance).
- **QuerySet companion methods** (#330, #337, @gusevgrishaem1) — complete the QuerySet API from v0.34.3.
  - `CommandEncoder.ResolveQuerySet(querySet, firstQuery, queryCount, dst, dstOffset)` — copy query results to buffer.
  - `RenderPassDescriptor.TimestampWrites` — attach timestamp queries to render pass boundaries.
  - Wired through both public `toHAL()` and live `convertRenderPassDesc` → core → HAL paths.
- **GLES Linux AdapterContext** (#332, #351, @lkmavi, FEAT-GLES-003) — thread-safe EGL context switching matching Windows WGL parity.
  - `AdapterContext` with `Lock()` / `LockForSurface()` / `Unlock()` — `sync.Mutex` + `runtime.LockOSThread` + `eglMakeCurrent`.
  - Instance owns shared context on X11/headless; Wayland keeps Surface-owned context (intentional divergence).
  - Device/Queue/Surface GL paths acquire the lock; Present rebinds the window EGLSurface before blit + swap.
  - Configure allocates swapchain FBO via `Lock()` (pbuffer), matching Windows hidden-DC pattern — avoids Mesa pbuffer↔window invalidation.
  - `Destroy*` paths lock before `glDelete*`; `AdapterContext.Destroy` takes the mutex (both Linux and Windows).
  - Removes Phase-1 `surface_linux_compat.go` wrappers in favor of shared `*With` swapchain helpers.

### Fixed

- **GLSL.std.450 opcodes** (#334, #350, @lkmavi) — implement missing software SPIR-V interpreter opcodes.
  - `MatrixInverse` (adjugate method), `Determinant` (mat2/mat3/mat4), `PackSnorm4x8`/`PackUnorm4x8`/`UnpackSnorm4x8`/`UnpackUnorm4x8`, `PackHalf2x16`/`UnpackHalf2x16` (f16 denorm-safe), `ModfStruct`/`FrexpStruct`/`Ldexp`, `FindILsb`/`FindSMsb`/`FindUMsb`, `NMin`/`NMax`/`NClamp` (NaN-aware).
  - Correct `MatrixInverse` adjugate cofactor signs and `PackHalf2x16` denorm packing.

## [0.34.3] - 2026-09-02

### Added

- **Validation Phase C** (#333) — usage-time feature gates and texture usage validation toward ~70% Rust wgpu-core parity.
  - **`core.RequireFeature`** / **`FeatureError`** — canonical helper for all feature-gated operations (VAL-C0).
  - **Feature registry** — `AllFeatureRequirements` documents 25 WebGPU features with resource entry points and Rust references.
  - **Format feature gates** (VAL-C5..C11) — BC/ETC2/ASTC compression, Depth32FloatStencil8, RG11B10Ufloat renderable, BGRA8 storage, unclipped depth in `ValidateTextureDescriptor` / `ValidateRenderPipelineDescriptor`.
  - **Shader feature gates** (VAL-C12/C19/C20) — WGSL f16/f64 via naga capability validation; subgroup operations/barrier via source scan in `ValidateShaderModuleDescriptor`.
  - **Texture usage matrix** (VAL-C14..C18) — `ValidateTextureUsageFlags` rejects invalid compressed usages, depth+storage, and multisampled storage; storage+render and depth+render allowed at creation (W3C); exhaustive `IsCompatible` matrix tests in `core/track`.
  - **Render pass gates** (VAL-C1/C3) — `FeatureMultiDrawIndirect` when `drawCount > 1`; `FeatureIndirectFirstInstance` when `firstInstance != 0`.
  - **Query set gates** (VAL-C24) — `ValidateQuerySetDescriptor` for timestamp queries; public `Device.CreateQuerySet` (#330).
  - **Float32 filterable** (VAL-C21) — bind-time validation in `ValidateBindGroupDescriptor` when filtering 32-bit float textures.
  - **SPIR-V capability introspection** — `OpCapability` scan for f16/f64/subgroup features in `ValidateShaderModuleDescriptor`.
  - **MultiDrawIndirectCount** (VAL-C2) — public `MultiDrawIndirectCount` / `MultiDrawIndexedIndirectCount` with `FeatureMultiDrawIndirectCount` gate; Vulkan `vkCmdDrawIndirectCount` when available.
  - **Test infrastructure** — `core/testutil.ValidationEnv` fixture builder; registry-driven `featureGateCases`; root `wgpu_feature_gate_test.go` smoke tests.

## [0.34.2] - 2026-08-31

### Added

- **Pipeline disk cache** (#331, @lkmavi) — driver-compiled GPU ISA persistence for faster cold starts on repeat launches. Extends existing in-memory shader cache to disk.
  - **Vulkan**: `VkPipelineCache` created at device init, passed to all `vkCreateGraphicsPipelines` / `vkCreateComputePipelines`, saved via `vkGetPipelineCacheData` on device destroy. Graceful fallback on stale/corrupt cache. Adapter key includes vendorID + deviceID + driverVersion + PipelineCacheUUID. Disk path: `UserCacheDir()/gogpu/vulkan/<adapterKey>/pipeline.cache`
  - **DX12**: `GetCachedBlob` after PSO creation, `D3D12_CACHED_PIPELINE_STATE` on restore. Per-PSO blobs keyed by root signature + shader bytecode + fixed-function state SHA-256 (including full depth/stencil hash with all stencil ops). Stale blob → E_INVALIDARG → automatic retry without cache. DX12 PSO caching is **ahead of Rust wgpu** (which has an empty stub). Disk path: `UserCacheDir()/gogpu/dx12/<adapterKey>/`
  - **`internal/pipelinecache`**: shared atomic blob I/O (`write-tmp + rename` for crash safety) and adapter-scoped cache path helpers. Follows ADR-069 internal package pattern. 179 LOC tests.
  - Pipeline cache init is **non-fatal** — failure logs warning and continues with `pipelineCache = 0` (VK_NULL_HANDLE) or nil PSO cache.

### Fixed

- **Race conditions** (@lkmavi) — `RegisterHALBackends()` wrapped in `sync.Once` (prevents double registration on concurrent `CreateInstance`), `instanceEnumerateMu` mutex serializes adapter probing (Windows driver init not thread-safe).
- **codecov.yml** — `hal/**` glob pattern for nested packages (was `hal/` which missed sub-packages), patch coverage target 85%.

## [0.34.1] - 2026-08-31

### Changed

- **Remove ALL type aliases** (ADR-073) — 35 type aliases in `types.go` + 7 in `hal/` replaced with direct `gputypes.X` qualified imports. Go type aliases (`type X = Y`) are designed for gradual migration (Russ Cox proposal, Go 1.9), not permanent architecture. Google Go style guide: "Don't use type aliasing when it is not needed." Our data: 94.6% of ecosystem callers (580/613) already used `gputypes` directly — aliases served 33 of 613 use cases. Users import `gputypes` alongside `wgpu` (IDE auto-import, zero friction). 99 files changed, net -63 LOC.

## [0.34.0] - 2026-08-31

### Changed

- **Public API struct params** (ADR-072, #342) — `SetViewport`, `SetScissorRect`, `Draw`, `DrawIndexed` now take struct params instead of 4-6 positional same-type args. Go has no named arguments — struct params prevent silent swap bugs. Extensible for v1.0+ (new fields with zero-value defaults).
  - `SetViewport(vp gputypes.Viewport)` — was `(x, y, w, h, minDepth, maxDepth float32)`
  - `SetScissorRect(rect gputypes.ScissorRect)` — was `(x, y, w, h uint32)`
  - `Draw(args gputypes.DrawArgs)` — was `(vertexCount, instanceCount, firstVertex, firstInstance uint32)`
  - `DrawIndexed(args gputypes.DrawIndexedArgs)` — was `(indexCount, instanceCount, firstIndex uint32, baseVertex int32, firstInstance uint32)`
  - `Dispatch(x, y, z uint32)` — stays positional (3 params, convention strong)
  - Struct field order byte-identical to VkDrawIndirectCommand / D3D12_DRAW_ARGUMENTS (GPU ABI compatible)
- **HAL type aliases** — `hal.Viewport`, `hal.ScissorRect`, `hal.DrawArgs`, `hal.DrawIndexedArgs` are now type aliases to `gputypes` (no local struct definitions). `renderpass_native.go` no longer imports `hal/`. Unblocks ADR-070 (hal/ → internal/).
- **deps:** gputypes v0.7.0 → v0.8.0, gpucontext v0.31.2 → v0.31.3

### Why

Go has no named arguments — 4-6 same-type positional params (e.g., `SetViewport(x, y, w, h, minDepth, maxDepth float32)`) are a silent swap bug risk. The compiler cannot distinguish `width` from `height` when both are `float32`. Every native GPU API (Vulkan, Metal, DX12, SDL3, Qt6 QRhi) uses structs for viewport/scissor/draw. The W3C WebGPU spec uses positional because JavaScript has no cheap value types — Go does. Struct params are extensible after v1.0 (new fields with zero-value defaults = backward compatible); positional params are frozen forever. ADR-072 documents this decision with enterprise references.

## [0.33.1] - 2026-08-30

### Changed

- **HAL: SetViewport/SetScissorRect struct params** (#340) — positional parameters replaced with `hal.Viewport` and `hal.ScissorRect` structs on `hal.RenderPassEncoder` interface. Maps 1:1 to native GPU API structs (VkViewport, MTLViewport, D3D12_VIEWPORT). Public API unchanged (still positional per W3C spec). Rust wgpu HAL uses `Rect<f32>` + `Range<f32>` (`lib.rs:1667`); our monolithic `Viewport` avoids the split because Go interfaces don't support generic methods.
- **deps:** gpucontext v0.30.0 → v0.31.2

## [0.33.0] - 2026-08-30

### Added

- **DownlevelCapabilities** (ADR-071) — 27 Rust-parity capability flags for graceful degradation on non-conformant adapters. The W3C WebGPU spec excludes non-conformant adapters; as a native Go library, we degrade gracefully instead of refusing to run.
  - **Public API**: `Adapter.DownlevelCapabilities()` on native, browser, and Rust FFI variants. Matches Rust wgpu `Adapter::get_downlevel_capabilities()` (`adapter.rs:174`)
  - **Types**: `gputypes.DownlevelCapabilities` struct (Flags, Limits, ShaderModel — 3 fields), 27 `DownlevelFlags` with explicit `1 << N` bit positions matching Rust wgpu-types (`limits.rs:1102-1246`)
  - **Device validation**: `core.Device.RequireDownlevelFlags()` validates at pipeline creation time. `CreateComputePipeline` gates on `DownlevelFlagsComputeShaders` (Rust `resource.rs:4367` parity)
  - **gpucontext**: `DeviceProvider.DownlevelCapabilities()` — 7th interface method, follows `Features()` precedent. Flutter pattern: "check capabilities, not backend type"

### Fixed

- **Vulkan/Metal**: `DownlevelFlags: 0` → `DefaultDownlevelCapabilities()`. All modern Vulkan/Metal hardware supports all capabilities
- **Vulkan**: 8 conditional flags queried from `VkPhysicalDeviceFeatures` (Rust `adapter.rs:684-719` parity): CubeArrayTextures, AnisotropicFiltering, FragmentWritableStorage, MultisampledShading, IndependentBlend, FullDrawIndexUint32, DepthBiasClamp, TextureCompression
- **DX12**: Both `Adapter` and `AdapterLegacy` use `DefaultDownlevelCapabilities()` (DX12 FL 11.0+ guarantees all)
- **GLES**: `queryDownlevelFlags()` expanded from 4 to ~20 dynamic checks (Rust `adapter.rs:387-452` parity). IndirectExecution exact Rust logic. MSL2_1 unconditional. Both OES + GL_EXT extension variants
- **Software**: 1 flag → 13 flags, each verified against implementation code (BaseVertex, IndependentBlend, FullDrawIndexUint32, etc.)
- **Noop**: `DefaultDownlevelCapabilities()` (Rust `noop/mod.rs:188-192` parity)
- **TEXTURE_COMPRESSION**: `BC || (ETC2 && ASTC)` per W3C WebGPU spec (was `BC || ETC2 || ASTC`)
- **Flag naming**: `IndirectFirstInstance` → `IndirectExecution` (different concept), `BaseVertexBaseInstance` → `BaseVertex` (Rust name)
- **Bit positions**: `AnisotropicFiltering` moved from bit 5 to bit 10 (Rust position). Dead backward-compat aliases removed

### Changed

- **deps**: gputypes v0.6.0 → v0.7.0 (DownlevelCapabilities types), gpucontext v0.29.0 → v0.30.0 (DeviceProvider method)
- **hal/descriptor.go**: Local DownlevelFlags/DownlevelCapabilities types replaced with gputypes imports
- **ShaderModel**: Raw `uint32` (50, 60) → `gputypes.ShaderModel` named type (Sm2/Sm4/Sm5)

## [0.32.1] - 2026-08-28

### Fixed

- **Software backend**: `FeatureRayQuery` now advertised in adapter features — consumers can discover RT capability via `device.Features().Contains(FeatureRayQuery)`. RT limits set (MaxBlasPrimitiveCount=1M, MaxBlasGeometryCount=64, MaxTlasInstanceCount=65K).
- **RT example**: copyright header + proper error handling on `WriteBuffer`/`Submit`
- **CHANGELOG**: Software backend description — "full RT on any platform without GPU" (was "CI/testing only")

### Changed

- **docs**: `docs/RAY-TRACING.md` — public RT documentation (backends, architecture, limitations)
- **docs**: AGENTS.md updated to v0.32.0 with RT section and corrected dependency versions
- **docs**: README.md — ray tracing added to features table and examples
- **docs**: ROADMAP.md + ARCHITECTURE.md updated for v0.32.0

## [0.32.0] - 2026-08-27

### Added

- **Ray Tracing Extensions** (experimental, ADR-062) — inline ray queries across 4 GPU backends + CPU
  - **HAL interface**: `AccelerationStructure`, 5 Device + 4 CommandEncoder methods
  - **Vulkan**: VK_KHR_acceleration_structure + VK_KHR_ray_query (real FFI calls)
  - **DX12**: DXR Tier 1.1 + SM 6.5 (COM bindings for ID3D12Device5/CommandList4)
  - **Metal**: MTLAccelerationStructure (macOS 15.0+)
  - **Software**: CPU BVH build + Möller-Trumbore intersection — full RT on any platform without GPU (servers, CI, containers, embedded)
  - **`internal/raytracing/`**: build orchestration, compaction state machine, 9 validation checks (96.8% coverage)
  - **Example**: `examples/raytracing-headless/` — visual RT verification on software backend
- **`NewBackend()` constructors** on all 6 backends (enterprise API consistency)

### Changed

- `software.API` / `noop.API` renamed to `Backend` (consistent with Vulkan/DX12/Metal/GLES)
- **deps**: gputypes v0.5.2 → v0.6.0, gpucontext v0.28.0 → v0.29.0

## [0.31.8] - 2026-08-27

### Fixed

- **all backends:** Multiple Render Targets (MRT) — render passes now honor all `ColorAttachments`, not just `[0]` (#322, @dvoyni, @darkliquid)
  - **Vulkan:** `RenderPassKey`/`FramebufferKey` refactored from scalar to `[MaxColorAttachments]` arrays; `BeginRenderPass` iterates all attachments; `createRenderPass` builds N `VkAttachmentReference` entries; `CreateRenderPipeline` multi-target blend (ADR-061)
  - **DX12:** `IndependentBlendEnable` set to TRUE (was hardcoded 0 — D3D12 replicated `RenderTarget[0]` across all targets)
  - **GLES:** `glDrawBuffers` + per-attachment `glClearBufferfv` + FBO multi-attachment + `ColorTargetDesc` per-target blend (Rust wgpu parity)
  - **Software:** SPIR-V interpreter multi-output (`@location(N)`), per-target blend, `MRTFragmentShaderFunc`
  - **Metal:** verified already MRT-ready (iterates all attachments)
  - **Core validation:** `ValidateRenderPassDescriptor` (attachment count/sampleCount/dimensions), `RenderPassContext.CheckCompatible` (pipeline/pass format+sampleCount+depthStencil match)
  - Constants: `MaxColorAttachments=8`, `MaxTotalAttachments=17` (Rust wgpu parity)
  - Zero heap allocations in MRT hot paths (benchmarked: RenderPassKey 192B stack, FramebufferKey 160B stack)
  - Validated against Rust wgpu reference and WebGPU specification

## [0.31.7] - 2026-08-27

### Fixed

- **vulkan:** Fix array texture uploads — `Origin.Z` now maps to `BaseArrayLayer` for 2D textures (#323, @dvoyni)
  - Non-3D textures: `Origin.Z` / `DepthOrArrayLayers` → array layers (was incorrectly mapped to depth offset)
  - Pending-write barriers now target correct array subresources (was hardcoded `BaseArrayLayer: 0`)
  - Barrier `Aspect` uses caller-supplied value instead of hardcoded `TextureAspectAll`

### Changed

- **deps:** naga v0.18.0 → v0.19.0

## [0.31.6] - 2026-08-23

### Added

- **core:** Atomic copy usage tracking for all 4 copy commands (#312, @besmpl)
  - `CopyBufferToBuffer`, `CopyBufferToTexture`, `CopyTextureToBuffer`, `CopyTextureToTexture` — preflight validates ALL endpoints before committing any scope mutation
  - `ReplaceUsage` on `BufferUsageScope` / `TextureUsageScope` for post-preflight unconditional commit
  - `RecordTextureUsage` / `ReplaceTextureUsage` on `CoreCommandEncoder`
  - `explicitTextureTransitions` map for barrier-aware scope resolution
  - Released buffer check in `CopyBufferToBuffer` (was silently returning)
  - 1,100+ LOC tests: atomicity invariants, refcount lifecycle, guard branches

### Fixed

- **docs:** Update stale dependency versions in AGENTS.md, README.md, ARCHITECTURE.md

## [0.31.5] - 2026-08-18

### Added

- **mapped-range:** `MappedRange.BytesMut()` and `MappedRange.Flush()` on native backend (#318, @tarmo888)
  - API parity with browser and Rust backends — cross-backend code compiles without build tags
  - Native `BytesMut()` aliases `Bytes()` (direct mapping already writable); `Flush()` is a no-op (direct pointer, no staging)
  - Prerequisite for `gogpu/g3d` geometry upload API

## [0.31.4] - 2026-08-13

### Changed

- **deps:** gpucontext v0.27.0 → v0.28.0

## [0.31.3] - 2026-08-13

### Fixed

- **browser:** Nil descriptor guards for all `Device.Create*` methods (#315, @darkliquid)
  - `CreateTextureView` panicked on nil descriptor — now defaults to empty view (WebGPU spec)
  - `CreateSampler` panicked on nil descriptor — now defaults to empty sampler (WebGPU spec)
  - `CreateBuffer`, `CreateTexture`, `CreateShaderModule`, `CreateBindGroupLayout`, `CreatePipelineLayout`, `CreateBindGroup`, `CreateRenderPipeline`, `CreateComputePipeline` — return error on nil (consistent with native/rust backends)
  - Unblocks ironwail-go WASM HUD rendering in Chrome/Edge

## [0.31.2] - 2026-08-11

### Changed

- **deps:** gpucontext v0.26.0 → v0.27.0 (Key enum + InputState)

## [0.31.1] - 2026-08-11

### Fixed

- **core:** Own surface configuration state — defensive copy prevents aliasing (#311, @besmpl)
  - `Surface.Configure` copies input config, `Config()` returns independent copy
  - Failed configure/reconfigure preserves previous state
  - Race-safe under concurrent access

### Changed

- **deps:** gputypes v0.5.1 → v0.5.2 (`Features.Contains` all-bits fix)

## [0.31.0] - 2026-08-10

### Added

- **core:** Full resource tracker — TextureTracker + BufferTracker + DeviceTracker (ADR-060, #308)
  - `core/track/texture.go` — TextureUses flags (10 states, Rust wgpu-types bit-exact parity), SkipBarrier, TextureUsageScope with conflict detection, TextureTracker with Merge + barrier generation
  - `core/device_tracker.go` — DeviceTracker wrapping texture + buffer trackers, MergeTextureScope/MergeBufferScope, TrackPresentTexture, BarrierCBFromAllTransitions
  - Wire dormant BufferTracker (built 8 months ago, never used) to Submit path
  - TrackerIndex allocation for Texture + Buffer resources via real allocators
  - Usage conflict validation in BeginRenderPass (WebGPU spec: no concurrent COLOR_TARGET + RESOURCE)

- **core:** Multi-CB encoder — Rust wgpu `InnerCommandEncoder` parity (ADR-060, #308)
  - `OpenPass`/`CloseCB`/`CloseAndSwap`/`CloseAndPushFront`/`CloseIfOpen` methods
  - `Finish()` returns ALL CBs, `Submit()` flattens via `halBufferList()`
  - Enables barrier CB injection before/after render passes in same submit

- **core:** Submit-time texture + buffer barrier injection via DeviceTracker (ADR-060, #308)
  - `prependTextureBarriers` merges scopes into device tracker, generates PendingTransitions
  - Barrier CB prepended before user CBs in same `vkQueueSubmit`

### Fixed

- **vulkan:** Inline present barrier in EndEncoding — zero extra `vkQueueSubmit` (ADR-060, #308)
  - Barrier `COLOR_ATTACHMENT_OPTIMAL → PRESENT_SRC_KHR` injected inside user's command buffer before `vkEndCommandBuffer`
  - `ensurePresentLayout()` becomes fallback (early-returns when inline barrier fired)
  - Reverse barrier `PRESENT_SRC → COLOR_ATTACHMENT` for multi-submit `LoadOp::Load`
  - Single-submit frames: 1 `vkQueueSubmit` (was 2 in v0.30.37)
- **vulkan:** Barrier submit signals present semaphore (ADR-060)
  - `ensurePresentLayout()` fallback now allocates present semaphore via `allocPresentSemaphore()`
  - `present()` reordered: `ensurePresentLayout` before `presentWaitSemaphores` — barrier semaphore included in wait list
- **surface:** Cache swapchain `core.Texture` per-surface, not per-frame (#307, ADR-060)
  - `GetCurrentTexture()` was creating new `core.Texture` + `TrackerIndex` every frame — leaked monotonically
  - Now cached on `Surface.swapchainTexture`, destroyed on Unconfigure/Release
- **core:** Barrier encoder deferred recycling uses actual submission index (not stale `lastSubmissionIndex`)
- **core:** `Texture.Release()` now frees TrackerIndex — prevents leak for user-created textures
- **vulkan:** `DiscardEncoding` resets swapchain layout tracking to UNDEFINED

### Changed

- **core:** Removed `pendingBufferBarriers`/`pendingTextureBarriers` unused stubs from `core/command.go`
- **core:** `populateTextureScope` records COLOR_TARGET/DEPTH_STENCIL usage in BeginRenderPass
- **core:** Activated `TrackingData` — wired to real `TrackerIndexAllocator` (was returning `InvalidTrackerIndex`)
- **docs:** Updated stale comments in `core/resource.go`, `hal/software/shader/interpreter.go`, `hal/vulkan/swapchain.go`
- **lint:** Moved `maintidx` exclusion to `.golangci.yml` HAL path, removed 10 redundant `//nolint:maintidx`
- **deps:** gpucontext v0.24.0 → v0.26.0 (damage tracking interfaces, Key enum redesign)

## [0.30.37] - 2026-08-07

### Fixed

- **vulkan:** Align swapchain render pass FinalLayout with Rust wgpu / Dawn (ADR-059)
  - Render passes for swapchain images now use `COLOR_ATTACHMENT_OPTIMAL` instead of `PRESENT_SRC_KHR` as FinalLayout
  - Explicit barrier `COLOR_ATTACHMENT_OPTIMAL → PRESENT_SRC_KHR` in `ensurePresentLayout()` before present
  - Eliminated synchronous `vkWaitForFences` GPU stall — barrier submit uses no fence, command pool reset deferred to next `acquireNextImage()` where acquire fence guarantees completion
  - Matches Rust wgpu (`device.rs:119-120`) and Dawn (`RenderPassCache.cpp:173-174`) — both use `InitialLayout == FinalLayout == COLOR_ATTACHMENT_OPTIMAL`
  - Removes unnecessary PRESENT_SRC_KHR round-trip on multi-pass frames (TBDR: no extra decompress/compress cycle)

## [0.30.36] - 2026-08-06

### Fixed

- **vulkan:** Accumulated present semaphores for multi-submit synchronization (ADR-058)
  - Fixed race condition when multiple `queue.Submit()` calls target the same swapchain image per frame
  - Present semaphore was previously signaled only by the first submit; subsequent submits had no synchronization with `vkQueuePresentKHR`
  - New per-image semaphore pool (Rust wgpu `SwapchainPresentSemaphores` pattern): each submit signals a new semaphore, present waits on all accumulated semaphores
  - Pools grow on demand, recycle after present (zero overhead for single-submit-per-frame common case)
  - Fixes visual glitches on TBDR GPUs (Apple Silicon via Asahi Linux) when using multi-pass rendering (g3d#22)
  - Acquire wait and present signal are now separate concerns: acquire waits once per frame, present signals every submit

## [0.30.35] - 2026-08-02

### Fixed

- **dx12:** DirectComposition path for per-pixel alpha transparency (#298, PR #299)
  - `CompositeAlphaModePremultiplied` now works on DX12 via `CreateSwapChainForComposition`
  - Lazy-loaded `dcomp.dll` bindings (IDCompositionDevice/Target/Visual)
  - Auto-select: Premultiplied → DComp path, Opaque → HWND path (unchanged)
  - Adapter correctly reports Premultiplied only when `dcomp.dll` available
  - Alpha mode change detection in Configure (forces full recreate vs ResizeBuffers)
  - MakeWindowAssociation skipped on DComp path (Rust wgpu parity)
  - `GOGPU_DX12_FORCE_HWND=1` env var override for RenderDoc compatibility
  - ADR-057, Rust wgpu `dcomp.rs` parity

## [0.30.34] - 2026-08-02

### Changed

- **deps:** naga v0.17.16 → v0.18.0 — unified validator (ADR-002), Rust naga parity
- **deps:** webgpu v0.5.4 → v0.5.5 — goffi v0.6.3 cascade

## [0.30.33] - 2026-08-01

### Changed

- **deps:** goffi v0.6.2 → v0.6.3 — fixes ARM64 HFA return checkptr crash under
  `-race` (go-webgpu/goffi#67)

## [0.30.32] - 2026-08-01

### Changed

- **deps:** gpucontext v0.23.0 → v0.24.0 — `ScaleChangedEvent` for runtime DPI change (ADR-059, gogpu#409)

## [0.30.31] - 2026-08-01

### Fixed

- **Metal: block callbacks crash under `-race` (checkptr)** — all 4 ObjC block
  callback trampolines converted `uintptr blockPtr` to `unsafe.Pointer` to read
  `blockID` at offset 32. checkptr rejects this because `uintptr` from goffi's
  reflect callback has no pointer provenance. Replaced with reverse map lookup
  (`blockPtrToID sync.Map`) — block pointer used as opaque integer key only,
  no `unsafe.Pointer` conversion. Follows purego (Ebitengine) pattern.
  wgpu#280 fix was insufficient — fixed arithmetic but not the base conversion.
  (#293)

## [0.30.30] - 2026-07-31

### Fixed

- **Memory leak: validation maps pinned every resource per frame** —
  `SetBindGroup` copied every bound buffer and texture into encoder maps per draw
  call (O(bindings × draws)). Validation maps were never cleared after Submit or
  Release, pinning BindGroup objects indefinitely. Now tracks bind groups only;
  `validateCommandBufferForSubmit` walks `boundBuffers`/`boundTextures` transitively.
  `dropUsedSets()` clears maps in both `postSubmit` and `Release()`.
  Contributor: @samyfodil (#291)

- **Validation error precedence: buffer/texture errors beat bind group errors** —
  Two-pass validation: first walks all bound resources from all bind groups, then
  checks `bg.released`. Deterministic regardless of map iteration order. Matches
  Rust wgpu ordering (buffers 1780-1808, bind groups 1815-1817). (#291)

## [0.30.29] - 2026-07-30

### Fixed

- **Queue.LastSubmissionIndex deadlock** — `onZero` callbacks from `Triage()`
  called `lastSubmissionIndex()` which locked `Queue.mu`, already held by
  `Submit()`. Changed `lastSubmissionIndex` from `mutex`-protected `uint64` to
  `atomic.Uint64` — single writer (Submit), lock-free readers (onZero callbacks).
  ADR-056 deadlock chain: Submit→Triage→onZero→lastSubmissionIndex→mu.

## [0.30.28] - 2026-07-30

### Fixed

- **Resource lifecycle: BindGroup/Pipeline Release() bypasses ref-counting** —
  `Release()` called `dq.Defer(lastSubmissionIndex)` directly, ignoring the
  `ResourceRef` ref-counting system. On shared encoder path, this caused
  use-after-free: HAL resource destroyed while GPU still processing commands.
  Now `Release()` calls `ref.Drop()` — HAL destruction deferred until ALL
  refs (user + GPU) are dropped. Matches Rust wgpu `Arc<BindGroup>` pattern.
  Applied to: BindGroup, RenderPipeline, ComputePipeline. (ADR-056, #287)

- **DestroyQueue deadlock: Triage → onZero → Defer re-entry** —
  `Triage()` held mutex while executing callbacks. When `onZero` fired and
  called `Defer()`, it tried to acquire the same mutex → deadlock. Now
  callbacks execute outside the lock. Same fix applied to `FlushAll()`.

## [0.30.27] - 2026-07-30

### Fixed

- **GLES: depth/stencil not attached to swapchain FBO on surface render pass** —
  `setupSurfaceTarget()` had an early return that skipped depth/stencil attachment,
  causing `GL_INVALID_FRAMEBUFFER_OPERATION` (0x506) on every draw call.
  Now attaches depth/stencil to the swapchain FBO via `AttachDepthStencilToFBOCommand`.
  Attachment point chosen by format: `GL_DEPTH_ATTACHMENT` for depth-only,
  `GL_DEPTH_STENCIL_ATTACHMENT` for combined formats (Rust wgpu-hal parity,
  command.rs:577-580). Also fixes the same wrong attachment point in the existing
  `AttachDepthStencilCommand` for offscreen FBOs. 2D overlay now renders correctly
  on GLES surface targets. (#284)

- **GLES: MappedAtCreation buffer data silently discarded on Unmap** —
  `UnmapBuffer` only flushed shadow data to GL when `BufferUsageMapWrite` was set.
  Per WebGPU spec, `MappedAtCreation` does NOT require `MapWrite` usage. Buffers
  created with `Uniform|CopyDst` + `MappedAtCreation` (the standard g3d pattern)
  had their data thrown away, leaving GL buffers zero-filled — zero MVP matrices,
  zero vertices, zero indices. Root cause of invisible 3D geometry on GLES. (#284)

- **GLES: 3D geometry invisible due to stale depth mask** — `ClearDepthCommand`
  did not call `glDepthMask(true)` before `glClear(GL_DEPTH_BUFFER_BIT)`. If a
  prior pipeline set `DepthWriteEnabled=false`, the depth clear was silently
  masked on subsequent frames, causing all 3D geometry to fail the depth test.
  Also adds `glClearDepth(value)` before clear (was relying on GL default 1.0).
  Rust ref: queue.rs:1199-1205. (#284)

- **GLES: viewport depth range ignored** — `SetViewportCommand` called
  `glViewport` but not `glDepthRange(minDepth, maxDepth)`. Depth range fields
  were stored but never passed to GL. Rust ref: queue.rs:1295-1296. (#284)

### Added

- `gl.Context.ClearDepth()` and `gl.Context.DepthRange()` — wrapper methods for
  both Windows (syscall, double) and Linux (goffi, float32 for GLES). Function
  pointers were loaded via `getProcAddr` but had no callable methods.

### Changed

- **deps:** gpucontext v0.22.0 → v0.23.0

## [0.30.25] - 2026-07-29

### Changed

- **deps:** gpucontext v0.21.1 → v0.22.0 — `FontSmoothing` type + coordinate space docs (gogpu#396, gogpu#398)

## [0.30.24] - 2026-07-28

### Fixed

- **Browser/Rust Surface missing methods** — `PresentPixels`, `WritePixels`,
  `SetPrepareFrame`, and `SetPresentsWithTransaction` now exist on all backends.
  Missing methods return clear errors or no-op, matching ADR-047 (unified public
  API). Fixes WASM build failure introduced by gogpu PR #370. (#281)

- **Metal checkptr abort under `-race`** — ObjC block callback trampolines used
  `unsafe.Pointer(blockPtr + 32)` which violates Go's pointer provenance rules.
  Replaced with `unsafe.Add(unsafe.Pointer(blockPtr), 32)` (Go 1.17+) at all 4
  block callback locations. `go test -race` now works on Metal compute. (#280)

### Added

- **Compile-time Surface API contract** — anonymous interface assertion
  (`var _ interface{...} = (*Surface)(nil)`) in each backend file enforces that
  all public methods exist at compile time (ADR-047 enforcement).

- **CI cross-compile job** — `GOOS=js GOARCH=wasm` (browser) and `-tags=rust`
  (Rust FFI) builds added to CI pipeline. Missing Surface methods now fail the
  PR, not the downstream consumer.

## [0.30.23] - 2026-07-26

### Fixed

- **Device teardown GPU drain ordering** — `Device.Release()` now drains GPU work
  via internal `waitIdle()` before destroying staging buffers and encoders.
  Previously, the public `WaitIdle()` returned `ErrReleased` immediately due to
  the released flag, leaving in-flight submissions unreferenced. Matches Rust
  wgpu `Queue::Drop` ordering. Contributor: @besmpl (#264).

- **Vulkan swapchain fail-closed lifecycle** — surface capabilities are fully
  validated before committing to state changes, semaphore/fence errors propagate
  instead of being silently ignored, and swapchain reconfiguration is transactional
  (old swapchain survives until replacement is ready). Adds `broken` flag to prevent
  reuse after synchronization failures. Contributor: @besmpl (#265).

- **Explicit mock adapter construction** — `core.NewInstance` no longer fabricates
  a mock adapter when no HAL backend yields adapters. Registration failures are
  now observable. Tests that need a deterministic adapter opt in via
  `NewInstanceWithMock`. Matches Rust wgpu behavior. Contributor: @besmpl (#266).

- **Surface lifetime ownership** — centralized acquisition/teardown with opaque
  lease system that invalidates retained texture wrappers on present/discard/
  unconfigure/destruction. Instance owns deterministic release ordering (devices
  before surfaces before native instance). Vulkan HAL gains device-level swapchain
  tracking with orderly and device-loss abandon paths.
  Contributor: @besmpl (#269).

### Added

- **Surface-qualified adapter selection** — `RequestAdapterWithSurface` validates
  adapters against the target surface's presentation queue via
  `vkGetPhysicalDeviceSurfaceSupportKHR`. Creates request-local adapter wrappers
  that carry the proven queue family into `Open()`, keeping cached adapters
  immutable. Iterates all queue families — ahead of Rust wgpu which hardcodes
  `queue_family_index = 0`. Contributor: @besmpl (#267).

- **Typed surface targets** — add retained-provider
  `CreateSurfaceFromTarget` and explicit raw-handle `CreateSurfaceUnsafe`
  paths modeled on Rust `wgpu` v29. The original two-`uintptr` method remains a
  compatibility adapter across native, Rust, and browser implementations. The
  native path creates one surface per successful enabled backend and qualifies
  adapters against their matching backend surface, as Rust `wgpu` does.

- **Android raw surface target** — route `ANativeWindow*` explicitly through
  public, HAL, Vulkan, and Rust-tag surface creation without cgo or Activity/JNI
  policy in WGPU.

- **Headless software surface readback (non-standard)** — add the zero-sized
  `HeadlessSurfaceTarget` and root `Surface.ReadPixels()` lifecycle. The Pure-Go
  software backend now returns owned, tightly packed RGBA8 snapshots after
  present/discard for both RGBA8 and BGRA8 configurations. Other backends fail
  explicitly through the optional `hal.PixelReader` capability rather than
  widening the mandatory HAL surface interface. (#256)

### Changed

- **Counted indirect draws** — added `RenderPassEncoder.MultiDrawIndirect` and
  `MultiDrawIndexedIndirect` for consecutive 16-byte and 20-byte argument
  records. Existing two-argument `DrawIndirect` and `DrawIndexedIndirect`
  remain single-draw APIs. The Vulkan `FeatureMultiDrawIndirect` capability is
  used only as a performance hint; Vulkan multi-draw calls fall back to exact
  loops when unavailable or over the device limit. GLES indirect drawing
  remains unsupported as before. `FeatureMultiDrawIndirectCount` remains
  reserved for future GPU-driven count buffers. External HAL adapters must add
  the `drawCount` parameter to both indirect draw methods.

- **CONTRIBUTING.md** — Smart Coding framework (AI-assisted policy), updated
  project structure, pre-submit checklist with cross-platform lint.

### Changed

- **Bump naga** v0.17.15 → v0.17.16 — MSL 64-bit atomics rejection (#82, @besmpl)
- **Bump goffi** v0.6.1 → v0.6.2 — Windows AMD64 float returns fix (#65, @besmpl)
- **Bump webgpu** v0.5.3 → v0.5.4 — Android surface, Queue.GetTimestampPeriod, callback strings (#23-#25, @besmpl)
- **DX12 lint cleanup** — `copy` param renamed to `region` (builtin shadow), `placedSlice` struct replaces 6 named returns, dead code removed, redundant `//nolint` directives removed

## [0.30.22] - 2026-07-16

### Fixed

- **Metal MSAA storage mode crash on Intel Mac** — use `MTLGPUFamilyApple1`
  detection instead of `hasUnifiedMemory` for texture storage mode selection.
  Non-Apple GPU family devices (Intel/AMD) now always use `MTLStorageModePrivate`
  for textures. Apple Silicon keeps `MTLStorageModeShared` optimization for
  single-sample textures. Fixes #271.

## [0.30.21] - 2026-07-15

### Fixed

- **Software `CopyTextureToBuffer` row stride** — row-by-row copy respecting
  `BytesPerRow` from `BufferLayout`. Was flat `copy(dst, src)` ignoring row
  alignment, causing progressive row shift (128 bytes/row at 800px width)
  that produced horizontal dashed-line artifacts in GPU texture readback.

- **Software `configureRasterPipeline` blend state** — extract blend state from
  `Fragment.Targets[0].Blend` into the raster pipeline. Was always `BlendDisabled`,
  preventing premultiplied alpha compositing for textured quads. Added
  `convertBlendState`, `convertBlendFactor`, `convertBlendOp` conversion functions.

- **Software `readTexel` BGRA format** — swap R/B channels when sampling textures
  with `BGRA8Unorm` or `BGRA8UnormSrgb` format. Was always reading as RGBA,
  causing red/blue channel swap for offscreen BGRA textures.

## [0.30.20] - 2026-07-14

### Fixed

- **PresentPixels check-before-mutate** — move `hal.PixelPresenter` type assertion
  before acquired texture discard. Failed `PresentPixels` on GPU backends no longer
  corrupts surface state. Validate-then-mutate pattern matches Rust wgpu.

### Added

- **DX12 UMA GPU classification** — `CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE)`
  replaces DedicatedVideoMemory heuristic for integrated/discrete detection.
  Matches Rust wgpu pattern exactly. Contributor: @Zeroes1 (#254).
- **DX12 `CacheCoherentUMA`** — stored for future memory pool optimization
  (`D3D12_MEMORY_POOL_L0` vs `L1`).
- **DX12 architecture diagnostic logging** — `hal.Logger().Info("dx12: adapter architecture", ...)`

## [0.30.19] - 2026-07-12

### Changed

- **Bump `go-webgpu/webgpu`** v0.5.2 → v0.5.3 (Rust FFI backend)

## [0.30.18] - 2026-07-12

### Fixed

- **Vulkan crash: C array params in vk-gen** — `vkCmdSetBlendConstants(const float[4])`
  was generated with scalar float CIF (`SigVoidHandleF32`) instead of pointer CIF
  (`SigVoidHandlePtr`). C array function parameters decay to pointers in C ABI.
  Generator now detects `[` in vk.xml RawXML and classifies as `ptr` with
  double-pointer arg pattern (ADR-044). Also fixes `CmdSetFragmentShadingRateKHR`
  and `CmdSetFragmentShadingRateEnumNV` (`combinerOps[2]`).
- **vk-gen deterministic output** — extension enum map keys sorted before iteration.
  Go map order is random; without sorting, `const_gen.go` changed on every
  regeneration (1780+ line noise diffs). Now fully idempotent.

## [0.30.17] - 2026-07-12

### Changed

- **Bump `goffi`** v0.5.6 → v0.6.0 — `CallFunction` now returns `(syscall.Errno, error)`.
  Migrated all 764 FFI call sites (17 files) to three-tier error handling per ADR-049:
  Tier 1 (creation/submit) checks FFI error + API result; Tier 2 (void/hot path) infallible
  by GPU API contract; Tier 3 (platform syscalls) captures errno for diagnostics.
  Enterprise reference: Rust wgpu-hal `()` for all draw/destroy/barrier commands.

## [0.30.16] - 2026-07-12

### Changed

- **Bump `golang.org/x/sys`** v0.46.0 → v0.47.0
- **Bump `gpucontext`** v0.21.0 → v0.21.1

## [0.30.15] - 2026-07-11

### Fixed

- **Software: remove debug rejected logs from hot path** — `executeFullscreenBlit`
  per-attempt debug logs (blitStateValid, no bound texture) incorrectly included in
  v0.30.14 merge. Removed.

## [0.30.14] - 2026-07-11

### Fixed

- **Software: WriteTexture SurfaceTexture bug** (BUG-SW-010) — `Queue.WriteTexture`
  silently dropped writes to `*SurfaceTexture` due to Go type assertion failure
  (`*SurfaceTexture` embeds `Texture` by value, not pointer). Fix: `resolveTexture()`
  type switch handles both `*Texture` and `*SurfaceTexture`.
- **Software: Tier 1 blit false-positive** — tightened fullscreen quad detection to
  require bound texture dimensions match render target. Prevents incorrect blit when
  2-triangle quad has mismatched texture.
- **Software: removed debug logging from hot path** — `executeFullscreenBlit` rejection
  logs removed (per-attempt overhead). Path-tracing logs (per-frame) retained.

### Extensions (non-standard)

- **`Surface.PresentPixels(data, width, height, damageRects)`** — software-backend-only
  atomic pixel write + present. Single-pass RGBA→BGRA swizzle into DIB section
  framebuffer + BitBlt to window. Bypasses entire WebGPU render pass pipeline
  (WriteTexture → render pass → blit). 3 copies → 1 copy per frame.
  Not part of WebGPU specification. Returns error on GPU backends.
  Enterprise references: SDL3 `UpdateWindowSurface`, Qt6 `QBackingStore::flush`,
  rio/softbuffer `buffer.present()`.
- **`Surface.WritePixels(data, width, height)`** — write RGBA pixels into surface
  framebuffer without presenting. Software-backend-only extension.
- **`hal.PixelPresenter`** / **`hal.PixelWriter`** — optional HAL capability interfaces
  (`io.WriterTo` pattern alongside `hal.Surface`).

### Architecture

- 3-layer `PresentPixels`: public API (`surface_native.go`) → core state machine
  validation (`core/surface.go`) → HAL implementation (`hal/software/resource.go`).
  Bypasses Acquire state — surface stays in Configured.
- ADR: `ADR-SOFTWARE-ZERO-COPY-PRESENTATION.md` — 10 research agents, SDL3/Qt6/Skia/rio
  enterprise reference analysis.

## [0.30.13] - 2026-07-10

### Fixed

- **Software: Tier 1 fullscreen quad blit detection** (#241) — when vertex buffers
  are bound and the resulting 2 triangles form a fullscreen axis-aligned quad covering
  the render target, bypass SPIR-V fragment shader entirely and use direct memcpy/swizzle.
  Restores 50+ FPS from 18 FPS for textured quad render passes on software backend.
  Detection: `isFullscreenQuad()` (bounding box check, 1.5px tolerance) + `blitStateValid()`
  (blend, depth/stencil, write mask, multisampling).

## [0.30.12] - 2026-07-10

### Fixed

- **`SurfaceTexture.CreateView()` sets parent texture** — all 3 build targets (native,
  Rust FFI, browser) now pass parent texture to `TextureView` when created from
  `SurfaceTexture.CreateView()`. Without this, `view.Texture()` returned nil for
  surface texture views. Found during v0.30.11 validation.

## [0.30.11] - 2026-07-09

### Added

- **`TextureView.Texture()`** — returns parent Texture (Rust wgpu parity:
  `TextureView::texture()`). All 3 build targets (native, Rust FFI, browser).
  Unblocks gg BUG-SW-002 offscreen texture upload.
- **`SurfaceTexture.AsTexture()`** — lightweight Texture wrapper for direct
  `Queue.WriteTexture()` to surface textures. Enables spec-compliant CPU pixmap
  display without render pass. Configure surface with `TextureUsageCopyDst`.

### Fixed

- **Software: hardened `executeFullscreenBlit`** — added Skia-inspired state
  validation (`blitStateValid`): checks blend mode, depth/stencil, write mask,
  multisampling before allowing memcpy fast path. Previously blit bypassed these
  checks, potentially producing incorrect results with non-trivial render state.

## [0.30.10] - 2026-07-08

### Fixed

- **Metal: IOSurface retain leak** — `AcquireTexture` retained both the drawable and
  MTLTexture, but nothing released the texture retain. Every presented frame leaked one
  IOSurface pin, accumulating 4+ GB during resize-heavy sessions. Fix: `releaseAcquired()`
  called from `SurfaceTexture.Destroy()` and `DiscardTexture`.
- **Metal: nextDrawable nil spiral** — with default `allowsNextDrawableTimeout=true`,
  `nextDrawable` returned nil under pool pressure, triggering surface reconfiguration
  (positive-feedback leak loop). Fix: `allowsNextDrawableTimeout=false` (matches Rust
  wgpu-hal and rio terminal).
- **Metal: CA stretch artifact** — `kCAGravityResize` (default) scaled the last rendered
  frame during live resize. Fix: `contentsGravity=topLeft`.
- **Metal: drawable stockpiling** — `presentsWithTransaction=true` during live drag
  synchronizes drawable swap with CA transaction, preventing old drawable accumulation.
- **Metal: test crash** — removed incorrect `defer Release(desc)` on +0 autoreleased
  `MTLRenderPassDescriptor`.

### Added

- **Metal: UMA direct writes** — `MTLStorageModeShared` on Apple Silicon; `WriteTexture`
  uses `replaceRegion:` for zero-copy CPU→GPU upload (bypasses staging buffers).
- **Metal: `setPurgeableState(empty)`** in `DestroyTexture` for immediate page reclaim.
- **Metal: `frameSemaphore`** (cap=2) — CPU-side throttle for in-flight frames.
- **Metal: `maximumDrawableCount=3`** — matches Rust wgpu and rio terminal.
- `Surface.SetPresentsWithTransaction()` — public API for toggling transaction present.
- `Device.maintainAfterIdle()` — processes DestroyQueue after WaitIdle.
- `RunInFramePool()` — per-frame NSAutoreleasePool wrapper.
- Reusable `alignBuf` in `pendingWrites` — eliminates per-upload allocation.

### Contributors

- **@lkmavi** ([PR #239](https://github.com/gogpu/wgpu/pull/239)) — discovered and fixed
  Metal IOSurface leak, verified on Apple Silicon M4.

## [0.30.9] - 2026-07-05

### Dependencies

- goffi v0.5.5 → v0.5.6 — fixes callback stack-move corruption. Callbacks that
  caused goroutine stack growth could corrupt `callbackArgs` pointers because Go's
  moving GC relocates stacks. Fix uses `sync.Pool` + `runtime.Pinner` (PR go-webgpu/goffi#59, @tie).

## [0.30.8] - 2026-06-28

### Fixed

- **Software: reject SampleCount > 1** (#234) — `CreateTexture` now returns error for
  MSAA textures. Software backend has no real multisampling; the false acceptance caused
  gg to allocate useless MSAA textures and perform no-op resolve copies every frame.
  Also removed `Multisample`/`MultisampleResolve` flags from adapter capabilities.
- **Software: BGRA swizzle on alpha blending readback** (#235) — when loading existing
  framebuffer pixels for compositing, raw BGRA bytes were read as RGBA. On Windows
  (BGRA8 surface) this produced incorrect colors for semi-transparent blending. Both
  vertex-draw and SPIR-V draw paths fixed.
- **Software: buffer binding offset/size + dynamic offsets** (#236) — `CreateBindGroup`
  now stores `BufferBinding.Offset` and `Size`; `SetBindGroup` accepts `dynamicOffsets`;
  `buildExecutionContext` slices buffers correctly. Previously all buffer data was passed
  from byte 0, violating WebGPU spec for sub-allocated uniform buffers.

## [0.30.7] - 2026-06-28

### Fixed

- **Software: format-aware copy commands** — `CopyBufferToTexture`, `CopyTextureToBuffer`,
  `CopyTextureToTexture` used hardcoded 4 bytes/pixel. Now use `formatBytesPerPixel()` →
  `BlockCopySize()`. R8 copies computed 4× too much data, RGBA16Float computed half.
- **Software: format-aware Clear()** — texture clear used `i += 4` loop. Now handles
  1-byte (R8), 2-byte (RG8/R16), and 4+ byte formats correctly. R8 render target
  clear no longer writes out of format bounds.
- **GLES: flaky integration test** — `TestGLObjectCreation` intermittently returned 0
  from `glGenBuffers` in CI. Root cause: EGL/GL context bound to OS thread, but Go test
  goroutines migrate between threads. Added `runtime.LockOSThread()` to all 5 EGL tests.

## [0.30.6] - 2026-06-28

### Changed

- **Migrate to `gputypes.TextureFormat.BlockCopySize()`** — canonical format size
  from gputypes v0.5.1 replaces two independent implementations:
  - Deleted `hal/vulkan/command.go:blockCopySize()` (30 formats, private)
  - Simplified `hal/software/resource.go:formatBytesPerPixel()` to delegate (was 8 formats)
  - Software backend now correctly handles RGBA16Float (8 bytes), RGBA32Float (16 bytes),
    Stencil8 (1 byte), Depth16 (2 bytes) — previously all defaulted to 4.

### Dependencies

- gputypes v0.5.0 → v0.5.1 (adds `BlockCopySize()` — 87 formats, Rust wgpu-types parity)

## [0.30.5] - 2026-06-27

### Fixed

- **Software: R8 texture sampling stride** — texture allocation, `WriteTexture`, and
  `readTexel` all hardcoded 4 bytes/pixel (RGBA8). For R8 textures (1 byte/texel, e.g.
  glyph coverage atlas) this caused a 4× horizontal stride: sampling at U read texel at
  4×U, producing garbled/blank text. Now derived from format via `formatBytesPerPixel`.
- **Software: DrawIndexed implemented** — was a no-op (`func DrawIndexed(_, _, _ uint32,
  _ int32, _ uint32) {}`). Glyph-mask and MSDF text pipelines use indexed draws
  exclusively, so all text vanished. Resolves index buffer (uint16/uint32, baseVertex)
  into vertex indices shared with the non-indexed rasterizer path.

### Added

- `formatBytesPerPixel` helper — single source of truth for R8(1), RG8/R16(2),
  RGBA8/BGRA8(4). Used by CreateTexture, WriteTexture, and SPIR-V sampler.
- `readTexel` format-aware unpacking — R8→(r,0,0,1), RG8→(r,g,0,1) per WebGPU spec.
- `Texture2D.BytesPerPixel` field for SPIR-V interpreter texture sampling.
- Integration tests: `TestR8SampleCoordRepro`, `TestDrawIndexedRenders`.

### Contributors

- **@samyfodil** ([PR #229](https://github.com/gogpu/wgpu/pull/229)) — discovered and
  fixed R8 stride + DrawIndexed via gg glyph-mask text on software backend.

## [0.30.4] - 2026-06-25

### Fixed

- **Metal: stencil state translation** — `CreateRenderPipeline` now translates
  `StencilFront`/`StencilBack` face states (compare function, fail/depth-fail/pass ops)
  and read/write masks into `MTLDepthStencilState`. Previously Metal kept defaults
  (`Always` + `Keep`), silently disabling the stencil test. Visible as rounded UI
  rendering as squares on macOS (stencil-then-cover fill path).
- **Metal: stencil attachment pixel format** — set `stencilAttachmentPixelFormat` on
  the render pipeline descriptor for formats with stencil aspects (`Depth24PlusStencil8`,
  `Depth32FloatStencil8`, `Stencil8`). Matches Rust wgpu-hal Metal pattern.
- **Metal: depth-stencil descriptor leak** — `Release(depthStencilDesc)` after
  `newDepthStencilStateWithDescriptor:` (descriptor properties copy).

### Added

- `stencilOperationToMTL` — explicit WebGPU→Metal stencil operation mapping
  (required: enum values differ, e.g. `Invert`: WebGPU=4, Metal=5).

### Contributors

- **@samyfodil** ([PR #227](https://github.com/gogpu/wgpu/pull/227)) — discovered and
  fixed Metal stencil state, verified on Apple Silicon M4.

## [0.30.3] - 2026-06-24

### Added

- **SPIR-V interpreter: hyperbolic math** — `Sinh`/`Cosh`/`Tanh`/`Asinh`/`Acosh`/`Atanh`
  (GLSL.std.450 opcodes 19–24). Previously returned silent zeros.
- **SPIR-V interpreter: integer clamp** — `UClamp` (44) and `SClamp` (45) for unsigned
  and signed integers. Only float `FClamp` was implemented before.
- `glslTernaryUint`/`glslTernaryInt` helpers for ternary integer operations.

### Contributors

- **@amery** ([PR #225](https://github.com/gogpu/wgpu/pull/225)) — discovered and fixed
  missing opcodes via Born ML's software backend path.

## [0.30.2] - 2026-06-17

### Dependencies

- goffi v0.5.3 → v0.5.5

## [0.30.1] - 2026-06-15

### Fixed

- **Remove broken gpucontext sentinel methods** — `gpucontext_sentinel.go` deleted.
  Unexported methods don't work cross-package per Go spec.

### Added

- **gpucontext handle helpers** — type-safe conversion isolating `unsafe.Pointer`
  from consumers: `DeviceFromHandle/ToHandle`, `QueueFromHandle/ToHandle`,
  `AdapterFromHandle/ToHandle`, `SurfaceFromHandle/ToHandle`, `InstanceFromHandle/ToHandle`.

### Dependencies

- **gpucontext v0.21.0** — opaque struct tokens (ADR-018 pattern). New dependency:
  wgpu → gpucontext (DIP: implementation → abstraction).

## [0.30.0] - 2026-06-15

### Changed (BREAKING)

- **Unified public API across all build targets (ADR-047)** — 6 divergences fixed
  between native, Rust, and browser builds. Consumer code now compiles on all targets.
- **StencilOperation → gputypes** — canonical webgpu.h spec values (uint32, 0x1-based).
  Was: HAL uint8 iota (0-based) on native, independent uint32 (0-based) on browser.
  Breaking: numeric values changed (Keep: 0→0x1, Zero: 1→0x2, etc.).
- **Device.released → atomic.Bool** — fixes data race when Release() called
  concurrently with CreateBuffer(). Was plain bool.
- **gpucontext sentinel methods** — `*wgpu.Device` now satisfies `gpucontext.Device`
  interface (with sentinel). Requires gpucontext v0.20.0.

### Added

- **MinBindGroups = 4** — WebGPU spec guaranteed minimum. Portable code should
  use ≤4 bind groups. MaxBindGroups (8) is HAL hard cap.
- **CommandEncoder.CopyBufferToTexture** — WebGPU spec method, was browser-only.
  Now available on native (routes through HAL).
- **CommandEncoder.ClearBuffer** — WebGPU spec method, was browser-only.
  Now available on native.
- **Browser fence stubs** — DestroyFence, ResetFence, GetFenceStatus, WaitForFence
  (no-op on browser, matching native signatures).
- **Browser ComputePipelineDescriptor** — added Constants and
  ZeroInitializeWorkgroupMemory fields (were native-only).
- **browser-compute example** — WASM WebGPU compute validation
  (shader → dispatch → readback).

## [0.29.16] - 2026-06-15

### Fixed

- **HAL wrapper stubs for Rust and Browser builds** — `NewDeviceFromHAL`,
  `NewSurfaceFromHAL`, `NewTextureFromHAL`, `NewTextureViewFromHAL`,
  `NewSamplerFromHAL` now have stubs in `wrap_rust.go` (error return) and
  `wrap_browser.go` (`any` params, nil return). Previously these 5 public
  functions disappeared with `-tags=rust` or `js/wasm`, breaking consumers
  that reference them. Public API must compile on all build targets.

## [0.29.15] - 2026-06-15

### Dependencies

- naga v0.17.15 — HLSL sampler comparison fix (@georgebuilds first contribution, @lkmavi hardware verification)
- golang.org/x/sys v0.46.0

## [0.29.14] - 2026-06-11

### Fixed

- **GLES: missing vertexBuffers in Linux RenderPipeline** — `device_linux.go`
  `CreateRenderPipeline` did not store `desc.Vertex.Buffers` in the pipeline
  struct. Windows `device.go` had it. Without vertex buffer layout, vertex
  attributes were never configured → all geometry silently discarded → blank
  window. One-line fix enables full gg rendering (SDF shapes, text, widgets)
  on GLES Linux. Found by @lkmavi (PR #215).

## [0.29.13] - 2026-06-11

### Added

- **GLES: GLSL version propagation from driver (Rust wgpu-hal parity)** —
  `compileWGSLToGLSL` no longer hardcodes `glsl.Version430`. The detected
  `GL_SHADING_LANGUAGE_VERSION` is propagated from adapter → device → naga
  GLSL writer. On GL 4.1 (GLSL 410) emits `#version 410 core` instead of
  `#version 430 core`. Verified on WSL2 Mesa d3d12 gallium (GL 4.1).
  Rust reference: `adapter.rs:279-298` → `device.rs:1228` → naga Options.
- **GLES: runtime binding fallback for GL < 4.2 (Rust device.rs:438-461)** —
  When `layout(binding=N)` is unavailable (GLSL < 420), bindings are assigned
  after `glLinkProgram` via `glGetUniformBlockIndex` + `glUniformBlockBinding`
  (UBOs) and `glGetUniformLocation` + `glUniform1i` (samplers). Storage buffers
  return error on GL < 4.2. New `shaderBindingLayout` capability flag mirrors
  Rust `PrivateCapabilities::SHADER_BINDING_LAYOUT`.
- **GLES: MSAA sample count validation in CreateTexture** — validates
  `SampleCount` against `GL_MAX_SAMPLES` before texture allocation. Logs warning
  and clamps if exceeded. `glGetError` checked after `TexImage2DMultisample` and
  `TexImage2D` — returns proper error instead of leaving stale GL errors in queue.
- **GLES: GLES-aware GL function loading** — `gl.Context.Load()` accepts `isGLES`
  flag. On GLES contexts, loads `glClearDepthf` (not `glClearDepth`), tries OES
  suffix for VAO functions. Fixes Mesa d3d12 gallium dispatch stub errors.
- **GLES: lazy VAO creation in CreateCommandEncoder** — persistent VAO allocated
  on first encoder creation (after Configure), not during Adapter.Open (before
  Configure). Ensures VAO lives on the window surface context.
- **GLES: compute dispatch VERTEX_ATTRIB_ARRAY_BARRIER_BIT** — added to memory
  barrier after compute dispatch. Required when compute writes SSBO that is read
  as vertex buffer (e.g. particles ping-pong). Found by @lkmavi (PR #215).

### Fixed

- **GLES: tiered EGL config — WindowBit-only tier for Wayland** —
  `chooseEGLConfig` adds `WindowBit` alone as middle tier. Mesa Wayland EGL
  does not support `PbufferBit` — combined `WindowBit|PbufferBit` returns
  0 configs. `WindowBit` alone = 48 configs on Mesa Wayland.
- **GLES: skip Wayland instance context** — `CreateInstance` skips EGL context
  on Wayland (no `wl_display*` at init). Prevents second wl_display connection
  and GL object namespace issues between pbuffer and window surface.
- **GLES: GLES 3.0 fallback in CreateSurface** — tries desktop GL first, falls
  back to GLES 3.0 when Mesa Wayland EGL only exposes `EGL_OPENGL_ES3_BIT`
  configs. Found by @lkmavi (PR #215).
- **GLES: CoreProfile guard for GLES contexts** — `createEGLContext` skips
  `EGL_CONTEXT_OPENGL_PROFILE_MASK` on GLES (invalid, some drivers reject it).
  Found by @lkmavi (PR #215).

### Verified

- **Triangle renders on GLES WSL2 Wayland** — first Pure Go GLES rendering
  on Linux Wayland. Red triangle on gray background, GL 4.1 Core Profile,
  Mesa d3d12 gallium, `#version 410 core`.

### Known Issues

- gg rendering (SDF shapes, text) not yet working on GL 4.1 — separate gg task.
  Wayland EGL alpha channel causes transparent window (gg clears with alpha=0).

### Dependencies

- naga v0.17.14 — `SupportsExplicitLocations()`, `UniformInfo` reflection,
  version-gated `layout(binding=N)` emission

## [0.29.12] - 2026-06-08

### Fixed

- **GLES: Wayland EGL nativeDisplay=0 fallback to surfaceless** — `GetEGLDisplay`
  with `nativeDisplay=0` on Wayland tried `eglGetPlatformDisplay(WAYLAND, 0)` which
  opens a second `wl_display` connection via `wl_display_connect(NULL)`. Surface's
  `wl_surface*` is on the app's display → "Proxy and queue point to different
  wl_displays" crash. Fix: skip Wayland platform when `nativeDisplay=0` (Instance
  init), fall back to surfaceless. `CreateSurface` calls again with real `wl_display*`.
  Also: `CreateSurface` Path A skips sharing Instance context when it used surfaceless
  display (can't create window surface on surfaceless EGL display). Found by @lkmavi.

## [0.29.11] - 2026-06-08

### Added

- **GLES: shared context in CreateSurface (Windows AdapterContext parity)** —
  When Instance has a pre-created EGL context (X11/headless), `CreateSurface`
  shares it instead of creating a new one. Surface stores `ownsContext=false` and
  only references the Instance context. On Wayland (no Instance context),
  `CreateSurface` creates its own (`ownsContext=true`). Matches Windows pattern
  where Surface is lightweight (HWND + shared AdapterContext reference).
- **GLES: tiered EGL config selection (Rust wgpu-hal egl.rs:218-293 parity)** —
  `chooseEGLConfig` now tries WINDOW+PBUFFER first, falls back to PBUFFER-only.
  Ensures the chosen config supports both headless rendering (pbuffer) and later
  window presentation.
- **GLES: CI GL object creation test** — `TestGLObjectCreation` verifies
  `GenBuffers`, `GenTextures`, `GenVertexArrays`, `GenFramebuffers` return non-zero
  IDs through goffi. Catches the FFI pointer convention bug (PR #210, ADR-044)
  that went undetected because CI previously only tested EGL init.

## [0.29.10] - 2026-06-08

### Added

- **GLES: instance-level EGL context on Linux (Rust wgpu-hal parity)** —
  `CreateInstance` now creates an EGL context via surfaceless/pbuffer at init time,
  matching Rust wgpu-hal `egl.rs:846` and Windows hidden window pattern (v0.28.6).
  `EnumerateAdapters` uses the instance context to return real GPU name/vendor/version
  instead of placeholder "Unknown" values. On Wayland (no `wl_display*` at init),
  gracefully degrades — `CreateSurface` provides context later (nil guard from PR #210).

### Fixed

- **GLES: EGL surfaceless context fallback (Rust wgpu-hal egl.rs:735-758 parity)** —
  `NewContext` now checks for `EGL_KHR_surfaceless_context` or EGL 1.5+ before
  creating pbuffer. When surfaceless is available, `MakeCurrent(EGL_NO_SURFACE)`
  works without a dummy 1×1 pbuffer. Fallback to pbuffer on older drivers.
- **GLES: FFI pointer convention in context_linux.go** (PR #210, @lkmavi) —
  30+ GL calls fixed: `unsafe.Pointer(&value)` → `unsafe.Pointer(&pointer)` for
  PointerType goffi arguments. See ADR-044. Fundamental fix enabling GLES rendering
  on Linux for the first time.

## [0.29.9] - 2026-06-07

### Fixed

- **Software: Wayland SHM triple-buffer freeze — bufferBusyMap pointer fix** —
  `bufferBusyMap` stored pointer to temporary struct from `waylandCreateShmBuffer`,
  but caller did `*buf = *newBuf` (value copy into `wl.buffers[idx]`). Release
  callback set `busy=false` on the dead heap object, not on the array element —
  all 3 buffers stuck `busy=true` after 3 frames, presentation frozen. Fix: register
  in `bufferBusyMap` AFTER value copy, with pointer to `&wl.buffers[idx]`.
- **Software: Wayland SHM dispatch — roundtrip_queue instead of dispatch_queue_pending** —
  `wl_display_dispatch_queue_pending` only processes already-read events.
  Nobody reads wire data into `shmQueue` — gogpu's `read_events` runs on the
  main thread independently. Result: `dispatch_queue_pending` sees empty queue,
  release callbacks never fire. Fix: `wl_display_roundtrip_queue(display, shmQueue)`
  which does prepare_read → read_events → dispatch in one call.

## [0.29.8] - 2026-06-06

### Fixed

- **Software: Wayland queue mismatch — display wrapper pattern (gogpu#292)** —
  `obtainWlShm()` created `wl_registry` and `wl_shm` via raw `wl_display*`,
  placing them on the DEFAULT queue. gogpu dispatches only its `appQueue`
  (ADR-041) — DEFAULT queue events were never dispatched, causing proxy state
  corruption and SIGSEGV on frame 2. Fix: create a display wrapper via
  `wl_proxy_create_wrapper(display)` + `wl_proxy_set_queue(wrapper, shmQueue)`
  so all child proxies (registry, wl_shm, pool, buffer) inherit `shmQueue`.
  Uses `wl_display_roundtrip_queue` instead of `wl_display_roundtrip` to dispatch
  the correct queue. Matches Qt6 ephemeral wrapper pattern
  (`qwaylandwindow.cpp:1799-1802`). Also fixes proxy leak: registry and wl_shm
  now properly destroyed in `destroyWaylandBlitState`. Removes manual
  `wl_proxy_set_queue` on buffer proxies — queue inheritance is automatic via
  libwayland `proxy_create` (`wayland-client.c:492`).

## [0.29.7] - 2026-06-06

### Fixed

- **Software: eager Wayland wl_shm init in Configure — fix SIGSEGV (gogpu#292)** —
  `obtainWlShm()` called `wl_display_roundtrip()` on the render thread during first
  present, concurrent with the main thread's Wayland event dispatch. Two concurrent
  dispatches on the same `wl_display` corrupt proxy state → SIGSEGV at offset 0x18
  (`wl_proxy.display` field from NULL). Moved detection + wl_shm binding to
  `Configure()` on the main thread, before the event loop starts. Enterprise
  references unanimously do this during init: GLFW (`glfwInit`, `wl_init.c:568`),
  SDL3 (`SDL_Init`, `SDL_waylandvideo.c:1548`), Qt6 (`QWaylandDisplay()`,
  `qwaylanddisplay.cpp:531` — explicit comment about this exact race), winit
  (`EventLoop::new`, `event_loop/mod.rs:92`). Affects both @lkmavi (ARM64 Fedora)
  and @omer316 (x86_64 Pop!_OS) from gogpu#292.

## [0.29.6] - 2026-06-06

### Fixed

- **GLES: Fence.Signal returns error on glFenceSync failure (Rust parity)** —
  `Fence.Signal()` silently fell back to marking submissions as immediately
  complete when `glFenceSync` returned 0 (OOM). Now returns `error`, propagated
  through `Queue.Submit()`. Matches Rust wgpu-hal `fence.rs:37-52` which returns
  `Result<(), DeviceError::OutOfMemory>`.

## [0.29.5] - 2026-06-06

### Fixed

- **GLES: fence sync ordering — glFenceSync before glFlush (Rust parity)** —
  `Queue.Submit()` called `glFlush()` before `fence.Signal()` (`glFenceSync`),
  leaving the fence in an unflushed client-side buffer. `PollCompleted()` uses
  non-blocking `glGetSynciv` (no implicit flush), so the fence returned
  `GL_UNSIGNALED` indefinitely — stalling deferred resource destruction in
  headless/compute workloads. Headed rendering was unaffected (`SwapBuffers`
  provides implicit flush). Reordered to match Rust wgpu-hal `queue.rs:1915-1921`:
  `fence.Maintain` → `fence.Signal` → `glFlush`. Confirmed by ANGLE bug 6464
  (Samsung deadlock in production), virglrenderer commit `21bbc9ea` (Windows/macOS
  stalls), Mesa Gallium (internally flushes in `glFenceSync`, masking the bug on
  Linux). Affects both Windows WGL and Linux EGL paths.
- **GLES: remove redundant Maintain() from PollCompleted** — Rust wgpu-hal only
  calls `get_latest()` in the poll path (`device.rs:1564`); fence cleanup happens
  during `Submit()`. Removes double `GetLatest()` per poll cycle.

## [0.29.4] - 2026-06-06

### Fixed

- **Software: dedicated wl_event_queue for SHM buffer release dispatch** — SHM `wl_buffer`
  proxies were on Wayland default queue, but gogpu dispatches a separate app queue — release
  callbacks never fired, causing triple-buffer exhaustion after 3 frames. Fix: per-surface
  `wl_event_queue` via `wl_display_create_queue`, buffer proxies moved via `wl_proxy_set_queue`,
  `wl_display_dispatch_queue_pending` after flush processes release events. No race with main
  thread (queue is per-surface, render thread only).

## [0.29.3] - 2026-06-05

### Fixed

- **Software: Wayland SHM present (enterprise quality)** (ADR-042/043, gogpu#292) —
  `blit_wayland.go` implements Wayland-native presentation via wl_shm triple-buffered
  SHM. Auto-detects Wayland vs X11 via `WAYLAND_DISPLAY` env var. Loads
  libwayland-client.so independently. No pixel format conversion (BGRA = ARGB8888 on LE).
  Enterprise features validated against Qt6, Rust wgpu-hal, SDL3, GLFW:
  - `wl_buffer.release` listener (Qt6 `qwaylandbuffer.cpp` pattern) — compositor signals
    when buffer is safe to reuse, prevents data race on busy buffers
  - Triple-buffering (Qt6 uses up to 5) — eliminates frame skips on slow compositors
  - `PrepareVariadicCallInterface` (goffi v0.5.2+ ADR-043) — correct ARM64 AAPCS64
    variadic ABI for `wl_proxy_marshal` / `wl_proxy_marshal_constructor` (7 CIFs)
  - Cached CIFs — zero heap allocations per frame in present hot path
  - `wl_surface.damage_buffer` opcode 9 (buffer coordinates, HiDPI correct)
  - Row-based partial copy — `waylandPresentDamage` copies only damaged regions
    (1080p small damage: 332µs → 1.6µs, 208× speedup)
  - Eager `obtainWlShm` init — roundtrip removed from per-frame hot path
  - Dedicated helpers: `waylandSurfaceAttach`/`waylandSurfaceDamageBuffer`/`waylandSurfaceCommit`
- **GLES: Wayland EGL window surface (Rust wgpu-hal parity)** (ADR-042, gogpu#292) —
  `egl/wayland_egl.go` loads libwayland-egl.so for `wl_egl_window_create/destroy/resize`.
  `resource_linux.go` creates EGL window surface via wl_egl_window. EGL 1.5
  `eglCreatePlatformWindowSurface` with runtime detection + EGL 1.4 fallback (Rust wgpu-hal
  `egl.rs:1479` parity). Correct destroy order (eglDestroySurface before wl_egl_window_destroy).
- **GLES: fix compute shaders, instanced rendering, primitive topology** (Rust wgpu-hal parity) —
  Three critical bugs in `command.go` fixed: (1) storage buffers now bind as
  `GL_SHADER_STORAGE_BUFFER` instead of `GL_UNIFORM_BUFFER` — compute shaders work
  (Rust `command.rs:731-746`); (2) draw commands use pipeline topology instead of
  hardcoded `GL_TRIANGLES` — PointList/LineList/LineStrip/TriangleStrip all correct;
  (3) `glVertexAttribDivisor` called for per-instance vertex attributes — instanced
  rendering works (Rust `queue.rs:1372`). Verified: particles example renders 4096
  compute-driven particles on GLES.

## [0.29.2] - 2026-06-05

### Fixed

- **Vulkan: comprehensive VK_ERROR_SURFACE_LOST_KHR handling (Rust wgpu parity)** —
  `acquireNextImage`, `present`, and `createSwapchain` now handle
  `VK_ERROR_SURFACE_LOST_KHR` → `hal.ErrSurfaceLost` in all code paths, matching
  Rust wgpu-hal `native.rs` (acquire line 452, present line 584, create line 228).
  Added defensive `sc.handle == 0` guard in `present()`. Triggered by Wayland
  SIGSEGV investigation (gogpu#292) — two users on Intel ANV and AMD RADV confirmed
  crash in `vkQueuePresentKHR`. While the root cause is in gogpu's Wayland surface
  lifecycle (missing configure gate + thread safety), robust error handling in the
  Vulkan HAL prevents future crashes from surfacing as segfaults.

### Changed

- **deps:** goffi v0.5.2 → v0.5.3

## [0.29.1] - 2026-05-27

### Changed

- **deps:** go-webgpu/webgpu v0.5.1 → v0.5.2

## [0.29.0] - 2026-05-27

### Added

- **ADR-038: Rust backend at public API level (browser pattern)** — Triple-backend architecture via build tags. `(default)` Pure Go core→HAL, `(-tags rust)` go-webgpu/webgpu v0.5.0 → wgpu-native v29, `(js,wasm)` Browser WebGPU. 24 new `_rust.go` files with platform-specific surface creation (Windows HWND, macOS Metal, Linux X11/Wayland). Same `*wgpu.Device`, `*wgpu.Buffer`, `*wgpu.Texture` API on all backends.

### Removed

- **ADR-039: Speculative Hal* escape hatches** — Removed `HalTexture()`, `HalTextureView()`, `HalQueue()` from public API. Zero production callers across ecosystem. Browser backend already lacked them. HAL is an internal detail of the Native Go path, not part of cross-backend API.

### Changed

- **deps:** go-webgpu/webgpu v0.5.1 (direct), goffi v0.5.2, x/sys v0.45.0 (Rust backend)

## [0.28.11] - 2026-05-26

### Fixed

- **Core: eliminate intermediate trackedRefs copies in pass encoders** — Pass encoders
  now write tracked ResourceRefs directly to the parent CommandEncoder's slice, eliminating
  per-pass intermediate slices and the copy at End(). Previously each pass had its own
  `trackedRefs` slice copied to the encoder via `append()` at End(), creating abandoned
  backing arrays. Encoder pre-allocates trackedRefs with capacity 64. For Born ML (10K
  dispatches × 4 buffers): eliminates 40K pointer copies per pass + all intermediate arrays.
  Matches Rust wgpu where trackers live in the command encoder throughout recording.

## [0.28.10] - 2026-05-26

### Fixed

- **Core: pre-allocate trackedRefs slices in pass encoders** — `BeginComputePass`,
  `BeginRenderPass`, and `CreateCommandEncoder` now pre-allocate `trackedRefs` with
  capacity 64.

## [0.28.9] - 2026-05-26

### Fixed

- **Core: refcount-driven Buffer destruction via onZero (Rust Drop parity)** —
  `Buffer.Release()` now calls `ResourceRef.Drop()` instead of Phase 1
  `DestroyQueue.Defer(lastSubmissionIndex)`. The onZero callback on ResourceRef
  fires `core.Buffer.Destroy()` only when the last reference drops — either
  from explicit Release (refCount 1→0 if never encoded) or from Phase 2
  Triage after GPU completion (refCount 1→0 when tracked Clone'd refs drop).
  Previously Phase 1 used `lastSubmissionIndex` which could be stale if
  Release() was called before Submit(), allowing premature HAL destruction
  while GPU still used the buffer. Now Phase 2 Clone/Drop is the sole
  mechanism for buffer lifetime — deterministic, refcount-driven, Rust parity.

## [0.28.8] - 2026-05-26

### Fixed

- **Core: Clone buffer ResourceRefs in SetBindGroup (use-after-free prevention)** —
  `SetBindGroup` now calls `ResourceRef.Clone()` on each buffer referenced by the bind group,
  keeping buffers alive until GPU completes the submission. Previously only `BindGroup.ref` was
  Clone'd — individual buffer refs were tracked for validation only (VAL-A6), not refcounted.
  If a caller called `Buffer.Release()` before `Queue.Submit()`, the buffer could be
  HAL-destroyed while still referenced by a pending command buffer. Matches Rust wgpu
  `merge_bind_group` → `ResourceMetadata.insert(Arc<Buffer>)` pattern. Affects both
  `RenderPassEncoder.SetBindGroup` and `ComputePassEncoder.SetBindGroup`.

## [0.28.7] - 2026-05-21

### Fixed

- **Core: trigger deferred GLES enumeration in RequestAdapter** — `RequestAdapter()` now
  calls `enumerateDeferredGLES(nil)` before adapter selection. Previously, GLES adapters
  were only enumerated via `RequestAdapterWithSurface(surface)` with a non-nil surface hint.
  After gogpu LIFECYCLE Phase 2 decoupled adapter from surface, `RequestAdapter(nil)` skipped
  GLES enumeration entirely, returning "Software Renderer" instead of "Intel Iris Xe". Safe
  with nil since v0.28.6 (hidden window GL context ignores surface parameter).

## [0.28.6] - 2026-05-21

### Fixed

- **GLES: Instance-owned GL context on hidden window (Rust wgpu parity)** — GL context
  now lives on a hidden 1×1 HWND owned by Instance, surviving any user Surface destruction.
  Previously the context was tied to the user window — closing the window killed the context,
  leaving Adapter/Device/Queue with dangling references. New `AdapterContext` wraps the context
  with `sync.Mutex`-protected `MakeCurrent` switching: `Lock()` → hidden DC for resource
  creation/submit, `LockForDC()` → user DC for presentation. Surface is lightweight (no context
  ownership). Windows WGL Phase 1; Linux EGL Phase 2 planned.
  Follows Rust wgpu-hal/src/gles/wgl.rs `AdapterContext::lock()`/`lock_with_dc()` pattern.

## [0.28.5] - 2026-05-21

### Fixed

- **Metal: autorelease pool leak in Present()** — `pool.Drain()` now deferred, preventing
  ObjC autorelease pool leak on panic. Rust wgpu uses closure-scoped `autoreleasepool`.

- **Metal: explicit drawable count in Configure()** — added `setMaximumDrawableCount:3`
  matching Rust wgpu `surface.rs:176` (`maximum_frame_latency + 1`).

- **Core: indirect validation nil pointer on noop backend** (#189) — `NewIndirectValidation`
  now checks `MaxComputeWorkgroupSizeX > 0` before creating GPU resources. Noop/test backends
  skip validation gracefully. Rust wgpu checks `DownlevelFlags::INDIRECT_EXECUTION`.

## [0.28.4] - 2026-05-21

### Added

- **macOS software backend presentation** (PR #187 by @k-chimi) — windowed rendering via
  CoreGraphics (CALayer `setContents:`) and Metal (CAMetalLayer `nextDrawable` + `replaceRegion`).
  Dual-path: runtime detection selects CALayer or CAMetalLayer. Damage rects on CALayer,
  full-blit fallback on CAMetalLayer. Self-contained ObjC bindings with selector caching.
  Headless CI guard via `os.Stat` before Metal framework load. 1310 LOC. Closes #163.
  **All 3 desktop platforms now have software backend presentation** (Windows GDI, Linux X11, macOS CG+Metal).

- **GPU dispatch indirect validation** — pre-dispatch compute shader validates workgroup
  counts against `maxComputeWorkgroupsPerDimension`. Invalid counts produce `(0,0,0)`
  output, preventing GPU hang/TDR. Matches Rust wgpu-core `indirect_validation/dispatch.rs`.

### Fixed

- **GLES: GPU fence via `glFenceSync`** — replaced atomic-only fake fence (always "complete")
  with real `glFenceSync`/`glClientWaitSync`. Proper GPU completion tracking. Graceful fallback
  to atomic mode when GL sync unavailable. Matches Rust wgpu-hal `gles/fence.rs`.

- **GLES: `CopyBufferToTexture`** — was no-op stub. Now uses `GL_PIXEL_UNPACK_BUFFER` (PBO) +
  `glTexSubImage2D`. Matches Rust wgpu-hal `gles/queue.rs`.

- **GLES: `CopyTextureToTexture`** — was no-op stub. Now uses FBO attach +
  `glCopyTexSubImage2D`. Matches Rust wgpu-hal `gles/queue.rs`.

- **GLES: timestamp queries** — `CreateQuerySet` was returning `ErrTimestampsNotSupported`.
  Now creates GL query objects via `glGenQueries`, writes timestamps via `glQueryCounter`.
  Resolves via `glGetQueryObjectui64v`. Matches Rust wgpu-hal `gles/device.rs`.

- **GLES: adapter capability detection** — replaced 146 LOC of hardcoded defaults with
  real GL introspection (813 LOC): version/extension probing, 10+ WebGPU features from
  GL extensions, 30+ limits from `GL_MAX_*` queries, per-format texture capabilities,
  device type + vendor ID inference. Matches Rust wgpu-hal `gles/adapter.rs`.

- **macOS blit lint fix** — resolved 38 golangci-lint issues in `blit_darwin.go`:
  errcheck, unconvert, revive, staticcheck, unused. 0 issues on all 3 platforms.
  - Closes #163.

## [0.28.3] - 2026-05-17

### Fixed

- **Vulkan: log actual swapchain extent after creation** — diagnostic logging after
  `vkCreateSwapchainKHR` shows actual extent, image count, format, and present mode.
  Complements v0.28.2 capabilities logging to verify driver-created images match
  requested dimensions on HiDPI configurations. Closes #185.

## [0.28.2] - 2026-05-17

### Added

- **`Surface.ActualExtent()`** — returns actual swapchain dimensions after driver clamping.
  On Vulkan, the driver may clamp the requested extent to its capabilities range (common on
  X11 HiDPI where compositor reports physical pixels). Previously silent — now logged with
  `slog.Warn` when clamping occurs. All 8 backends implement the HAL interface method.
  Non-Vulkan backends return configured dimensions (no clamping). Closes #183.

## [0.28.0] - 2026-05-14

### Added

- **Browser WebGPU backend** (WASM-001) — complete browser WebGPU support via `syscall/js` →
  `navigator.gpu`. Same public API, same user code — `GOOS=js GOARCH=wasm go build` produces
  a working WASM binary. ~6500 LOC across 5 phases:
  - **Phase 1:** Instance, Adapter, Device — `navigator.gpu` access, pre-bound JS methods (Ebiten pattern)
  - **Phase 2:** Resources + Pipelines — Buffer, Texture, ShaderModule (WGSL passthrough), BindGroup,
    RenderPipeline, ComputePipeline. 97 TextureFormats + 31 VertexFormats + all WebGPU enum conversions
  - **Phase 3:** Command Recording + Submit — CommandEncoder, RenderPassEncoder (13 methods),
    ComputePassEncoder, Queue.Submit/WriteBuffer/WriteTexture with `js.CopyBytesToJS` data transfer
  - **Phase 4:** Surface/Canvas — HTMLCanvasElement + GPUCanvasContext, Configure, GetCurrentTexture,
    Present (no-op — browser auto-presents), preferred format detection
  - **Phase 5:** Buffer Mapping — MapAsync (Promise→goroutine), MappedRange with lazy copy
    (Rust OnceCell pattern), dirty write-back on Release (Rust Drop pattern)
  - Architecture: bypasses core/hal (browser validates internally), matches Rust wgpu `backend/webgpu.rs`
  - Zero external dependencies — only `syscall/js` from Go stdlib
  - 29+ enum conversion tests running on native (no WASM required)

## [0.27.5] - 2026-05-14

### Fixed

- **Vulkan: crash on destroyed texture barrier** — `TransitionTextures` passed NULL VkImage
  to `vkCmdPipelineBarrier` when a destroyed texture (handle=0) was in the barrier array,
  causing access violation (Exception 0xc0000005 at address 0x23e). Now skips invalid
  barriers with a warning log. Same fix applied to `TransitionBuffers`.
  Rust wgpu prevents this at the core layer via `Snatchable<TextureInner>` + `SnatchGuard`.
  Our fix adds defense-in-depth at three levels:
  1. **Public API** (`encoder_native.go`) — filters nil/destroyed textures before HAL
  2. **Vulkan HAL** (`hal/vulkan/command.go`) — skips barriers with handle=0
  3. **DX12 HAL** (`hal/dx12/command.go`) — skips barriers with nil raw resource

## [0.27.4] - 2026-05-13

### Fixed

- **Flaky TestThread_CallAsync on Windows CI** — replaced `time.Sleep(10ms)` with
  channel-based synchronization. Same deterministic pattern as SnatchLock fix (f940eb7).
  Verified: 100/100 passes with `-count=100`.

### Changed

- **goffi v0.5.0 → v0.5.1** — struct by-value argument passing (System V AMD64 ABI),
  9-16B struct return via XMM registers (NSPoint, CGSize — critical for Metal backend),
  callback struct arguments, CGO_ENABLED=1 support (race detector), E2E test infra.
  Contributors: @jiyeyuran (CGO), @pekim (callbacks).
- **x/sys v0.43.0 → v0.44.0** — latest platform syscall definitions.

## [0.27.3] - 2026-05-11

### Added

- **Software backend: render pass instrumentation** (FEAT-SW-009) — two-level observability:
  1. `hal.Logger().Debug()` events at BeginRenderPass, SetScissorRect, Draw, End — zero
     overhead when logger is nop (default). Enable via `GOGPU_LOG=debug`.
  2. `RenderPassStats` struct via `pass.(*software.RenderPassEncoder).Stats()` — typed
     assertions for CI e2e tests (DrawCount, HasScissor, ScissorRect, Width, Height, ColorLoadOp).

### Fixed

- **Metal: documented MsgSend void-return pattern** — `_ = MsgSend(obj, Sel("set..."))` is
  correct for void-returning ObjC selectors. objc_msgSend always returns a register-sized value
  regardless of method return type. Same pattern as Rust wgpu-hal/metal via objc msg_send! macro.

## [0.27.2] - 2026-05-10

### Added

- **DX12: timestamp queries** — `CreateQuerySet`, `DestroyQuerySet`, `ResolveQuerySet`,
  begin/end-of-pass timestamp writes. Uses `EndQuery` for timestamps (DX12 pattern, not
  begin/end pair). FFI wrappers: `EndQuery`, `ResolveQueryData`. Matches Rust wgpu-hal
  dx12 command.rs:834-887.

### Fixed

- **Vulkan: GetTimestampPeriod** returned hardcoded 1.0 — now reads
  `VkPhysicalDeviceLimits.TimestampPeriod` at device init. Previously incorrect on
  AMD/NVIDIA GPUs.
- **GLES: compute memory barriers** — `TransitionBuffers`/`TransitionTextures` were no-ops.
  Compute shader writes not guaranteed visible to subsequent draw/dispatch. Now emits
  `glMemoryBarrier` with appropriate barrier bits when transitioning from storage usage.
  Matches Rust wgpu-hal/gles command.rs:279-327.
- **Queue thread safety** — `Submit`, `WriteBuffer`, `WriteTexture`, `LastSubmissionIndex`
  serialized via `sync.Mutex`. Matches Rust wgpu-core which uses `RwLock::write()` on
  `device.fence` + `device.command_indices` during submit (queue.rs:1171-1173). Prevents
  data race on `lastSubmissionIndex` from concurrent goroutines.

## [0.27.1] - 2026-05-08

### Fixed

- **Vulkan offscreen texture trail artifacts** (BUG-WGPU-VK-007) — offscreen textures with
  `TextureBinding` usage were left in `COLOR_ATTACHMENT_OPTIMAL` layout after render pass.
  When subsequently sampled by a fragment shader, Intel CCS (Color Compression Subsystem)
  metadata was not decompressed → stale pixels → visual trails. Fix: `offscreenFinalLayout()`
  returns `IMAGE_LAYOUT_GENERAL` for mixed-usage textures (render + sample), matching Rust
  wgpu `derive_image_layout()` behavior.

- **Vulkan MSAA resolve target stale pixels** (BUG-WGPU-MSAA-RESOLVE-001) — resolve
  attachment had `LoadOp=DONT_CARE`, leaving uncovered pixels with previous frame content
  (trail artifacts). Fix: `LoadOp=CLEAR` with MSAA clear color, matching Rust wgpu.
  Only Vulkan affected — DX12/GLES/Metal/Software already resolve all pixels.
- **Software: persistent stencil buffer** (BUG-SW-005) — stencil buffer was recreated per
  Draw() call, losing stencil writes from previous draws within the same render pass. On GPU
  the stencil buffer is the depth/stencil attachment texture — persistent for the entire pass.
  Fix: create once at BeginRenderPass, reuse for all Draw() calls. Enables stencil-based
  clipping (gg clip_demo rounded rect clip).

### Added

- **Software: OpTypeMatrix in SPIR-V interpreter** (BUG-SW-003) — `mat4x4<f32>` uniform
  support. Enables textured_quad shader execution (ortho projection matrix). Required for
  offscreen texture compositing on software backend.
- **Software: SamplerBinding in CreateBindGroup** (BUG-SW-004) — sampler resources now
  registered and wired into SPIR-V ExecutionContext for correct texture filtering.
- **Damage rect pixel-level tests** — 29 tests + 3 benchmarks: partial blit correctness,
  BGRA byte order, rect clipping, integration with multiple Present calls.

### Dependencies

- **naga** v0.17.11 → **v0.17.13** — DXIL PHI ordering fix, ARCH-001 internal packages,
  ~60% test coverage, 13 panics→errors, public API real types.

## [0.27.0] - 2026-05-06

### Added

- **Software backend: full SPIR-V interpreter** (FEAT-SW-004) — CPU interpreter for SPIR-V
  shaders. Designed for **shader debugging, CI/CD testing, and GPU-less fallback** — not for
  production rendering (interpreted, ~100× slower than JIT). ~10K LOC, 370+ tests, 84%
  coverage. Seven phases:
  - **Phase 1**: Basic vertex/fragment (triangle renders red)
  - **Phase 2**: Uniform/storage buffers, vector/matrix ops
  - **Phase 3**: Texture sampling (nearest, bilinear, 3 wrap modes)
  - **Phase 4**: GLSL.std.450 math intrinsics (30+ functions)
  - **Phase 5**: Control flow (loops, phi nodes, function calls, switch)
  - **Phase 6**: Compute shaders (dispatch, atomics, workgroup shared memory)
  - **Phase 7**: Shader debugger (DebugContext, breakpoints, JSON trace, zero overhead)
- **Software compute HAL integration** — `CreateComputePipeline` + `ComputePassEncoder.Dispatch`
  execute SPIR-V compute shaders via interpreter. Naga WGSL→SPIR-V compilation in
  `CreateShaderModule`. Full integration with storage buffers.
- **Per-pixel SPIR-V fragment shader** — `DrawTrianglesWithFragmentShader` in raster pipeline.
  Executes fragment shader per-pixel with interpolated `@location` inputs from vertex outputs.
- **Instanced rendering + TriangleStrip** on software backend — instance-rate vertex buffers,
  `@builtin(vertex_index)` + `@builtin(instance_index)`, alternating winding.
- **Software-test example** — `examples/software-test/` end-to-end compute verification.

### Changed

- **SPIR-V interpreter performance** — 3× faster, 75% less memory. Slice-based values
  (replaced `map[uint32]Value`), Pointer pool, optimized compositeConstruct.
  Vertex: 18→8 allocs (-56%), 2848→712 B (-75%). Fragment: 11→4 allocs (-64%).

### Fixed

- **RGBA→BGRA pixel order** — unified `writeRasterToTarget` helper for all draw paths
  (SPIR-V, vertex buffer, fragment shader). Framebuffer is BGRA for GDI/X11.
- **OpAccessChain on function-local composites** — SubPointer type ensures struct member
  writes propagate to parent variable (was creating disconnected copies).
- **Struct byte size calculation** — uses MemberDecorate Offset instead of naive fallback
  (wrong stride caused storage buffer corruption for RuntimeArray elements).
- **zeroValueForVar for TypeStruct** — creates zero-initialized Array with per-member
  recursion (was returning Uint32(0), breaking struct navigation).
- **All 71 lint warnings resolved** — 0 issues on Windows, Linux, macOS.
- **Flaky TestSnatchLock_ReadWriteExclusion** — replaced `time.Sleep(10ms)` with channel-based
  synchronization. Was failing intermittently on Windows CI (goroutine scheduler too slow for
  10ms deadline). Now deterministic — 100/100 passes.

### Changed

- **Tagged union Value** — SPIR-V interpreter values replaced from `any` (interface boxing,
  heap alloc per scalar) to 48-byte tagged struct with inline F[4]float32 + U[4]uint32.
  Fragment shader: 4→3 allocs (-25%), 490→438 ns (-11%).
- **Fullscreen blit priority** (ADR-020) — `executeFullscreenBlit` (memcpy) checked before
  `executeSPIRVDraw` (interpreted). 60 FPS vs 0.65 FPS for textured quad blit.

### Dependencies

- **naga** v0.17.10 → **v0.17.11** — fix #170 (SIGSEGV → error for `dot(v)` wrong arg count),
  BUG-DXIL-041 (fine.wgsl 100% valid), lint hardening. gg production: 61/61 DXIL valid.

## [0.26.12] - 2026-05-01

### Added

- **Test coverage boost** (COV-004) — 8 new test files, ~160 test functions:
  - `core/error_test.go` — 10 error types: all Kind variants, Unwrap/errors.Is/errors.As chains
  - `core/buffer_mapping_test.go` — MapWaiter lifecycle, BeginMap states, concurrent Wait
  - `core/device_poll_test.go` — deviceMapTracker, PollMaps, submission resolution
  - Root package: device lifecycle, encoder tracking, mapping state machine, pipeline accessors,
    wrap.go HAL constructors, fence CRUD, resource Release idempotency
  - core/ coverage: 73.9% → 85.5%, root package: 69.1% → 78.4%

### Fixed

- **Metal: entry point name resolution** (#168, PR #167 by @k-chimi) — naga MSL renames
  reserved words (`main` → `main_`), but the Metal HAL used the original name to look up
  functions in MTLLibrary. Now stores `TranslationInfo.EntryPointNames` from naga compile
  and uses the translated name at pipeline creation. Applies to vertex, fragment, and compute.
- **Codecov ignore patterns** — `hal/**/*` format did not exclude GPU backends from coverage
  calculation. Changed to `hal/` (matching gogpu pattern). Badge now reflects testable code only.

### Dependencies

- **naga** v0.17.8 → **v0.17.10**

## [0.26.11] - 2026-04-30

### Fixed

- **DX12: DispatchIndirect, DrawIndirect, DrawIndexedIndirect** (BUG-DX12-012) — all three
  were no-op stubs. Implemented via `ID3D12GraphicsCommandList::ExecuteIndirect` with
  pre-created `ID3D12CommandSignature` objects (Rust wgpu-hal pattern). Three command
  signatures created at device init: dispatch (12B stride), draw (16B), draw indexed (20B).
  DX12 was the only GPU backend with stub indirect methods — now all 4 GPU backends
  (Vulkan, Metal, GLES, DX12) have full indirect dispatch/draw support.

## [0.26.10] - 2026-04-30

### Added

- **Validation Phase B — correctness checks** (5 P1 checks, full Rust wgpu-core parity):
  - **VAL-B1:** CreateBindGroup `MinBindingSize` early check — rejects buffer smaller than
    layout-declared minimum at bind group creation (not deferred to draw time)
  - **VAL-B2:** DrawIndexed index buffer format mismatch — validates format matches pipeline's
    `StripIndexFormat` for strip topologies
  - **VAL-B3:** Indirect buffer validation — `INDIRECT` usage check, 4-byte offset alignment,
    and buffer overrun bounds check (DrawIndirect 16B, DrawIndexedIndirect 20B,
    DispatchIndirect 12B)
  - **VAL-B4:** Depth/stencil format aspect granularity — `hasDepthAspect`/`hasStencilAspect`
    helpers, rejects depth-only format with stencil ops or stencil-only with depth ops
  - **VAL-B5:** BindGroup destruction tracking at Queue.Submit — tracks bind group references
    during encoding, validates not destroyed at submit time

- 7 new sentinel errors: `ErrDrawIndexFormatMismatch`, `ErrDrawIndirectBufferUsage`,
  `ErrDrawIndirectOffsetAlignment`, `ErrDrawIndirectBufferOverrun`,
  `ErrDispatchIndirectBufferUsage`, `ErrDispatchIndirectOffsetAlignment`,
  `ErrDispatchIndirectBufferOverrun`, `ErrSubmitBindGroupDestroyed`

## [0.26.8] - 2026-04-26

### Fixed

- **Vulkan: buffer mapping spec compliance** (BUG-VK-009) — 6 fixes from Rust wgpu-hal audit:
  1. **CopyDst buffers no longer force host-visible memory** — only MapRead/MapWrite/MappedAtCreation
     get HOST_ACCESS. CopyDst stays DEVICE_LOCAL (Rust parity). Fixes wrong memory type selection.
  2. **nonCoherentAtomSize alignment** for InvalidateMappedMemoryRanges/FlushMappedMemoryRanges.
     Offset aligned down, size aligned up. Fixes Vulkan spec violation on non-Intel GPUs.
  3. **InvalidateMappedMemoryRanges return value checked** — was silently ignored (`_ =`).
  4. **mappedMemory cache invalidated on vkFreeMemory** — prevents use-after-free via
     VkDeviceMemory handle recycling. Allocator notifies Device via onFreeCallback.
  5. **Conditional invalidation** — skip for HOST_COHERENT memory (Intel, most desktop GPUs).
     `BufferMapping.IsCoherent` now reports actual coherency from memory type properties.
  6. **Diagnostic logging** in MapBuffer — slog.Debug with pointer chain for debugging.

## [0.26.7] - 2026-04-26

### Added

- **DX12: buffer state tracking** (BUG-DX12-012) — per-buffer `D3D12_RESOURCE_STATES`
  tracking with automatic transition barriers before copy commands. Storage buffers
  marked `UNORDERED_ACCESS` after compute dispatch. Implements DX12 implicit promotion
  rules. Follows Rust wgpu-core `BufferTracker` pattern. 11 tests, 27+ test cases.
- **Pipeline overridable constants passthrough** (FEAT-COMPUTE-001) — `Constants
  map[string]float64` now flows from public API through HAL to all backends.
  Backend-specific implementation (VkSpecializationInfo, MTLFunctionConstantValues)
  tracked as TODOs.
- **Zero-initialize workgroup memory** (FEAT-COMPUTE-002) — `ZeroInitializeWorkgroupMemory`
  field added to compute pipeline descriptor. Defaults to `true` per WebGPU spec.
  `*bool` in public API (nil = true), plain `bool` at HAL boundary.

## [0.26.5] - 2026-04-26

### Added

- **Public API: `CommandEncoder.CopyTextureToTexture`** — WebGPU spec
  `GPUCommandEncoder.copyTextureToTexture()`. DMA hardware copy between textures with
  sub-region support (Origin + Size). Uses Copy engine, not 3D engine — significantly
  cheaper than render pass blit. Enables dirty-region-only present path for UI frameworks.
  Implemented in all 6 HAL backends, now exposed on public API.
- `TextureCopy` descriptor type for texture-to-texture copy regions.

## [0.26.6] - 2026-04-26

### Added

- **Compute dispatch memory barriers** (VAL-008) — automatic compute→compute memory barrier
  after every `Dispatch` and `DispatchIndirect` across all GPU backends. Prevents silent
  data corruption when consecutive dispatches share storage buffers. Vulkan:
  `vkCmdPipelineBarrier`, DX12: global UAV barrier, Metal: `memoryBarrierWithScope:`, GLES:
  already had per-dispatch barriers. Matches Rust wgpu-core `flush_bindings` pattern.
- **Dispatch workgroup count validation** (VAL-009) — `Dispatch(x, y, z)` checks each
  dimension against `MaxComputeWorkgroupsPerDimension`. Returns clean error instead of
  driver crash. `(0, 0, 0)` allowed as no-op per WebGPU spec.
- **CreateComputePipeline workgroup_size validation** (VAL-010) — validates each dimension
  against `MaxComputeWorkgroupSizeX/Y/Z` and total invocations against
  `MaxComputeInvocationsPerWorkgroup`. Rejects workgroup_size containing 0.

## [0.26.4] - 2026-04-25

### Fixed

- **Vulkan: missing PRESENT_SRC_KHR layout transition** (BUG-WGPU-VK-006) — swapchain image
  presented in `VK_IMAGE_LAYOUT_UNDEFINED` when render pass didn't directly target it (blit-only,
  resolve, offscreen paths) → validation error VUID-VkPresentInfoKHR-pImageIndices-01430 → flickering.
  Fix: track swapchain image layout per-image, insert explicit pipeline barrier before
  `vkQueuePresentKHR` when layout ≠ PRESENT_SRC_KHR. Fence-synchronized barrier pool prevents
  `vkResetCommandPool` on pending command buffers (VUID-vkResetCommandPool-commandPool-00040).
  Zero overhead in common case (render pass sets finalLayout). ADR-020.

## [0.26.3] - 2026-04-25

### Fixed

- **Vulkan: offscreen submit hijacks swapchain semaphores** (BUG-WGPU-VK-005) — when two GPU
  submits occur per frame (offscreen RepaintBoundary + compositor), the first submit consumed
  acquire/present semaphores meant for the compositor → race condition → flickering. Fix:
  `Queue.SetSwapchainSuppressed(bool)` temporarily disables semaphore binding for offscreen
  submits. Follows VK-004 precedent (`WriteTexture` save/restore pattern). ADR-019.

## [0.26.2] - 2026-04-25

### Fixed

- **Automatic Buffer/BindGroup cleanup via `runtime.AddCleanup`** (BUG-WGPU-RESOURCE-LIFECYCLE-001) —
  per-frame resources that are not explicitly Released are now automatically scheduled for deferred
  destruction when collected by GC. Prevents resource leaks (120 buffers/sec) that caused stuttering
  on Intel Iris Xe. Matches Rust wgpu `Arc<T>` + `Drop` pattern and gogpu `Texture` `AddCleanup` pattern.
  Leak detection: `slog.Warn` when GC releases a forgotten resource. Explicit `Release()` still preferred
  and cancels the cleanup (no double-free). ADR-018.

- **Interior pointer bug in `released` field** — changed `Buffer.released` and `BindGroup.released`
  from embedded `atomic.Bool` to heap-allocated `*atomic.Bool`. The embedded value created an interior
  pointer in the cleanup ref, preventing GC from ever collecting the object.

### Changed

- **Zero-allocation WriteBuffer batching** — pre-allocate `[1]hal.BufferCopy` in `pendingWrites`
  struct to avoid heap escape through `hal.CommandEncoder` interface method call. Stack-allocate
  `[8]hal.BufferBarrier` for flush barriers. Batching path: 43 B/op → 19 B/op, 1 alloc → **0 allocs**.
  All PendingWrites hot paths now 0 allocs/op.

## [0.26.1] - 2026-04-25

### Added

- **Vulkan: damage-aware present via `VK_KHR_incremental_present`** — chains
  `VkPresentRegionsKHR` into `VkPresentInfoKHR.pNext` when damage rects provided.
  Extension probed at adapter enumeration; graceful fallback when unavailable.
- **DX12: damage-aware present via `IDXGISwapChain1::Present1`** — passes
  `DXGI_PRESENT_PARAMETERS.pDirtyRects` to DWM compositor. Requires opt-in
  `EnableDamagePresent: true` in `SurfaceConfiguration` (selects `FLIP_SEQUENTIAL`).
  Triple guard: damage rects + FLIP_SEQUENTIAL + no tearing. Falls back to `Present()`.
- **GLES: damage-aware present via `eglSwapBuffersWithDamageKHR`** (Linux only) —
  probes extension at init, Y-flips coordinates (EGL bottom-left → WebGPU top-left).
  Falls back to `eglSwapBuffers` when extension unavailable. WGL (Windows) unchanged.
- `hal.SurfaceConfiguration.EnableDamagePresent` — opt-in flag for DX12 `FLIP_SEQUENTIAL`.
- Zero allocations maintained: stack arrays `[8]vk.RectLayerKHR`, `[8]dxgi.RECT`,
  `[32]int32` for ≤8 damage rects across all backends.

## [0.26.0] - 2026-04-25

### Added

- **Damage-aware surface presentation** (#150) — first WebGPU implementation with compositor
  damage hints. `Surface.PresentWithDamage(texture, rects)` passes dirty rectangles to the
  display compositor (DWM, Wayland), allowing it to skip recompositing unchanged pixels.
  `Present()` remains unchanged — calls `PresentWithDamage(nil)` internally.
  - **Software backend:** partial `BitBlt` (Windows) and `XPutImage` (Linux) per damage rect
  - **All GPU backends:** accept damage rects parameter (Vulkan/DX12/GLES implementation in
    future phases — currently pass through to standard present)
  - **Zero allocations:** 0 B/op for nil path (identical to old Present), 0 B/op for ≤8 rects
    (stack-allocated platform struct conversion)
  - Coordinates: physical pixels, top-left origin (`image.Rectangle`)
  - Neither Rust wgpu, Dawn, nor wgpu-native support this feature

## [0.25.7] - 2026-04-24

### Fixed

- **v0.25.6 retag fix** — v0.25.6 was incorrectly retagged after Go module proxy cached the
  original. This release contains the correct code with all pool reset fixes.

## [0.25.6] - 2026-04-24

### Changed

- **Vulkan: command buffer free list architecture** (VK-CMD-001) — replaced single-CB-per-encoder
  with industry-standard free list pattern. Each `CommandEncoder` owns a pool of pre-allocated
  command buffers (batch 16, matching Rust `ALLOCATION_GRANULARITY`). `BeginEncoding` pops from
  free list, `EndEncoding` returns handle to caller, `ResetAll` recycles via `vkResetCommandPool`.
  Enterprise parity: Khronos, NVIDIA, ARM, Mesa, Rust wgpu-hal.

### Fixed

- **Vulkan: `recyclePool` now calls `vkResetCommandPool`** before returning pool to free list.
  Without this, recycled pools had CBs in executable state, causing validation errors on reuse.
- **`returnEncoderToPool` calls `ResetAll`** before release — ensures command pool is reset when
  encoder is returned on error/discard path. Matches Rust `InnerCommandEncoder::drop`
  (`command/mod.rs:726-738`).

### Dependencies

- **naga** v0.17.5 → **v0.17.6**

## [0.25.5] - 2026-04-23

### Changed

- **WASM platform split** (WASM-001 Phase 0) — root package files split into
  `_native.go` / `_browser.go` variants with build tags. Browser stubs compile for
  `GOOS=js GOARCH=wasm` but panic at runtime (Phase 1+ adds real implementations).
  All `core/`, `hal/`, and `internal/` directories excluded from WASM build via
  `//go:build !(js && wasm)`. Native path unchanged — zero behavior differences.
  304 files touched, pure structural refactoring.

## [0.25.4] - 2026-04-23

### Added

- **Late buffer binding size validation** (VAL-006) — WebGPU spec compliance: when
  `MinBindingSize = 0`, buffer sizes are validated at draw/dispatch time against shader
  requirements. Full Rust wgpu-core parity: naga IR stored on ShaderModule, `LateSizedBufferGroup`
  on pipelines, `LateBufferBindingInfo` on bind groups, order-independent binder tracking.
  12 new tests.
- **Vulkan relay semaphores** (VK-SYNC-001) — two alternating binary VkSemaphores chain
  consecutive `vkQueueSubmit` calls for GPU-side execution ordering. Fixes undefined behavior
  in WriteTexture staging→draw path. Mesa ANV bug #5508 workaround. Rust wgpu-hal parity.

### Dependencies

- **naga** v0.17.4 → **v0.17.5** — `ir.TypeSize()` for buffer size reflection (VAL-006)

## [0.26.9] - 2026-04-30

### Added

- **WebGPU validation Phase A — crash prevention** (ADR-VALIDATION-PHASES) — 18 P0 checks
  matching Rust wgpu-core, preventing GPU crashes from invalid API usage:

  **Queue.WriteBuffer bounds** (VAL-A1):
  - Buffer not mapped, COPY_DST usage required, offset/size 4-byte alignment, bounds check

  **CreateBindGroup buffer validation** (VAL-A2):
  - Buffer usage matches binding type (UNIFORM/STORAGE), offset alignment
    (minUniformBufferOffsetAlignment/minStorageBufferOffsetAlignment), binding size limits,
    offset+size bounds, zero-size rejection, storage 4-byte alignment

  **Draw-time state validation** (VAL-A3):
  - 12 typed sentinel errors with `errors.Is()` support: `ErrDrawMissingPipeline`,
    `ErrDrawMissingBindGroup`, `ErrDrawIncompatibleBindGroup`, `ErrDrawMissingVertexBuffer`,
    `ErrDrawMissingIndexBuffer`, `ErrDrawMissingBlendConstant`, `ErrDrawLateBufferTooSmall`,
    `ErrDispatchMissingPipeline`, `ErrDispatchMissingBindGroup`,
    `ErrDispatchIncompatibleBindGroup`, `ErrDispatchLateBufferTooSmall`,
    `ErrDispatchWorkgroupCountExceeded`
  - `EncoderStateError.Unwrap()` — error chain preserved through Finish()

  **CreatePipelineLayout validation** (VAL-A4):
  - Bind group layout count vs `MaxBindGroups` limit

  **Format type guards** (VAL-A5):
  - Color target must be color format (not depth/stencil)
  - Depth/stencil attachment must be depth/stencil format (not color)

  **Queue.Submit resource validation** (VAL-A6):
  - Referenced buffers not destroyed, not mapped
  - Referenced textures not destroyed
  - Double-submit prevention
  - Resource tracking during encoding (SetBindGroup, SetVertexBuffer, SetIndexBuffer, etc.)

- `CreatePipelineLayoutError` typed error with `errors.As()` support
- `CreateBindGroupError` extended with 6 buffer validation error kinds
- `CreateRenderPipelineError` extended with color/depth format guard error kinds

### Dependencies

- **naga** v0.17.6 → **v0.17.8**

### Research

- **Validation Gap Analysis** — 121-check comparison vs Rust wgpu-core. Coverage: 22% → ~37% after Phase A.
- **Validation Phases ADR** — phased implementation plan (A: crash prevention, B: correctness, C: spec compliance)

## [0.25.4] - 2026-04-23

### Fixed

- **Vulkan: GetTimestampPeriod returned hardcoded 1.0** — now reads
  `VkPhysicalDeviceLimits.TimestampPeriod` from the physical device at init.
  Previously all timestamp durations were incorrect on AMD/NVIDIA GPUs
  (Intel typically has period=1.0, but others vary).

## [0.25.3] - 2026-04-23

### Fixed

- **SIGSEGV on large Queue.WriteBuffer** (#142) — `copyToMappedMemory` crashed when writing
  data larger than `maxMemoryAllocationSize` (e.g., 544MB on Lavapipe with 256MB limit).
  Root cause: `vkAllocateMemory` silently fails on oversized requests; the staging belt then
  wrote past the valid mapped region. Four fixes applied:
  1. **Query and enforce `maxMemoryAllocationSize`** (Vulkan 1.1 core) — allocator rejects
     allocations exceeding the driver limit with `ErrAllocationTooLarge`
  2. **Chunk large writes** — staging belt caps individual staging buffers at 64MB (Rust wgpu
     parity: `1 << 26`), automatically splits larger writes into multiple CopyBufferToBuffer
  3. **MappedPtr null check** — `ensureMemoryMapped` returns error if `vkMapMemory` returns null
  4. **MappedSize bounds check** — `WriteBuffer` verifies `offset + len(data) <= MappedSize`
     before `copyToMappedMemory`, turning SIGSEGV into a clear error message

### Added

- `hal.MaxStagingBufferSizer` optional interface — backends can advertise their maximum
  staging buffer size. Vulkan returns `min(64MB, maxMemoryAllocationSize)`. Non-implementing
  backends default to 64MB.
- `memory.ErrAllocationTooLarge` sentinel error for allocations exceeding device limits.
- `MemoryBlock.MappedSize` field for bounds checking mapped memory access.

## [0.25.2] - 2026-04-21

### Dependencies

- **gputypes** v0.4.0 → **v0.5.0** — PrimitiveState zero value = WebGPU spec default (breaking
  enum renumber in gputypes). Go zero-init now produces correct defaults without explicit field
  assignment. Aligns with gpucontext v0.13.0.

## [0.25.1] - 2026-04-21

### Added

- **Software backend: Linux X11 windowed presentation** — `blitFramebufferToWindow` via
  `XPutImage` (Skia enterprise pattern). Lazy-loads libX11.so via goffi on first blit.
  Constructs XImage on stack pointing to BGRA framebuffer — no pixel format conversion
  needed (BGRA = X11 ZPixmap LSBFirst on little-endian). Graceful fallback: if libX11 is
  unavailable (headless CI), blit silently no-ops.

### Changed

- **Software Surface: store display handle** — `CreateSurface(display, window)` now stores
  both handles. Required for X11 `XPutImage` which needs Display* in addition to Window ID.

## [0.25.0] - 2026-04-21

### Added

- **WebGPU-compliant Buffer mapping API** (FEAT-WGPU-MAPPING-001) — `Buffer.Map(ctx)`,
  `Buffer.MapAsync`, `Buffer.MappedRange`, `Buffer.Unmap`, `Buffer.MapState`, and
  `Device.Poll(PollType)`. Follows WebGPU spec §5.3 with a Go-idiomatic dual-layer design:
  a primary blocking path driven by `context.Context` (the 95% path) and an async escape
  hatch (`MapAsync` + `MapPending` + `Device.Poll(PollPoll)`) for game loops and event-driven
  renderers. Both layers are zero-allocation in steady state (benchmarked: `0 B/op, 0 allocs/op`
  on both `BenchmarkBufferMapReadPrimary` and `BenchmarkBufferMapAsyncEscapeHatch`).

  Example — primary blocking path (matches `database/sql` idiom):
  ```go
  if err := buf.Map(ctx, wgpu.MapModeRead, 0, size); err != nil { return err }
  defer buf.Unmap()
  rng, _ := buf.MappedRange(0, size)
  data := rng.Bytes()
  ```

  Example — async escape hatch (for frame-budgeted readback):
  ```go
  pending, _ := buf.MapAsync(wgpu.MapModeRead, 0, size)
  // ... continue rendering other frames ...
  device.Poll(wgpu.PollPoll)
  if ready, _ := pending.Status(); ready {
      rng, _ := buf.MappedRange(0, size)
      handle(rng.Bytes())
      buf.Unmap()
  }
  ```

  Typed error taxonomy: `ErrMapAlignment`, `ErrMapAlreadyPending`, `ErrMapAlreadyMapped`,
  `ErrMapNotMapped`, `ErrMapRangeOverlap`, `ErrMapRangeOverflow`, `ErrMapRangeDetached`,
  `ErrMapInvalidMode`, `ErrMapCanceled`, `ErrBufferDestroyed`, `ErrMapDeviceLost` — all usable
  with `errors.Is`.

  Core state machine mirrors Rust wgpu-core `BufferMapState` +
  `LifetimeTracker::triage_submissions` (`wgpu-core/src/device/life.rs:319`). A per-device
  `pendingMaps` map tracks which buffers are waiting on which submission index; `Device.Poll`
  drains completed submissions and issues the HAL `MapBuffer` call. `Queue.Submit` auto-polls
  at its tail (matching Rust `queue.rs:1429-1431`) so beginner code paths never have to call
  `Device.Poll` explicitly.

  Safety (all CVE classes from the WebGPU real-world history are mitigated):
  - **Destroy during pending map** (CVE-2026-5281 Dawn UAF pattern) → state transitions to
    `BufferMapStateDestroyed` under the buffer mutex; Poll triage checks it before calling HAL.
  - **Unmap during pending map** → `ErrMapCanceled` signalled to waiter.
  - **Overlapping MappedRange** → `ErrMapRangeOverlap` (spec §5.3.4).
  - **UAF after Unmap** → per-buffer atomic generation counter; stale `MappedRange.Bytes()`
    returns nil rather than exposing freed memory.
  - **Alignment** → WebGPU `MAP_ALIGNMENT=8`, size multiple of 4, checked synchronously.
  - **Concurrent Device.Poll** → safe (mutex-protected `pendingMaps`, short critical section
    dropped around each HAL call).
- HAL interface now exposes `Device.MapBuffer(buf, offset, size) (BufferMapping, error)` and
  `Device.UnmapBuffer(buf)`. All 6 backends (DX12, Vulkan, Metal, GLES, software, noop)
  implement them. DX12 persists mapped pointers across calls; Vulkan returns the cached
  `VkDeviceMemory` map pointer; Metal calls `MTLBuffer.contents()`; GLES uses a CPU shadow
  slice plus `glMapBuffer` fallback; software returns a slice pointer; noop reuses its
  in-memory backing storage.

- **GLES: swapchain offscreen FBO + Present Y-flip blit** (BUG-GLES-YFLIP-001) — added the
  missing swapchain FBO architecture matching Rust wgpu-hal/gles. Previously, non-MSAA
  render-to-surface paths rendered upside-down because GLES Y-axis is inverted vs WebGPU.
  Now all GLES rendering goes through an offscreen FBO with a Y-flipping blit at Present time.
- **DX12: in-process DXIL validation + BindingMap plumbing** — naga IR → DXIL direct
  compilation pipeline with register binding remapping matching the root signature layout.
  Enables `GOGPU_DX12_DXIL=1` for compute and graphics pipelines.
- **DX12: sampler heap plumbing for DXIL** (BUG-DXIL-028) — forward `SamplerBufferBindingMap`
  and `SamplerHeapTargets` from HLSL options to DXIL options so texture/sampler pipelines
  match the root signature. Without this, any DXIL shader using textures/samplers got
  `E_INVALIDARG` from `CreateGraphicsPipelineState`.
- **DX12: pipeline error logging** — `CreateGraphicsPipelineState` and
  `CreateComputePipelineState` failures now log via `slog.Error` with pipeline label,
  entry points, and HRESULT. Previously errors were silently swallowed because
  `hal.Logger()` defaults to nop.
- **DX12: headless triangle example** — `examples/triangle-headless` for DXIL debugging
  with `GOGPU_DX12_DXIL_OVERRIDE_VS` / `GOGPU_DX12_DXIL_OVERRIDE_PS` env-var hooks.
- **DX12: ID3D12InfoQueue.GetMessage** now accepts `S_FALSE` on size query (was incorrectly
  treated as error).

### Fixed

- **DX12 compute readback data race** — the removed `Queue.ReadBuffer` mapped the staging
  buffer before the GPU finished the `CopyBufferToBuffer`, so `compute-copy`/`compute-sum`
  returned all zeros on DX12. The new state-machine-driven mapping path waits on the
  submission fence via `Device.Poll` before calling HAL `MapBuffer`, fixing the race at the
  root. Verified: `GOGPU_GRAPHICS_API=dx12 go run ./examples/compute-copy` returns 1024/1024
  matches; `compute-sum` CPU sum matches GPU sum.

### Removed (breaking)

- `Queue.ReadBuffer` removed from both the public `wgpu.Queue` API and the `hal.Queue`
  interface; all 6 backends dropped their `ReadBuffer` implementation. Callers migrate to
  the WebGPU spec-compliant `Buffer.Map(ctx, wgpu.MapModeRead, 0, size) + MappedRange + Unmap`
  flow.

  Migration — before:
  ```go
  data := make([]byte, size)
  queue.ReadBuffer(buf, 0, data)
  ```

  Migration — after:
  ```go
  if err := buf.Map(ctx, wgpu.MapModeRead, 0, size); err != nil { return err }
  defer buf.Unmap()
  rng, _ := buf.MappedRange(0, size)
  copy(data, rng.Bytes())
  ```

  `Queue.WriteBuffer` is **kept** — it is legitimate `GPUQueue.writeBuffer` from the WebGPU
  spec and is distinct from mapping.

- All three in-repo examples (`compute-copy`, `compute-sum`, `compute-particles`) migrated
  to the new API. Downstream repos (`gogpu/gg`, `gogpu/gogpu`, `gogpu/ui`, `gogpu/g3d`) have
  separate migration tasks in their kanban.

### Dependencies

- **naga** v0.17.3 → **v0.17.4** — DXIL full rendering (55 commits: DCE pass, inline pass,
  mem2reg, phi promotion, sampler heap config, CBV struct layout, register packing).
  First Pure Go DXIL generator that renders full 2D applications (text, SDF shapes, widgets).

## [0.24.7] - 2026-04-11

### Fixed

- **Software backend: DWM freeze after window resize** — replaced `GetDC` + `StretchDIBits`
  (raw pixel pointer) with `CreateDIBSection` + `BitBlt` (GDI-managed bitmap). The old approach
  caused DWM compositor to stop updating the window after resize because DWM does not track
  raw GDI paints from non-UI threads. The new approach follows the SDL3/Qt6 enterprise pattern:
  a DIB section is created at `Configure` time, the render pipeline writes directly into its
  pixel buffer (zero-copy), and `Present` does `BitBlt` from the memory DC. (#133)

### Changed

- **Software backend: skip redundant clear for fullscreen blit** — `applyClear` is no longer
  called before `executeFullscreenBlit` since the blit overwrites every pixel. Saves ~18% CPU
  at fullscreen resolution.
- **Software backend: optimized scaled blit** — pre-computed column map eliminates per-pixel
  multiply+divide; row deduplication skips ~50% of pixel loops when upscaling during resize.
- **Software backend: format-aware Clear** — `Texture.Clear` now writes bytes in the texture's
  native format (BGRA for BGRA textures), fixing wrong colors in clear-only frames.
- **Software backend: proper WriteTexture** — respects `dst.Origin`, `layout.BytesPerRow`,
  `layout.Offset`, and `size` for correct partial texture updates.

### Dependencies

- **naga** v0.17.1 → **v0.17.3** — SPIR-V OpIMul→OpVectorTimesScalar fix, DXIL hardening
- **x/sys** v0.42.0 → **v0.43.0**

## [0.24.6] - 2026-04-08

### Added

- **Metal: depth texture support in render pass** — `DepthStencil` descriptor now applied on Metal:
  depth attachment pixel format, `MTLDepthStencilState` with compare function and write enable,
  depth bias parameters. Set on render encoder via `setDepthStencilState:` / `setDepthBias:slopeScale:clamp:`.
  (PR #136 by @jdbann)

### Changed

- **naga** v0.17.0 → **v0.17.1** — SPIR-V Workgroup ArrayStride fix (text invisible on Adreno Vulkan)

## [0.24.5] - 2026-04-08

### Fixed

- **Metal: cull mode and front face winding** — `RenderPipelineDescriptor.Primitive.CullMode`
  and `FrontFace` were not applied on Metal. Now stored in `RenderPipeline` and set on the
  render encoder via `setCullMode:` / `setFrontFacingWinding:` at `SetPipeline` time.
  (PR #132 by @jdbann)

## [0.24.4] - 2026-04-08

### Added

#### Software Backend — Enterprise Windowed Rendering

- **Present() auto-blits framebuffer via GDI** — Same pattern as `vkQueuePresentKHR`
  (Vulkan), `presentDrawable` (Metal), `swapChain.Present` (DX12). Framebuffer is
  BGRA after `executeFullscreenBlit` swizzle — passed directly to GDI `StretchDIBits`,
  zero conversion needed. Headless (hwnd=0) remains no-op. gogpu calls `Present()`
  identically for all backends — no backend-specific knowledge required.

- **Core routing for software surface** — `ensureHALSurface` auto-swaps HAL surface
  when device backend differs from initially created one. `halInstanceMap` for
  backend-to-instance lookup. `FilterBackendsByMask` includes software as fallback
  for all masks; `RequestAdapter` prefers GPU, software only if no GPU or
  `ForceFallbackAdapter` set.

- **allbackends registers software** instead of noop — software backend is production
  fallback, noop is testing-only.

- **GetFramebuffer BGRA→RGBA normalization** — callers always receive RGBA for
  consistent readback API regardless of surface format.

- **Software triangle example** — `cmd/sw-triangle` renders red triangle on blue
  background using CPU rasterizer + GDI blit. ~30 FPS at 800×600.

- **Float32x3 vertex color support** — `hasVertexColors` recognizes RGB (Float32x3)
  in addition to RGBA. Vertex attributes padded to 4 components (alpha=1.0).

- **Adapter selection logging** — `RequestAdapter` logs selected adapter name,
  backend, and device type via slog.

### Fixed

#### GLES

- **X11 display use-after-close in eglInitialize** — `GetEGLDisplay()` closed X11
  display connection (`defer owner.Close()`) before returning. EGL display referenced
  the closed X11 → SIGSEGV in `eglInitialize` on Linux. `DisplayOwner` now stored in
  `Context` and closed after `eglTerminate` in `Destroy()`. Matches Rust wgpu-hal
  where `DisplayOwner` lives in Instance, `XCloseDisplay` only in `Drop`.
  (BUG-GLES-001)

## [0.24.2] - 2026-04-07

### Fixed

#### Metal

- **Cross-group sequential slot offsets in SetBindGroup** — `SetBindGroup` reset
  buffer/texture/sampler slot counters to 0 on each call, but naga MSL generates
  `[[buffer(N)]]` with cross-group sequential numbering (group(0)→`[[buffer(0)]]`,
  group(1)→`[[buffer(1)]]`). PipelineLayout now stores cumulative `GroupSlotOffsets`
  per bind group. Fixes SDF shapes invisible on Metal (gg#171). Matches Rust wgpu-hal
  `base_resource_indices` pattern. (BUG-METAL-002)

## [0.24.1] - 2026-04-07

### Fixed

#### Metal

- **Actual GPU completion tracking via addCompletedHandler** — `PollCompleted()`
  returned a conservative heuristic (`submissionIndex - maxFramesInFlight`)
  causing `maintain()` to recycle staging belt chunks before GPU finished using
  them. Now uses `atomic.Uint64` updated by Metal completion handler — same
  pattern as Rust wgpu-hal `Fence.completed_value`. (BUG-METAL-001 Fix #2)

#### Core

- **Command encoder pool — recycle HAL encoders after GPU completion** — Each
  `CreateCommandEncoder()` created a new DX12 `ID3D12CommandAllocator` (~64KB)
  that leaked after `Finish()`. Device-level pool acquires/releases encoders,
  matching Rust wgpu-core `CommandAllocator` pattern. Encoder travels:
  Pool → CommandEncoder → CommandBuffer → Submit → GPU done → ResetAll → Pool.
  Fixes ~7.5 MB/min memory leak on DX12. (BUG-DX12-004)

- **Unified single encoder pool per device** — User command encoders and
  PendingWrites internal staging encoders now share single `encoderPool`,
  matching Rust wgpu-core single `device.command_allocator` (allocator.rs).
  PendingWrites borrows pool reference, does not own or destroy it.
  (CLEANUP-ENCODER-003)

- **CommandBuffer.Release()** — Explicit cleanup for non-submitted command buffers.
  Returns HAL encoder to pool and drops tracked resource refs. Matches Rust
  `InnerCommandEncoder::Drop` (command/mod.rs:726-738). A CommandBuffer must be
  either Submit()'d or Release()'d to avoid encoder leak. (CLEANUP-ENCODER-001)

- **Vulkan VkCommandPool double-free fix** — In pool-managed mode, CommandBuffer
  no longer carries VkCommandPool ref (cb.pool=0). Encoder exclusively owns pool.
  Prevents triple-free at shutdown (FreeCommandBuffer + encoder.Destroy +
  destroyAllocators). (BUG-DX12-004)

- **Shutdown order: WaitIdle → Triage → FlushAll → pool.destroy → hal.Destroy** —
  WaitIdle ensures PollCompleted returns final index so all deferred encoder
  recycling callbacks fire before pool destruction. Prevents vkDestroyCommandPool
  crash on shutdown. (BUG-DX12-004)

- **All WriteBuffer through staging + DX12 HEAP_TYPE_CUSTOM** — MapWrite buffers
  bypassed PendingWrites with direct memcpy, causing data races when CPU overwrites
  while GPU reads (texture flickering on Metal). Now ALL WriteBuffer goes through
  staging belt on all backends. DX12 MapWrite buffers switched from
  `D3D12_HEAP_TYPE_UPLOAD` (GENERIC_READ, can't be copy destination) to
  `D3D12_HEAP_TYPE_CUSTOM` with `WRITE_COMBINE` + `COMMON` state (allows implicit
  promotion to COPY_DST). Matches Rust wgpu-hal `suballocation.rs:437-464`.
  Readback buffers also use CUSTOM heap with WRITE_BACK. (BUG-METAL-001 Fix #1)

## [0.24.0] - 2026-04-06

### Added

#### DX12

- **DXIL direct compilation path** — DX12 HAL can now compile shaders via naga
  DXIL backend (`GOGPU_DX12_DXIL=1`), bypassing HLSL→FXC entirely. Generates
  LLVM 3.7 bitcode with dx.op intrinsics wrapped in DXBC container with BYPASS
  hash. SM 6.0+, zero external dependencies (no d3dcompiler_47.dll). First Pure
  Go DXIL generator. Integrated with existing shader cache. HLSL→FXC remains
  default. (TASK-WGPU-DXIL-001)

### Changed

- **naga v0.16.6 → v0.17.0** — DXIL backend (12,475 LOC, 190 tests). Direct LLVM
  3.7 bitcode generation from naga IR. Vertex + fragment shaders, SM 6.0, BYPASS
  hash. Dead code cleanup (flattenBinding removed).

## [0.23.9] - 2026-04-05

### Performance

- **BuddyAllocator thread-safe + slice-based free lists** — Added mutex for
  concurrent safety (fixed crash in parallel benchmark). Replaced map-based free
  lists with slices and bitset. 3.3× faster Alloc, 2× faster Free. (PERF-BUDDY-001)

- **SnatchGuard zero heap allocation** — Return guards as value types instead of
  pointers. Eliminates 1 heap alloc per HAL call on hottest path (~3000 allocs/sec
  eliminated at 60 FPS). Snatchable.Get: 82→42 ns/op. (PERF-SNATCH-001)

- **Vulkan debug name reuse** — Reuse byte buffer for null-terminated label strings.
  Embed BuddyBlock as value. Saves 2-3 allocs per object creation. (PERF-VK-001)

- **PendingWrites map bucket reuse** — Use `clear()` instead of `make()` after flush
  to keep allocated hash table buckets. WriteBufferBatching: 354→155 ns/op,
  2→1 allocs. (PERF-PW-001)

- **Registry capped growth** — Changed from unbounded 2× doubling to capped 1.5×
  with max 1024 extra slots. Peak allocation: 324KB→193KB. (PERF-REG-001)

### Changed

- **naga v0.16.4 → v0.16.6** — 4.9× fewer allocs for SPIR-V backend, TypeRegistry
  zero-alloc lookups, lexer/parser pre-sizing. Overall: 594→562 allocs/op.

## [0.23.8] - 2026-04-05

### Fixed

#### Metal

- **Descending vertex buffer indices** — Metal vertex, uniform and storage buffers
  share the same index range. Vertex buffers now use descending indices from the
  end of the range (`maxVertexBuffers - 1 - slot`) to avoid collisions with
  uniform/storage buffers assigned from the start. Matches Rust wgpu-hal pattern.
  Contributed by @jdbann. (gogpu/gogpu#165)

#### GLES

- **Per-type sequential binding counters** — Replaced hardcoded `group*16+binding`
  formula with per-type sequential counters (samplers, textures, images, uniform
  buffers, storage buffers) computed at PipelineLayout creation. Fixes binding
  collision when >16 bindings per group. Removed all `maxBindingsPerGroup=16`
  constants. Matches Rust wgpu-hal `device.rs:1154-1221`. (GLES-001)

- **StagingBelt configurable alignment** — Default alignment changed from 16 to 8
  bytes (Rust wgpu `MAP_ALIGNMENT` parity). Alignment now configurable per-belt.
  WebGPU `COPY_BUFFER_ALIGNMENT` is 4. (TASK-WGPU-BELT-002)

#### Core

- **Default limits when RequiredLimits is zero struct** — `RequestDevice()` with a
  descriptor containing zero-value `RequiredLimits` caused all device limits to be 0,
  rejecting all bind group layouts ("binding count N exceeds maximum 0"). Now detects
  zero struct and falls back to WebGPU spec defaults. Matches Rust wgpu
  `DeviceDescriptor::default()` behavior. (BUG-WGPU-LIMITS-001)

- **PowerPreference fallback per WebGPU spec** — `RequestAdapter()` with
  `PowerPreference: HighPerformance` on systems with only integrated GPU returned
  error instead of falling back. WebGPU spec: powerPreference is a hint, "must not
  cause requestAdapter() to fail if there is at least one available adapter."
  Now uses two-pass selection: prefer matching, fall back to any GPU. Matches Rust
  wgpu sort-not-filter approach. (BUG-WGPU-ADAPTER-002)

- **Device inherits adapter limits instead of WebGPU defaults** — `RequestDevice()`
  with empty `RequiredLimits` returned WebGPU spec minimums (e.g., 8 storage buffers)
  instead of the adapter's actual capabilities (e.g., 200 on Intel Iris Xe). Blocked
  gg Vello coarse shader (9 storage buffer bindings). Device now inherits adapter
  limits when no explicit limits requested. (BUG-WGPU-LIMITS-002)

## [0.23.7] - 2026-04-04

### Changed

- **naga v0.16.1 → v0.16.4** — HLSL 72/72 parity, ForceLoopBounding,
  per-element workgroup array zero-init (330× faster FXC for arrays ≥256).
  GLSL same fix for GL driver compiler slowdown.

## [0.23.6] - 2026-04-04

### Added

#### Core

- **Deferred resource destruction (ResourceRef + DestroyQueue)** — All GPU
  resources (Buffer, Texture, TextureView, BindGroup, Pipeline, Sampler, etc.)
  now defer HAL destruction until the GPU completes the submission that was active
  when `Release()` was called. Prevents use-after-free crashes on DX12 (TDR) and
  validation errors on Vulkan when resources are released while the GPU is still
  rendering with them. Implements Go equivalent of Rust wgpu-core's
  `LifetimeTracker` pattern with `ResourceRef` (atomic refcount, Go analog of
  Rust `Arc`) and `DestroyQueue` (submission-scoped triage).
  (TASK-WGPU-CORE-LIFETIME-001)

- **Per-command-buffer resource tracking** — Command encoders now Clone()
  ResourceRef for every resource bound during render/compute pass encoding
  (SetVertexBuffer, SetBindGroup, SetPipeline, etc.). Refs transfer through
  `End()` → `Finish()` → `Submit()` → `DestroyQueue.TrackSubmission()` and are
  Drop()'d when GPU completes the submission. Matches Rust wgpu-core
  `EncoderInFlight` pattern where `Arc` refs in trackers keep resources alive.
  (TASK-WGPU-CORE-LIFETIME-002)

- **Unified destruction mechanism** — Migrated TextureView and BindGroup from
  duplicate `pendingWrites` deferred mechanism to `core.DestroyQueue`. All 9
  resource types now use a single destruction path. Removed 234 lines of
  duplicate code. (TASK-WGPU-CORE-LIFETIME-003)

#### DX12

- **In-memory HLSL→DXBC shader cache** — Caches FXC compilation results keyed
  by SHA-256(HLSL source) + entry point + stage + target profile. 30 pipelines
  sharing 8 unique shaders → 8 FXC calls instead of 30. LRU eviction at 200
  entries retaining last 100. Matches Rust wgpu ShaderCache pattern
  (wgpu-hal/src/dx12/mod.rs:1136). Fixes DEVICE_HUNG on first frame for complex
  UI (Gallery with 15-30 PSOs). (TASK-DX12-PSO-CACHE-001)

- **DRED diagnostics (Device Removed Extended Data)** — When DX12 debug mode is
  enabled (`InstanceFlagsDebug`), auto-breadcrumbs and page fault tracking are
  activated. On TDR/device removal, logs which GPU command was executing
  (breadcrumb context window around hang point) and which allocation was accessed
  (use-after-free detection via recently freed allocations list). Provides
  enterprise-level GPU crash diagnostics not available in Rust wgpu.
  (TASK-DX12-DRED-001)

### Fixed

#### Core

- **Deferred resource destruction — use-after-free fix** — `Buffer.Release()`,
  `Texture.Release()`, and all other resource `Release()` methods were calling HAL
  destroy immediately while the GPU was still using the resource. On DX12 this caused
  TDR (DEVICE_HUNG) after ~300-700 frames in gallery app. Root cause: missing
  LifetimeTracker after wgpu core API migration (v0.21.0). Now all 9 resource types
  defer destruction via `core.DestroyQueue` until GPU completes the associated
  submission. (TASK-WGPU-CORE-LIFETIME-001)

## [0.23.5] - 2026-04-04

### Fixed

#### GLES

- **ADJUST_COORDINATE_SPACE for correct gl_FragCoord Y convention** — GLES backend
  was missing naga's `ADJUST_COORDINATE_SPACE` flag, causing `gl_FragCoord.y` to use
  OpenGL convention (Y=0 at bottom) instead of WebGPU (Y=0 at top). This broke
  `rrect_clip_coverage()` in fragment shaders and required a fragile manual scissor
  Y-flip. Now matches Rust wgpu-hal GLES with 4 coordinated changes: naga Y-flip
  in vertex shader, scissor pass-through, front face CW↔CCW swap, and MSAA resolve
  blit Y-flip for presentation. Fixes invisible scrollbar and dividers in UI on GLES.
  (BUG-GLES-SCROLLBAR-001)

- **Normalized vertex format support (unorm/snorm)** — `vertexFormatToGL()` was
  missing `Unorm8x4`, `Snorm8x4`, `Unorm16x2`, `Snorm16x2` etc. These fell back
  to float formats (16 bytes instead of 4), causing incorrect per-vertex color
  rendering. Added all normalized variants and `normalized=true` parameter in
  `glVertexAttribPointer`. Required for text batching per-vertex color (unorm8x4).

#### Vulkan

- **Fence pool recycling before allocation** — `fencePool.signal()` was not calling
  `maintain()` before allocating a fence, causing signaled fences to accumulate in
  the active list instead of being recycled to the free list. On the binary fence
  path (Vulkan 1.0/1.1 without timeline semaphores), every `vkQueueSubmit` created
  a new `VkFence` via `vkCreateFence`. On NVIDIA Linux drivers, each `VkFence`
  consumes a file descriptor — ~1000 unrecycled fences exhaust the default FD limit
  and crash with `VK_ERROR_OUT_OF_HOST_MEMORY`. Now calls `maintain()` before
  allocation, matching Rust wgpu-hal `Queue::submit`. No impact on timeline
  semaphore path (Vulkan 1.2+). (VK-SYNC-002)

### Added

- **Blend constant draw-time validation** — `Draw`, `DrawIndexed`, `DrawIndirect`,
  and `DrawIndexedIndirect` now validate that `SetBlendConstant()` has been called
  when the current pipeline uses `BlendFactorConstant` or
  `BlendFactorOneMinusConstant`. Without this, the GPU uses undefined blend constant
  values, causing silent rendering errors. Pipeline creation scans color targets to
  detect constant blend factor usage. Matches Rust wgpu-core `OptionalState` pattern
  and `DrawError::MissingBlendConstant`. (VAL-005)

### Changed

- **gputypes v0.3.0 → v0.4.0** — adds `BlendComponent.UsesConstant()` used by
  blend constant validation (VAL-005).
- **naga v0.16.0 → v0.16.1** — SPIR-V backend 164/164 validation pass (100%).
  Fixes atomics, barriers, images, pointer spill, binding-arrays, depth sampling,
  integer ops, matrix decomposition.

## [0.23.4] - 2026-04-02

### Fixed

#### GLES

- **Texture completeness for non-mipmapped textures** — `GL_TEXTURE_MAX_LEVEL`
  defaulted to 1000, making single-mip textures incomplete (invisible text, missing
  UI elements). Now set to `MipLevelCount-1`. Texture uploads use `glTexSubImage2D`
  after pre-allocated `glTexImage2D` storage, matching Rust wgpu-hal pattern.
  (BUG-GLES-TEXT-001)

- **DYNAMIC_DRAW for all writable buffers** — `GL_STATIC_DRAW` was used for
  non-MAP_READ buffers. Some vendors (Intel) take the hint literally, causing
  stale data on frequently rewritten uniform/storage buffers. Now uses
  `GL_DYNAMIC_DRAW` for all non-read-only buffers, matching Rust wgpu-hal.

#### DX12

- **Deferred BindGroup/TextureView descriptor destruction** — Root cause of DX12
  TDR (GPU timeout) with `maxFramesInFlight=2`: descriptors in SRV/sampler heaps
  were freed immediately on `Release()` while the GPU was still referencing them.
  Descriptors now tracked via `AddPendingRef`/`DecPendingRef` and freed only after
  GPU fence confirms completion. (BUG-DX12-007)

- **Staging SRV/sampler heap descriptor recycling** — Heap descriptor slots were
  not returned to the free list after GPU completion, causing gradual exhaustion.
  (BUG-DX12-008)

- **Texture initial state COMMON instead of COPY_DEST** — DX12 textures were
  created in `D3D12_RESOURCE_STATE_COPY_DEST`. Correct initial state is
  `D3D12_RESOURCE_STATE_COMMON`, which is implicitly promotable to any read state.
  (BUG-DX12-009)

- **Buffer barriers after PendingWrites copies** — Buffers stayed in
  `COPY_DEST` state after staging copies, causing undefined behavior on
  subsequent shader reads. Added `COPY_DEST -> VERTEX/INDEX/CONSTANT/SRV`
  transition barriers after copy commands. (BUG-DX12-010)

### Added

- **GLES: SamplerBindMap for combined texture-sampler binding** — GLES lacks
  separate texture and sampler objects. WGSL `texture_sample(t, s, uv)` now
  correctly maps to combined GLSL `sampler2D` via `SamplerBindMap` derived from
  naga `TextureMappings`. Matches Rust wgpu-hal GLES architecture.

- **DX12: GPU-based validation** — `InstanceFlagsValidation` enables D3D12
  GPU-based validation (GBV) for catching shader-level resource access errors.

- **DX12: encoder pool (Rust wgpu-core CommandAllocator pattern)** — Command
  allocators are pooled and recycled after GPU fence completion instead of
  allocated per-encoder. Reduces DX12 memory churn.

- **StagingBelt ring-buffer allocator (Rust wgpu util::StagingBelt pattern)** —
  Replaces per-WriteBuffer staging buffer creation with bump-pointer sub-allocation
  from reusable 256KB chunks. Zero heap allocations in steady state (0 allocs/op,
  22ns — 15× faster than per-write staging). Oversized writes (> chunkSize) fall
  back to one-off buffers. Chunks recycled after GPU completion via recall().

- **Instance flags propagation** — `InstanceFlags` (debug layer, validation)
  now propagated from `wgpu.CreateInstance` through to HAL backends.

### Changed

- **naga v0.15.2 → v0.16.0** — GLSL TextureMappings for SamplerBindMap, 34 SPIR-V
  validation fixes (spirv-val 52% → 73%), depth texture combined sampler fix.

## [0.23.3] - 2026-04-01

### Fixed

- **GLES: blurred text on Qualcomm Adreno** — Unconditional `GL_LINEAR` texture
  defaults caused blurry font rendering when sampler override was incomplete.
  Now aligned with Rust wgpu: only set `GL_NEAREST` for non-filterable formats
  (integer, depth, 32-bit float), let sampler objects control filterable textures.

- **DX12/Vulkan/Metal: PendingWrites batching (Rust wgpu-core pattern)** —
  `WriteBuffer`/`WriteTexture` previously did per-call staging→submit→WaitIdle
  (20+ GPU round-trips per frame). Now batched into a single shared command
  encoder, flushed once at `Queue.Submit`. Staging buffers freed asynchronously
  via fence tracking. Reduces DX12 submits from 120 to ~10 per frame.

### Added

- **Enterprise logging system (Rust wgpu parity)** — Comprehensive diagnostic
  logging across DX12 and GLES backends, matching Rust wgpu's tracing patterns:
  - **DX12**: adapter capabilities (ResourceBindingTier, TiledResourcesTier),
    descriptor heap creation, pipeline layout, HLSL compilation preview,
    pipeline creation timing, submit/present timing, fence signal timing,
    descriptor heap exhaustion errors, texture label in error logs
  - **GLES**: GL_VENDOR/GL_RENDERER/GL_VERSION at device init, generated GLSL
    source preview, shader compile/link info log on success (driver warnings),
    texture creation, sampler creation/binding, WriteTexture, pipeline timing
  - Enable with `GOGPU_LOG=debug` or `GOGPU_WGPU_LOG=debug`

## [0.23.2] - 2026-03-31

### Fixed

- **DX12: vertex input semantic mismatch** — Changed input layout semantic from
  `TEXCOORD{N}` to `LOC{N}` to match naga HLSL output. DX12 validates exact
  semantic name match between shader and input layout. Previous mismatch caused
  `CreateGraphicsPipelineState` to fail with `E_INVALIDARG` on all render pipelines.

- **GLES: texture sampling broken — BindingMap not passed to GLSL compiler** —
  Without BindingMap, naga GLSL emitted default `layout(binding=0)` for all
  samplers. Runtime bound textures at `group*16+binding` (unit 1+). Shader
  sampled unit 0 (empty) → invisible text and textures on all GLES backends.

- **GLES (Linux): WriteTexture used wrong internalFormat** — Linux path discarded
  `internalFormat` from `textureFormatToGL()` and passed `GL_TEXTURE_2D` (0x0DE1)
  as internal format to `glTexImage2D`. Texture upload silently failed.

- **GLES: missing GL_UNPACK_ALIGNMENT for R8 textures** — Added
  `glPixelStorei(GL_UNPACK_ALIGNMENT, 1)` before R8 uploads to prevent corrupted
  font glyphs on non-power-of-2 widths.

- **DX12: proper sampler heap** — Implemented global sampler pool + per-group
  sampler index buffers (matching Rust wgpu-hal architecture). Deferred HLSL
  compilation with SamplerBufferBindingMap. Fixes invisible text/textures on DX12.

### Known Issues

- **DX12: rendering noticeably slower than Vulkan/GLES** — Needs profiling.
  Possible causes: HLSL compilation overhead, descriptor heap allocation, sync.
  Tracked in PERF-DX12-001.

## [0.23.0] - 2026-03-30

### Added

- **`Adapter.GetSurfaceCapabilities(surface)`** — New public API. Returns supported
  texture formats, present modes, and composite alpha modes for a surface. Queries
  HAL capabilities (`vkGetPhysicalDeviceSurfacePresentModesKHR` on Vulkan). Follows
  Rust wgpu `surface.get_capabilities(&adapter)` pattern.

- **`Queue.Poll()`** — Non-blocking completion query. Returns the highest submission
  index known to be completed by the GPU.

### Changed

- **Enterprise fence architecture** — HAL `Queue.Submit()` no longer accepts user
  fence parameter. Returns `(submissionIndex uint64, err error)` instead. HAL owns
  all fence management internally (binary fence pool or timeline semaphore). Matches
  Rust wgpu, Dawn, Godot, DXVK, vkd3d-proton architecture. All 6 backends updated
  (Vulkan, DX12, Metal, GLES, Software, Noop). Eliminates double `vkQueueSubmit`
  on binary fence path that caused first-frame loss on llvmpipe Vulkan 1.0.2.
  (BUG-GOGPU-004, fixes ui#66)

- **`Queue.Submit()` is now non-blocking** — Returns `(uint64, error)` with
  submission index for deferred resource tracking. Use `Queue.Poll()` to check
  completion.

- **deps: naga v0.14.8 → v0.15.0** — Full Rust parity: IR 144/144, SPIR-V 87/87,
  MSL 91/91, HLSL 58/58, GLSL 68/68.

### Removed

- **`Queue.SubmitWithFence()`** — Replaced by `Queue.Submit()` + `Queue.Poll()`.
  HAL manages fences internally, application layer uses submission indices.

## [0.22.2] - 2026-03-29

### Fixed

- **Metal: per-type sequential slot indices in SetBindGroup** — Fixed descriptor set
  binding for Metal backend when multiple bind groups use different resource types
  (samplers, textures, buffers). Previously all resources shared a single index counter,
  causing incorrect slot assignments. (PR #112 by @timzifer)

- **GLES: disable scissor test before MSAA resolve blit** — Prevents clipped resolve
  when scissor rect from previous draw call was still active during MSAA resolve.
  Fixes rendering artifacts on NVIDIA GPUs. (gg#226)

### Changed

- **deps: goffi v0.4.2 → v0.5.0** — Adds Windows ARM64 (Snapdragon X) support.
  First Go GPU framework with Windows ARM64 support. (go-webgpu/goffi#31, tested by @SideFx)

## [0.22.1] - 2026-03-20

### Fixed

- **Vulkan: null command buffer guards** — Defense-in-depth checks across 19 methods
  prevent SIGSEGV if vkAllocateCommandBuffers silently returns null handle. 17 unit tests.

- **GLES: disable scissor before glClear** — Prevents garbage/noise pixels during
  window resize. glClear was clipped by stale scissor rect from previous frame.

### Performance

- **Vulkan: restore post-acquire fence wait** — Re-enabled fence in vkAcquireNextImageKHR
  for proper frame pacing on Windows (Intel driver timeouts fixed in 2026 drivers).
  Matches Rust wgpu pattern (issues #8310, #8354).

- **DX12: waitable swapchain frame latency** — GetFrameLatencyWaitableObject + wait
  in AcquireTexture. Was flag-only (no-op). Now provides proper CPU frame pacing.

## [0.22.0] - 2026-03-20

### Added

- **GLES: GL sampler objects** — Proper sampler state via `glGenSamplers`/`glBindSampler`
  (GL 3.3+). Samplers now honor `FilterModeLinear`/`FilterModeNearest`, address modes,
  LOD clamp, anisotropy, and compare functions. Previously all textures were hardcoded
  to `GL_NEAREST` and sampler bindings were no-ops. Matches Rust wgpu GLES approach.

- **GLES: texture unit overflow validation** — Warns via `slog` when flattened binding
  index exceeds `GL_MAX_TEXTURE_IMAGE_UNITS` (typically 8 on Intel). Reports actual
  hardware limit in adapter `Limits.MaxSampledTexturesPerShaderStage`.

### Fixed

- **GLES: scissor Y-coordinate flip** — `glScissor` now correctly converts WebGPU
  top-left origin to OpenGL bottom-left origin (`glY = fbHeight - y - height`).
  Previously the scissor was vertically mirrored, clipping out content in complex
  UI layouts with nested clip rects. Includes clamp to 0 for safety.

- **GLES: Linux colorWriteMask** — `CreateRenderPipeline` on Linux was missing
  `colorWriteMask` extraction from fragment targets, causing all color writes to
  be masked (black screen). Now matches Windows implementation.

- **GLES: Linux CreateBuffer nil check** — Added nil descriptor guard matching
  the Windows version to prevent nil pointer panic.

- **GLES: texture defaults changed to LINEAR** — Default texture filter changed
  from `GL_NEAREST` to `GL_LINEAR`. GL sampler objects override this when bound.

### Performance

- **DX12: batch CopyDescriptors** — `CreateBindGroup` now batches descriptor copies
  via the full `CopyDescriptors` D3D12 API instead of calling `CopyDescriptorsSimple`
  per descriptor (~800 syscalls/frame → ~200). Estimated +20-30% FPS for complex UI.

- **DX12: frame pacing** — GPU wait moved from `Present` to `AcquireTexture`,
  allowing CPU/GPU overlap. Matches Rust wgpu approach. Estimated +15-25% FPS
  when GPU is the bottleneck.

- **DX12: pool descriptor heap slice** — Replaced heap-allocated slice in
  `ensureDescriptorHeapsBound` with fixed `[2]` array field on `CommandEncoder`.

## [0.21.3] - 2026-03-16

### Added

- **software: Draw() with vertex rasterization + textured blit** — Software backend
  now renders textured quads (fullscreen blit) and vertex-buffer-based triangles via
  `raster.Pipeline`. Resource registry for handle→resource lookup. MSAA resolve in End().
  21 tests.

- **core: entry-by-entry BindGroupLayout compatibility** — Layouts compared by entries,
  not pointer equality, matching WebGPU spec and Rust wgpu-core. 7 tests.

- **core: lazy GLES adapter enumeration with surface hint** — GLES backends defer
  adapter enumeration until `RequestAdapter` with `CompatibleSurface`. OpenGL requires
  GL context which only exists after surface creation.

- **RequestAdapterOptions** — Proper struct with `CompatibleSurface *Surface` field
  (was alias to gputypes). Follows WebGPU spec `requestAdapter({compatibleSurface})`.

### Fixed

- **DX12: reduce CBV/SRV/UAV heap to 1M** — D3D12 Tier 1/2 spec maximum. Was 1,048,576.
  Fixes `E_INVALIDARG` on NVIDIA. ([wgpu#106](https://github.com/gogpu/wgpu/issues/106))

- **GLES: nil context guard in Adapter.Open** — Returns error instead of panic when
  adapter created without surface. ([wgpu#107](https://github.com/gogpu/wgpu/issues/107))

- **GLES: match naga flattened binding indices** — GL binding = `group * 16 + binding`,
  matching naga GLSL output. Fixes SDF shapes invisible on GLES.

- **core: prefer GPU adapters over Software in RequestAdapter** — GPU adapters selected
  before CPU/Software. ForceFallbackAdapter correctly returns CPU. 3 tests.

### Dependencies

- naga v0.14.7 → v0.14.8 (GLSL bind group collision fix)

## [0.21.2] - 2026-03-16

### Added

- **core: Binder struct for render/compute pass validation** — Tracks assigned vs expected
  bind group layouts per slot (matching Rust wgpu-core pattern). At draw/dispatch time,
  `checkCompatibility()` verifies all expected slots have compatible bind groups assigned.
  13 binder tests.

- **core: comprehensive render/compute pass state validation** — SetBindGroup validates
  MAX_BIND_GROUPS hard cap (8), pipeline bind group count, and dynamic offset alignment
  (256 bytes). Draw/DrawIndexed validate pipeline is set, vertex buffer count, and index
  buffer presence. Dispatch validates pipeline set + bind group compatibility.
  25+ new tests.

### Fixed

- **core: SetBindGroup index bounds validation** — Prevents `vkCmdBindDescriptorSets`
  crash on AMD/NVIDIA GPUs when bind group index exceeds pipeline layout set count.
  Intel silently tolerates this spec violation; AMD/NVIDIA crash with access violation.
  Fixes [ui#52](https://github.com/gogpu/ui/issues/52).

## [0.21.1] - 2026-03-15

### Fixed

- **core: per-stage resource limit validation in CreateBindGroupLayout** — Validates
  storage buffer, uniform buffer, sampler, sampled texture, and storage texture counts
  per shader stage against device limits before calling HAL. Prevents wgpu-native abort
  when Vello compute requests 9 storage buffers on devices with limit 8. Error is now
  returned gracefully, enabling fallback to SDF renderer.

## [0.21.0] - 2026-03-15

### Added

- **public API: complete three-layer WebGPU stack** — The root `wgpu` package now
  provides a full typed API for GPU programming. All operations go through
  wgpu (public) → wgpu/core (validation) → wgpu/hal (backend). Consumers never
  need to import `wgpu/hal` for standard use.

- **public API: SetLogger / Logger** — `wgpu.SetLogger()` and `wgpu.Logger()`
  propagate the logger to the entire stack (API, core, HAL backends).

- **public API: Fence and async submission** — `Fence` type, `Device.CreateFence()`,
  `WaitForFence()`, `ResetFence()`, `GetFenceStatus()`, `FreeCommandBuffer()`.
  `Queue.SubmitWithFence()` for non-blocking GPU submission with fence signaling.

- **public API: Surface lifecycle** — `Surface.SetPrepareFrame()` for platform
  HiDPI/DPI hooks. `Surface.DiscardTexture()` for canceled frames. `Surface.HAL()`
  escape hatch. Delegates to `core.Surface` state machine.

- **public API: CommandEncoder extensions** — `CopyTextureToBuffer()`,
  `TransitionTextures()`, `DiscardEncoding()`. All use wgpu types (no hal in signatures).

- **public API: HAL accessors** — `Device.HalDevice()`, `Device.HalQueue()`,
  `Texture.HalTexture()`, `TextureView.HalTextureView()` for advanced interop.

- **public API: proper type definitions** — Replaced hal type aliases with proper
  structs: `Extent3D`, `Origin3D`, `ImageDataLayout`, `DepthStencilState`,
  `StencilFaceState`, `TextureBarrier`, `TextureRange`, `TextureUsageTransition`,
  `BufferTextureCopy`. Unexported `toHAL()` converters. No hal leakage in godoc.

- **core: complete resource types (CORE-001)** — All 12 stub resource types
  (Texture, Sampler, BindGroupLayout, PipelineLayout, BindGroup, ShaderModule,
  RenderPipeline, ComputePipeline, CommandEncoder, CommandBuffer, QuerySet, Surface)
  now have full struct definitions with HAL handle wrapping.

- **core: Surface state machine (CORE-002)** — Unconfigured → Configured → Acquired
  lifecycle with PrepareFrameFunc hook and auto-reconfigure on dimension changes.

- **core: CommandEncoder state machine (CORE-003)** — Recording/InRenderPass/
  InComputePass/Finished/Error states with validated transitions.

- **core: resource accessors (CORE-004)** — Read-only accessors and idempotent
  Destroy() for all resource types.

- **cmd/wgpu-triangle** — Single-threaded wgpu API triangle example.

- **cmd/wgpu-triangle-mt** — Multi-threaded wgpu API triangle example.

### Changed

- **Updated naga v0.14.6 → v0.14.7** — Fixes MSL sequential per-type binding
  indices across bind groups.

## [0.20.2] - 2026-03-12

### Fixed

- **Vulkan: validate WSI query functions in LoadInstance** — `vkGetPhysicalDevice-
  SurfaceCapabilitiesKHR`, `vkGetPhysicalDeviceSurfaceFormatsKHR`, and
  `vkGetPhysicalDeviceSurfacePresentModesKHR` are now verified during instance
  initialization. Previously, if any WSI function failed to load (returned nil),
  the error was silent until a later SIGSEGV via goffi nil function pointer call.
  Now fails fast with a clear error message.

## [0.20.1] - 2026-03-11

### Fixed

- **Metal: missing stencil attachment in render pass** — `BeginRenderPass` configured
  only the depth attachment, completely skipping the stencil attachment. On Apple Silicon
  TBDR GPUs, this left the stencil load action as `MTLLoadActionDontCare`, causing
  undefined stencil values and progressive rendering artifacts on Retina displays.
  Now configures `rpDesc.stencilAttachment` with texture, load/store actions, and clear
  value — matching the Vulkan and DX12 backends.
  ([#171](https://github.com/gogpu/gg/issues/171))

- **Metal: missing `setClearDepth:` call** — depth clear value was never explicitly set,
  relying on Metal's default of 1.0. Now calls `setClearDepth:` when `DepthLoadOp` is
  `LoadOpClear` for correctness.

## [0.20.0] - 2026-03-10

### Added

- **Core validation layer** (VAL-002) — exhaustive spec-level validation before
  HAL calls. 7 validation functions in `core/validate.go` covering 30+ WebGPU
  rules for textures, samplers, shaders, pipelines, bind groups, and bind group
  layouts. Validates dimensions, limits, multisampling, formats, and usage flags.

- **Typed error types** (VAL-002) — 7 new typed errors with specific error kinds
  and context fields: `CreateTextureError` (13 kinds), `CreateSamplerError` (5),
  `CreateShaderModuleError` (3), `CreateRenderPipelineError` (8),
  `CreateComputePipelineError` (3), `CreateBindGroupLayoutError` (3),
  `CreateBindGroupError` (2). All support `errors.As()` for programmatic handling.

- **Deferred nil error detection** (VAL-003) — 10 pass encoder and command encoder
  methods that previously silently ignored nil inputs now record deferred errors
  following the WebGPU spec pattern. Errors surface at `End()` / `Finish()`:
  `RenderPass.SetPipeline`, `SetBindGroup`, `SetVertexBuffer`, `SetIndexBuffer`,
  `DrawIndirect`, `DrawIndexedIndirect`, `ComputePass.SetPipeline`, `SetBindGroup`,
  `DispatchIndirect`, `CommandEncoder.CopyBufferToBuffer`.

- **Format conversion tests** (COV-001) — 26 new test functions across Metal (20),
  Vulkan (4), DX12 (2), and GLES (5 format cases) backends.

### Fixed

- **5 nil panic paths** (VAL-001) — added nil checks in `CreateBindGroup` (nil layout),
  `CreatePipelineLayout` (nil bind group layout element), `Queue.Submit` (nil command
  buffer), `Surface.Configure` (nil device), `Surface.Present` (nil texture).

- **Metal: CopyDst buffer storage mode** — buffers with `CopyDst` usage were
  allocated with `StorageModePrivate` (GPU-only), causing "buffer not mappable"
  errors on Apple Silicon when `Queue.WriteBuffer()` tried to write. Now uses
  `StorageModeShared` for `CopyDst` and `MappedAtCreation` buffers, matching
  the Vulkan backend behavior. On UMA (all Apple Silicon) this is zero-cost.
  ([gg#170](https://github.com/gogpu/gg/issues/170))

- **Metal: staging buffer fallback for ReadBuffer/WriteBuffer** — defense-in-depth:
  if a buffer is `StorageModePrivate`, `WriteBuffer` and `ReadBuffer` now fall
  back to a temporary staging buffer + blit instead of failing. Mirrors the
  pattern already used by `WriteTexture` and matches Rust wgpu behavior.

- **Metal: zero-length data guard** — `WriteBuffer` and `ReadBuffer` now return
  early for empty data slices, preventing a potential panic in the staging path.

### Changed

- **HAL defense-in-depth** (VAL-004) — HAL nil checks now use `"BUG: ..."` prefix
  to signal core validation gaps. Removed 6 redundant spec checks (buffer size,
  texture dimensions) from Vulkan, Metal, DX12 — core validates these. Added 9
  missing nil checks to GLES, Software, and Noop backends.

### Dependencies

- **gputypes v0.2.0 → v0.3.0** — `TextureUsage.ContainsUnknownBits()` method,
  used by core validation for texture descriptor validation (VAL-002).

## [0.19.7] - 2026-03-07

### Added

- **Queue.WriteTexture** — public API for writing data to textures. Includes
  `ImageCopyTexture` descriptor, `ImageDataLayout` alias, and full nil validation
  with specific error messages.
  ([#95](https://github.com/gogpu/wgpu/pull/95) by [@Carmen-Shannon](https://github.com/Carmen-Shannon))

### Changed

- **Update naga v0.14.5 → v0.14.6** — MSL pass-through globals fix: helper
  functions now receive texture/sampler as extra parameters instead of using
  `[[binding]]` attributes. Fixes black screen on M3 Mac.
  ([naga#40](https://github.com/gogpu/naga/pull/40))

## [0.19.6] - 2026-03-05

### Fixed

- **Metal: MSAA resolve store action** — when a render pass has a resolve target
  (MSAA → single-sample), Metal requires `MTLStoreActionMultisampleResolve` or
  `MTLStoreActionStoreAndMultisampleResolve`. We were setting `MTLStoreActionStore`,
  causing Metal to silently skip the resolve. The surface texture stayed
  uninitialized (purple/magenta screen).
  ([ui#23](https://github.com/gogpu/ui/issues/23))

## [0.19.5] - 2026-03-05

### Fixed

- **Metal: add vertex descriptor to render pipeline creation** — Metal requires
  an explicit `MTLVertexDescriptor` when the vertex function has input attributes.
  Without it, pipeline creation fails with "Vertex function has input attributes
  but no vertex descriptor was set." Added `buildVertexDescriptor()` that maps
  WebGPU `VertexBufferLayout` to Metal vertex attributes and buffer layouts.
  ([ui#23](https://github.com/gogpu/ui/issues/23))

### Added

- **Complete Metal vertex format mapping** — all WebGPU vertex formats (8/16/32-bit
  int/uint/float, normalized, packed 10-10-10-2) now map to corresponding
  `MTLVertexFormat` constants.

### Changed

- **Update goffi v0.4.1 → v0.4.2**
- **Update naga v0.14.4 → v0.14.5**

## [0.19.4] - 2026-03-02

### Changed

- **Update goffi v0.3.9 → v0.4.1** — fix SIGSEGV on Linux/macOS for Vulkan
  functions with >6 arguments (`vkCmdPipelineBarrier`, etc.)
  ([goffi#19](https://github.com/go-webgpu/goffi/issues/19),
  [gogpu#119](https://github.com/gogpu/gogpu/issues/119))

## [0.19.3] - 2026-03-01

### Changed

- **Update naga v0.14.3 → v0.14.4** — MSL backend fixes: vertex `[[stage_in]]`
  for struct-typed arguments, `metal::discard_fragment()` namespace prefix
  ([naga#38](https://github.com/gogpu/naga/pull/38),
  [ui#23](https://github.com/gogpu/ui/issues/23))

## [0.19.2] - 2026-03-01

### Fixed

- **Metal: SIGBUS crash on Apple Silicon from ObjC block PAC re-signing** —
  ObjC blocks were constructed with `_NSConcreteStackBlock` but allocated on the
  Go heap. When Metal calls `Block_copy()` during `addCompletedHandler:`, ARM64e
  Pointer Authentication (PAC) re-signs the invoke function pointer. Since
  `ffi.NewCallback` pointers are unsigned, authentication fails and produces a
  corrupted pointer that causes SIGBUS ~0.7s after launch when Metal's completion
  queue invokes the callback. Fixed by switching to `_NSConcreteGlobalBlock` with
  `BLOCK_IS_GLOBAL` flag, which makes `Block_copy()` a complete no-op (no memmove,
  no PAC re-signing). Added `blockPinRegistry` to prevent GC collection of block
  literals while Metal holds references. Removed stale `runtime.KeepAlive(uintptr)`
  calls that were no-ops (GC doesn't track `uintptr` as roots).
  ([wgpu#89](https://github.com/gogpu/wgpu/issues/89),
  [ui#23](https://github.com/gogpu/ui/issues/23))

### Changed

- **CI: upgraded codecov-action v4 → v5**, added `codecov.yml` configuration
- **Tests: added coverage tests** for core, HAL backends, and format conversion

## [0.19.1] - 2026-03-01

### Fixed

- **Metal: crash on Apple Silicon (M1/M2/M3/M4) with depth/stencil textures** —
  `Depth24PlusStencil8` was hardcoded to `MTLPixelFormatDepth24UnormStencil8` (255),
  which is unsupported on Apple Silicon GPUs (only available on legacy AMD GPUs in
  Intel-era Macs). Metal rejected the invalid pixel format with SIGABRT. Additionally,
  `Depth24Plus` was completely missing from the format mapping, returning
  `MTLPixelFormatInvalid` (0). Fixed by detecting device capability via
  `isDepth24Stencil8PixelFormatSupported` at adapter enumeration and choosing
  `Depth32Float`/`Depth32FloatStencil8` (universally supported) when Depth24 is
  unavailable. Follows the same pattern as wgpu-rs (`wgpu-hal/src/metal/adapter.rs`).
  ([ui#23](https://github.com/gogpu/ui/issues/23))

## [0.19.0] - 2026-03-01

### Changed

- **BREAKING: `hal.Queue.WriteBuffer` now returns `error`** — previously a silent void method
  that could swallow errors from all backends (Vulkan `FlushMappedMemoryRanges`, Metal/DX12
  buffer mapping, etc.). All 7 backend implementations (vulkan, metal, dx12, gles, gles_linux,
  software, noop) updated. All callers in tests and examples now check errors.
- **BREAKING: `hal.Queue.WriteTexture` now returns `error`** — previously a void method.
  All 7 backend implementations updated with proper error propagation from staging buffer
  allocation, data copy, and submission. Callers updated across the ecosystem.
- **BREAKING: `wgpu.Queue.WriteBuffer` now returns `error`** — public API wrapper updated
  to propagate errors from HAL layer.
- **BREAKING: `wgpu.Queue.WriteTexture` now returns `error`** — public API wrapper updated
  to propagate errors from HAL layer.

### Fixed

- **Vulkan: `WriteTexture` consumes swapchain acquire semaphore** — `WriteTexture` performs
  an internal staging `Submit()` that consumed the swapchain acquire semaphore meant for the
  render pass. This caused `vkQueueSubmit` to fail or produce undefined behavior when the
  render pass subsequently tried to use the already-consumed semaphore. Fixed by saving and
  restoring `activeSwapchain`/`acquireUsed` state around the staging submit, protected by mutex.
  ([gogpu#119](https://github.com/gogpu/gogpu/issues/119))
- **Vulkan: `VK_ERROR_DEVICE_LOST` masked by void `WriteTexture`** — Vulkan staging submit
  errors were silently discarded because `WriteTexture` returned void. Now all Vulkan errors
  (buffer mapping, memory flush, queue submit) propagate to the caller.
- **Vulkan: `CmdSetBlendConstants` codegen regression** — auto-generated binding used scalar
  float signature instead of pointer-to-float-array. Vulkan ABI expects `const float[4]` as
  pointer, not scalar. Caused SIGSEGV in `BeginRenderPass` for any application using blend.
- **Noop: `WriteBuffer` rejects non-mapped buffers** — noop `CreateBuffer` returns `*Resource`
  (not `*Buffer`) for non-mapped buffers. `WriteBuffer` type assertion now handles both types.

## [0.18.1] - 2026-02-27

### Fixed

- **Vulkan: buffer-to-image copy row stride corruption** — `convertBufferImageCopyRegions` incorrectly
  inferred `bytesPerTexel` via integer division `BytesPerRow / Width` instead of using the texture
  format's known block size. When `BytesPerRow` was padded to 256-byte alignment, the division
  produced wrong results for most image widths (126 out of 204 possible widths for RGBA8).
  For example, width=204: `1024 / 204 = 5` (should be 4) → Vulkan received wrong `bufferRowLength`
  → pixel corruption on rounded rectangles and other non-power-of-2 width textures.
  Fixed by adding `blockCopySize()` static lookup matching the Rust wgpu reference implementation's
  `TextureFormat::block_copy_size()`. Covers all non-compressed WebGPU texture formats.
  ([gogpu#96](https://github.com/gogpu/gogpu/discussions/96))

## [0.18.0] - 2026-02-27

### Added

- **Public API root package** — `import "github.com/gogpu/wgpu"` provides a safe, ergonomic,
  WebGPU-spec-aligned API for third-party applications. Wraps `core/` and `hal/` into 20 public
  types: Instance, Adapter, Device, Queue, Buffer, Texture, TextureView, Sampler, ShaderModule,
  BindGroupLayout, PipelineLayout, BindGroup, RenderPipeline, ComputePipeline, CommandEncoder,
  CommandBuffer, RenderPassEncoder, ComputePassEncoder, Surface, SurfaceTexture.
  - `wgpu.CreateInstance()` → `instance.RequestAdapter()` → `adapter.RequestDevice()` flow
  - All `Create*` methods on Device with `(T, error)` returns
  - Synchronous `Queue.Submit()` with internal fence management
  - `Queue.WriteBuffer()` / `Queue.ReadBuffer()` for CPU↔GPU data transfer
  - Type aliases re-exported from `gputypes` (no need to import `gputypes` directly)
  - Deterministic cleanup via `Release()` on all resource types
  - Backend registration via blank import (`_ "github.com/gogpu/wgpu/hal/allbackends"`)
  - Full command recording: `RenderPassEncoder.SetPipeline/SetBindGroup`,
    `ComputePassEncoder.SetPipeline/SetBindGroup`, `CommandEncoder.CopyBufferToBuffer`
    delegate to HAL via new `RawPass()` / `RawEncoder()` core accessors
  - Examples rewritten to use public API (`examples/compute-copy/`, `examples/compute-sum/`)
  - Integration tests with software backend (15 tests covering full Instance→Submit flow)
  - `core/instance.go`: software backend now enumerated as real adapter (noop still skipped)

## [0.17.1] - 2026-02-27

### Fixed

- **Metal: MSAA texture view crash** — `CreateTextureView` crashed on Apple Silicon (M3) when
  creating a `TextureViewDimension2D` view from a multisampled (4x MSAA) source texture. Metal
  requires the view type to match the source texture's multisample state
  (`MTLTextureType2DMultisample`), unlike Vulkan which handles this implicitly.
  ([ui#23](https://github.com/gogpu/ui/issues/23), [#80](https://github.com/gogpu/wgpu/issues/80))

## [0.17.0] - 2026-02-27

### Added

- **Wayland Vulkan surface creation** — `CreateWaylandSurface()` method on Vulkan API for creating
  surfaces from `wl_display*` and `wl_surface*` C pointers via `VK_KHR_wayland_surface` extension.
  Function pointer `vkCreateWaylandSurfaceKHR` loaded via `vkGetInstanceProcAddr`, following the
  same pattern as X11, XCB, and Metal surface creation.

## [0.16.17] - 2026-02-26

### Fixed

- **Vulkan: load platform surface creation functions** — `vkCreateXlibSurfaceKHR`,
  `vkCreateXcbSurfaceKHR`, `vkCreateWaylandSurfaceKHR`, and `vkCreateMetalSurfaceEXT` were never
  loaded via `GetInstanceProcAddr` — only `vkCreateWin32SurfaceKHR` was. On Linux/macOS the
  function pointer stayed nil, and goffi FFI returned zeros (result=0, surface=0x0) instead of
  crashing, causing "null surface" errors downstream.
  ([gogpu#106](https://github.com/gogpu/gogpu/issues/106))

## [0.16.16] - 2026-02-25

### Fixed

- **Vulkan: X11/macOS surface creation pointer bug** — `CreateSurface` passed the Go stack address
  of the `display` parameter (`unsafe.Pointer(&display)`) instead of the actual `Display*` value
  (`unsafe.Pointer(display)`). This caused `vkCreateXlibSurfaceKHR` to receive a Go stack pointer
  instead of the real Xlib `Display*`, resulting in null surfaces or SIGSEGV. Same fix applied to
  macOS `CAMetalLayer*` in the Vulkan-on-MoltenVK path.
  ([gogpu#106](https://github.com/gogpu/gogpu/issues/106))

## [0.16.15] - 2026-02-25

### Changed

- **Software backend: always compiled** — removed `//go:build software` build tags from all 34 files
  in `hal/software/`, `hal/software/raster/`, and `hal/software/shader/`. The software backend is now
  always available without `-tags software`. Pure Go, zero system dependencies — ideal for CI/CD,
  headless rendering, and fallback when no GPU is available.
  ([gogpu#106](https://github.com/gogpu/gogpu/issues/106))

### Fixed

- **Software backend: nestif complexity** — extracted `clearDepthStencilAttachment()` helper in
  `RenderPassEncoder.End()` to reduce nesting depth (pre-existing issue exposed by build tag removal).

## [0.16.14] - 2026-02-25

### Fixed

- **Vulkan: null surface handle guard** — `EnumerateAdapters`, `SurfaceCapabilities`, and
  `createSwapchain` now check for null `VkSurfaceKHR` handle before calling Vulkan surface
  functions. Prevents SIGSEGV on Linux when surface creation fails (e.g., X11 connection issues).
  ([gogpu#106](https://github.com/gogpu/gogpu/issues/106))

### Changed

- **Dependencies:** naga v0.14.2 → v0.14.3 (5 SPIR-V compute shader bug fixes)

## [0.16.13] - 2026-02-24

### Fixed

- **Vulkan: load VK_EXT_debug_utils via GetInstanceProcAddr** — `vkSetDebugUtilsObjectNameEXT`
  was loaded via `GetDeviceProcAddr`, which bypasses the validation layer's handle wrapping on
  NVIDIA drivers, causing `VUID-VkDebugUtilsObjectNameInfoEXT-objectType-02590` ("Invalid
  VkDescriptorPool Object") errors. Now loaded via `GetInstanceProcAddr` as required for instance
  extensions. Also loads `vkCreateDebugUtilsMessengerEXT` and `vkDestroyDebugUtilsMessengerEXT`
  which were previously missing — debug messenger callback now works correctly.
  ([gogpu#98](https://github.com/gogpu/gogpu/issues/98))

## [0.16.12] - 2026-02-23

### Fixed

- **Vulkan: debug object naming** (VK-VAL-002) — added `setObjectName` helper that calls
  `vkSetDebugUtilsObjectNameEXT` after every Vulkan object creation. Labels buffers, textures,
  pipelines, render passes, framebuffers, descriptor pools, swapchain images, semaphores, and
  more with human-readable names. Eliminates false-positive `VUID-VkDebugUtilsObjectNameInfoEXT-objectType-02590`
  validation errors on NVIDIA where the validation layer's handle tracking lost sync with packed
  non-dispatchable handles. No-op when `VK_EXT_debug_utils` is unavailable. Resources display
  named labels in RenderDoc/Nsight captures.
  ([gogpu#98](https://github.com/gogpu/gogpu/issues/98))

## [0.16.11] - 2026-02-23

### Fixed

- **Vulkan: zero-extent swapchain on window minimize** (VK-VAL-001) — `createSwapchain()` used
  `capabilities.CurrentExtent` as primary extent source. NVIDIA drivers report `CurrentExtent = {0, 0}`
  when minimized, passing zero directly to `vkCreateSwapchainKHR` and violating
  `VUID-VkSwapchainCreateInfoKHR-imageExtent-01274`. Now uses `config` dimensions as primary source
  (matching Rust wgpu-hal `native.rs:189-197` pattern), with `CurrentExtent` only for clamping to
  the valid range. Returns `hal.ErrZeroArea` when clamped extent is zero.
  ([gogpu#98](https://github.com/gogpu/gogpu/issues/98))

- **Vulkan: unconditional viewport/scissor in BeginRenderPass** — viewport and scissor dynamic state
  was conditionally set only when render dimensions > 0. When zero-extent frames slipped through,
  the pipeline's dynamic state was never initialized, causing `VUID-vkCmdDraw-None-07831` and
  `VUID-vkCmdDraw-None-07832` validation errors. Now always sets viewport/scissor using
  `max(dim, 1)` as safety net.
  ([gogpu#98](https://github.com/gogpu/gogpu/issues/98))

### Changed

- **Public examples moved to `examples/`** — `compute-copy` and `compute-sum` moved from `cmd/` to
  `examples/` following Go project layout conventions. `cmd/` retains internal tools (vk-gen, backend tests).

## [0.16.10] - 2026-02-22

### Fixed

- **Vulkan: pre-acquire semaphore wait** (VK-IMPL-004) — Acquire semaphores are rotated across
  frames, but nothing guaranteed the GPU had consumed the previous wait before reuse, violating
  `VUID-vkAcquireNextImageKHR-semaphore-01779` on some drivers. Now tracks the submission fence
  value per acquire semaphore and waits before reuse, matching Rust wgpu's
  `previously_used_submission_index` pattern. Also adds binary fence pool tracking to
  `SubmitForPresent` which previously submitted with no fence at all.
  ([gogpu#98](https://github.com/gogpu/gogpu/issues/98))

### Dependencies

- naga v0.14.1 → v0.14.2 (GLSL GL_ARB_separate_shader_objects fix, golden snapshot tests)

## [0.16.9] - 2026-02-21

### Dependencies

- naga v0.14.0 → v0.14.1 (HLSL row_major matrices for DX12, GLSL namedExpressions leak fix for GLES)

## [0.16.8] - 2026-02-21

### Fixed

- **Metal: blank window on macOS** ([gogpu#89](https://github.com/gogpu/gogpu/issues/89)) —
  `Queue.Present()` only released the drawable reference without calling `presentDrawable:`.
  Now creates a dedicated command buffer for presentation matching the Rust wgpu pattern:
  `commandBuffer` → `presentDrawable:` → `commit`. Fixes blank rendering on macOS Tahoe M2 Max.

## [0.16.7] - 2026-02-21

### Dependencies

- naga v0.13.1 → v0.14.0 (Essential 15/15 reference shaders, 48 type aliases, 25 math ops, 20+ SPIR-V fixes)

## [0.16.6] - 2026-02-18

### Added

- **Metal backend debug logging** — 23 new `hal.Logger()` calls across the critical
  rendering path: `AcquireTexture`, `Submit`, `Present`, `BeginEncoding`/`EndEncoding`,
  `CreateCommandEncoder`, `Wait`/`WaitIdle`, `Destroy`, and all three ObjC block callback
  invocations (shared event, completion handler, frame completion). Enables diagnosis of
  blank window issues on macOS (gogpu/gogpu#89) and validates goffi callback delivery
  (go-webgpu/goffi#16). Metal backend now has ~38 log points, matching Vulkan/DX12 coverage.

### Changed

- **goffi** v0.3.8 → v0.3.9

## [0.16.5] - 2026-02-18

### Fixed

- **Vulkan per-encoder command pools** (VK-POOL-001) — Each `CreateCommandEncoder` now gets
  its own dedicated `VkCommandPool` + `VkCommandBuffer` pair, matching Rust wgpu-hal architecture.
  Eliminates race condition between per-frame bulk pool reset (`vkResetCommandPool`) and individual
  command buffer freeing (`vkFreeCommandBuffers`) that caused `vkBeginCommandBuffer(): Couldn't find
  VkCommandBuffer Object` access violation crashes. Pools are recycled via a thread-safe free list
  with lazy reset on next acquire. No API changes — `hal.Device` interface unchanged.

## [0.16.4] - 2026-02-18

Vulkan timeline semaphore fences, binary fence pool, hot-path allocation optimization,
and enterprise benchmarks. Internal performance improvements — no API changes.

### Added

- **Enterprise hot-path benchmarks** — 44+ benchmarks with `ReportAllocs()` covering Vulkan
  Submit/Present/Encoding cycle, descriptor operations, memory allocator, noop backend overhead,
  and cross-backend HAL interface. Table-driven sub-benchmarks for different sizes and workloads.
- **Compute shader SDF integration test** — End-to-end GPU test: WGSL SDF shader → naga compile →
  Vulkan compute pipeline → dispatch → ReadBuffer → CPU reference verification (256 pixels, ±0.01).
- **Compute shader examples** — `examples/compute-sum/` (parallel pairwise reduction) and
  `examples/compute-copy/` (scaled buffer copy) demonstrating the compute pipeline API.
- **Timestamp queries for compute passes** — `ComputePassTimestampWrites`, `CreateQuerySet`,
  `ResolveQuerySet` with full Vulkan implementation (`vkCmdWriteTimestamp`, `vkCmdCopyQueryPoolResults`).
  Other backends return `ErrTimestampsNotSupported`.
- **Software backend compute error** — `ErrComputeNotSupported` sentinel error with `errors.Is` support.
- **Compute shader documentation** — `docs/compute-shaders.md` (getting started guide) and
  `docs/compute-backends.md` (backend support matrix).

### Changed

- **Vulkan timeline semaphore fence** (VK-IMPL-001) — Single `VkSemaphore` with monotonic `uint64`
  counter replaces binary `VkFence` ring buffer on Vulkan 1.2+. Signal attached to real
  `vkQueueSubmit` (eliminates empty submit per frame). Replaces transfer fence state machine.
  Graceful fallback to binary fences on pre-1.2 drivers. Based on Rust wgpu-hal `Fence::TimelineSemaphore`.
- **Vulkan command buffer batch allocation** (VK-IMPL-002) — Batch-allocate 16 command buffers
  per `vkAllocateCommandBuffers` call (matches wgpu-hal `ALLOCATION_GRANULARITY`). Free/used list
  recycling per frame slot. Handles are valid after `vkResetCommandPool` (flag 0).
- **Vulkan binary fence pool** (VK-IMPL-003) — `fencePool` with per-submission tracking for
  Vulkan <1.2 where timeline semaphores are unavailable. Active/free lists with non-blocking
  `maintain()` polling, `signal()` fence acquisition, `wait()` with watermark fast-path.
  Replaces 2-slot binary fence ring buffer and separate transfer fence. Mirrors Rust wgpu-hal
  `FencePool` pattern. `deviceFence` now always created (never nil) — unified dual-path dispatch.
- **Vulkan hot-path allocation reduction** — `sync.Pool` for CommandEncoder, CommandBuffer,
  ComputePassEncoder, RenderPassEncoder. Stack-allocated `[3]vk.ClearValue` in BeginRenderPass.
  Removed CommandPool wrapper struct. Per-frame Submit uses pooled `[]vk.CommandBuffer` slices.
  Result: BeginEndEncoding 15→13 allocs, ComputePassBeginEnd 25→22 allocs, EncodeSubmitCycle 28→26 allocs.

### Fixed

- **Vulkan transfer fence race condition** — `Submit()` now waits for previous GPU work before
  resetting transfer fence, preventing "vkResetFences: pFences[0] is in use" validation error.
- **Vulkan swapchain image view leak** — `createSwapchain()` now calls `destroyResources()`
  (semaphores + image views) instead of `releaseSyncResources()` (semaphores only) when
  reconfiguring, preventing "VkImageView has not been destroyed" validation errors on shutdown.
- **Vulkan device destroy fence wait** — `Destroy()` waits for all in-flight frame slots
  before destroying fences, preventing fence-in-use errors during cleanup.

## [0.16.3] - 2026-02-16

### Added

- **`hal.Device.WaitIdle()` interface method** — Waits for all GPU work to complete before
  resource destruction. Implemented across all backends: Vulkan (`vkDeviceWaitIdle`),
  DX12 (`waitForGPU`), Metal (`waitUntilCompleted`), GLES (`glFinish`), noop/software (no-op).

### Fixed

- **Vulkan per-frame fence tracking** — Replaced single shared `frameFence` with per-slot
  `VkFence` objects (one per frame-in-flight). Each fence is only reset after `vkWaitForFences`
  confirms it is signaled. Fixes `vkResetFences(): pFences[0] is in use` validation error.
  Frame fence signaling moved from `Submit()` to `Present()` to avoid fence reuse across
  multiple submits per frame. Pattern based on Rust wgpu-hal FencePool design.

- **DX12 per-frame fence tracking** — Per-frame command allocator pool with timeline fence.
  `advanceFrame()` waits only for the specific old frame slot instead of all GPU work.
  Eliminates two `waitForGPU()` stalls per frame (in `BeginEncoding` and `Present`).

- **Metal per-frame fence tracking** — `maxFramesInFlight` semaphore (capacity 2) limits
  CPU-ahead-of-GPU buffering. `frameCompletionHandler` signals semaphore on GPU completion.
  Event-based `Wait()` replaces polling loop. Async `WriteTexture` via staging buffer and
  blit encoder.

- **GLES VSync on Windows** — Load `wglSwapIntervalEXT` via `wglGetProcAddress` during
  `Surface.Configure()`. Maps `PresentMode` to swap interval: Fifo=1 (VSync on),
  Immediate=0 (VSync off). Fixes 100% GPU usage on the GLES Windows backend.

## [0.16.2] - 2026-02-16

### Fixed

- **Metal autorelease pool LIFO violation** — Replaced stored autorelease pools with
  scoped pools that drain immediately within the same function. Previously, pools were
  stored in `CommandBuffer` structs and drained asynchronously via `FencePool`, causing
  LIFO violations when frame N+1 overlapped with frame N on the ObjC pool stack.
  macOS Tahoe (26.2) upgraded this from a warning to fatal SIGABRT. Fix matches the
  Rust wgpu-hal Metal backend pattern. Fixes gogpu/gogpu#83.

## [0.16.1] - 2026-02-15

### Fixed

- **Vulkan framebuffer cache invalidation** — `DestroyTextureView` now invalidates
  cached framebuffers before calling `vkDestroyImageView`, ensuring framebuffers that
  reference the view are destroyed first. Fixes Vulkan validation error:
  `vkDestroyImageView`/`vkDestroyFramebuffer` in use by `VkCommandBuffer`.

## [0.16.0] - 2026-02-15

Major release: full GLES rendering pipeline, structured logging across all backends,
MSAA support, and cross-backend stability fixes.

### Added

#### Structured Logging
- **`log/slog` integration** — All HAL backends now emit structured diagnostic logs
  via Go's standard `log/slog` package. Silent by default; enable with
  `slog.SetLogLoggerLevel(slog.LevelDebug)` or a custom handler. Zero overhead
  when logging is disabled.

#### OpenGL ES Backend (Full Rendering Pipeline)
- **WGSL-to-GLSL shader compilation** — End-to-end shader pipeline via naga:
  WGSL source is compiled to GLSL, then loaded via `glShaderSource`/`glCompileShader`.
  Includes VAO creation, FBO setup, and triangle rendering.
- **Offscreen FBO and MSAA textures** — Framebuffer objects for off-screen rendering,
  multi-sample texture support, and `CopyTextureToBuffer` readback path.
- **Vertex attributes, stencil state, color mask** — Full vertex attribute layout
  configuration, stencil test state, per-channel color write masks, and BGRA readback
  format conversion.
- **VAO, viewport, blend state, bind group commands** — Vertex Array Objects,
  viewport/scissor state, blend equation/factor configuration, and bind group
  resource binding.

#### Metal Backend
- **SetBindGroup** — Bind group resource binding for render and compute encoders.
- **WriteTexture** — GPU texture upload via staging buffer and blit encoder.
- **Fence synchronization** — CPU-GPU synchronization for command completion.

#### DX12 Backend
- **CreateBindGroup** — Bind group creation with SRV/CBV/sampler descriptor
  mapping to root parameter slots.
- **InfoQueue debug messages** — `ID3D12InfoQueue` captures validation
  errors/warnings when debug layer is enabled. `DrainDebugMessages()` reads
  and logs all pending messages after Submit and Present.

#### Vulkan Backend
- **MSAA render pass support** — Multi-sample render pass with automatic resolve
  attachment configuration. Includes depth/stencil usage flag fixes for MSAA targets.

### Fixed

#### DX12 Backend
- **GPU hang causing DPC_WATCHDOG_VIOLATION BSOD** — Resolved a device hang that
  triggered a Windows kernel watchdog timeout on some hardware configurations.
- **Texture resource state tracking** — Correct resource barriers via per-texture
  state tracking. Fixes rendering corruption from missing or incorrect
  COMMON/COPY_DEST/SHADER_RESOURCE transitions. Also fixes a COM reference leak.
- **MSAA resolve, view dimensions, descriptor recycling** — MSAA resolve copies
  now target the correct subresource. Texture view dimensions match the underlying
  resource. Descriptor recycling frees slots from the correct staging heaps.
- **Readback pitch alignment and barrier states** — Buffer readback row pitch is
  now aligned to D3D12_TEXTURE_DATA_PITCH_ALIGNMENT (256 bytes). Resource barriers
  use correct before/after states for copy operations.
- **Staging descriptor heaps** — SRV and sampler descriptors are now created in
  non-shader-visible staging heaps, then copied to shader-visible heaps via
  `CopyDescriptorsSimple`. Follows the DX12 specification requirement that
  `CopyDescriptorsSimple` source must be non-shader-visible. Prevents subtle
  rendering corruption on some hardware.
- **Descriptor recycling** — `TextureView.Destroy()` and `Sampler.Destroy()` now
  free descriptors from the correct staging heaps, enabling proper slot reuse.

#### Vulkan Backend
- **Descriptor pool allocation** — Always include all descriptor types (uniform buffer,
  storage buffer, sampled image, sampler, storage image) in pool creation. Fixes
  `VK_ERROR_OUT_OF_POOL_MEMORY` when bind groups reference previously unused types.
- **vkCmdSetBlendConstants FFI signature** — Corrected goffi calling convention to
  pass blend constants by pointer, matching the Vulkan specification.
- **Dynamic pipeline states** — All 4 dynamic states (viewport, scissor, stencil
  reference, blend constants) are now declared on every render pipeline. Prevents
  validation errors on drivers that require complete dynamic state declarations.

#### Metal Backend
- **Command buffer creation deferred to BeginEncoding** — `CreateCommandEncoder`
  eagerly created a Metal command buffer, conflicting with `BeginEncoding`'s guard
  (`cmdBuffer != 0`). Every `BeginEncoding` call returned "already recording" error,
  and the pre-allocated command buffer + autorelease pool were never released.
  At 60fps this leaked ~30GB in minutes. Fix: defer command buffer creation to
  `BeginEncoding`, matching the two-step pattern used by Vulkan and DX12 backends.
  (Fixes [#55])

#### GLES Backend
- **Surface resolve** — Correct resolve blit from MSAA renderbuffer to single-sample
  surface texture for presentation.

### Changed

- **Metal queue** — Eliminated `go vet` unsafe.Pointer warnings by using typed
  wrapper functions for Objective-C message sends.
- **DX12 descriptor heap management** — Free list recycling for descriptor slots,
  reducing allocation overhead for long-running applications.
- **naga v0.12.0 → v0.13.0** — GLSL backend improvements, HLSL/SPIR-V fixes

## [0.15.1] - 2026-02-13

Critical fixes across DX12, Metal, and Vulkan backends.

### Fixed

- **DX12 WriteBuffer** was a no-op stub, causing blank renders with uniform data
  - Staging buffer + `CopyBufferRegion` for DEFAULT heap (GPU-only) buffers
  - Direct CPU mapping for UPLOAD heap buffers (zero-copy path)
  - D3D12 auto-promotion from COMMON state for buffer copies
- **DX12 WriteTexture** was a no-op stub, textures never uploaded to GPU
  - Staging buffer + `CopyTextureRegion` with 256-byte row pitch alignment
  - Resource barriers: COMMON → COPY_DEST → SHADER_RESOURCE
- **DX12 shader compilation** produced empty DXBC bytecode
  - Added `d3dcompile` package — Pure Go bindings to d3dcompiler_47.dll
  - Wired `compileWGSLModule`: WGSL → naga HLSL → D3DCompile → DXBC
- **Metal memory leak** — 30GB+ memory usage on macOS (Issue #55)
  - `FreeCommandBuffer` was a no-op — command buffers never released after submit
  - NSString labels leaked in `BeginEncoding`, `BeginComputePass`, `CreateBuffer`, `CreateTexture`

### Added

- **Vulkan debug messenger** — validation errors now logged via `log.Printf` (Issue #53)
  - `VK_EXT_debug_utils` messenger created when `InstanceFlagsDebug` is set
  - Captures ERROR and WARNING severity from validation layers
  - Cross-platform callback via `goffi/ffi.NewCallback`
  - Zero overhead when debug mode is off

## [0.15.0] - 2026-02-10

HAL Queue ReadBuffer for GPU→CPU data transfer, enabling compute shader result readback.

### Added

#### HAL Interface
- **`ReadBuffer`** on `Queue` interface — GPU→CPU buffer readback for storage/staging buffers
  - Maps buffer memory, copies data to Go byte slice, unmaps
  - Enables compute shader pipelines (e.g., SDF rendering) to read results back to CPU
  - Implemented in Vulkan backend via `vkMapMemory`/`vkUnmapMemory`

### Changed

- **naga** dependency updated v0.11.1 → v0.12.0 — adds `OpFunctionCall`, compute shader codegen fixes
- **golang.org/x/sys** updated v0.39.0 → v0.41.0

## [0.14.0] - 2026-02-09

Debug toolkit for GPU resource management and error handling.

### Added

#### Debug & Diagnostics (`core/`)
- **GPU Resource Leak Detection** — Track unreleased GPU resources at runtime
  - `SetDebugMode(true)` enables tracking with zero overhead when disabled (~1ns atomic load)
  - `ReportLeaks()` returns `LeakReport` with per-type counts (Buffer, Texture, Device, etc.)
  - `ResetLeakTracker()` for test cleanup
  - Integrated into Device, Buffer, Instance, CommandEncoder lifecycle
- **W3C WebGPU Error Scopes** — Programmatic GPU error capture per the WebGPU spec
  - `ErrorScopeManager` with LIFO stack-based scopes
  - `ErrorFilter`: Validation, OutOfMemory, Internal
  - `GPUError` type implementing Go `error` interface
  - Device integration: `device.PushErrorScope()`, `device.PopErrorScope()`
  - Lazy initialization, thread-safe via internal mutex
- **Thread Safety Tests** — Concurrent access validation
  - Concurrent leak tracking (track/untrack from 50+ goroutines)
  - Concurrent error scope operations (push/pop/report)
  - Concurrent instance creation and adapter requests

### Changed

- **naga** dependency updated v0.11.0 → v0.11.1 — fixes SPIR-V OpLogicalAnd, comparison/shift opcodes, variable initializers, runtime-sized arrays

## [0.13.2] - 2026-02-07

### Changed

- **naga** dependency updated v0.10.0 → v0.11.0 — fixes SPIR-V `if/else` GPU hang, adds 55 new WGSL built-in functions

## [0.13.1] - 2026-02-06

### Fixed

- **Render pass InitialLayout for LoadOpLoad** — Set correct `InitialLayout` when `LoadOp` is `Load` instead of unconditional `ImageLayoutUndefined`. Previously, Vulkan was allowed to discard image contents between render passes, causing ClearColor output to be lost (black background instead of the expected color). Affects both color and depth/stencil attachments.

## [0.13.0] - 2026-02-01

Major HAL interface additions: format capabilities, array textures, and render bundles.

### Added

#### Format & Surface Capabilities
- **GetTextureFormatCapabilities** — Query actual Vulkan format capabilities
  - Returns TextureFormatCapabilityFlags based on `vkGetPhysicalDeviceFormatProperties`
  - No more hardcoded flags — real hardware support detection
- **GetSurfaceCapabilities** — Query surface capabilities from Vulkan
  - Uses `vkGetPhysicalDeviceSurfaceFormatsKHR` and `vkGetPhysicalDeviceSurfacePresentModesKHR`
  - Returns real supported formats, present modes, and alpha modes

#### Array Textures & Cubemaps
- **Array texture support** — Proper VkImageViewType selection
  - `VK_IMAGE_VIEW_TYPE_2D_ARRAY` for 2D array textures
  - `VK_IMAGE_VIEW_TYPE_CUBE` for cubemaps (6 layers)
  - `VK_IMAGE_VIEW_TYPE_CUBE_ARRAY` for cubemap arrays
- **ArrayLayers tracking** — Separate from depth dimension in Texture struct

#### Render Bundles
- **RenderBundleEncoder interface** — Pre-record render commands for reuse
  - SetPipeline, SetBindGroup, SetVertexBuffer, SetIndexBuffer
  - Draw, DrawIndexed, Finish
- **RenderBundle interface** — Execute pre-recorded commands
- **Vulkan implementation** — Secondary command buffers with `VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT`
- **ExecuteBundle** — Execute render bundles via `vkCmdExecuteCommands`

#### HAL Interface Extensions
- **ResetFence** — Reset fence to unsignaled state
- **GetFenceStatus** — Non-blocking fence status check
- **FreeCommandBuffer** — Explicit command buffer cleanup
- **CreateRenderBundleEncoder** / **DestroyRenderBundle** — Bundle lifecycle

### Changed
- All HAL backends updated with stub implementations for new interface methods

## [0.12.0] - 2026-01-30

### Added

- **NativeHandle interface** (`hal/`) — Access raw GPU handles for interop
  - `NativeTextureHandle()` returns platform-specific texture handle
  - Enables integration with external graphics libraries

### Fixed

- **Vulkan texture rendering** — Critical BufferRowLength fix
  - `BufferRowLength` now correctly specified in **texels**, not bytes
  - Fixes aspect ratio distortion (squashed circles → proper circles)
  - Root cause: Vulkan `VkBufferImageCopy` expects texel count, not byte count

- **WriteBuffer support** — Buffer memory mapping implementation
  - Proper staging buffer creation and memory mapping
  - Fixes texture upload pipeline

### Changed

- **Vulkan pipeline creation** — Code cleanup and refactoring
- **Update naga v0.8.4 → v0.9.0** — Sampler types, swizzle, SPIR-V fixes

## [0.11.2] - 2026-01-29

### Changed

- **Update gputypes to v0.2.0** for webgpu.h spec-compliant enum values
  - All enum values now match official WebGPU C header specification
  - Binary compatibility with wgpu-native and other WebGPU implementations

### Fixed

- **CompositeAlphaMode naming** — Fixed `PreMultiplied` → `Premultiplied` in all HAL adapters
  - Matches webgpu.h spec naming convention
  - Affected: Vulkan, DX12, GLES, Metal, Noop, Software adapters

## [0.11.1] - 2026-01-29

### Breaking Changes

- **Removed `types/` package** — Use `github.com/gogpu/gputypes` instead
  - All WebGPU types now come from shared `gputypes` package
  - Import `github.com/gogpu/gputypes` for TextureFormat, BufferUsage, etc.
  - 1,745 lines removed, unified ecosystem types

### Changed

- All packages now import `gputypes` for WebGPU type definitions
- **HAL types are now gputypes aliases** — No more type converters needed!
  - `hal.PresentMode` = `gputypes.PresentMode`
  - `hal.CompositeAlphaMode` = `gputypes.CompositeAlphaMode`
- 97 files updated for consistent type usage

### Migration

```go
// Before (wgpu v0.10.x)
import "github.com/gogpu/wgpu/types"
types.TextureFormatRGBA8Unorm

// After (wgpu v0.11.1)
import "github.com/gogpu/gputypes"
gputypes.TextureFormatRGBA8Unorm
```

## [0.10.3] - 2026-01-28

Enterprise-level multi-thread architecture for window responsiveness.

### Added

#### Internal
- **Thread Package** (`internal/thread/`) — Cross-platform thread abstraction
  - `Thread` — Dedicated OS thread with `runtime.LockOSThread()` for GPU operations
  - `RenderLoop` — Manages UI/render thread separation with deferred resize
  - `Call()`, `CallVoid()`, `CallAsync()` — Sync/async thread communication
  - `RequestResize()` / `ConsumePendingResize()` — Thread-safe resize coordination
  - Comprehensive tests (`thread_test.go`)

#### Vulkan Triangle Demo
- **Multi-Thread Architecture** — Ebiten-style separation for responsive windows
  - Main thread: Win32 message pump only (`runtime.LockOSThread()` in `init()`)
  - Render thread: All GPU operations including `vkDeviceWaitIdle`
  - Deferred swapchain resize: size captured in WM_SIZE, applied on render thread
  - No more "Not Responding" during resize/drag operations

#### Windows Platform
- **WM_SETCURSOR Handling** — Proper cursor restoration after resize
  - Fixes resize cursor staying 5-10 seconds after resize ends
  - Arrow cursor explicitly set when mouse enters client area

### Changed

#### HAL/Vulkan
- Removed unused fence wrapper functions from `swapchain.go`
  - `vkCreateFenceSwapchain`, `vkDestroyFenceSwapchain`
  - `vkWaitForFencesSwapchain`, `vkResetFencesSwapchain`
  - `vkGetFenceStatusSwapchain`

### Architecture

The multi-thread pattern follows Ebiten/Gio best practices:

```
Main Thread (OS Thread 0)     Render Thread (Dedicated)
├─ runtime.LockOSThread()     ├─ runtime.LockOSThread()
├─ Win32 Message Pump         ├─ Vulkan Device Operations
├─ WM_SIZE → RequestResize()  ├─ ConsumePendingResize()
└─ PollEvents()               ├─ vkDeviceWaitIdle (non-blocking UI!)
                              └─ Acquire → Render → Present
```

This architecture ensures:
- Window remains responsive during GPU operations
- Swapchain recreation doesn't freeze UI
- Proper handling of modal resize loops (WM_ENTERSIZEMOVE/WM_EXITSIZEMOVE)

## [0.10.2] - 2026-01-24

### Changed

- **goffi v0.3.8** — Fixed CGO build tag consistency ([#43](https://github.com/gogpu/wgpu/issues/43))
  - Clear error message when building with CGO enabled: `undefined: GOFFI_REQUIRES_CGO_ENABLED_0`
  - Consistent `!cgo` build tags across all FFI files
  - See [goffi v0.3.8 release notes](https://github.com/go-webgpu/goffi/releases/tag/v0.3.8)

## [0.10.1] - 2026-01-16

Window responsiveness fix for Vulkan swapchain.

### Added

#### HAL
- **ErrNotReady Error** — New error for non-blocking acquire signaling
  - Returned when swapchain image is not ready yet
  - Signals caller to skip frame without error

### Changed

#### HAL/Vulkan
- **Non-blocking swapchain acquire** — Improved window responsiveness
  - Use 16ms timeout instead of infinite wait in `acquireNextImage()`
  - Return `ErrNotReady` on timeout instead of blocking forever
  - Don't advance semaphore rotation on timeout (matches wgpu-hal pattern)
  - Based on wgpu-hal `vulkan/swapchain/native.rs` implementation

### Fixed
- Window lag during resize/drag operations on Windows
- "Not responding" window state during GPU-bound rendering

## [0.10.0] - 2026-01-15

New HAL backend integration layer for unified multi-backend support.

### Added

#### Core
- **Backend Interface** — New abstraction for HAL backend management
  - `Backend` interface with `Name()`, `CreateInstance()`, `SupportsWindow()` methods
  - `Resource` interface for GPU resource lifecycle management
  - Platform-independent backend selection

- **HAL Backend Integration** — Seamless backend auto-registration
  - `hal/allbackends` package for platform-specific registration
  - Vulkan backend auto-registered on Windows/Linux
  - Metal backend auto-registered on macOS
  - Import `_ "github.com/gogpu/wgpu/hal/allbackends"` to enable all available backends

- **Enhanced Instance** — HAL backend support in core.Instance
  - `Instance.Backend()` returns active backend
  - `Instance.AvailableBackends()` lists registered backends
  - Automatic backend selection based on platform

#### HAL
- **Backend Init Functions** — Auto-registration via `init()`
  - `hal/vulkan/init.go` — Registers Vulkan backend
  - `hal/metal/init.go` — Registers Metal backend

### Changed
- Instance creation now uses HAL backend abstraction internally

## [0.9.3] - 2026-01-10

Critical Intel Vulkan fixes: VkRenderPass support, wgpu-style swapchain synchronization.

### Added

#### HAL
- **ErrDriverBug Error** — New error type for driver specification violations
  - Returned when GPU driver violates API spec (e.g., returns success but invalid handle)
  - Provides actionable guidance: update driver, try different backend, or use software rendering

#### Vulkan Backend
- **VkRenderPass Support** — Classic render pass implementation for Intel compatibility
  - New `renderpass.go` with VkRenderPass and VkFramebuffer management
  - Switched from VK_KHR_dynamic_rendering (broken on Intel) to classic approach
  - Works across all GPU vendors
- **wgpu-Style Swapchain Synchronization** — Proper frame pacing for Windows/Intel
  - Rotating acquire semaphores (one per max frames in flight)
  - Per-image present semaphores
  - Post-acquire fence wait (fixes "Not Responding" on Windows)
  - Per-acquire fence tracking for stutter-free rendering
- **Fence Status Optimization** — Skip unnecessary fence waits
  - `vkGetFenceStatus` check before blocking wait
  - Improves frame latency when GPU is already done
- **Device Management** — New methods for resource management
  - `Device.WaitIdle()` — Wait for all GPU operations
  - `Device.ResetCommandPool()` — Reset all command buffers
- **WSI Function Loading** — Explicit loading of Window System Integration functions

### Fixed

#### Vulkan Backend
- **Intel Null Pipeline Workaround** — Defensive check for Intel Vulkan driver bug
  - Intel Iris Xe drivers may return `VK_SUCCESS` but write `VK_NULL_HANDLE` to pipeline
  - Returns `hal.ErrDriverBug` instead of crashing
- **goffi Pointer Argument Passing** — Fixed FFI calling convention
  - goffi expects pointer-to-pointer pattern for pointer arguments
- **vkGetDeviceProcAddr Loading** — Fixed device function loading on Intel
- **Validation Layer Availability** — Gracefully skip validation if Vulkan SDK not installed

### Changed
- Updated naga dependency v0.8.3 → v0.8.4 (SPIR-V instruction ordering fix)

### Dependencies
- `github.com/gogpu/naga` v0.8.4 (was v0.8.3)

## [0.9.2] - 2026-01-05

### Fixed

#### Metal Backend
- **NSString Double-Free** — Fix crash on autorelease pool drain ([#39])
  - `NSString()` used `stringWithUTF8String:` returning autoreleased object
  - Callers called `Release()` causing double-free when pool drained
  - Fix: Use `alloc/initWithUTF8String:` for +1 retained ownership

[#39]: https://github.com/gogpu/wgpu/pull/39

## [0.9.1] - 2026-01-05

### Fixed

#### Vulkan Backend
- **vkDestroyDevice Memory Leak** — Fixed memory leak when destroying Vulkan devices ([#32])
  - Device was not properly destroyed due to missing goffi call
  - Now correctly calls `vkDestroyDevice` via `ffi.CallFunction` with `SigVoidHandlePtr` signature
- **Features Mapping** — Implemented `featuresFromPhysicalDevice()` ([#33])
  - Maps 9 Vulkan features to WebGPU features (BC, ETC2, ASTC, IndirectFirstInstance, etc.)
  - Reference: wgpu-hal/src/vulkan/adapter.rs:584-829
- **Limits Mapping** — Implemented proper Vulkan→WebGPU limits mapping ([#34])
  - Maps 25+ hardware limits from `VkPhysicalDeviceLimits`
  - Includes: texture dimensions, descriptor limits, buffer limits, compute limits
  - Reference: wgpu-hal/src/vulkan/adapter.rs:1254-1392

[#32]: https://github.com/gogpu/wgpu/issues/32
[#33]: https://github.com/gogpu/wgpu/issues/33
[#34]: https://github.com/gogpu/wgpu/issues/34

## [0.9.0] - 2026-01-05

### Added

#### Core-HAL Bridge
- **Snatchable Pattern** — Safe deferred resource destruction with `Snatchable[T]` wrapper
- **TrackerIndex Allocator** — Efficient dense index allocation for resource state tracking
- **Buffer State Tracker** — Tracks buffer usage states for validation
- **Core Device with HAL** — `NewDevice()` creates device with HAL backend integration
- **Core Buffer with HAL** — `Device.CreateBuffer()` creates GPU-backed buffers
- **Core CommandEncoder** — Command recording with HAL dispatch

### Changed
- **Code Quality** — Replaced 58 TODO comments with proper documentation notes
  - Core layer: Deprecated legacy ID-based API functions with HAL-based alternatives
  - HAL backends: Documented feature gaps with version targets (v0.5.0, v0.6.0)

### Known Limitations (Vulkan Backend)

The following features are not yet fully implemented in the Vulkan backend:

| Feature | Status | Target |
|---------|--------|--------|
| Feature Detection | ~~Returns 0~~ **Fixed in v0.9.1** | ✅ |
| Limits Mapping | ~~Uses defaults~~ **Fixed in v0.9.1** | ✅ |
| Array Textures | Single layer only | v0.10.0 |
| Render Bundles | Not implemented | v0.10.0 |
| Timestamp Period | Hardcoded to 1.0 | v0.10.0 |

**Note:** Basic rendering (triangles, textures, compute) works correctly. These limitations affect capability reporting and advanced features only.

## [0.8.8] - 2026-01-04

### Fixed

#### CI
- **Metal Tests on CI** — Skip Metal tests on GitHub Actions (Metal unavailable in virtualized macOS)
  - See: https://github.com/actions/runner-images/discussions/6138

### Changed
- Updated dependency: `github.com/gogpu/naga` v0.8.2 → v0.8.3
  - Fixes MSL `[[position]]` attribute placement (now on struct member, not function)

## [0.8.7] - 2026-01-04

### Fixed

#### Metal Backend (ARM64)
- **ObjC Typed Arguments** — Proper type-safe wrappers for ARM64 AAPCS64 ABI compliance
- **Shader Creation** — Improved error handling in Metal shader module creation
- **Pipeline Creation** — Better error messages for render pipeline failures

### Added
- **Metal ObjC Tests** — Comprehensive test coverage for ObjC interop (`objc_test.go`)
- **Surface Tests** — Metal surface creation and configuration tests (`surface_test.go`)

### Changed
- Updated dependency: `github.com/go-webgpu/goffi` v0.3.6 → v0.3.7
- Updated dependency: `github.com/gogpu/naga` v0.8.1 → v0.8.2

### Contributors
- @ppoage — ARM64 ObjC fixes and Metal backend testing

## [0.8.6] - 2025-12-29

### Fixed
- **Metal Double Present Issue** — Removed duplicate `[drawable present]` call in `Queue.Present()`
  - `presentDrawable:` is already scheduled in `Submit()` before command buffer commit
  - Duplicate present was causing synchronization issues on some Metal drivers

### Changed
- Updated dependency: `github.com/go-webgpu/goffi` v0.3.5 → v0.3.6
  - **ARM64 HFA Returns** — `NSRect` (4×float64) now correctly returns all values on Apple Silicon
  - **Large Struct Returns** — Structs >16 bytes properly use X8 register for implicit pointer
  - **Fixes macOS ARM64 blank window** — `GetSize()` no longer returns (0,0) on M1/M2/M3/M4 Macs
  - Resolves [gogpu/gogpu#24](https://github.com/gogpu/gogpu/issues/24)

## [0.8.5] - 2025-12-29

### Added
- **DX12 Backend Registration** — DirectX 12 backend now auto-registers on Windows
  - Added `hal/dx12/init.go` with `RegisterBackend()` call
  - DX12 backend (~12.7K LOC) now available alongside Vulkan on Windows
  - Windows backend priority: Vulkan → DX12 → GLES → Software

## [0.8.4] - 2025-12-29

### Changed
- Updated dependency: `github.com/gogpu/naga` v0.8.0 → v0.8.1
  - Fixes missing `clamp()` built-in function in WGSL shader compilation
  - Adds comprehensive math function tests

## [0.8.3] - 2025-12-29

### Fixed
- **Metal macOS Blank Window** (Issue [gogpu/gogpu#24](https://github.com/gogpu/gogpu/issues/24))
  - Root cause: `[drawable present]` called separately after command buffer commit
  - Fix: Schedule `presentDrawable:` on command buffer BEFORE `commit` (Metal requirement)
  - Added `SetDrawable()` method to CommandBuffer for drawable attachment
  - Added `Drawable()` accessor to SurfaceTexture

- **Metal TextureView NSRange Parameters**
  - Root cause: `newTextureViewWithPixelFormat:textureType:levels:slices:` expects `NSRange` structs
  - Fix: Pass `NSRange` struct pointers instead of raw integers
  - Fixed array layer count calculation (was previously ignored)

## [0.8.2] - 2025-12-29

### Changed
- Updated dependency: `github.com/gogpu/naga` v0.6.0 → v0.8.0
  - HLSL backend for DirectX 11/12
  - Code quality and SPIR-V bug fixes
  - All 4 shader backends now stable
- Updated dependency: `github.com/go-webgpu/goffi` v0.3.3 → v0.3.5

## [0.8.1] - 2025-12-28

### Fixed
- **DX12 COM Calling Convention Bug** — Fixes device operations on Intel GPUs
  - Root cause: D3D12 methods returning structs require `this` pointer first, output pointer second
  - Affected methods: `GetCPUDescriptorHandleForHeapStart`, `GetGPUDescriptorHandleForHeapStart`,
    `GetDesc` (multiple types), `GetResourceAllocationInfo`
  - Reference: [D3D12 Struct Return Convention](https://joshstaiger.org/notes/C-Language-Problems-in-Direct3D-12-GetCPUDescriptorHandleForHeapStart.html)

- **Vulkan goffi Argument Passing Bug** — Fixes Windows crash (Exception 0xc0000005)
  - Root cause: vk-gen generated incorrect FFI calls after syscall→goffi migration
  - Before: `unsafe.Pointer(ptr)` passed pointer value directly
  - After: `unsafe.Pointer(&ptr)` passes pointer TO pointer (goffi requirement)
  - Affected all Vulkan functions with pointer parameters

### Added
- **DX12 Integration Test** (`cmd/dx12-test`) — Validates DX12 backend on Windows
  - Tests: backend creation, instance, adapter enumeration, device, pipeline layout

- **Compute Shader Support (Phase 2)** — Core API implementation
  - `ComputePipelineDescriptor` and `ProgrammableStage` types
  - `DeviceCreateComputePipeline()` and `DeviceDestroyComputePipeline()` functions
  - `ComputePassEncoder` with SetPipeline, SetBindGroup, Dispatch, DispatchIndirect
  - `CommandEncoderImpl.BeginComputePass()` for compute pass creation
  - Bind group index validation (0-3 per WebGPU spec)
  - Indirect dispatch offset alignment validation (4-byte)
  - Comprehensive tests (~700 LOC) with concurrent access testing

- **HAL Compute Infrastructure (Phase 1)**
  - GLES: `glDispatchCompute`, `glMemoryBarrier`, compute shader constants
  - DX12: `SetBindGroup` for ComputePassEncoder/RenderPassEncoder
  - Metal: Pipeline workgroup size extraction from naga IR

## [0.8.0] - 2025-12-26

### Added
- **DirectX 12 Backend** — Complete HAL implementation (~12K LOC)
  - Pure Go COM bindings via syscall (no CGO!)
  - D3D12 API access via COM interface vtables
  - DXGI integration for swapchain and adapter enumeration
  - Descriptor heap management (CBV/SRV/UAV, Sampler, RTV, DSV)
  - Flip model swapchain with tearing support (VRR)
  - Command list recording with resource barriers
  - Root signature and PSO creation
  - Buffer, Texture, TextureView, Sampler resources
  - RenderPipeline, ComputePipeline creation
  - Full format conversion (WebGPU → DXGI)

- **Metal CommandEncoder Test** — Regression test for Issue #24

### Changed
- All 5 HAL backends now complete:
  - Vulkan (~27K LOC) — Windows, Linux, macOS
  - Metal (~3K LOC) — macOS, iOS
  - DX12 (~12K LOC) — Windows
  - GLES (~7.5K LOC) — Windows, Linux
  - Software (~10K LOC) — All platforms

### Fixed
- Metal encoder test updated to use `IsRecording()` method instead of non-existent field

## [0.7.2] - 2025-12-26

### Fixed
- **Metal CommandEncoder State Bug** — Fixes Issue [#24](https://github.com/gogpu/wgpu/issues/24)
  - Root cause: `isRecording` flag was not set in `CreateCommandEncoder()`
  - Caused `BeginRenderPass()` to return `nil` on macOS
  - Fix: Removed boolean flag, use `cmdBuffer != 0` as state indicator
  - Follows wgpu-rs pattern where `Option<CommandBuffer>` presence indicates state
  - Added `IsRecording()` method for explicit state checking

### Changed
- Updated `github.com/gogpu/naga` dependency from v0.5.0 to v0.6.0

## [0.7.1] - 2025-12-26

### Added
- **ErrZeroArea error** — Sentinel error for zero-dimension surface configuration
  - Matches wgpu-core `ConfigureSurfaceError::ZeroArea` pattern
  - Comprehensive unit tests in `hal/error_test.go`

### Fixed
- **macOS Zero Dimension Crash** — Fixes Issue [#20](https://github.com/gogpu/gogpu/issues/20)
  - Added zero-dimension validation to all `Surface.Configure()` implementations
  - Returns `ErrZeroArea` when width or height is zero
  - Affected backends: Metal, Vulkan, GLES (Linux/Windows), Software
  - Follows wgpu-core pattern: "Wait to recreate the Surface until the window has non-zero area"

### Notes
- This fix allows proper handling of minimized windows and macOS timing issues
- Window becomes visible asynchronously on macOS; initial dimensions may be 0,0

## [0.7.0] - 2025-12-24

### Added
- **Metal WGSL→MSL Compilation** — Full shader compilation pipeline via naga v0.5.0
  - Parse WGSL source
  - Lower to intermediate representation
  - Compile to Metal Shading Language (MSL)
  - Create MTLLibrary from MSL source
- **CreateRenderPipeline** — Complete Metal implementation (~120 LOC)
  - Get vertex/fragment functions from library
  - Configure color attachments and blending
  - Create MTLRenderPipelineState

### Changed
- Added `github.com/gogpu/naga v0.5.0` dependency

## [0.6.1] - 2025-12-24

### Fixed
- **macOS ARM64 SIGBUS crash** — Corrected goffi API usage in Metal backend
  - Fixed pointer argument passing pattern for Objective-C runtime calls
  - Resolved SIGBUS errors on Apple Silicon (M1/M2/M3) systems
- **GLES/EGL CI integration tests** — Implemented EGL surfaceless platform
  - Added `EGL_MESA_platform_surfaceless` support for headless testing
  - Added `QueryClientExtensions()` and `HasSurfacelessSupport()` functions
  - Updated `DetectWindowKind()` to prioritize surfaceless in CI environments
  - Removed Xvfb dependency, using Mesa llvmpipe software renderer
- **staticcheck SA5011 warnings** — Added explicit returns after `t.Fatal()` calls

### Changed
- Updated goffi to v0.3.2 for ARM64 macOS compatibility
- CI workflow now uses `LIBGL_ALWAYS_SOFTWARE=1` for reliable headless EGL

## [0.6.0] - 2025-12-23

### Added
- **Metal backend** (`hal/metal/`) — Pure Go via goffi (~3K LOC)
  - Objective-C runtime bindings via goffi (go-webgpu/goffi)
  - Metal framework access: MTLDevice, MTLCommandQueue, MTLCommandBuffer
  - Render encoder: MTLRenderCommandEncoder, MTLRenderPassDescriptor
  - Resource management: MTLBuffer, MTLTexture, MTLSampler
  - Pipeline state: MTLRenderPipelineState, MTLDepthStencilState
  - Surface presentation via CAMetalLayer
  - Format conversion: WebGPU → Metal texture formats
  - Cross-compilable from Windows/Linux to macOS

### Changed
- Updated ecosystem: gogpu v0.5.0 (macOS Cocoa), naga v0.5.0 (MSL backend)
- Pre-release check script now uses kolkov/racedetector (Pure Go, no CGO)

### Notes
- **Community Testing Requested**: Metal backend needs testing on real macOS systems (12+ Monterey)
- Requires naga v0.5.0 for MSL shader compilation

## [0.5.0] - 2025-12-19

### Added
- **Software rasterization pipeline** (`hal/software/raster/`) — Full CPU-based triangle rendering
  - Edge function (Pineda) algorithm with top-left fill rule
  - Perspective-correct attribute interpolation
  - Depth buffer with 8 compare functions (Never, Less, Equal, LessEqual, etc.)
  - Stencil buffer with 8 operations (Keep, Zero, Replace, IncrementClamp, etc.)
  - 13 blend factors, 5 blend operations (WebGPU spec compliant)
  - 6-plane frustum clipping (Sutherland-Hodgman algorithm)
  - Backface culling (CW/CCW winding)
  - 8x8 tile-based rasterization for cache locality
  - Parallel rasterization with worker pool
  - Incremental edge evaluation (O(1) per pixel stepping)
  - ~6K new lines of code, 70+ tests
- **Callback-based shader system** (`hal/software/shader/`)
  - `VertexShaderFunc` and `FragmentShaderFunc` interfaces
  - Built-in shaders: SolidColor, VertexColor, Textured
  - Custom shader support for flexible rendering
  - Matrix utilities (Mat4, transforms)
  - ~1K new lines of code, 30+ tests

### Changed
- Pre-release check script now matches CI behavior for go vet exclusions
- Improved WSL fallback for race detector tests

## [0.4.0] - 2025-12-13

### Added
- **Linux support for OpenGL ES backend** (`hal/gles/`) via EGL
  - EGL bindings using goffi (Pure Go FFI)
  - Platform detection: X11, Wayland, Surfaceless (headless)
  - Full Device and Queue HAL implementations
  - CI integration tests with Mesa software renderer
  - ~4000 new lines of code

## [0.3.0] - 2025-12-10

### Added
- **Software backend** (`hal/software/`) - CPU-based rendering for headless scenarios
  - Real data storage for buffers and textures
  - Clear operations (fill framebuffer with color)
  - Buffer/texture copy operations
  - Thread-safe access with `sync.RWMutex`
  - `Surface.GetFramebuffer()` for pixel readback
  - 11 unit tests
  - Build tag: `-tags software`
- Use cases: CI/CD testing, server-side image generation, embedded systems

## [0.2.0] - 2025-12-08

### Added
- **Vulkan backend** (`hal/vulkan/`) - Complete HAL implementation (~27K LOC)
  - Auto-generated bindings from official Vulkan XML specification
  - Memory allocator with buddy allocation
  - Vulkan 1.3 dynamic rendering
  - Swapchain management with automatic recreation
  - Complete resource support: Buffer, Texture, Sampler, Pipeline, etc.
  - 93 unit tests
- Native Go backend integration with gogpu/gogpu

### Changed
- Backend registration system improved

## [0.1.0] - 2025-12-07

### Added
- Initial release
- **Types package** (`types/`) - WebGPU type definitions
  - Backend types (Vulkan, Metal, DX12, GL)
  - 100+ texture formats
  - Buffer, sampler, shader types
  - Vertex formats with size calculations
- **Core package** (`core/`) - Validation and state management
  - Type-safe ID system with generics
  - Epoch-based use-after-free prevention
  - Hub with 17 resource registries
  - 127 tests with 95% coverage
- **HAL package** (`hal/`) - Hardware abstraction layer
  - Backend, Instance, Adapter, Device, Queue interfaces
  - Resource interfaces
  - Command encoding
  - Backend registration system
  - 54 tests with 94% coverage
- **Noop backend** (`hal/noop/`) - Reference implementation for testing
- **OpenGL ES backend** (`hal/gles/`) - Pure Go via goffi (~3.5K LOC)

[#55]: https://github.com/gogpu/wgpu/issues/55
[Unreleased]: https://github.com/gogpu/wgpu/compare/v0.35.0...HEAD
[0.35.0]: https://github.com/gogpu/wgpu/compare/v0.34.15...v0.35.0
[0.34.14]: https://github.com/gogpu/wgpu/compare/v0.34.13...v0.34.14
[0.17.0]: https://github.com/gogpu/wgpu/compare/v0.16.17...v0.17.0
[0.16.14]: https://github.com/gogpu/wgpu/compare/v0.16.13...v0.16.14
[0.16.13]: https://github.com/gogpu/wgpu/compare/v0.16.12...v0.16.13
[0.16.12]: https://github.com/gogpu/wgpu/compare/v0.16.11...v0.16.12
[0.16.11]: https://github.com/gogpu/wgpu/compare/v0.16.10...v0.16.11
[0.16.10]: https://github.com/gogpu/wgpu/compare/v0.16.9...v0.16.10
[0.16.9]: https://github.com/gogpu/wgpu/compare/v0.16.8...v0.16.9
[0.16.8]: https://github.com/gogpu/wgpu/compare/v0.16.7...v0.16.8
[0.16.7]: https://github.com/gogpu/wgpu/compare/v0.16.6...v0.16.7
[0.16.6]: https://github.com/gogpu/wgpu/compare/v0.16.5...v0.16.6
[0.16.5]: https://github.com/gogpu/wgpu/compare/v0.16.4...v0.16.5
[0.16.4]: https://github.com/gogpu/wgpu/compare/v0.16.3...v0.16.4
[0.16.3]: https://github.com/gogpu/wgpu/compare/v0.16.2...v0.16.3
[0.16.2]: https://github.com/gogpu/wgpu/compare/v0.16.1...v0.16.2
[0.16.1]: https://github.com/gogpu/wgpu/compare/v0.16.0...v0.16.1
[0.16.0]: https://github.com/gogpu/wgpu/compare/v0.15.1...v0.16.0
[0.15.1]: https://github.com/gogpu/wgpu/compare/v0.15.0...v0.15.1
[0.15.0]: https://github.com/gogpu/wgpu/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/gogpu/wgpu/compare/v0.13.2...v0.14.0
[0.13.2]: https://github.com/gogpu/wgpu/compare/v0.13.1...v0.13.2
[0.13.1]: https://github.com/gogpu/wgpu/compare/v0.13.0...v0.13.1
[0.13.0]: https://github.com/gogpu/wgpu/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/gogpu/wgpu/compare/v0.11.2...v0.12.0
[0.11.2]: https://github.com/gogpu/wgpu/compare/v0.11.1...v0.11.2
[0.11.1]: https://github.com/gogpu/wgpu/compare/v0.10.3...v0.11.1
[0.10.3]: https://github.com/gogpu/wgpu/compare/v0.10.2...v0.10.3
[0.10.2]: https://github.com/gogpu/wgpu/compare/v0.10.1...v0.10.2
[0.10.1]: https://github.com/gogpu/wgpu/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/gogpu/wgpu/compare/v0.9.3...v0.10.0
[0.9.3]: https://github.com/gogpu/wgpu/compare/v0.9.2...v0.9.3
[0.9.2]: https://github.com/gogpu/wgpu/compare/v0.9.1...v0.9.2
[0.9.1]: https://github.com/gogpu/wgpu/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/gogpu/wgpu/compare/v0.8.8...v0.9.0
[0.8.8]: https://github.com/gogpu/wgpu/compare/v0.8.7...v0.8.8
[0.8.7]: https://github.com/gogpu/wgpu/compare/v0.8.6...v0.8.7
[0.8.6]: https://github.com/gogpu/wgpu/compare/v0.8.5...v0.8.6
[0.8.5]: https://github.com/gogpu/wgpu/compare/v0.8.4...v0.8.5
[0.8.4]: https://github.com/gogpu/wgpu/compare/v0.8.3...v0.8.4
[0.8.3]: https://github.com/gogpu/wgpu/compare/v0.8.2...v0.8.3
[0.8.2]: https://github.com/gogpu/wgpu/compare/v0.8.1...v0.8.2
[0.8.1]: https://github.com/gogpu/wgpu/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/gogpu/wgpu/compare/v0.7.2...v0.8.0
[0.7.2]: https://github.com/gogpu/wgpu/compare/v0.7.1...v0.7.2
[0.7.1]: https://github.com/gogpu/wgpu/compare/v0.6.1...v0.7.1
[0.6.1]: https://github.com/gogpu/wgpu/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/gogpu/wgpu/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/gogpu/wgpu/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/gogpu/wgpu/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/gogpu/wgpu/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/gogpu/wgpu/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/gogpu/wgpu/releases/tag/v0.1.0

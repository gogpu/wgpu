# wgpu Roadmap

> **Unified Go WebGPU Package — Three Implementations, One API**
>
> Native Go (5 HAL backends), Rust FFI (wgpu-native), Browser (WASM). Zero CGO.

---

## Vision

**wgpu** is a complete WebGPU implementation in Pure Go. No CGO required — single binary deployment on all platforms.

### Core Principles

1. **Pure Go** — No CGO, FFI via goffi library
2. **Multi-Backend** — Vulkan, Metal, DX12, GLES, Software
3. **WebGPU Spec** — Follow W3C WebGPU specification
4. **Production-Ready** — Tested on Intel, NVIDIA, AMD, Apple

---

## Current State: v0.35.15

✅ **Metal stops CPU writes into GPU-written textures; fewer DX12 and Vulkan recording and submission allocations (v0.35.15)** — a Metal Shared texture now records GPU writes (copy destinations, render pass attachments, storage textures) and sends later `WriteTexture` calls through the staging blit instead of `replaceRegion:`, which on the Apple Paravirtual GPU wiped the other images (#527, by @samyfodil); DX12 and Vulkan keep command, submit and state storage with the owning encoder or queue, cutting allocations per submit/record and for texture state summaries, with partial texture state vectors expanded before updates (#524, by @Uzer007-admin). No public API change.
✅ **naga v0.22.11 and webgpu v0.6.3 (v0.35.14)** — dependencies only (PATCH, no public API change): naga v0.22.11 requires `enable wgpu_f64;` for WGSL `f64` and `lf` as Rust naga (the two embedded WGSL f64 fixtures are updated), and webgpu v0.6.3 raises `golang.org/x/sys` to v0.51.0; the Go floor stays 1.27.
✅ **SPIR-V shader modules on Metal, GLES and DX12; queue-order fix for host-writable textures; naga v0.22.10 (v0.35.13)** — Metal, GLES and DX12 now run SPIR-V shader modules, parsed and validated through naga's SPIR-V frontend and lowered to shaderir (DX12 takes SPIR-V magic words as source and keeps other words as pre-compiled bytecode; Vulkan and the software backend keep running the words) (#523, by @samyfodil), with naga bumped to v0.22.10 (MSL fixes gogpu/naga#290, gogpu/naga#291 and gogpu/naga#292, including an entry point taking only the globals it names or refers to); Metal keeps queue order for writes into host-writable (Metal Shared) textures and makes completion tracking fail-closed when a submit's completion handler cannot be created (#522, by @samyfodil). No public API change.
✅ **GLES texture readback reaches the GL buffer, Metal point-list draws at one pixel, goffi v0.6.10 and webgpu v0.6.2 (v0.35.12)** — GLES `CopyTextureToBuffer` now writes the copied rows into the GL buffer as well as its CPU shadow, so buffer-to-buffer copies, vertex fetches and shaders read the copied data instead of zeros (#518, by @samyfodil); Metal builds the vertex stage of a point-list pipeline with naga's `AllowAndForcePointSize`, giving points a size of 1.0 instead of whatever Metal's undefined default produces (#521, by @samyfodil); dependencies goffi v0.6.10 and webgpu v0.6.2 (PATCH, no API change).
✅ **Metal present command buffer released per frame, software fragment dispatch and vertex fills fixed (v0.35.11)** — Metal releases its present command buffer after commit, so one `MTLCommandBuffer` no longer leaks per presented frame (#460); the software backend runs the fragment shader of vertex-buffer draws when the vertex shader writes no `@location` output, and fills vertex input components an attribute format lacks from `(0, 0, 0, 1)` (#517, by @samyfodil).
✅ **Metal: sizes upload only for the entry point that reads it (v0.35.10)** — the buffer-sizes binding list was built from the whole module's runtime-sized arrays for every entry point of a stage, while naga declares the `_buffer_sizes` argument only on an entry point that uses one; an entry point that uses no runtime-sized array now carries no sizes bindings and reads no sizes upload, while one that uses any keeps the module-wide list as naga numbers the fields over the module (#484, by @cssbruno); gpucontext v0.32.3.
✅ **DX12 texture writes stage at the copy-offset alignment (v0.35.9)** — a `Queue.WriteTexture` in a pending-writes batch no longer gets silently dropped when its staging offset is not a multiple of 512 (`D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`): texture writes stage at `max(256, BufferCopyOffset)` through `staging.Belt.AllocateAligned`, buffer writes keep their 8-byte packing, and a failed write's rollback restores the offset with the padding (#510, by @samyfodil).
✅ **The Go 1.27 floor, backend fixes and allocation cuts (v0.35.8)** — the module requires Go 1.27 or newer (`go 1.27.0`, the tools module too) and pins the 1.27-floor dependency set (naga v0.22.9, gputypes v0.9.3, gpucontext v0.32.2, goffi v0.6.9, webgpu v0.6.1); Metal forgets its completion-block pointer per submit (#475), reports `MaxNonSamplerBindings` so `DefaultLimits()` is accepted (#476) and checks the sizes buffer only for a stage with a sizes slot (#477); all logging goes through `SetLogger` (#478); Vulkan takes the smallest per-dimension dispatch limit (#487), runs `MultiDrawIndirectCount` without the segfault and enables `drawIndirectCount` (#493), compiles subgroup shaders per stage where a stage lacks subgroup support (#495) and reports the driver name and version in `AdapterInfo` (#497); GLES runs on NVIDIA's EGL and keeps pixel unpack buffer offsets out of pointer slots (#488); the generated Vulkan wrappers, two per-draw paths and the queue's `Submit`/`WriteTexture` stop allocating (#482, #480, #504).
✅ **Four fixes across Vulkan, DX12 and the core tracker (v0.35.7)** — Vulkan `CopyTextureToTexture` copies array layers other than 0, so a texture array grown by copying its layers into a larger texture no longer loses them (#461); DX12 answers a lost device at `Queue.Submit` and `Queue.Present` as `ErrDeviceLost`, matching `errors.Is` and latching the lost state (#462); the software backend's destroy calls release the buffer, view and sampler from its device registry — about 4 KB per destroyed buffer stayed reachable since v0.21.3 (#464); finished and submitted command encoders release their usage trackers, the shape of Rust wgpu's consumed command buffer (#460); naga v0.22.8
✅ **Metal depth bias, software multisampling and a zero-area surface sentinel (v0.35.6)** — Metal applies render-pipeline depth bias (the constant bias, slope scale and clamp reached the encoder as integers and were ignored) (#455); the software backend multisamples color at four samples, with coverage at the standard sample positions, one shade per pixel, per-sample blending and a linear-space resolve, refusing multisampled depth/stencil, alpha to coverage and sampling a multisampled texture (#453); `Surface.Configure` reports `ErrSurfaceZeroArea`, so a caller distinguishes a minimized window from a failed configure (#454); gpucontext v0.32.1 (gputypes v0.9.2 inside); contributors no longer edit `CHANGELOG.md` — the maintainer writes the credited entry at merge (#457)
✅ **Adapter hardware identity (v0.35.5)** — `(*Adapter).Identity()` reports what each backend can say about the physical GPU: the Vulkan device UUID (persistent per device), the PCI slot locator from `VK_EXT_pci_bus_info` (persistent per slot, distinguishes identical cards), the session-local Windows LUID (Vulkan `deviceLUID`, equal to the DXGI LUID, filled by both DX12 paths) and the Metal registry ID — as a value separate from `AdapterInfo`, zero = not reported, with the lifetime promise per identifier documented; verified on hardware, where the UUID renders exactly `nvidia-smi`'s string and the PCI id matches `pci.bus_id`; the browser, GLES, the software backend and `-tags rust` report zeros (gputypes v0.9.2)
✅ **Adapter enumeration and a correct linear-filter edge (v0.35.4)** — `Instance.EnumerateAdapters()` returns every adapter the instance knows as a live handle (inspect `Info`/`Features`/`Limits`/`DownlevelCapabilities`, or `RequestDevice` the chosen one), in registration order with the instance-owned snapshot contract and the non-openable GLES placeholder filtered, on the native and browser builds (the `-tags rust` leg is a documented empty until the webgpu binding exposes enumeration) (#360); the software backend's linear filter wraps each footprint texel on its own, so a repeating texture blends across its edge instead of showing a seam, matching the address-mode model the spec describes (#438); actions/setup-go 7.1.0 (#439)
✅ **Device-lost callbacks, the interpreter arena and the corpus in CI (v0.35.3)** — the public device-lost and uncaptured-error surface exists on every build: `SetLostCallback`/`LostInfo`/`SetUncapturedErrorCallback`, `DeviceLostReason`/`DeviceLostInfo`, the spec's four-case `PopErrorScope` (on a lost device `(nil, nil)`, the stack untouched) and `CheckHealth` latching the same loss, with callbacks that never run under an internal lock and a per-build note for `-tags rust` (driver and uncaptured sources land with webgpu v0.6.0) (#417); the software interpreter's per-fragment temporaries go through a per-invocation scratch arena with heap fallback — the fullscreen textured draw drops from 10.16M to ~180 allocations per frame (#419); the naga readback corpus runs in CI on lavapipe with the Khronos validation layer, WARP and llvmpipe, with `WGPU_REQUIRE` failing a job whose promised adapter or layer is missing; naga v0.22.7
✅ **The concurrent-Release guard class, lazy software targets and naga v0.22.6 (v0.35.2)** — every publicly reachable resource wrapper — fourteen types across native, rust and browser builds, the pooled `MappedRange`/`MapPending` included — guards its destroy with a compare-and-swap, proven per type by a concurrent-release test and its own mutation probe, with the thread-safety contract written down in the package docs; the software backend allocates its color and depth targets lazily and reuses one raster pipeline per pass (−98.21% per-draw bytes on the text-rendering shape, 3.44× faster); naga v0.22.6, whose writers the downstream gate proved byte-identical for every existing shader (1240 comparisons, zero deltas)
✅ **The Metal command-buffer budget fix, error scopes on every build and naga v0.22.5 (v0.35.1)** — an encoder records one command buffer where its backend transitions nothing (Metal, software), so a frame of many render passes no longer blocks inside Metal's 64-uncompleted-command-buffer limit; Metal's queue is created with a larger budget and an exhausted budget fails with a clear error instead of blocking (#428); `PopErrorScope` is wired and reshaped on every backend with `errors.Is` classification; a failed `Poll` no longer resolves pending maps; usage scopes are subresource-correct (#424); the Objective-C runtime resolves lazily and never caches a zero selector; naga v0.22.5
✅ **The internal-layout release (v0.35.0, ADR-070)** — the implementation moves into `internal/`; the public package set is three packages — the root declaration layer, a thin `hal` (`BackendKind` + `Handles`: 16 names, no functions, no imports) and `wgputest`; four `HAL()` accessors on every build tag return the native handles; the Pure Go software backend registers by default and is selected explicitly (`BackendsSoftware`, or `ForceFallbackAdapter`), the default adapter mask stays hardware-only; the backends register themselves, so the per-backend blank imports go away; gputypes v0.9.1, naga v0.22.4; behaviour is unchanged outside the migration notes in the [CHANGELOG](CHANGELOG.md)

✅ **Vulkan presents what it acquired and survives device loss (v0.34.15)** — present barriers are tracked submissions whose fence is waited before the command pool is reset, every acquired surface presents, a surface is configured only on a queue family that can present to it and answers capabilities from any surface, and Unconfigure on a lost device destroys its swapchain; DX12 `ClearBuffer` clears its range; naga v0.21.12

✅ **Platform hardware backends register by default (v0.34.14)** — importing `wgpu` registers Vulkan, DX12 and OpenGL ES on Windows, Vulkan and OpenGL ES on Linux, Metal on macOS (MoltenVK with `-tags wgpu_moltenvk`) and Vulkan/OpenGL ES on Android, with per-backend opt-out build tags; the Pure Go software backend stays an explicit import until v0.35.0; `wgputest` and `Device.CheckHealth` are new
✅ **Metal: run-time-indexed stores into workgroup vectors are correct (v0.34.13)** — naga v0.21.10 writes them through a scalar pointer; the readback corpus passes on the Apple Paravirtual device with no known failure left
✅ **Vulkan shaders use only what the device enabled, and `discard` follows WGSL (v0.34.12)** — naga gets the device's SPIR-V capabilities (packed dot products native or polyfilled), `discard` demotes to a helper invocation where `VK_EXT_shader_demote_to_helper_invocation` is supported
✅ **naga's readback corpus runs on every adapter in the test suite (v0.34.12)** — `TestReadbackCorpus` compares the words every backend writes with the corpus's expected values
✅ **Resources released after recording stay alive through the work that uses them (v0.34.11)** — a `QuerySet` and a `PipelineLayout` are reference counted as samplers are; a released layout is refused at creation instead of reaching `vkAllocateDescriptorSets`; a pipeline keeps its layout until its own destruction
✅ **Pass input is validated as the spec requires (v0.34.11)** — `SetViewport` per spec section and Rust, vertex formats gputypes does not define refused at pipeline creation
✅ **GLES works on real OpenGL ES contexts (v0.34.11)** — MSAA as renderbuffers, `glMapBufferRange` for mapping, immutable storage textures for compute, BC from core GL versions and ARB names
✅ **Resources released after recording stay alive for the recorded work (v0.34.10)** — `Release()` is a drop, as in Rust wgpu: frame-batching consumers can free textures, views, samplers, bind groups and buffers before the frame's submit
✅ **Software backend renders like the GPU backends (v0.34.9)** — commands at `Queue.Submit`, clip-space clipping, viewport, perspective-correct interpolation, 2x2 quads for derivatives and implicit LOD, two-sided stencil, exact integer values, BC/ETC2 sampling; checked by readback against Vulkan, DX12 and GLES
✅ **Triple-backend architecture (ADR-038)** — Native Go, Rust FFI, Browser WASM via build tags
✅ **All 5 Native HAL backends complete**
✅ **Three-layer Native stack** — wgpu API → wgpu/internal/core → wgpu/internal/hal
✅ **Complete public API** — consumers import only the root package and the thin `hal` interop package
✅ **Core validation layer** — Rust wgpu-core parity checks
✅ **Text rendering on all 3 GPU backends** — Vulkan, DX12, GLES
✅ **DX12 TDR fixed** — deferred resource destruction + DRED diagnostics
✅ **PendingWrites batching** — Rust wgpu-core pattern for WriteBuffer/WriteTexture
✅ **Enterprise fence architecture** — HAL owns fences, SubmissionIndex tracking
✅ **Deferred resource destruction** — ResourceRef (Go Arc) + DestroyQueue (Rust LifetimeTracker). Buffer onZero callback (Rust Drop parity) — refcount-driven HAL destruction, no stale submission index risk.
✅ **Per-command-buffer resource tracking** — Clone/Drop in encoders (Rust EncoderInFlight)
✅ **DX12 HLSL shader cache** — in-memory SHA-256 keyed, LRU eviction
✅ **DX12 DRED diagnostics** — auto-breadcrumbs + page fault tracking on TDR
✅ **DX12 DXIL direct compilation** — naga DXIL backend, SM 6.0+, zero external dependencies, first Pure Go DXIL generator. Full 2D rendering (text, SDF shapes, widgets) verified on Intel Iris Xe.
✅ **Blend constant draw-time validation** — Rust wgpu-core OptionalState pattern
✅ **Vulkan fence pool recycling** — matches Rust wgpu-hal maintain() before submit
✅ **WebGPU Buffer mapping API** — `Buffer.Map`/`MapAsync`/`MappedRange`/`Unmap`, `Device.Poll`
✅ **GLES Y-flip fix** — swapchain offscreen FBO + Present blit (Rust wgpu-hal parity)
✅ **Encoder pool** — per-Device shared pool (Rust CommandAllocator pattern)
✅ **Software DWM-safe presentation** — CreateDIBSection+BitBlt (SDL3/Qt6 pattern)
✅ **Software Linux X11 presentation** — XPutImage via goffi (Skia pattern)
✅ **Vulkan maxMemoryAllocationSize enforcement** — prevents SIGSEGV on large writes
✅ **Staging belt auto-chunking** — writes >64MB automatically split (Rust wgpu parity)
✅ **Late buffer binding validation** — draw/dispatch-time MinBindingSize=0 checks (Rust parity)
✅ **Compute dispatch barriers** — per-dispatch memory barriers on all GPU backends (Rust parity)
✅ **Dispatch workgroup validation** — count + size limits checked before dispatch
✅ **Validation Phase A — crash prevention** — 18 P0 checks (WriteBuffer bounds, BindGroup buffer validation, draw-time state with typed sentinel errors, PipelineLayout count, format type guards, Queue.Submit resource state)
✅ **Validation Phase B — correctness** — MinBindingSize early check, index buffer format mismatch, indirect buffer bounds overrun, depth/stencil aspect granularity, BindGroup destruction at Submit.
✅ **DX12 buffer state tracking** — per-buffer D3D12_RESOURCE_STATES with automatic transition barriers (Rust BufferTracker pattern)
✅ **Pipeline constants passthrough** — Constants map flows from public API through HAL
✅ **Zero-init workgroup memory** — WebGPU spec default, plumbed through all layers
✅ **CopyTextureToTexture public API** — DMA hardware copy with sub-region support
✅ **Vulkan relay semaphores** — GPU-side submission ordering (Mesa ANV workaround)
✅ **WASM platform split** — root package _native.go/_browser.go, core/hal excluded from WASM build
✅ **Vulkan command buffer free list** — batch alloc 16 CBs, pool reset (Khronos/NVIDIA/ARM/Mesa/Rust parity)
✅ **Damage-aware surface presentation** — `PresentWithDamage()` with compositor dirty rects. First WebGPU implementation. Software + Vulkan + DX12 + GLES backends.
✅ **Automatic resource lifecycle** — `runtime.AddCleanup` for Buffer/BindGroup (ADR-018, Rust Arc+Drop pattern). GC safety net prevents per-frame resource leaks.
✅ **Zero-allocation WriteBuffer batching** — pre-allocated BufferCopy + stack barrier arrays. All PendingWrites hot paths 0 allocs/op.
✅ **Full SPIR-V interpreter** — 7 phases (~10K LOC): vertex/fragment/compute on CPU, texture sampling, GLSL.std.450 intrinsics, control flow, atomics, workgroup shared memory. Shader debugger with breakpoints and JSON trace. For debugging/CI, not production.
✅ **DX12 timestamp queries** — CreateQuerySet, EndQuery, ResolveQueryData (Rust wgpu-hal parity); `FeatureTimestampQuery` offered since v0.34.7
✅ **Queue thread safety** — Submit/WriteBuffer/WriteTexture serialized via sync.Mutex (Rust wgpu-core parity)
✅ **GLES compute memory barriers** — glMemoryBarrier for storage→draw/dispatch transitions (Rust parity)
✅ **Software render pass instrumentation** — slog debug events + RenderPassStats for CI e2e assertions
✅ **Browser WebGPU backend** — `syscall/js` → `navigator.gpu` implementation; error scopes not yet implemented there. Instance, Adapter, Device, Resources, Pipelines, Command Recording, Queue Submit, Surface/Canvas, Buffer Mapping. Bypasses core/hal (Rust wgpu pattern). 97 TextureFormats, 31 VertexFormats, 29+ tests. Zero external dependencies.
✅ **GLES hidden window context (Windows)** — GL context owned by Instance on hidden 1×1 HWND, shared via mutex-protected `AdapterContext`. Adapter/Device/Queue survive Surface destruction. Follows Rust wgpu-hal `wgl.rs` `AdapterContext::lock()`/`lock_with_dc()` pattern. Surface lightweight — no context ownership.
✅ **Metal stencil state translation** — MTLDepthStencilState front/back face states, stencilAttachmentPixelFormat, ObjC descriptor leak fix (v0.30.4, @samyfodil)
✅ **Metal IOSurface leak fix** — retain/release balance, presentsWithTransaction, frameSemaphore, UMA StorageModeShared (v0.30.10, @lkmavi)
✅ **Software DrawIndexed** — index buffer resolution (uint16/uint32, baseVertex), vertex fetch integration (v0.30.5, @samyfodil)
✅ **Software R8/format-aware textures** — `formatBytesPerPixel` → `gputypes.BlockCopySize()` canonical (87 formats, Rust parity). Format-aware copy commands, Clear, readTexel (v0.30.5-v0.30.7)
✅ **Software MSAA honest reporting** — removed false Multisample/MultisampleResolve capabilities, CreateTexture rejects SampleCount>1 (v0.30.8) — **superseded in v0.35.6**: colour multisampling is implemented (4 samples, standard positions, per-sample blending, linear resolve); multisampled depth/stencil stays refused
✅ **Software BGRA swizzle on alpha blending** — framebuffer readback R↔B swap for Windows BGRA8 surfaces (v0.30.8)
✅ **Software buffer binding offsets** — CreateBindGroup stores Offset/Size, SetBindGroup accepts dynamicOffsets (v0.30.8)
✅ **GLES LockOSThread in integration tests** — EGL context thread affinity fix, eliminates CI flaky (v0.30.7)
✅ **TextureView.Texture() accessor** — Rust wgpu parity, all 3 build targets (v0.30.11)
✅ **SurfaceTexture.AsTexture()** — spec-compliant Queue.WriteTexture to surface textures (v0.30.11)
✅ **Software blit state validation** — Skia-inspired blitStateValid() checks blend/depth/mask/MSAA (v0.30.11)
✅ **Software PresentPixels extension** — atomic CPU pixel write + present. 3-layer (HAL→core→public), hal.PixelPresenter/PixelWriter interfaces. 3 copies → 1 copy. SDL3/Qt6/rio pattern. Non-standard WebGPU extension (v0.30.14)
✅ **GLES instance-level EGL context (Linux)** — surfaceless/pbuffer context at CreateInstance (Rust wgpu-hal `egl.rs:846` parity). Tiered config selection WINDOW+PBUFFER → PBUFFER-only (Rust `egl.rs:218-293`). Shared context in CreateSurface on X11/headless, own context on Wayland.
✅ **GLES FFI pointer convention fix (Linux)** — 30+ GL calls in `context_linux.go` fixed: pointer-type args corrected for goffi `CallFunction` (PR #210, @lkmavi). ADR-044 documents convention. CI test verifies GenBuffers/GenTextures through goffi.
✅ **GLES fence sync ordering** — `glFenceSync` before `glFlush` (was reversed). PollCompleted uses non-blocking `glGetSynciv`. Confirmed by ANGLE bug 6464, virglrenderer commit 21bbc9ea, Mesa Gallium. `Fence.Signal` returns error (Rust parity).
✅ **GLES GLSL version propagation (Rust parity)** — detected `GL_SHADING_LANGUAGE_VERSION` flows from adapter → device → naga GLSL writer. No more hardcoded `#version 430`. Runtime binding fallback (`glGetUniformBlockIndex` + `glUniformBlockBinding` + `glUniform1i`) for GL < 4.2 where `layout(binding=N)` unavailable. `shaderBindingLayout` capability flag (Rust `SHADER_BINDING_LAYOUT` parity). Triangle verified on WSL2 Mesa d3d12 GL 4.1.
✅ **Wayland SHM presentation (enterprise quality)** — display wrapper pattern (Qt6 parity), `wl_display_roundtrip_queue`, proper proxy cleanup, triple-buffer freeze fix (bufferBusyMap pointer + roundtrip_queue dispatch). Verified on WSL2.
✅ **Codecov OIDC** — replaced token + GPG verification with GitHub OIDC. No more intermittent CI failures from GPG keyserver.
✅ **PresentPixels check-before-mutate** — validate `hal.PixelPresenter` before discarding acquired texture. Rust wgpu validate-then-mutate pattern (v0.30.20)
✅ **DX12 UMA GPU classification** — `CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE)` replaces VRAM heuristic. Exact Rust wgpu parity. CacheCoherentUMA stored for future memory pool optimization (v0.30.20, @Zeroes1)
✅ **goffi v0.6.0 — ADR-049 three-tier FFI error handling** — 764 call sites migrated. Tier 1 (creation): check error. Tier 2 (void/hot path): infallible by GPU spec. Tier 3 (Wayland syscalls): errno diagnostics. Enterprise research: Rust wgpu-hal, Mesa, ash (v0.30.17)
✅ **vk-gen enterprise improvements** — C array params decay to pointers, deterministic output (sorted map keys), auto-gofmt via go/format, correct build tag (v0.30.18)
✅ **Software CopyTextureToBuffer row stride** — row-by-row copy respecting BytesPerRow (v0.30.21)
✅ **Software blend state wiring** — extract blend from Fragment.Targets into raster pipeline (v0.30.21)
✅ **Software BGRA readTexel** — R/B channel swap for BGRA8Unorm/Srgb textures (v0.30.21)
✅ **Metal MSAA storage mode fix** — `MTLGPUFamilyApple1` detection replaces `hasUnifiedMemory` for texture storage mode. Intel Mac SIGABRT on MSAA fixed. Apple Silicon keeps Shared optimization (v0.30.22, @AnyCPU #271)
✅ **Device teardown GPU drain** — private `waitIdle()` bypasses released guard, `queue.release()` after drain. Rust `Queue::Drop` parity (@besmpl #264)
✅ **Vulkan swapchain fail-closed** — transactional reconfiguration, capability snapshot validation, broken-state tracking, semaphore/fence error propagation (@besmpl #265)
✅ **Explicit mock adapter** — `NewInstance` no longer fabricates mock adapter. Rust wgpu parity (@besmpl #266)
✅ **Surface-qualified adapter selection** — `RequestAdapterWithSurface` validates via `vkGetPhysicalDeviceSurfaceSupportKHR`. Iterates all queue families — ahead of Rust wgpu (@besmpl #267)
✅ **Surface lifetime ownership** — centralized acquisition/teardown with lease system. Instance owns release ordering. Vulkan device-level swapchain tracking (@besmpl #269)
✅ **Vulkan nil pipeline layout guard** — HAL rejects nil layouts before Vulkan call (@besmpl #257)
✅ **Metal autorelease pool thread pinning** — `LockOSThread` prevents goroutine migration between pool create/drain. Go 1.14+ async preemption fix (@besmpl #260)
✅ **Metal texture array copy shape** — `setArrayLength` for 1D/2D arrays instead of `setDepth`. Rust wgpu `device.rs:436-453` parity. metalCopyPlan decomposition (@besmpl #261)
✅ **Fixed-count indirect multi-draw** — `drawCount` on DrawIndirect/DrawIndexedIndirect. 2 improvements over Rust: feature check for both draw kinds + offset advance in fallback loop (gfx-rs/wgpu#9870). `internal/indirect` overflow-safe arithmetic (@besmpl #253)
✅ **Metal ICB optimization** — indirect command buffers for large indexed multi-draws (1024-52428 commands). Original optimization beyond Rust wgpu (Rust uses simple loop). Deferred render encoder + compute dispatch (@besmpl #263)
✅ **DX12 submission-ordered state reconciliation** — command-local state tracker, preamble barriers at submit time, per-plane depth/stencil tracking, preamble pool, COM lifecycle safety (@besmpl #262)
✅ **Rust v29 typed surface targets** — `SurfaceTarget`/`SurfaceTargetUnsafe` with opaque constructors for Win32, Xlib, Wayland, Android NDK, Metal, Web. `hal.SurfaceTarget.RequireKind()` discriminator. Same contract across native/rust/browser (@besmpl #273)
✅ **Android arm64 Vulkan (guarded preview)** — API 29+, Bionic loader via goffi v0.6.1, Rust v29 WSI parity. Callbacks rejected pending physical-device proof (@besmpl #268)
✅ **Headless surface readback** — `HeadlessSurfaceTarget` + `Surface.ReadPixels()` for golden image testing. The HAL's optional `PixelReader` capability. Closes #256 (@besmpl #276)
✅ **MRT fix** — Multiple Render Targets across all 5 backends (#322, @darkliquid)
✅ **Ray Tracing HAL code (experimental, ADR-062)** — acceleration structure code in the HAL for Vulkan, DX12, Metal and software (CPU BVH), and `internal/raytracing/` with build orchestration, compaction and validation. Not reachable through the public API and never run on a GPU (see [RAY-TRACING.md](docs/RAY-TRACING.md)).
✅ **Unified backend naming** — `NewBackend()` constructor on all 6 backends, `API` → `Backend` (software/noop)

### Remaining validation (planned)
- **Phase C** (P2): Spec compliance edge cases, feature gates

| Backend | Platform | Status |
|---------|----------|--------|
| Vulkan | Windows, Linux, macOS | ✅ Stable — text, compute, MSAA |
| Metal | macOS | ✅ Stable — community-tested on Apple Silicon; the v0.34.x changes have not been run on a Mac yet |
| DX12 | Windows | ✅ Stable — TDR fixed, PendingWrites, deferred destruction |
| GLES | Windows, Linux | ✅ Stable — hidden window (Win), instance-level EGL (Linux), FFI pointer fix (@lkmavi), GLSL version propagation (GL 4.1+ verified), runtime binding fallback (GL <4.2), Wayland EGL surfaceless/pbuffer, tiered config (WindowBit-only for Wayland), fence sync, compute barriers |
| Software | Windows, Linux, macOS | ✅ Stable — windowed presentation (GDI/X11/Wayland SHM/CG+Metal), SPIR-V interpreter, colour MSAA (4 samples, v0.35.6). Wayland: display wrapper pattern, roundtrip_queue, triple-buffer. |

→ **See [CHANGELOG.md](CHANGELOG.md) for detailed per-version notes**

---

## Roadmap

### Near-term (Q4 2026)

Before v1.0, a MINOR release is reserved for a large new capability. Bug fixes, stricter validation of what the
spec never allowed, small features, and features that were already claimed but not implemented ship as PATCH
releases.

**Release v0.35.0** (2026-11-17, MINOR — internal layout, ADR-070):
- [x] Implementation moves into `internal/`; three public packages remain — the root declaration layer, a thin 16-name `hal` and `wgputest` (ADR-070)
- [x] Four `HAL()` accessors on every build tag; the five `New*FromHAL` constructors, `HalDevice`, `SetPrepareFrame` and the backend registrars leave the public API
- [x] Software backend registers by default (outside the default hardware adapter set) with the `wgpu_nosoftware` opt-out; `ErrNoBackendRegistered` / `ErrNoHardwareAdapter` / `ErrNoFallbackAdapter` wired (ADR-083)
- [x] gputypes v0.9.1, naga v0.22.4; the map-tracker race fix and the Vulkan 3D-texture barrier fix (#412)

**Next patch release, after v0.35.0:**
- [ ] GLES: compute blit for non-renderable copy sources; snorm readback without EXT_render_snorm; vertex-storage flag tightened against Mesa d3d12 (P2-GLES-023, P1-GLES-025 items 2 and 4)
- [ ] Metal: compressed small mips and HDR formats (P2-MTL-001)
- [ ] Software: ASTC sampling (P1-SW-029 step 2)
- [ ] Release only: `BindGroupLayout` reference counted as Rust and Dawn do; the Release-vs-create race contract (P2-CORE-027, P2-CORE-026)
- [ ] A tracked WARP + GPU-based-validation test package (P2-INFRA-009, P1-CORE-028 for the selection API)

**Patch release v0.34.14** (2026-11-12, registration):
- [x] Platform hardware backends register by default with per-backend opt-out build tags; the Pure Go software backend stays an explicit import until v0.35.0 (ADR-083 Phase 0)
- [x] `wgputest`: software and noop test devices with a recorder and fault injection (P1-API-027)
- [x] `Device.CheckHealth()`; a DX12 device-removal error satisfies `errors.Is(err, wgpu.ErrDeviceLost)`
- [x] `internal/hal/noop` stops registering itself in `init`

**Patch release v0.34.13** (2026-11-11, naga v0.21.10):
- [x] naga v0.21.10: Metal stores into run-time-indexed components of workgroup vectors and matrix columns, MSL parity fixes (atomic `workgroupUniformLoad`, packed `vec3` bitcasts, return temporary names)

**Patch release v0.34.12** (2026-11-09, naga v0.21.9):
- [x] Vulkan: the device's SPIR-V capability set for naga, integer dot products enabled where supported (P2-VK-014)
- [x] Vulkan: `discard` as `OpDemoteToHelperInvocation` where supported (P2-VK-018); software: the same semantics in the interpreter (P3-SW-035)
- [x] `TestReadbackCorpus`: naga's GPU readback corpus on every adapter of every backend (P1-INFRA-001)
- [x] naga v0.21.9, gpucontext v0.32.0

**Patch release v0.34.11** (2026-11-08, naga v0.21.7):
- [x] `QuerySet` reference counted; pipelines keep their `PipelineLayout` alive; released layouts refused at creation (P1-CORE-021, P2-CORE-022, P2-CORE-023)
- [x] GLES on OpenGL ES contexts: MSAA, buffer mapping, storage textures (P1-GLES-025 items 1 and 3)
- [x] GLES: BC detection on core and ARB contexts (P2-GLES-024)
- [x] `SetViewport` and vertex formats validated (P2-CORE-019); `PushErrorScope` reports an unknown filter (P3-API-025)
- [x] The module builds on GOARCH=386 (P1-INFRA-008); CI lints windows and darwin targets and builds 386 (P2-INFRA-007)
- [x] naga v0.21.7: DX12 `position.w` is `1/w` (the dx12 exclusion in the readback is gone), DXIL bool locals merge as i32 with the `flow/short-circuit-or-rt` case; DXIL worker storage above the model's limit is refused

**Patch release v0.34.10** (2026-11-08, naga v0.21.5):
- [x] `Queue.Submit` accepts textures, views, bind groups and buffers released after recording (gogpu#461)
- [x] Samplers are reference counted; a bind group keeps its samplers alive; a texture view keeps its texture alive
- [x] Vulkan: descriptor pools hold the dynamic buffer types
- [x] naga v0.21.5: WGSL swizzle-chain out-of-memory fix

**Patch release v0.34.9** (2026-11-08, naga v0.21.4):
- [x] Software backend: commands at `Queue.Submit`; clip-space clipping; `SetViewport`; perspective-correct interpolation and `@interpolate(linear)`; 2x2 quads for derivatives and implicit LOD; two-sided stencil; exact integer values; BC1-BC7 and ETC2/EAC sampling
- [x] GLES: integer vertex formats as integers; flat varyings from the first vertex
- [x] Compressed textures must be 2D and block-aligned, as WebGPU requires

**Patch release v0.34.8** (2026-11-06, naga v0.21.3):
- [x] GLES on Linux: no segfault on exit on Wayland (#379); EGL displays counted and terminated with their last user
- [x] `InstanceDescriptor.Display`: the instance's EGL context built on the app's native display
- [x] naga v0.21.3: security fixes for untrusted shader input, DXIL correctness fixes

**Patch release v0.34.7** (2026-11-03, naga v0.21.2):
- [x] naga v0.21.0: WGSL checked by the WGSL spec and Rust naga (`enable` directives, stage rules, operand types)
- [x] Shader modules validated once, with the device's capabilities, and handed to the backend
- [x] Shader interface read per entry point
- [x] Metal: MSL language version from the device
- [x] Shader features in gputypes for every naga capability Rust gates, advertised per backend as Rust wgpu-hal does
- [x] f16 on Vulkan, and timestamp queries on Vulkan and DX12, where the device supports them (f16 on Metal waits for a run on a Mac)
- [x] `RequestDevice` refuses features the adapter does not expose; workgroup storage limit checked
- [x] Vertex layout validation completed, and `arrayStride: 0` (broadcast) supported on every backend (#364)
- [x] Out-of-bounds storage access contained on Vulkan (#370)
- [x] Bind group resources tracked per pass, with the barriers they need
- [x] Vulkan binding generator and loader fixes (#372–#377); descriptor writes (#356)
- [x] Copy, clear and `WriteTexture` validation as in Rust wgpu-core; texture view formats validated
- [x] Render bundles on every backend, recorded and replayed in core as Rust does
- [x] Bind groups kept across pipeline changes (core binder); dynamic offsets on DX12; `DispatchIndirect` correct on every backend
- [x] Textures and texture views reference counted; resources kept alive by unsubmitted encoders and queue writes
- [x] Indirect draws and dispatches, storage textures and depth on GLES and the software backend

**Next minor release, v0.35.0: backend registration, adapter selection, internal packages**

Goal: one correct, predictable way for every Go program to get a GPU. The right adapter is chosen the same way
everywhere, from code or from the environment. With no hardware adapter, the program gets an explicit answer:
either a visible software fallback, or a refusal when it demanded hardware. All of this is settled before the v1.0
API freeze.
- [ ] Platform backends registered by default, with no blank import; opt-out build tags
- [ ] The Pure Go software backend selected only explicitly, with its own `Backends` bit; `Backends` widened to 32 bits
- [ ] One environment contract (`GOGPU_GRAPHICS_API` and related variables) shared by the whole ecosystem
- [ ] `Instance.EnumerateAdapters` with a documented, stable order (#360); selection by index or PCI bus id; a
  hardware-only option with typed errors; the chosen adapter logged once
- [ ] Implementation moved to `internal/`, root package as the thin public API (#329), with a public test seam that
  replaces HAL test doubles
- [ ] Integrate `gogpu/galloc` into Vulkan memory pools (replace BuddyAllocator)

Where this differs from Rust wgpu, and why: we have our own Pure Go software backend (Rust's CPU adapters come from
drivers); Go has no Cargo features, so a library cannot opt a backend out for its users; several libraries share
one device and must agree on one environment contract; GPU servers need hardware-only selection by index or PCI
bus id, which Rust leaves to the application.

**GLES Linux Enterprise Parity:**
- [x] Shared AdapterContext for Linux — mutex + LockOSThread (FEAT-GLES-003, #332). Windows parity.
- [ ] Systematic GL error checking layer — `checkGL()` after every call (ADR-046)

**Public API Quality (#218):**
- [x] Remove HAL leaks from public API — public accessors return only `hal.Handles`; no `core`/`hal` implementation type is public (ADR-070)
- [x] `Device.CreateQuerySet` public wrapper
- [ ] Document Surface single-thread requirement

**DX12:**
- [x] ~~DeviceTextureTracker~~ → submission-ordered state reconciliation (#262, done)
- [ ] DXIL as default shader path (currently opt-in via `GOGPU_DX12_DXIL=1`)
- [ ] Integrate galloc into DX12 descriptor heap management

### Mid-term (Q4 2026)

**API Stabilization:**
- [ ] Remove 31 type aliases + 46 const re-exports from `types.go` — users import `gputypes` directly
- [ ] Move `StencilOperation` from hal alias to gputypes definition
- [x] `Device.CreateRenderBundleEncoder` — render bundles
- [ ] `Device.GetTextureFormatFeatures` — per-format capability query
- [x] `Adapter.GetSurfaceCapabilities` on all backends
- [ ] Validation Phase C — spec compliance edge cases, feature gates

**Platform Expansion:**
- [x] ~~Android~~ — Vulkan surface via typed `SurfaceTarget` (#268/#273, guarded preview)
- [ ] Android physical-device evidence (API 29 + API 36 arm64)
- [ ] **iOS** — Metal backend ready (naga MSL 91/91), needs platform integration

### v1.0.0 — Production Release (November 2027, Go 18th birthday)

Target: stable, documented, conformant WebGPU implementation in Pure Go.

- [ ] Full WebGPU specification compliance
- [ ] API stability guarantee — no breaking changes after v1.0
- [ ] Conformance test suite (WebGPU CTS subset)
- [ ] Comprehensive documentation (pkg.go.dev, examples, migration guide)
- [ ] Full render/compute pass validation (resource transitions)
- [ ] Clean public API — no HAL/core leaks, no type aliases, typed errors

### Future

**Platform:**
- [ ] **WebGL2 fallback** — GLES backend `_js.go` for browsers without WebGPU
- [ ] **Embedded Linux** — headless compute (Mesa surfaceless, Raspberry Pi)

**Advanced GPU Features:**
- [ ] Inline ray queries in the public API (Rust `EXPERIMENTAL_RAY_QUERY` shape), Vulkan first, then the other backends verified on hardware (#369; HAL code since v0.32.0)
- [ ] Ray tracing pipelines (VK_KHR_ray_tracing_pipeline) — future, after ray query stabilization
- [ ] Bindless resources (descriptor indexing)
- [ ] Mesh shaders (VK_EXT_mesh_shader)
- [ ] Video decode/encode (VK_KHR_video_queue)

---

## Architecture

```
                    WebGPU API (internal/core/)
                          │
          ┌───────────────┼───────────────┐
          │               │               │
          ▼               ▼               ▼
      Instance        Device           Queue
          │               │               │
          └───────────────┼───────────────┘
                          │
                   HAL Interface
                          │
     ┌──────┬──────┬──────┼──────┬──────┐
     ▼      ▼      ▼      ▼      ▼      ▼
  Vulkan  Metal   DX12   GLES  Software Noop
```

---

## Released Versions

Patch releases between these rows are listed in [CHANGELOG.md](CHANGELOG.md).

| Version | Date | Highlights |
|---------|------|------------|
| **v0.35.0** | 2026-11 | **BREAKING (imports):** implementation moves into `internal/` — three public packages (root declaration layer, thin 16-name `hal`, `wgputest`); four `HAL()` accessors; the software backend registers by default and is selected explicitly, the default adapter mask stays hardware-only; every backend registers itself; gputypes v0.9.1, naga v0.22.4; behaviour unchanged outside the migration notes |
| **v0.34.10** | 2026-11 | `Queue.Submit` accepts resources released after recording (`Release()` is a drop); samplers reference counted and held by their bind groups; naga v0.21.5 (WGSL out-of-memory fix) |
| **v0.34.9** | 2026-11 | Software backend renders like the GPU backends: commands at `Queue.Submit`, clip-space clipping, viewport, perspective-correct interpolation, quad derivatives and implicit LOD, two-sided stencil, exact integers, BC/ETC2 sampling; GLES integer vertex attributes and first-vertex flat varyings; compressed texture shape validation; naga v0.21.4 |
| **v0.34.8** | 2026-11 | GLES on Wayland: no segfault on exit (#379), EGL display refcount, `InstanceDescriptor.Display`, `ErrContextReleased`; `RenderPassColorAttachment.DepthSlice` on every backend; render-stage pipeline constants; software: shared workgroup memory and barriers, every mip level, array layer, cube face and 3D slice, color formats and sRGB views; GLES format table from Rust, compressed textures, stencil uploads by draw blit, integer clears and sRGB targets; spec defaults for zero-value descriptor fields; WARP as a CPU adapter, adapters ranked hardware → CPU → software; `LodMaxClamp` zero = 32 everywhere; naga v0.21.3 (security and DXIL fixes) |
| **v0.34.7** | 2026-11 | naga v0.21.2 (stricter WGSL), shader capability features, shaders validated once in core, bind groups in pass usage scopes and kept across pipelines, copy and clear validation, render bundles on every backend, texture refcounting, Vulkan robust access (#370), timestamps on Vulkan/DX12, `arrayStride: 0` (#364), DX12 special constants and dynamic offsets |
| **v0.34.6** | 2026-11 | Tracker fixes (#365, #371), Vulkan/GLES MSAA resolve, GLES 3.3 / ES 3.0 minimum, software cull mode, DX12 `ShaderF16` only on DXIL, naga v0.20.5, goffi v0.6.8 |
| **v0.34.0** | 2026-08 | **BREAKING:** struct parameters for `SetViewport`, `SetScissorRect`, `Draw`, `DrawIndexed` |
| **v0.33.0** | 2026-08 | DownlevelCapabilities — Rust-parity capability flags for graceful degradation |
| **v0.32.0** | 2026-08 | Ray tracing HAL code (experimental) for Vulkan, DX12, Metal and software; no public API yet, not run on a GPU |
| **v0.31.0** | 2026-08 | Full resource tracker: TextureTracker, BufferTracker, DeviceTracker |
| **v0.30.22** | 2026-07 | Metal: MSAA storage mode crash on Intel Mac — `MTLGPUFamilyApple1` detection (#271) |
| **v0.30.21** | 2026-07 | Software: CopyTextureToBuffer row stride, blend state wiring, BGRA readTexel |
| **v0.30.20** | 2026-07 | PresentPixels check-before-mutate + DX12 UMA classification (@Zeroes1 #254) |
| **v0.30.17-19** | 2026-07 | goffi v0.6.0 ADR-049 (764 FFI call sites), vk-gen array params + deterministic output, webgpu v0.5.3 |
| **v0.30.15** | 2026-07 | PresentPixels/WritePixels 3-layer API, software blit debug cleanup |
| **v0.30.0** | 2026-06 | **BREAKING: Unified public API (ADR-047).** StencilOperation→gputypes, Device.released→atomic.Bool, sentinel methods, MinBindGroups, CopyBufferToTexture+ClearBuffer native, browser fence stubs, browser-compute example. |
| **v0.29.16** | 2026-06 | HAL wrapper stubs for Rust/Browser builds — public API compiles on all build targets. README updated. |
| **v0.29.15** | 2026-06 | naga v0.17.15 (HLSL sampler fix, @georgebuilds), x/sys v0.46.0. |
| **v0.29.14** | 2026-06 | GLES: missing vertexBuffers in Linux pipeline — one-line fix enables full gg rendering (SDF, text, widgets) on GLES Linux. @lkmavi. |
| **v0.29.13** | 2026-06 | **GLES enterprise parity**: GLSL version propagation, runtime binding fallback (GL <4.2), MSAA validation, GLES function names, lazy VAO, compute VERTEX_ATTRIB barrier, Wayland EGL fixes. First triangle on GLES WSL2 Wayland. Credits: @lkmavi (PR #210, #215). |
| **v0.29.12** | 2026-06 | GLES: Wayland EGL nativeDisplay=0 surfaceless fallback. CreateSurface Path A guard. |
| **v0.29.11** | 2026-06 | GLES: shared context + tiered config + CI GL test. Completes ADR-045 enterprise parity. |
| **v0.29.10** | 2026-06 | GLES: instance-level EGL context (Linux), surfaceless fallback, FFI pointer fix (PR #210, @lkmavi). |
| **v0.29.9** | 2026-06 | Software: Wayland SHM triple-buffer freeze fix (bufferBusyMap + roundtrip_queue). |
| **v0.29.8** | 2026-06 | Software: Wayland display wrapper pattern — queue mismatch fix. |
| **v0.29.7** | 2026-06 | Software: eager Wayland wl_shm init in Configure (SIGSEGV fix, gogpu#292). |
| **v0.29.6** | 2026-06 | GLES: Fence.Signal returns error on glFenceSync failure (Rust parity). |
| **v0.29.5** | 2026-06 | GLES: fence sync ordering — glFenceSync before glFlush. Confirmed by ANGLE/virglrenderer/Mesa. |
| **v0.29.4** | 2026-06 | Software: dedicated wl_event_queue for SHM buffer release dispatch. |
| **v0.29.3** | 2026-06 | Software: Wayland SHM present (enterprise). GLES: compute/instancing/topology fixes. |
| **v0.29.2** | 2026-06 | Vulkan: VK_ERROR_SURFACE_LOST_KHR (Rust parity). goffi v0.5.3. |
| **v0.29.1** | 2026-05 | go-webgpu/webgpu v0.5.2. |
| **v0.29.0** | 2026-05 | ADR-038: Rust backend at public API level (browser pattern). |
| **v0.28.11** | 2026-05 | Core: direct-write trackedRefs (pass → encoder, zero intermediate copies). |
| **v0.28.10** | 2026-05 | Core: pre-allocate trackedRefs in pass encoders (ML OOM fix). |
| **v0.28.9** | 2026-05 | Core: refcount-driven Buffer destruction via onZero (Rust Drop parity). Eliminates Phase 1 stale index risk. |
| **v0.28.8** | 2026-05 | Core: Clone buffer ResourceRefs in SetBindGroup — prevents use-after-free (Rust wgpu parity). |
| **v0.28.7** | 2026-05 | Core: deferred GLES enumeration in RequestAdapter (adapter name fix). |
| **v0.28.6** | 2026-05 | **GLES hidden window context** (Rust parity). Instance-owned GL context, AdapterContext mutex, Surface lightweight. Fixes context death on window close. |
| **v0.28.5** | 2026-05 | Metal: defer pool.Drain, drawable count. Core: indirect validation nil guard (#189). |
| **v0.28.4** | 2026-05 | macOS blit (@k-chimi), GLES Rust parity (fence+copies+timestamps+adapter), GPU dispatch indirect validation. |
| **v0.28.0** | 2026-05 | **Browser WebGPU backend** (WASM-001). Complete `syscall/js` → `navigator.gpu`. 6500 LOC, 5 phases, zero deps. First Pure Go WebGPU in the browser. |
| **v0.27.5** | 2026-05 | Defensive NULL handle guard in TransitionTextures/Buffers (Vulkan, DX12, public API). Prevents crash on destroyed resource barriers. |
| **v0.27.4** | 2026-05 | goffi v0.5.1 (struct ABI, XMM return, CGO_ENABLED=1), x/sys v0.44.0, flaky TestThread_CallAsync fix |
| **v0.27.3** | 2026-05 | Software render pass instrumentation (slog + RenderPassStats), Metal MsgSend docs |
| **v0.27.2** | 2026-05 | DX12 timestamp queries, Queue mutex, GLES compute barriers, Vulkan timestampPeriod fix |
| **v0.27.1** | 2026-05 | MSAA resolve LoadOp=CLEAR, Vulkan offscreen ImageLayoutGeneral, persistent stencil, naga v0.17.13 |
| **v0.27.0** | 2026-05 | **Full SPIR-V interpreter** (7 phases, ~10K LOC), shader debugger, compute HAL, particles rendering, tagged union optimization, naga v0.17.11, flaky test fix |
| **v0.26.12** | 2026-05 | **Test coverage** (core 85.5%, root 78.4%), Metal entry point fix (#168 by @k-chimi), naga v0.17.10 |
| **v0.26.11** | 2026-04 | **DX12 indirect dispatch/draw** — ExecuteIndirect + CommandSignature (was last GPU backend with stubs) |
| **v0.26.10** | 2026-04 | **Validation Phase B** — 5 P1 correctness checks (MinBindingSize, index format mismatch, indirect bounds, depth/stencil aspects, BindGroup Submit). Coverage 37% → 45%. |
| **v0.26.9** | 2026-04 | **Validation Phase A** — 18 P0 crash prevention checks (WriteBuffer bounds, BindGroup buffer, draw-time state, PipelineLayout, format guards, Submit resource state). Coverage 22% → 37%. |
| **v0.25.6** | 2026-04 | Vulkan command buffer free list (VK-CMD-001): batch alloc, pool reset, enterprise parity |
| **v0.25.5** | 2026-04 | WASM platform split (Phase 0): _native.go/_browser.go file split, core/hal excluded from WASM |
| **v0.25.4** | 2026-04 | Late buffer binding validation (VAL-006) + Vulkan relay semaphores (VK-SYNC-001) |
| **v0.25.3** | 2026-04 | Fix SIGSEGV on large WriteBuffer (#142): maxMemoryAllocationSize enforcement, staging belt auto-chunking, MappedSize bounds checking |
| **v0.25.2** | 2026-04 | gputypes v0.5.0 (PrimitiveState zero defaults) |
| **v0.25.1** | 2026-04 | Linux X11 software presentation via XPutImage (Skia pattern) |
| **v0.25.0** | 2026-04 | **WebGPU Buffer mapping API**, **DXIL full rendering** (naga v0.17.4), GLES Y-flip fix, sampler heap plumbing, pipeline error logging. Breaking: `Queue.ReadBuffer` removed. |
| **v0.24.7** | 2026-04 | DWM-safe software presentation (CreateDIBSection+BitBlt), rendering optimizations |
| **v0.23.8** | 2026-04 | Metal vertex buffer fix, GLES per-type binding counters, StagingBelt alignment |
| **v0.23.7** | 2026-04 | naga v0.16.4 (HLSL 72/72 parity, 330× faster FXC array init) |
| **v0.23.6** | 2026-04 | Deferred resource destruction, DX12 shader cache, DRED diagnostics |
| **v0.23.5** | 2026-04 | GLES coordinate space, Vulkan fence recycling, blend constant validation |
| **v0.23.4** | 2026-04 | GLES text fix, DX12 TDR (descriptor UAF), StagingBelt |
| **v0.23.3** | 2026-04 | GLES blur fix, enterprise logging system |
| **v0.23.2** | 2026-04 | DX12 sampler heap (Rust pattern), GLES BindingMap |
| **v0.23.1** | 2026-04 | Text/texture rendering on all non-Vulkan backends |
| **v0.23.0** | 2026-03 | Enterprise fence architecture, naga v0.15.0 |
| **v0.22.2** | 2026-03 | Metal per-type slots, GLES scissor, goffi v0.5.0 |
| **v0.22.1** | 2026-03 | Vulkan/GLES/DX12 patches |
| **v0.21.3** | 2026-03 | Validation layer + GLES/DX12/Software fixes |
| **v0.21.0** | 2026-03 | wgpu public API migration |
| **v0.18.0** | 2026-02 | Public API root package (20 types, WebGPU-aligned) |
| v0.17.1 | 2026-02 | Metal MSAA texture view crash fix |
| v0.17.0 | 2026-02 | Wayland Vulkan surface creation |
| **v0.16.16** | 2026-02 | Vulkan X11/macOS surface pointer fix (gogpu#106) |
| v0.16.15 | 2026-02 | Software backend always compiled, no build tags (gogpu#106) |
| v0.16.14 | 2026-02 | Vulkan null surface handle guard (gogpu#106), naga v0.14.3 |
| v0.16.13 | 2026-02 | Vulkan: debug_utils via GetInstanceProcAddr (gogpu#98) |
| v0.16.12 | 2026-02 | Vulkan debug object naming (VK-VAL-002, gogpu#98) |
| v0.16.11 | 2026-02 | Vulkan zero-extent swapchain fix (VK-VAL-001, gogpu#98) |
| v0.16.10 | 2026-02 | Vulkan pre-acquire semaphore wait (VK-IMPL-004) |
| v0.16.6 | 2026-02 | Metal debug logging (23 log points), goffi v0.3.9 |
| v0.16.5 | 2026-02 | Vulkan per-encoder command pools |
| v0.16.4 | 2026-02 | Timeline semaphore, FencePool, batch alloc, hot-path benchmarks |
| v0.16.3 | 2026-02 | Per-frame fence tracking, GLES VSync, WaitIdle interface |
| v0.16.2 | 2026-02 | Metal autorelease pool LIFO fix (macOS Tahoe crash) |
| v0.16.1 | 2026-02 | Vulkan framebuffer cache invalidation fix |
| v0.16.0 | 2026-02 | Full GLES pipeline, structured logging, MSAA, Metal/DX12 features |
| v0.15.1 | 2026-02 | DX12 WriteBuffer/WriteTexture fix, shader pipeline fix |
| v0.15.0 | 2026-02 | ReadBuffer for compute shader readback |
| v0.14.0 | 2026-02 | Leak detection, error scopes, thread safety |
| v0.13.x | 2026-02 | Format capabilities, render bundles, naga v0.11.1 |
| v0.12.0 | 2026-01 | BufferRowLength fix, NativeHandle, WriteBuffer |
| v0.11.x | 2026-01 | gputypes migration, webgpu.h compliance |
| v0.10.x | 2026-01 | HAL integration, multi-thread architecture |
| v0.9.x | 2026-01 | Vulkan fixes (Intel, features, limits) |
| v0.8.x | 2025-12 | DX12 backend, 5 HAL backends complete |
| v0.7.x | 2025-12 | Metal shader pipeline (WGSL→MSL) |
| v0.6.0 | 2025-12 | Metal backend |
| v0.5.0 | 2025-12 | Software rasterization |
| v0.4.0 | 2025-12 | Vulkan + GLES backends |
| v0.1-3 | 2025-10 | Core types, validation, HAL interface |

→ **See [CHANGELOG.md](CHANGELOG.md) for detailed release notes**

---

## Contributing

We welcome contributions! Priority areas:

1. **Compute Shaders** — Full compute pipeline support
2. **WebAssembly** — Browser WebGPU bindings
3. **Mobile** — Android and iOS support
4. **Performance** — Optimization and benchmarks

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

---

## Non-Goals

- **Game engine** — See gogpu/gogpu
- **2D graphics** — See gogpu/gg
- **GUI toolkit** — See gogpu/ui (planned)

---

## License

MIT License — see [LICENSE](LICENSE) for details.

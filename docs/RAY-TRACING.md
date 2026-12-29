# Ray Tracing (Experimental)

> **Status:** experimental, not in the W3C WebGPU spec. The API may change.
> Inline ray queries only, following Rust wgpu's `EXPERIMENTAL_RAY_QUERY`
> ([#369](https://github.com/gogpu/wgpu/issues/369)). Works on Vulkan and Metal.

## Using it

Request `FeatureRayQuery` from an adapter that offers it. Then:

- `Device.CreateBlas` and `Device.CreateTlas` create acceleration structures, and
  `CommandEncoder.BuildAccelerationStructures` builds them.
- `BindGroupEntry.AccelerationStructure` binds a `Tlas`.
- The shader starts with `enable wgpu_ray_query;` and uses `ray_query` and the `rayQuery*` functions.

The Go and WGSL code is the same on every backend. See `examples/ray-traced-triangle` and `examples/ray-scene`.

## Backends

| Backend | HAL code | Advertises `FeatureRayQuery` | Has run |
|---------|----------|------------------------------|---------|
| Vulkan | VK_KHR_acceleration_structure + VK_KHR_ray_query | When the adapter supports both | Yes: HAL smoke test on an Intel Arc GPU, examples on an RTX 5080, under the Khronos validation layer |
| Metal | MTLAccelerationStructure + `intersection_query` (macOS 15+, iOS 18+) | When the device supports ray tracing in compute and render stages | Yes: examples and API tests on an Apple M5 Pro, under Metal API and shader validation |
| DX12 | DXR Tier 1.1 (ID3D12Device5 / ID3D12GraphicsCommandList4) | No | No |
| Software | CPU BVH build and ray-triangle intersection | No: its SPIR-V interpreter does not execute ray queries | BVH build and intersection: unit tests |
| GLES, Noop | none (returns an error) | No | — |

The Rust FFI and browser backends return `ErrUnsupported` for the acceleration structure calls.

### Metal

- Metal does not track the BLASes that a trace reaches through a TLAS. The HAL orders builds and tracing passes with
  one fence per device, so passes that trace do not overlap each other, and it makes the BLASes resident for each
  submission.
- Loops over candidates (`rayQueryConfirmIntersection`, `rayQueryGenerateIntersection`), which non-opaque triangles
  and AABB geometry need, require a naga release after v0.22.12.
- The ray flags that cull front or back faces, or skip triangles or AABBs, have no effect, as in Rust naga.

## Tests

`go test . -run TestRayQuery_` traces rays through the public API and skips when no adapter offers
`FeatureRayQuery`.

`cmd/raytracing-headless/` creates a software HAL device, builds a BLAS from one triangle, and traces rays
against the resulting BVH in Go on the CPU to render a PNG. It shows the HAL build path. It does not run a shader
ray query.

## Limitations

- Ray tracing pipelines are not planned yet.
- `internal/raytracing/` holds build ordering, compaction and validation logic; compaction is not in the public API.
- The software BVH uses a simple midpoint split (not SAH): meant for tests, not performance.

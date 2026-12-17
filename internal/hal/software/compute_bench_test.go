//go:build !(js && wasm)

package software

import (
	"encoding/binary"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/hal"
)

// particlesWGSL integrates a storage buffer of particles: every invocation
// reads and writes struct members through storage buffer pointers, the shape
// of a typical compute pass.
const particlesWGSL = `
struct Particle {
    pos: vec4f,
    vel: vec4f,
    life: f32,
    id: u32,
}
@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    let i = gid.x;
    var p = particles[i];
    p.vel = p.vel + vec4f(0.0, -0.01, 0.0, 0.0);
    particles[i].pos = p.pos + p.vel;
    particles[i].vel = p.vel;
    particles[i].life = p.life - 0.016;
    particles[i].id = i + li;
}
`

// BenchmarkComputeParticles runs 50 compute passes of 1024 invocations each
// (16 workgroups of 64) over a storage buffer of structs.
func BenchmarkComputeParticles(b *testing.B) {
	backend := NewBackend()
	instance, _ := backend.CreateInstance(&hal.InstanceDescriptor{})
	defer instance.Destroy()
	adapters := instance.EnumerateAdapters(nil)
	openDev, _ := adapters[0].Adapter.Open(0, gputypes.DefaultLimits())
	defer openDev.Device.Destroy()
	dev := openDev.Device.(*Device)

	sm, err := dev.CreateShaderModule(&hal.ShaderModuleDescriptor{Label: "particles", Source: hal.ShaderSource{WGSL: particlesWGSL}})
	if err != nil {
		b.Fatalf("CreateShaderModule: %v", err)
	}
	pipeline, err := dev.CreateComputePipeline(&hal.ComputePipelineDescriptor{
		Label:   "particles",
		Compute: hal.ComputeState{Module: sm, EntryPoint: "main"},
	})
	if err != nil {
		b.Fatalf("CreateComputePipeline: %v", err)
	}
	const (
		invocations = 1024
		stride      = 48 // two vec4f, f32, u32, padded to 16
		passes      = 50
	)
	size := uint64(invocations * stride)
	buf, err := dev.CreateBuffer(&hal.BufferDescriptor{Label: "particles", Size: size, Usage: gputypes.BufferUsageStorage})
	if err != nil {
		b.Fatalf("CreateBuffer: %v", err)
	}
	bg, err := dev.CreateBindGroup(&hal.BindGroupDescriptor{
		Label:   "particles",
		Entries: []gputypes.BindGroupEntry{{Binding: 0, Resource: gputypes.BufferBinding{Buffer: buf.NativeHandle(), Size: size}}},
	})
	if err != nil {
		b.Fatalf("CreateBindGroup: %v", err)
	}

	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		enc, err := dev.CreateCommandEncoder(&hal.CommandEncoderDescriptor{Label: "particles"})
		if err != nil {
			b.Fatalf("CreateCommandEncoder: %v", err)
		}
		for range passes {
			pass := enc.BeginComputePass(&hal.ComputePassDescriptor{Label: "particles"})
			pass.SetPipeline(pipeline)
			pass.SetBindGroup(0, bg, nil)
			pass.Dispatch(invocations/64, 1, 1)
			pass.End()
		}
		submit(b, enc)
	}
}

// TestComputeBufferPointerLifetime checks that a storage buffer pointer taken
// early in an invocation stays valid while the invocation takes more access
// chains than the per-invocation arena holds (they fall back to the heap),
// and that the next invocation, which reuses the arena, sees its own.
func TestComputeBufferPointerLifetime(t *testing.T) {
	dev, _, cleanup := createSoftwareDevice(t)
	defer cleanup()
	const wgsl = `
@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let p = &out[g.x];
    *p = 1000u * g.x;
    for (var k = 0u; k < 200u; k = k + 1u) {
        out[4u + g.x] = out[4u + g.x] + 1u;
        *p = *p + 1u;
    }
}
`
	out := dispatchWGSL(t, dev, wgsl, 1, 8)
	for k := range uint32(4) {
		if got, want := binary.LittleEndian.Uint32(out[4*k:]), 1000*k+200; got != want {
			t.Errorf("out[%d] = %d, want %d", k, got, want)
		}
		if got := binary.LittleEndian.Uint32(out[4*(4+k):]); got != 200 {
			t.Errorf("out[%d] = %d, want 200", 4+k, got)
		}
	}
}

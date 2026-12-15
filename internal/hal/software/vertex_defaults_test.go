package software

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/hal"
)

// drawVertexBufferTriangle draws a triangle covering an 8x8 RGBA8 target
// cleared to red, its corners at (-1, -1), (3, -1) and (-1, 3) as two
// float32 lanes of a vertex buffer, with the vs and fs entry points of
// wgsl, and returns the target's pixel (4, 4).
func drawVertexBufferTriangle(t *testing.T, wgsl string) [4]byte {
	t.Helper()
	dev, _, cleanup := createSoftwareDevice(t)
	defer cleanup()
	sm, err := dev.CreateShaderModule(&hal.ShaderModuleDescriptor{Source: hal.ShaderSource{WGSL: wgsl}})
	if err != nil {
		t.Fatalf("CreateShaderModule: %v", err)
	}
	defer dev.DestroyShaderModule(sm)
	pipe, err := dev.CreateRenderPipeline(&hal.RenderPipelineDescriptor{
		Vertex: hal.VertexState{Module: sm, EntryPoint: "vs", Buffers: []gputypes.VertexBufferLayout{{
			ArrayStride: 8, StepMode: gputypes.VertexStepModeVertex,
			Attributes: []gputypes.VertexAttribute{{Format: gputypes.VertexFormatFloat32x2, ShaderLocation: 0}},
		}}},
		Fragment: &hal.FragmentState{Module: sm, EntryPoint: "fs", Targets: []gputypes.ColorTargetState{{
			Format: gputypes.TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll,
		}}},
	})
	if err != nil {
		t.Fatalf("CreateRenderPipeline: %v", err)
	}
	defer dev.DestroyRenderPipeline(pipe)
	tex, _ := dev.CreateTexture(&hal.TextureDescriptor{
		Size:   hal.Extent3D{Width: 8, Height: 8, DepthOrArrayLayers: 1},
		Format: gputypes.TextureFormatRGBA8Unorm, Usage: gputypes.TextureUsageRenderAttachment,
	})
	defer dev.DestroyTexture(tex)
	view, _ := dev.CreateTextureView(tex, &hal.TextureViewDescriptor{})
	defer dev.DestroyTextureView(view)
	vbData := make([]byte, 24)
	for i, v := range []float32{-1, -1, 3, -1, -1, 3} {
		writeFloat32(vbData, i*4, v)
	}
	vb, _ := dev.CreateBuffer(&hal.BufferDescriptor{Size: uint64(len(vbData))})
	defer dev.DestroyBuffer(vb)
	vb.(*Buffer).WriteData(0, vbData)

	enc, _ := dev.CreateCommandEncoder(&hal.CommandEncoderDescriptor{})
	pass := enc.BeginRenderPass(&hal.RenderPassDescriptor{ColorAttachments: []hal.RenderPassColorAttachment{{
		View: view, LoadOp: gputypes.LoadOpClear, StoreOp: gputypes.StoreOpStore, ClearValue: gputypes.Color{R: 1, A: 1},
	}}})
	pass.SetPipeline(pipe)
	pass.SetVertexBuffer(0, vb, 0)
	pass.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
	pass.End()
	submit(t, enc)
	data := tex.(*Texture).GetData()
	return [4]byte(data[(4*8+4)*4:])
}

// TestVertexInputMissingComponents checks that a vertex input wider than its
// format takes the components the format lacks from (0, 0, 0, 1): a vec4
// position fed two lanes has w = 1 and the triangle is drawn.
func TestVertexInputMissingComponents(t *testing.T) {
	got := drawVertexBufferTriangle(t, `
struct Out { @builtin(position) pos: vec4<f32>, @location(0) zw: vec2<f32> }
@vertex fn vs(@location(0) p: vec4<f32>) -> Out { return Out(p, p.zw); }
@fragment fn fs(@location(0) zw: vec2<f32>) -> @location(0) vec4<f32> { return vec4<f32>(zw, 1.0, 1.0); }
`)
	if want := [4]byte{0, 255, 255, 255}; got != want {
		t.Errorf("pixel (4, 4) = %v, want %v (z = 0, w = 1)", got, want)
	}
}

// TestVertexBufferDrawRunsFragmentShader checks that a draw from vertex
// buffers whose vertex shader writes no @location output runs its fragment
// shader, once for a constant color and per pixel for one that reads the
// position, rather than taking the color from a uniform or white.
func TestVertexBufferDrawRunsFragmentShader(t *testing.T) {
	const vs = `@vertex fn vs(@location(0) p: vec2<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(p, 0.0, 1.0); }
`
	for _, c := range []struct {
		name, fs string
		want     [4]byte
	}{
		{"constant", `@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.0, 0.0, 1.0, 1.0); }`, [4]byte{0, 0, 255, 255}},
		{"position", `@fragment fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> { return vec4<f32>(p.x / 8.0, 0.0, 0.0, 1.0); }`, [4]byte{143, 0, 0, 255}},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := drawVertexBufferTriangle(t, vs+c.fs); got != c.want {
				t.Errorf("pixel (4, 4) = %v, want %v", got, c.want)
			}
		})
	}
}

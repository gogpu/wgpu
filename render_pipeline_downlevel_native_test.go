//go:build !rust && !(js && wasm)

package wgpu

import (
	"strings"
	"testing"

	"github.com/gogpu/gputypes"
)

// TestCreateRenderPipelineDownlevelFlags: color targets that differ in blend
// state or write mask need DownlevelFlagsIndependentBlend, and a depth bias
// clamp needs DownlevelFlagsDepthBiasClamp. A device without the flag
// refuses the pipeline; its backend would apply target 0's state to every
// target, or drop the clamp.
func TestCreateRenderPipelineDownlevelFlags(t *testing.T) {
	const shader = `
struct Out { @location(0) a: vec4<f32>, @location(1) b: vec4<f32> }
@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.5, 1.0); }
@fragment fn fs() -> Out { var o: Out; o.a = vec4<f32>(1.0); o.b = vec4<f32>(1.0); return o; }
`
	target := func(mask gputypes.ColorWriteMask) gputypes.ColorTargetState {
		return gputypes.ColorTargetState{Format: gputypes.TextureFormatRGBA8Unorm, WriteMask: mask}
	}
	depth := func(clamp float32) *DepthStencilState {
		return &DepthStencilState{
			Format: gputypes.TextureFormatDepth32Float, DepthWriteEnabled: true,
			DepthCompare: gputypes.CompareFunctionAlways,
			StencilFront: StencilFaceState{Compare: gputypes.CompareFunctionAlways},
			StencilBack:  StencilFaceState{Compare: gputypes.CompareFunctionAlways},
			DepthBias:    4, DepthBiasClamp: clamp,
		}
	}
	all, red := gputypes.ColorWriteMaskAll, gputypes.ColorWriteMaskRed
	const (
		blendFlag = gputypes.DownlevelFlagsIndependentBlend
		clampFlag = gputypes.DownlevelFlagsDepthBiasClamp
	)
	tests := []struct {
		name    string
		flags   gputypes.DownlevelFlags
		targets []gputypes.ColorTargetState
		depth   *DepthStencilState
		missing string
	}{
		{name: "equal targets without the flags", targets: []gputypes.ColorTargetState{target(all), target(all)}},
		{name: "write masks differ with the flag", flags: blendFlag, targets: []gputypes.ColorTargetState{target(all), target(red)}},
		{name: "write masks differ without the flag", flags: clampFlag,
			targets: []gputypes.ColorTargetState{target(all), target(red)}, missing: "IndependentBlend"},
		{name: "depth bias without a clamp", targets: []gputypes.ColorTargetState{target(all), target(all)}, depth: depth(0)},
		{name: "depth bias clamp with the flag", flags: clampFlag,
			targets: []gputypes.ColorTargetState{target(all), target(all)}, depth: depth(0.5)},
		{name: "depth bias clamp without the flag", flags: blendFlag,
			targets: []gputypes.ColorTargetState{target(all), target(all)}, depth: depth(0.5), missing: "DepthBiasClamp"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			device := newDownlevelDevice(t, tt.flags)
			module, err := device.CreateShaderModule(&ShaderModuleDescriptor{WGSL: shader})
			if err != nil {
				t.Fatalf("CreateShaderModule: %v", err)
			}
			defer module.Release()
			pipeline, err := device.CreateRenderPipeline(&RenderPipelineDescriptor{
				Vertex:       VertexState{Module: module, EntryPoint: "vs"},
				Fragment:     &FragmentState{Module: module, EntryPoint: "fs", Targets: tt.targets},
				DepthStencil: tt.depth,
				Primitive:    gputypes.PrimitiveState{Topology: gputypes.PrimitiveTopologyTriangleList},
				Multisample:  gputypes.MultisampleState{Count: 1, Mask: 0xFFFFFFFF},
			})
			if err == nil {
				pipeline.Release()
			}
			switch {
			case tt.missing == "" && err != nil:
				t.Fatalf("CreateRenderPipeline: %v", err)
			case tt.missing != "" && err == nil:
				t.Fatalf("CreateRenderPipeline accepted, want missing downlevel flag %s", tt.missing)
			case tt.missing != "" && !strings.Contains(err.Error(), tt.missing):
				t.Errorf("CreateRenderPipeline error = %q, want it to name %s", err, tt.missing)
			}
		})
	}
}

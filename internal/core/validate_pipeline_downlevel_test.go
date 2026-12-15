package core

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/hal"
)

func TestRenderPipelineDownlevelFlags(t *testing.T) {
	blend := gputypes.BlendState{
		Color: gputypes.BlendComponent{SrcFactor: gputypes.BlendFactorOne, DstFactor: gputypes.BlendFactorOne, Operation: gputypes.BlendOperationAdd},
		Alpha: gputypes.BlendComponent{SrcFactor: gputypes.BlendFactorOne, DstFactor: gputypes.BlendFactorOne, Operation: gputypes.BlendOperationAdd},
	}
	other := blend
	other.Color.DstFactor = gputypes.BlendFactorZero
	target := func(b *gputypes.BlendState, mask gputypes.ColorWriteMask) gputypes.ColorTargetState {
		return gputypes.ColorTargetState{Format: gputypes.TextureFormatRGBA8Unorm, Blend: b, WriteMask: mask}
	}
	all := gputypes.ColorWriteMaskAll
	withTargets := func(targets ...gputypes.ColorTargetState) *hal.RenderPipelineDescriptor {
		return &hal.RenderPipelineDescriptor{Fragment: &hal.FragmentState{Targets: targets}}
	}
	sameBlend := blend
	otherFormat := target(nil, all)
	otherFormat.Format = gputypes.TextureFormatR8Unorm

	tests := []struct {
		name string
		desc *hal.RenderPipelineDescriptor
		want gputypes.DownlevelFlags
	}{
		{"nil descriptor", nil, 0},
		{"no fragment stage", &hal.RenderPipelineDescriptor{}, 0},
		{"one target", withTargets(target(&blend, all)), 0},
		{"equal targets", withTargets(target(nil, all), target(nil, all)), 0},
		{"equal blend through different pointers", withTargets(target(&blend, all), target(&sameBlend, all)), 0},
		{"formats differ only", withTargets(target(nil, all), otherFormat), 0},
		{"write masks differ", withTargets(target(nil, all), target(nil, gputypes.ColorWriteMaskRed)), gputypes.DownlevelFlagsIndependentBlend},
		{"blend on one target only", withTargets(target(nil, all), target(&blend, all)), gputypes.DownlevelFlagsIndependentBlend},
		{"blend states differ", withTargets(target(&blend, all), target(&other, all)), gputypes.DownlevelFlagsIndependentBlend},
		{"third target differs", withTargets(target(nil, all), target(nil, all), target(nil, 0)), gputypes.DownlevelFlagsIndependentBlend},
		{"depth bias without a clamp", &hal.RenderPipelineDescriptor{DepthStencil: &hal.DepthStencilState{DepthBias: 4}}, 0},
		{"depth bias clamp", &hal.RenderPipelineDescriptor{DepthStencil: &hal.DepthStencilState{DepthBias: 4, DepthBiasClamp: 0.5}},
			gputypes.DownlevelFlagsDepthBiasClamp},
		{"both", func() *hal.RenderPipelineDescriptor {
			d := withTargets(target(nil, all), target(nil, 0))
			d.DepthStencil = &hal.DepthStencilState{DepthBiasClamp: -1}
			return d
		}(), gputypes.DownlevelFlagsIndependentBlend | gputypes.DownlevelFlagsDepthBiasClamp},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := RenderPipelineDownlevelFlags(tt.desc); got != tt.want {
				t.Errorf("RenderPipelineDownlevelFlags = %v, want %v", got, tt.want)
			}
		})
	}
}

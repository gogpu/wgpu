//go:build !(js && wasm)

package wgputestbridge

import "github.com/gogpu/wgpu/internal/core"

// SurvivorsFromCore converts the core device sweep report into the bridge
// form. It is nil for an empty report, so callers can keep the nil-means-none
// contract without a separate length check.
func SurvivorsFromCore(report []core.Survivor) []Survivor {
	if len(report) == 0 {
		return nil
	}
	out := make([]Survivor, len(report))
	for i := range report {
		out[i] = Survivor{Kind: survivorKindFromCore(report[i].Kind), Label: report[i].Label}
	}
	return out
}

// survivorKindFromCore maps each core child kind to its stable bridge value.
func survivorKindFromCore(k core.ChildKind) SurvivorKind {
	switch k {
	case core.ChildKindBuffer:
		return SurvivorBuffer
	case core.ChildKindTexture:
		return SurvivorTexture
	case core.ChildKindTextureView:
		return SurvivorTextureView
	case core.ChildKindSampler:
		return SurvivorSampler
	case core.ChildKindBindGroup:
		return SurvivorBindGroup
	case core.ChildKindBindGroupLayout:
		return SurvivorBindGroupLayout
	case core.ChildKindPipelineLayout:
		return SurvivorPipelineLayout
	case core.ChildKindShaderModule:
		return SurvivorShaderModule
	case core.ChildKindRenderPipeline:
		return SurvivorRenderPipeline
	case core.ChildKindComputePipeline:
		return SurvivorComputePipeline
	case core.ChildKindQuerySet:
		return SurvivorQuerySet
	case core.ChildKindFence:
		return SurvivorFence
	case core.ChildKindBlas:
		return SurvivorBlas
	case core.ChildKindTlas:
		return SurvivorTlas
	default:
		return 0
	}
}

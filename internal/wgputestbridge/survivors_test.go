//go:build !(js && wasm)

package wgputestbridge

import (
	"testing"

	"github.com/gogpu/wgpu/internal/core"
)

// TestSurvivorKindValues pins the stable kind values shared by the core
// sweep report, the bridge and the public wgputest constants. VisitSurvivors
// and the public Survivors conversion pass the value through as a uint8, so
// the three tables must stay numerically identical.
func TestSurvivorKindValues(t *testing.T) {
	cases := []struct {
		core   core.ChildKind
		bridge SurvivorKind
		value  uint8
	}{
		{core.ChildKindBuffer, SurvivorBuffer, 1},
		{core.ChildKindTexture, SurvivorTexture, 2},
		{core.ChildKindTextureView, SurvivorTextureView, 3},
		{core.ChildKindSampler, SurvivorSampler, 4},
		{core.ChildKindBindGroup, SurvivorBindGroup, 5},
		{core.ChildKindBindGroupLayout, SurvivorBindGroupLayout, 6},
		{core.ChildKindPipelineLayout, SurvivorPipelineLayout, 7},
		{core.ChildKindShaderModule, SurvivorShaderModule, 8},
		{core.ChildKindRenderPipeline, SurvivorRenderPipeline, 9},
		{core.ChildKindComputePipeline, SurvivorComputePipeline, 10},
		{core.ChildKindQuerySet, SurvivorQuerySet, 11},
		{core.ChildKindFence, SurvivorFence, 12},
		{core.ChildKindBlas, SurvivorBlas, 13},
		{core.ChildKindTlas, SurvivorTlas, 14},
	}
	for _, tc := range cases {
		if got := survivorKindFromCore(tc.core); got != tc.bridge {
			t.Errorf("survivorKindFromCore(%s) = %d, want %d", tc.core, got, tc.bridge)
		}
		if uint8(tc.core) != tc.value || uint8(tc.bridge) != tc.value {
			t.Errorf("kind %s/bridge %d value mismatch: core=%d bridge=%d want %d",
				tc.core, tc.bridge, uint8(tc.core), uint8(tc.bridge), tc.value)
		}
	}
	report := SurvivorsFromCore([]core.Survivor{{Kind: core.ChildKindSampler, Label: "s"}})
	if len(report) != 1 || report[0].Kind != SurvivorSampler || report[0].Label != "s" {
		t.Fatalf("SurvivorsFromCore = %+v, want Sampler/s", report)
	}
	if got := SurvivorsFromCore(nil); got != nil {
		t.Fatalf("SurvivorsFromCore(nil) = %+v, want nil", got)
	}
}

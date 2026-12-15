// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build (windows || linux) && !(js && wasm)

package gles

import (
	"testing"

	"github.com/gogpu/gputypes"
)

// Each pipeline state enum is touched only on a context that has it: on
// any other, glEnable or glDisable raises GL_INVALID_ENUM after every
// SetPipelineStateCommand.
func TestQueryPipelineStateCaps(t *testing.T) {
	tests := []struct {
		name         string
		major, minor int
		isES         bool
		exts         []string
		want         pipelineStateCaps
	}{
		{"GL 3.3", 3, 3, false, nil,
			pipelineStateCaps{fixedIndexRestart: false, depthClamp: true, sampleMask: true}},
		{"GL 3.3 with ARB_ES3_compatibility", 3, 3, false, []string{"GL_ARB_ES3_compatibility"},
			pipelineStateCaps{fixedIndexRestart: true, depthClamp: true, sampleMask: true}},
		{"GL 4.2", 4, 2, false, nil,
			pipelineStateCaps{fixedIndexRestart: false, depthClamp: true, sampleMask: true}},
		{"GL 4.3", 4, 3, false, nil,
			pipelineStateCaps{fixedIndexRestart: true, depthClamp: true, sampleMask: true}},
		{"ES 3.0", 3, 0, true, nil,
			pipelineStateCaps{fixedIndexRestart: true, depthClamp: false, sampleMask: false}},
		{"ES 3.0 with ARB_ES3_compatibility listed", 3, 0, true, []string{"GL_ARB_ES3_compatibility"},
			pipelineStateCaps{fixedIndexRestart: true, depthClamp: false, sampleMask: false}},
		{"ES 3.1", 3, 1, true, nil,
			pipelineStateCaps{fixedIndexRestart: true, depthClamp: false, sampleMask: true}},
		{"ES 3.2 with EXT_depth_clamp", 3, 2, true, []string{"GL_EXT_depth_clamp"},
			pipelineStateCaps{fixedIndexRestart: true, depthClamp: true, sampleMask: true}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			exts := make(map[string]bool)
			for _, e := range tt.exts {
				exts[e] = true
			}
			if got := queryPipelineStateCaps(exts, tt.major, tt.minor, tt.isES); got != tt.want {
				t.Errorf("queryPipelineStateCaps = %+v, want %+v", got, tt.want)
			}
		})
	}
}

// Without GL_PRIMITIVE_RESTART_FIXED_INDEX an indexed strip draw sets the
// restart index of its format; list draws and contexts with the fixed index
// do not.
func TestNeedsRestartIndex(t *testing.T) {
	tests := []struct {
		name     string
		topology gputypes.PrimitiveTopology
		fixed    bool
		want     bool
	}{
		{"strip without fixed index", gputypes.PrimitiveTopologyTriangleStrip, false, true},
		{"line strip without fixed index", gputypes.PrimitiveTopologyLineStrip, false, true},
		{"list without fixed index", gputypes.PrimitiveTopologyTriangleList, false, false},
		{"strip with fixed index", gputypes.PrimitiveTopologyTriangleStrip, true, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			e := &RenderPassEncoder{pipeline: &RenderPipeline{
				primitiveTopology: tt.topology,
				stateCaps:         pipelineStateCaps{fixedIndexRestart: tt.fixed},
			}}
			if got := e.needsRestartIndex(); got != tt.want {
				t.Errorf("needsRestartIndex = %v, want %v", got, tt.want)
			}
		})
	}
	if (&RenderPassEncoder{}).needsRestartIndex() {
		t.Error("needsRestartIndex without a pipeline = true, want false")
	}
}

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package wgputest

import (
	"strconv"

	"github.com/gogpu/wgpu"
	"github.com/gogpu/wgpu/wgputest/internal/device"
)

// SurvivorKind identifies the kind of a live resource a device's Release had
// to tear down. Zero is not a kind; a value outside the constants formats as
// "SurvivorKind(<n>)" through String and never panics.
type SurvivorKind uint8

const (
	SurvivorBuffer SurvivorKind = iota + 1
	SurvivorTexture
	SurvivorTextureView
	SurvivorSampler
	SurvivorBindGroup
	SurvivorBindGroupLayout
	SurvivorPipelineLayout
	SurvivorShaderModule
	SurvivorRenderPipeline
	SurvivorComputePipeline
	SurvivorQuerySet
	SurvivorFence
	SurvivorBlas
	SurvivorTlas
)

var survivorKindNames = [...]string{
	SurvivorBuffer:          "Buffer",
	SurvivorTexture:         "Texture",
	SurvivorTextureView:     "TextureView",
	SurvivorSampler:         "Sampler",
	SurvivorBindGroup:       "BindGroup",
	SurvivorBindGroupLayout: "BindGroupLayout",
	SurvivorPipelineLayout:  "PipelineLayout",
	SurvivorShaderModule:    "ShaderModule",
	SurvivorRenderPipeline:  "RenderPipeline",
	SurvivorComputePipeline: "ComputePipeline",
	SurvivorQuerySet:        "QuerySet",
	SurvivorFence:           "Fence",
	SurvivorBlas:            "Blas",
	SurvivorTlas:            "Tlas",
}

// String returns the kind's name. Unknown values format as "SurvivorKind(<n>)"
// and never panic.
func (k SurvivorKind) String() string {
	if int(k) > 0 && int(k) < len(survivorKindNames) {
		return survivorKindNames[k]
	}
	return "SurvivorKind(" + strconv.Itoa(int(k)) + ")"
}

// Survivor describes one live resource that the Release sweep tore down. It
// has no pointers: Kind is a typed constant and Label is the string header
// from the descriptor (possibly empty, e.g. for a fence).
type Survivor struct {
	Kind  SurvivorKind
	Label string
}

// Survivors returns the live resources that the device's Release sweep had to
// tear down, in the order it destroyed them. The sweep order is part of the
// contract: BindGroup, Tlas, Blas, RenderPipeline, ComputePipeline,
// PipelineLayout, BindGroupLayout, ShaderModule, TextureView, Sampler,
// QuerySet, Fence, Texture, Buffer — dependents before what they reference.
// Within one kind the order is registry slot order: slots are reused LIFO
// after a child is destroyed, so slot order is stable but not necessarily
// creation order.
//
// A zero result is nil: nil is returned for a nil device, before Release, and
// when Release found no survivors. Because it is nil in both the
// not-yet-released and the clean-release cases, a zero-survivor assertion is
// only meaningful after Release (a test that forgets to Release passes
// vacuously). A repeated Release is a no-op and keeps the last report. The
// returned slice is a copy: mutating it does not change the stored report.
//
// Survivors is a test diagnostic and is not safe to call concurrently with
// Release, the same as the device's other calls during teardown. It is
// available in every build; the rust and browser builds keep no survivor
// registry and return nil.
func Survivors(d *wgpu.Device) []Survivor {
	var sink survivorSink
	device.VisitSurvivors(d, sink.add)
	return sink.out
}

// survivorSink collects the bridge's survivor values into the public typed
// form. The stable bridge kind values (1..14) are the SurvivorKind constants.
type survivorSink struct {
	out []Survivor
}

func (s *survivorSink) add(kind uint8, label string) {
	s.out = append(s.out, Survivor{Kind: SurvivorKind(kind), Label: label})
}

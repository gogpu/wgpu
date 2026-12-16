// Copyright 2025 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build windows && !(js && wasm)

package dx12

import (
	"cmp"
	"slices"
	"sync"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/hal"
	"github.com/gogpu/wgpu/internal/hal/dx12/d3d12"
)

// subresourceState is the command-local state of one resource subresource.
// The initial state is captured on first use; current is changed only while
// recording the command list. Neither field represents state currently owned
// by the GPU until Queue.Submit reconciles and commits the summary.
type subresourceState struct {
	subresource uint32
	initial     d3d12.D3D12_RESOURCE_STATES
	current     d3d12.D3D12_RESOURCE_STATES
}

// commandStateSummary is the state hand-off carried by a CommandBuffer.
// Resource is deliberately opaque here so the pure tracker can be tested
// without creating D3D12 resources; the queue type-switches it back to
// *Buffer/*Texture when emitting native barriers and committing state.
type commandStateSummary struct {
	commandIndex int
	resource     any
	states       []subresourceState
}

// stateBarrierPlan describes a queue preamble transition without any native
// D3D12 handle. Queue.Submit resolves Resource to its raw resource when it
// builds a temporary preamble command list.
type stateBarrierPlan struct {
	resource    any
	subresource uint32
	before      d3d12.D3D12_RESOURCE_STATES
	after       d3d12.D3D12_RESOURCE_STATES
}

// commandStateTracker owns state summaries for one command encoder. The map
// key is a resource pointer in production and a comparable test value in the
// pure tracker tests.
type commandStateTracker struct {
	resources map[any]resourceRecord
	count     int
}

// A buffer or single-mip UI texture needs just one state. Keep the
// uncommon second and subsequent subresources out of the hot path.
type resourceRecord struct {
	first subresourceState
	extra map[uint32]subresourceState
}

func newCommandStateTracker() commandStateTracker {
	return commandStateTracker{resources: make(map[any]resourceRecord)}
}

func (t *commandStateTracker) reset() {
	clear(t.resources)
	t.count = 0
}

// transition records a local transition and reports whether an inline barrier
// is required. It always uses explicit barriers; buffer callers may opt into
// DX12's COMMON implicit-promotion rules through transitionBuffer below.
func (t *commandStateTracker) transition(resource any, subresource uint32, initial, target d3d12.D3D12_RESOURCE_STATES) (before d3d12.D3D12_RESOURCE_STATES, barrier bool) {
	return t.transitionWithPolicy(resource, subresource, initial, target, true)
}

func (t *commandStateTracker) transitionWithPolicy(resource any, subresource uint32, initial, target d3d12.D3D12_RESOURCE_STATES, explicit bool) (before d3d12.D3D12_RESOURCE_STATES, barrier bool) {
	if t.resources == nil {
		t.resources = make(map[any]resourceRecord)
	}
	rec, seen := t.resources[resource]
	state := rec.first
	primary := !seen || state.subresource == subresource
	if !primary {
		if rec.extra == nil {
			rec.extra = make(map[uint32]subresourceState)
			t.resources[resource] = rec
		}
		state, seen = rec.extra[subresource]
	}
	if !seen {
		state = subresourceState{subresource: subresource, initial: initial, current: initial}
		t.count++
	}
	before = state.current
	if seen && before == target {
		return before, false
	}
	state.current = target
	if primary {
		rec.first = state
		t.resources[resource] = rec
	} else {
		// The extra map is already attached to the resource. Do not copy
		// the whole record back into the outer map for each layer.
		rec.extra[subresource] = state
	}
	return before, explicit && before != target
}

func (t *commandStateTracker) summary() []commandStateSummary {
	if len(t.resources) == 0 {
		return nil
	}
	result := make([]commandStateSummary, 0, len(t.resources))
	// The command buffer owns this snapshot independently of ResetAll.
	states := make([]subresourceState, 0, t.count)
	for key, rec := range t.resources {
		start := len(states)
		states = append(states, rec.first)
		for _, state := range rec.extra {
			states = append(states, state)
		}
		row := states[start:len(states):len(states)]
		if len(row) > 1 {
			slices.SortFunc(row, func(a, b subresourceState) int { return cmp.Compare(a.subresource, b.subresource) })
		}
		result = append(result, commandStateSummary{resource: key, states: row})
	}
	slices.SortStableFunc(result, func(a, b commandStateSummary) int {
		return cmp.Compare(stateResourceSortKey(a.resource), stateResourceSortKey(b.resource))
	})
	return result
}

func stateResourceSortKey(resource any) string {
	if value, ok := resource.(string); ok {
		return value
	}
	return "resource"
}

// planSubmissionState computes queue preambles and the state that would be
// scheduled after all command buffers execute in order. Buffer target states
// remain visible while planning command lists in the same ExecuteCommandLists
// call, then decay to COMMON at that call boundary. Snapshot each subresource
// on first use. Only commitScheduledStates publishes changes after execution.
func planSubmissionState(commands []commandStateSummary) ([][]stateBarrierPlan, map[any]map[uint32]d3d12.D3D12_RESOURCE_STATES) {
	current := make(map[any]map[uint32]d3d12.D3D12_RESOURCE_STATES)
	commandCount := 0
	for _, command := range commands {
		if command.commandIndex >= commandCount {
			commandCount = command.commandIndex + 1
		}
	}
	preambles := make([][]stateBarrierPlan, commandCount)

	for _, command := range commands {
		resourceStates := current[command.resource]
		if resourceStates == nil {
			resourceStates = make(map[uint32]d3d12.D3D12_RESOURCE_STATES)
			current[command.resource] = resourceStates
		}
		for _, state := range command.states {
			actual, exists := resourceStates[state.subresource]
			if !exists {
				switch resource := command.resource.(type) {
				case *Buffer:
					actual = resource.scheduledStateSnapshot()
				case *Texture:
					actual = resource.scheduledStateSnapshot(state.subresource)
				default:
					actual = state.initial
				}
			}
			if actual != state.initial {
				preambles[command.commandIndex] = append(preambles[command.commandIndex], stateBarrierPlan{
					resource:    command.resource,
					subresource: state.subresource,
					before:      actual,
					after:       state.initial,
				})
			}
			resourceStates[state.subresource] = state.current
		}
	}

	// D3D12 buffers decay to COMMON only after the ExecuteCommandLists call.
	// Do this after all command-list preambles have been planned so later lists
	// in this same call still observe the preceding list's target state.
	for resource, states := range current {
		if _, ok := resource.(*Buffer); ok {
			states[0] = d3d12.D3D12_RESOURCE_STATE_COMMON
		}
	}

	return preambles, current
}

func (t *commandStateTracker) transitionBuffer(buffer *Buffer, target d3d12.D3D12_RESOURCE_STATES) (d3d12.D3D12_RESOURCE_STATES, bool) {
	initial := buffer.scheduledStateSnapshot()
	current := t.currentState(buffer, 0, initial)
	return t.transitionWithPolicy(buffer, 0, initial, target, needsExplicitBarrier(current, target))
}

func (t *commandStateTracker) transitionTexture(texture *Texture, subresource uint32, target d3d12.D3D12_RESOURCE_STATES) (d3d12.D3D12_RESOURCE_STATES, bool) {
	initial := texture.scheduledStateSnapshot(subresource)
	return t.transition(texture, subresource, initial, target)
}

func (t *commandStateTracker) transitionBufferRead(buffer *Buffer, requested d3d12.D3D12_RESOURCE_STATES) (before, target d3d12.D3D12_RESOURCE_STATES, barrier bool) {
	initial := buffer.scheduledStateSnapshot()
	current := t.currentState(buffer, 0, initial)
	target = mergeCompatibleReadStates(current, requested)
	before, barrier = t.transitionWithPolicy(buffer, 0, initial, target, needsExplicitBarrier(current, target))
	return before, target, barrier
}

func (t *commandStateTracker) transitionTextureRead(texture *Texture, subresource uint32, requested d3d12.D3D12_RESOURCE_STATES) (before, target d3d12.D3D12_RESOURCE_STATES, barrier bool) {
	initial := texture.scheduledStateSnapshot(subresource)
	current := t.currentState(texture, subresource, initial)
	target = mergeCompatibleReadStates(current, requested)
	before, barrier = t.transition(texture, subresource, initial, target)
	return before, target, barrier
}

func (t *commandStateTracker) currentState(resource any, subresource uint32, fallback d3d12.D3D12_RESOURCE_STATES) d3d12.D3D12_RESOURCE_STATES {
	if rec, ok := t.resources[resource]; ok {
		if rec.first.subresource == subresource {
			return rec.first.current
		}
		if s, ok := rec.extra[subresource]; ok {
			return s.current
		}
	}
	return fallback
}

func mergeCompatibleReadStates(current, requested d3d12.D3D12_RESOURCE_STATES) d3d12.D3D12_RESOURCE_STATES {
	if current == d3d12.D3D12_RESOURCE_STATE_COMMON || requested == d3d12.D3D12_RESOURCE_STATE_COMMON {
		return requested
	}
	if current&d3d12WriteStates != 0 || requested&d3d12WriteStates != 0 {
		return requested
	}
	return current | requested
}

const d3d12WriteStates = d3d12.D3D12_RESOURCE_STATE_RENDER_TARGET |
	d3d12.D3D12_RESOURCE_STATE_UNORDERED_ACCESS |
	d3d12.D3D12_RESOURCE_STATE_DEPTH_WRITE |
	d3d12.D3D12_RESOURCE_STATE_STREAM_OUT |
	d3d12.D3D12_RESOURCE_STATE_COPY_DEST |
	d3d12.D3D12_RESOURCE_STATE_RESOLVE_DEST |
	d3d12.D3D12_RESOURCE_STATE_VIDEO_DECODE_WRITE |
	d3d12.D3D12_RESOURCE_STATE_VIDEO_PROCESS_WRITE |
	d3d12.D3D12_RESOURCE_STATE_VIDEO_ENCODE_WRITE

func (t *commandStateTracker) transitionTextureRange(texture *Texture, subresources []uint32, target d3d12.D3D12_RESOURCE_STATES) []stateBarrierPlan {
	plans := make([]stateBarrierPlan, 0, len(subresources))
	for _, subresource := range subresources {
		before, barrier := t.transitionTexture(texture, subresource, target)
		if barrier {
			plans = append(plans, stateBarrierPlan{resource: texture, subresource: subresource, before: before, after: target})
		}
	}
	return plans
}

// textureSubresource identifies both the native subresource index and its
// logical plane. Keeping the plane alongside the index lets depth/stencil
// attachment policy choose independent states for depth and stencil while
// callers that only need native barriers can continue using uint32 indexes.
type textureSubresource struct {
	subresource uint32
	plane       uint32
}

func textureAspectPlanes(texture *Texture, aspect gputypes.TextureAspect) []uint32 {
	if texture == nil {
		return nil
	}
	if texture.planeCount() < 2 {
		return []uint32{0}
	}
	if texture.format == gputypes.TextureFormatStencil8 {
		if aspect == gputypes.TextureAspectDepthOnly {
			return nil
		}
		// Stencil8 is backed by D24S8 on DX12, but only physical plane 1
		// belongs to its WebGPU interface.
		return []uint32{1}
	}
	if texture.format == gputypes.TextureFormatDepth24Plus {
		if aspect == gputypes.TextureAspectStencilOnly {
			return nil
		}
		// Depth24Plus is also backed by D24S8 but exposes only depth.
		return []uint32{0}
	}
	switch aspect {
	case gputypes.TextureAspectDepthOnly:
		return []uint32{0}
	case gputypes.TextureAspectStencilOnly:
		return []uint32{1}
	default:
		// Undefined follows WebGPU's default/all-aspects behavior. For a
		// packed D24S8/D32S8 resource this selects both physical planes.
		return []uint32{0, 1}
	}
}

func textureRangeSubresourcePlanes(texture *Texture, r hal.TextureRange) []textureSubresource {
	return textureRangeSubresourcePlanesForPlanes(texture, r, textureAspectPlanes(texture, r.Aspect))
}

func textureRangeSubresourcePlanesForPlanes(texture *Texture, r hal.TextureRange, planes []uint32) []textureSubresource {
	if texture == nil {
		return nil
	}
	mipLevels := texture.mipLevels
	if mipLevels == 0 {
		mipLevels = 1
	}
	baseMip := r.BaseMipLevel
	mipCount := r.MipLevelCount
	if mipCount == 0 {
		if baseMip >= mipLevels {
			return nil
		}
		mipCount = mipLevels - baseMip
	}
	if baseMip >= mipLevels || mipCount > mipLevels-baseMip {
		return nil
	}

	layers := uint32(1)
	if texture.dimension != gputypes.TextureDimension3D {
		layers = texture.size.DepthOrArrayLayers
		if layers == 0 {
			layers = 1
		}
	}
	baseLayer := r.BaseArrayLayer
	layerCount := r.ArrayLayerCount
	if texture.dimension == gputypes.TextureDimension3D {
		// Origin.Z is a texel coordinate for 3D copies; it never selects an
		// array layer or alters the subresource identity.
		baseLayer = 0
		layerCount = 1
	}
	if layerCount == 0 {
		if baseLayer >= layers {
			return nil
		}
		layerCount = layers - baseLayer
	}
	if baseLayer >= layers || layerCount > layers-baseLayer {
		return nil
	}

	result := make([]textureSubresource, 0, mipCount*layerCount*uint32(len(planes)))
	for _, plane := range planes {
		for layer := uint32(0); layer < layerCount; layer++ {
			for mip := uint32(0); mip < mipCount; mip++ {
				arrayLayer := baseLayer + layer
				result = append(result, textureSubresource{
					subresource: texture.subresourceIndexForPlane(baseMip+mip, arrayLayer, plane),
					plane:       plane,
				})
			}
		}
	}
	return result
}

func textureRangeSubresources(texture *Texture, r hal.TextureRange) []uint32 {
	planes := textureRangeSubresourcePlanes(texture, r)
	result := make([]uint32, 0, len(planes))
	for _, plane := range planes {
		result = append(result, plane.subresource)
	}
	return result
}

func depthStencilPlaneState(plane uint32, depthReadOnly, stencilReadOnly, shaderReadable bool) d3d12.D3D12_RESOURCE_STATES {
	readOnly := depthReadOnly
	if plane != 0 {
		readOnly = stencilReadOnly
	}
	if !readOnly {
		return d3d12.D3D12_RESOURCE_STATE_DEPTH_WRITE
	}
	state := d3d12.D3D12_RESOURCE_STATE_DEPTH_READ
	if shaderReadable {
		state |= d3d12.D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | d3d12.D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
	}
	return state
}

// depthStencilReadOnlyFlags protects physical planes that a WebGPU view does
// not expose. DX12 still sees those planes in the packed DSV and otherwise
// requires them to be in a writable depth/stencil state.
func depthStencilReadOnlyFlags(format gputypes.TextureFormat, aspect gputypes.TextureAspect, depthReadOnly, stencilReadOnly bool) (bool, bool) {
	switch format {
	case gputypes.TextureFormatDepth16Unorm, gputypes.TextureFormatDepth32Float:
		// Single-plane DSV formats cannot encode READ_ONLY_STENCIL.
		stencilReadOnly = false
	case gputypes.TextureFormatStencil8:
		depthReadOnly = true
	case gputypes.TextureFormatDepth24Plus:
		stencilReadOnly = true
	case gputypes.TextureFormatDepth24PlusStencil8, gputypes.TextureFormatDepth32FloatStencil8:
		if aspect == gputypes.TextureAspectStencilOnly {
			depthReadOnly = true
		}
		if aspect == gputypes.TextureAspectDepthOnly {
			stencilReadOnly = true
		}
	}
	return depthReadOnly, stencilReadOnly
}

// resourceStateOwner is embedded by Buffer and Texture. It is intentionally
// tiny: queue state is the only mutable state owned by the resource, while
// command-local state lives in commandStateTracker.
type resourceStateOwner struct {
	mu             sync.Mutex
	bufferState    d3d12.D3D12_RESOURCE_STATES
	bufferStateSet bool
	textureStates  []d3d12.D3D12_RESOURCE_STATES
}

func (o *resourceStateOwner) setTextureStates(states []d3d12.D3D12_RESOURCE_STATES) {
	o.mu.Lock()
	o.textureStates = append(o.textureStates[:0], states...)
	o.mu.Unlock()
}

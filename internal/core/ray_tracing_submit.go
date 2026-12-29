//go:build !(js && wasm)

package core

import (
	"fmt"
	"sync"

	"github.com/gogpu/wgpu/internal/hal"
	"github.com/gogpu/wgpu/internal/raytracing"
)

// deviceRayTracingState holds the device-wide acceleration structure state
// shared by all submissions.
type deviceRayTracingState struct {
	mu sync.Mutex
	// nextBuildIndex is the index the next submitted build command gets.
	// Indices start at 1; 0 means "never built".
	//
	// Reference: wgpu-core device/resource.rs
	// CommandIndices.next_acceleration_structure_build_command_index
	nextBuildIndex uint64
}

func newDeviceRayTracingState() *deviceRayTracingState {
	return &deviceRayTracingState{nextBuildIndex: 1}
}

// RecordTlasUse records that a TLAS is used by a bind group set in this
// encoder. At submit the TLAS must be built, and must not be older than any
// BLAS it references.
//
// Reference: wgpu-core AsAction::UseTlas, recorded when a draw or dispatch
// uses a bind group.
func (e *CoreCommandEncoder) RecordTlasUse(tlas *Tlas) {
	if tlas == nil {
		return
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.mutable != nil {
		e.mutable.asActions = append(e.mutable.asActions, asAction{useTlas: tlas})
	}
}

// takeTempBuffers removes and returns the encoder's temporary HAL buffers.
func (e *CoreCommandEncoder) takeTempBuffers() []hal.Buffer {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.mutable == nil {
		return nil
	}
	buffers := e.mutable.tempBuffers
	e.mutable.tempBuffers = nil
	return buffers
}

// TempBufferCount returns the number of temporary HAL buffers the encoder
// holds.
func (e *CoreCommandEncoder) TempBufferCount() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.mutable == nil {
		return 0
	}
	return len(e.mutable.tempBuffers)
}

// TlasUseCount returns the number of TLAS uses the encoder has recorded.
func (e *CoreCommandEncoder) TlasUseCount() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.mutable == nil {
		return 0
	}
	n := 0
	for _, action := range e.mutable.asActions {
		if action.useTlas != nil {
			n++
		}
	}
	return n
}

// DestroyTempBuffers destroys the encoder's temporary HAL buffers
// (acceleration structure scratch and staging). Called when the encoder is
// discarded, or its Finish failed, so no command buffer will use them.
func (e *CoreCommandEncoder) DestroyTempBuffers() {
	if e == nil {
		return
	}
	e.device.destroyHALBuffers(e.takeTempBuffers())
}

// takeTempBuffers removes and returns the command buffer's temporary HAL
// buffers.
func (cb *CoreCommandBuffer) takeTempBuffers() []hal.Buffer {
	if cb.mutable == nil {
		return nil
	}
	buffers := cb.mutable.tempBuffers
	cb.mutable.tempBuffers = nil
	return buffers
}

// DestroyTempBuffers destroys the command buffer's temporary HAL buffers.
// Called when the command buffer is released without being submitted.
func (cb *CoreCommandBuffer) DestroyTempBuffers() {
	if cb == nil {
		return
	}
	cb.device.destroyHALBuffers(cb.takeTempBuffers())
}

// TakeTempBufferDestroyer removes the command buffer's temporary HAL buffers
// (acceleration structure scratch and staging) and returns a function that
// destroys them, or nil if there are none. The queue defers it until the GPU
// has executed the command buffer.
//
// Reference: wgpu-core command/mod.rs CommandBufferMutable.temp_resources
// (TempResource, freed when the submission completes)
func (cb *CoreCommandBuffer) TakeTempBufferDestroyer() func() {
	if cb == nil {
		return nil
	}
	buffers := cb.takeTempBuffers()
	if len(buffers) == 0 {
		return nil
	}
	device := cb.device
	return func() { device.destroyHALBuffers(buffers) }
}

// destroyHALBuffers destroys internal HAL buffers, unless the device is gone.
func (d *Device) destroyHALBuffers(buffers []hal.Buffer) {
	if d == nil || len(buffers) == 0 {
		return
	}
	guard := d.snatchLock.Read()
	defer guard.Release()
	raw := d.Raw(guard)
	if raw == nil {
		return
	}
	for _, buf := range buffers {
		raw.DestroyBuffer(buf)
	}
}

// ValidateAccelerationStructureActions validates the acceleration structure
// actions of command buffers about to be submitted, in submission order.
//
// Each build command gets the next build index; the BLASes and TLASes it
// builds take that index as their BuiltIndex, built BLASes return to the Idle
// compaction state, and built TLASes take their new BLAS dependencies. Each
// TLAS use requires the TLAS to be built and every BLAS it depends on to be
// built no later than it.
//
// The result holds, for each command buffer, the distinct BLASes that the
// TLASes it builds or uses reference at that point of the submission; it is nil
// if there are none. Each one carries a reference that the caller must drop
// once the GPU has executed the command buffer: a later build in the same
// submission may drop the TLAS's own.
//
// Matches Rust wgpu-core command/ray_tracing.rs
// validate_acceleration_structure_actions and
// set_acceleration_structure_dependencies.
func (d *Device) ValidateAccelerationStructureActions(commandBuffers []*CoreCommandBuffer) (dependencies [][]*Blas, err error) {
	hasActions := false
	for _, cb := range commandBuffers {
		if cb != nil && cb.mutable != nil && len(cb.mutable.asActions) > 0 {
			hasActions = true
			break
		}
	}
	if !hasActions {
		return nil, nil
	}
	if d.rayTracing == nil || d.snatchLock == nil {
		return nil, ErrDeviceDestroyed
	}

	d.rayTracing.mu.Lock()
	defer d.rayTracing.mu.Unlock()

	// Dependencies replaced by new builds are dropped after the snatch guard
	// is released: dropping the last reference destroys the BLAS, which takes
	// the snatch lock exclusively.
	var replaced []*Blas
	defer func() {
		for _, blas := range replaced {
			blas.Ref.Drop()
		}
	}()

	guard := d.snatchLock.Read()
	defer guard.Release()

	all := make([][]*Blas, len(commandBuffers))
	for i, cb := range commandBuffers {
		if cb == nil || cb.mutable == nil {
			continue
		}
		seen := make(map[*Blas]struct{})
		addDependencies := func(blases []*Blas) {
			for _, blas := range blases {
				if _, ok := seen[blas]; ok {
					continue
				}
				seen[blas] = struct{}{}
				blas.Ref.Clone()
				all[i] = append(all[i], blas)
			}
		}
		for _, action := range cb.mutable.asActions {
			var err error
			if action.build != nil {
				replaced, err = d.applyBuild(action.build, replaced)
				if err == nil {
					for _, built := range action.build.tlases {
						addDependencies(built.dependencies)
					}
				}
			} else {
				var used []*Blas
				used, err = validateTlasUse(action.useTlas, guard)
				addDependencies(used)
			}
			if err != nil {
				// Dropped with the replaced ones, after the guard's release.
				for _, blases := range all {
					replaced = append(replaced, blases...)
				}
				return nil, err
			}
		}
	}
	return all, nil
}

// RawBlases returns the HAL acceleration structures of blases, without the
// destroyed ones.
func (d *Device) RawBlases(blases []*Blas) []hal.AccelerationStructure {
	guard := d.snatchLock.Read()
	defer guard.Release()
	raws := make([]hal.AccelerationStructure, 0, len(blases))
	for _, blas := range blases {
		if raw := blas.Raw(guard); raw != nil {
			raws = append(raws, raw)
		}
	}
	return raws
}

// applyBuild assigns the next build index to everything a build command
// built. Caller holds d.rayTracing.mu.
func (d *Device) applyBuild(build *asBuild, replaced []*Blas) ([]*Blas, error) {
	index := d.rayTracing.nextBuildIndex
	d.rayTracing.nextBuildIndex++

	for _, blas := range build.blases {
		blas.mu.Lock()
		// Validated out at encode time, as in Rust.
		if blas.state.Compaction != raytracing.CompactionCompacted {
			// Reset the compaction state, so pending compaction preparations end.
			blas.state.Compaction = raytracing.CompactionIdle
		}
		blas.state.BuiltIndex = index
		blas.mu.Unlock()
	}

	for _, built := range build.tlases {
		for _, blas := range built.dependencies {
			if blas.BuiltIndex() == 0 {
				return replaced, &ValidateAsActionsError{
					Kind: ValidateAsActionsErrorUsedUnbuiltBlas,
					Message: fmt.Sprintf("BLAS %q is used before it is built (in TLAS %q)",
						blas.Label(), built.tlas.Label()),
				}
			}
		}
		for _, blas := range built.dependencies {
			blas.Ref.Clone()
		}
		tlas := built.tlas
		tlas.mu.Lock()
		tlas.state.BuiltIndex = index
		old := tlas.dependencies
		tlas.dependencies = append([]*Blas(nil), built.dependencies...)
		tlas.mu.Unlock()
		replaced = append(replaced, old...)
	}
	return replaced, nil
}

// validateTlasUse checks that a TLAS bound for shader use is built and not
// older than the BLASes it references, and returns those BLASes.
func validateTlasUse(tlas *Tlas, guard SnatchGuard) ([]*Blas, error) {
	if tlas.Raw(guard) == nil {
		return nil, &ValidateAsActionsError{
			Kind:    ValidateAsActionsErrorDestroyedResource,
			Message: fmt.Sprintf("TLAS %q is destroyed", tlas.Label()),
		}
	}
	tlas.mu.Lock()
	tlasIndex := tlas.state.BuiltIndex
	deps := append([]*Blas(nil), tlas.dependencies...)
	tlas.mu.Unlock()

	if tlasIndex == 0 {
		return nil, &ValidateAsActionsError{
			Kind:    ValidateAsActionsErrorUsedUnbuiltTlas,
			Message: fmt.Sprintf("TLAS %q is used before it is built", tlas.Label()),
		}
	}
	for _, blas := range deps {
		blasIndex := blas.BuiltIndex()
		if blasIndex == 0 {
			return nil, &ValidateAsActionsError{
				Kind: ValidateAsActionsErrorUsedUnbuiltBlas,
				Message: fmt.Sprintf("BLAS %q is used before it is built (in TLAS %q)",
					blas.Label(), tlas.Label()),
			}
		}
		if blasIndex > tlasIndex {
			return nil, &ValidateAsActionsError{
				Kind: ValidateAsActionsErrorBlasNewerThanTlas,
				Message: fmt.Sprintf("BLAS %q is newer than the containing TLAS %q",
					blas.Label(), tlas.Label()),
			}
		}
		if blas.Raw(guard) == nil {
			return nil, &ValidateAsActionsError{
				Kind:    ValidateAsActionsErrorDestroyedResource,
				Message: fmt.Sprintf("BLAS %q (in TLAS %q) is destroyed", blas.Label(), tlas.Label()),
			}
		}
	}
	return deps, nil
}

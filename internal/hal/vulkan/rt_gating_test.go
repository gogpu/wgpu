//go:build !(js && wasm)

package vulkan

import (
	"testing"

	"github.com/gogpu/gputypes"

	"github.com/gogpu/wgpu/internal/hal"
)

// TestAccelerationStructureEntryPointsRequireRayQuery proves the HAL-level defense-in-depth gate:
// on a device created without FeatureRayQuery (rayQuery false) every acceleration-structure entry
// point refuses before it can reach a driver proc pointer. Before this gate the calls ran on with
// nil proc pointers and nil backing state (a zero Device has no allocator), which is exactly the
// silent-zero / panic class it closes.
func TestAccelerationStructureEntryPointsRequireRayQuery(t *testing.T) {
	d := &Device{} // rayQuery false, nil allocator, zero cmds: nothing below the gate is usable

	if _, err := d.CreateAccelerationStructure(&hal.AccelerationStructureDescriptor{}); err == nil {
		t.Fatalf("CreateAccelerationStructure with the feature off returned no error")
	}
	// Each call must refuse without touching a driver entry point. The device-side red-before is
	// the Create assertion above: on the pre-change code it panics below the gate on this zero
	// Device; the other three return early pre-change as well (nil/empty inputs), so they
	// smoke-check their gates rather than prove them.
	d.DestroyAccelerationStructure(nil)
	if got := d.GetAccelerationStructureBuildSizes(&hal.GetAccelerationStructureBuildSizesDescriptor{}); got != (hal.AccelerationStructureBuildSizes{}) {
		t.Fatalf("GetAccelerationStructureBuildSizes with the feature off = %+v, want the zero sizes", got)
	}
	if got := d.GetAccelerationStructureDeviceAddress(nil); got != 0 {
		t.Fatalf("GetAccelerationStructureDeviceAddress with the feature off = %d, want 0", got)
	}

	// The encoder gates are exercised with active != 0 and typed inputs, so the early return is
	// the flag gate and not the "not recording" short-circuit. These are red-before too: with
	// the gates removed this block panics on the pre-change code at the zero device state (the
	// call proceeds into command recording on a device that was never opened with ray query).
	e := &CommandEncoder{device: d, active: 1}
	e.BuildAccelerationStructures([]hal.BuildAccelerationStructureDescriptor{{}})
	e.CopyAccelerationStructure(&AccelerationStructure{}, &AccelerationStructure{}, gputypes.AccelerationStructureCopyModeClone)
	e.ReadAccelerationStructureCompactSize(&AccelerationStructure{}, nil, 0)
}

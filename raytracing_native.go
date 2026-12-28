//go:build !rust && !(js && wasm)

package wgpu

import (
	"fmt"
	"slices"

	"github.com/gogpu/gputypes"

	"github.com/gogpu/wgpu/internal/encoder"
	"github.com/gogpu/wgpu/internal/resource"
)

// Blas is a bottom-level acceleration structure: geometry (triangles or
// AABBs) that TLAS instances place in a scene. Experimental; requires
// FeatureRayQuery.
//
// The implementation lives in internal/resource (ADR-070).
//
// Matches Rust wgpu's Blas.
type Blas struct {
	impl *resource.Blas
}

// Handle returns the BLAS's device address, as written into TLAS instance
// data. The boolean is false if the backend has no such handle.
//
// Matches Rust wgpu's Blas::handle.
func (b *Blas) Handle() (uint64, bool) {
	if b == nil || b.impl.Core() == nil {
		return 0, false
	}
	return b.impl.Core().Handle(), true
}

// Release drops the application's reference to the BLAS. The acceleration
// structure is destroyed once no in-flight command buffer and no TLAS
// references it anymore. After Device.Release has torn the device down, a
// later Release is a no-op.
func (b *Blas) Release() {
	if b == nil {
		return
	}
	b.impl.Release()
}

// blasImpl returns the implementation handle of a BLAS wrapper, or nil.
func blasImpl(b *Blas) *resource.Blas {
	if b == nil {
		return nil
	}
	return b.impl
}

// Tlas is a top-level acceleration structure: a set of BLAS instances that
// shaders trace rays against. It holds MaxInstances instance slots, stored by
// value; a slot whose Blas is nil is empty. Experimental; requires
// FeatureRayQuery.
//
// Changes to the slots take effect at the next
// CommandEncoder.BuildAccelerationStructures that includes the TLAS: the
// build converts the slots as they are at that call.
//
// Empty slots are compacted out when the TLAS is built, so the
// instance_index a shader sees is the instance's position among the
// non-empty slots, not its slot index. Use CustomData to identify an
// instance in a shader.
//
// Tlas is not safe for concurrent use.
//
// Matches Rust wgpu's Tlas.
type Tlas struct {
	impl *resource.Tlas

	// instances are the instance slots. The implementation holds a reference
	// on the BLAS of each slot, taken when the slot is set
	// (resource.Tlas.RetainSlot).
	instances []TlasInstance
}

// MaxInstances returns the number of instance slots.
func (t *Tlas) MaxInstances() uint32 {
	return t.impl.Core().MaxInstances()
}

// Instances returns a copy of the instance slots as they are now. Changing
// the copy does not change the TLAS; use SetInstance or SetAll.
//
// The *Blas pointers in the copy are borrowed: the copy does not retain the
// BLASes, and they stay usable only as long as the application or a TLAS
// slot holds them.
//
// Matches Rust wgpu's Tlas::get.
func (t *Tlas) Instances() []TlasInstance {
	return slices.Clone(t.instances)
}

// InstanceAt returns instance slot i without allocating. The boolean reports
// whether i is a valid slot index: an empty slot returns the zero
// TlasInstance (nil Blas) and true, an out-of-range index the zero
// TlasInstance and false. As with Instances, the *Blas pointer is borrowed.
//
// Matches Rust wgpu's Tlas::get (one element).
func (t *Tlas) InstanceAt(i int) (TlasInstance, bool) {
	if i < 0 || i >= len(t.instances) {
		return TlasInstance{}, false
	}
	return t.instances[i], true
}

// SetInstance copies instance into slot i; an instance with a nil Blas
// empties the slot. The TLAS retains instance.Blas at this call and holds it
// until the slot changes or the TLAS is released, so the application may
// release its own reference right after. Changing instance afterwards does
// not change the TLAS.
//
// After Release, SetInstance still records the value but retains nothing.
//
// It panics if i is out of range, like indexing a slice. Setting a BLAS whose
// last reference is already gone empties the slot's reference, and the next
// build of the TLAS fails with ErrReleased.
//
// Matches Rust wgpu's Tlas IndexMut / get_mut_single.
func (t *Tlas) SetInstance(i int, instance TlasInstance) {
	t.instances[i] = instance
	t.impl.RetainSlot(i, t.slotBlas(i))
}

// SetAll copies slots into every instance slot, as SetInstance does for each
// one, for updating the whole TLAS at once (for example every frame). It
// panics unless len(slots) equals MaxInstances.
//
// Matches Rust wgpu's Tlas::get_mut_slice over all slots.
func (t *Tlas) SetAll(slots []TlasInstance) {
	if len(slots) != len(t.instances) {
		panic(fmt.Sprintf("wgpu: Tlas.SetAll: %d slots, want MaxInstances (%d)", len(slots), len(t.instances)))
	}
	copy(t.instances, slots)
	t.impl.RetainSlots(t.slotBlas)
}

// slotBlas returns the implementation handle of slot i's BLAS, or nil.
func (t *Tlas) slotBlas(i int) *resource.Blas {
	return blasImpl(t.instances[i].Blas)
}

// Release drops the application's reference to the TLAS and to the BLASes
// its instance slots hold. The acceleration structure is destroyed once no
// in-flight command buffer or bind group references it anymore. After
// Device.Release has torn the device down, a later Release is a no-op.
func (t *Tlas) Release() {
	if t == nil {
		return
	}
	t.impl.Release()
}

// tlasImpl returns the implementation handle of a TLAS wrapper, or nil.
func tlasImpl(t *Tlas) *resource.Tlas {
	if t == nil {
		return nil
	}
	return t.impl
}

// CreateBlas creates a bottom-level acceleration structure sized for the
// given geometry. It must be built with CommandEncoder.BuildAccelerationStructures
// before a TLAS referencing it is used. Requires FeatureRayQuery.
//
// Matches Rust wgpu's Device::create_blas.
func (d *Device) CreateBlas(desc *gputypes.CreateBlasDescriptor, sizes gputypes.BlasGeometrySizeDescriptors) (*Blas, error) {
	impl, err := d.impl.CreateBlas(desc, sizes)
	if err != nil {
		return nil, err
	}
	return &Blas{impl: impl}, nil
}

// CreateTlas creates a top-level acceleration structure with
// desc.MaxInstances empty instance slots. Requires FeatureRayQuery.
//
// Matches Rust wgpu's Device::create_tlas.
func (d *Device) CreateTlas(desc *gputypes.CreateTlasDescriptor) (*Tlas, error) {
	impl, err := d.impl.CreateTlas(desc)
	if err != nil {
		return nil, err
	}
	return &Tlas{impl: impl, instances: make([]TlasInstance, impl.Core().MaxInstances())}, nil
}

// BuildAccelerationStructures builds the given BLASes and then the given
// TLASes from their current instances. Either argument may be nil.
//
// Errors are deferred to Finish, like other encoder commands. Whether the
// BLASes the TLAS instances reference are built is checked at Submit.
//
// Matches Rust wgpu's CommandEncoder::build_acceleration_structures.
func (e *CommandEncoder) BuildAccelerationStructures(blas []BlasBuildEntry, tlas []*Tlas) {
	if e.impl.Released() {
		return
	}
	blasEntries := make([]encoder.BlasBuildEntry, len(blas))
	for i := range blas {
		blasEntries[i] = encoderBlasBuildEntry(&blas[i])
	}
	tlasPackages := make([]encoder.TlasPackage, len(tlas))
	for i, t := range tlas {
		pkg, err := t.buildPackage()
		if err != nil {
			e.setError(fmt.Errorf("wgpu: CommandEncoder.BuildAccelerationStructures: %w", err))
			return
		}
		tlasPackages[i] = pkg
	}
	e.impl.BuildAccelerationStructures(blasEntries, tlasPackages)
}

// encoderBlasBuildEntry converts a public BLAS build entry to the encoder's
// form over the implementation handles.
func encoderBlasBuildEntry(entry *BlasBuildEntry) encoder.BlasBuildEntry {
	out := encoder.BlasBuildEntry{Blas: blasImpl(entry.Blas)}
	if entry.Geometry.Triangles != nil {
		out.Triangles = make([]encoder.BlasTriangleGeometry, len(entry.Geometry.Triangles))
		for i := range entry.Geometry.Triangles {
			g := &entry.Geometry.Triangles[i]
			out.Triangles[i] = encoder.BlasTriangleGeometry{
				Size:                  g.Size,
				VertexBuffer:          bufferImpl(g.VertexBuffer),
				FirstVertex:           g.FirstVertex,
				VertexStride:          g.VertexStride,
				IndexBuffer:           bufferImpl(g.IndexBuffer),
				FirstIndex:            g.FirstIndex,
				TransformBuffer:       bufferImpl(g.TransformBuffer),
				TransformBufferOffset: g.TransformBufferOffset,
			}
		}
	}
	if entry.Geometry.AABBs != nil {
		out.AABBs = make([]encoder.BlasAabbGeometry, len(entry.Geometry.AABBs))
		for i := range entry.Geometry.AABBs {
			g := &entry.Geometry.AABBs[i]
			out.AABBs[i] = encoder.BlasAabbGeometry{
				Size:            g.Size,
				Stride:          g.Stride,
				AabbBuffer:      bufferImpl(g.AabbBuffer),
				PrimitiveOffset: g.PrimitiveOffset,
			}
		}
	}
	return out
}

// buildPackage converts the non-empty instance slots for a build. The BLAS
// references were taken when the slots were set; a slot whose BLAS could not
// be retained fails the build.
func (t *Tlas) buildPackage() (encoder.TlasPackage, error) {
	if t == nil {
		return encoder.TlasPackage{}, fmt.Errorf("TLAS is nil")
	}
	if t.impl.IsReleased() {
		return encoder.TlasPackage{Tlas: t.impl}, nil // the encoder reports it
	}
	pkg := encoder.TlasPackage{Tlas: t.impl, Instances: make([]encoder.TlasInstance, 0, len(t.instances))}
	for i := range t.instances {
		inst := &t.instances[i]
		if inst.Blas == nil {
			continue
		}
		if !t.impl.HoldsSlot(i, inst.Blas.impl) {
			return encoder.TlasPackage{}, fmt.Errorf("TLAS %q instance %d references a released BLAS: %w",
				t.impl.Core().Label(), i, ErrReleased)
		}
		pkg.Instances = append(pkg.Instances, encoder.TlasInstance{
			Blas:       inst.Blas.impl,
			Transform:  inst.Transform,
			CustomData: inst.CustomData,
			Mask:       inst.Mask,
		})
	}
	return pkg, nil
}

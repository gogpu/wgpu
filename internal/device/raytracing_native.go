//go:build !rust && !(js && wasm)

package device

import (
	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/core"
	"github.com/gogpu/wgpu/internal/resource"
)

// CreateBlas creates a bottom-level acceleration structure sized for the
// given geometry. Requires FeatureRayQuery.
//
// Matches Rust wgpu's Device::create_blas.
func (d *Device) CreateBlas(desc *gputypes.CreateBlasDescriptor, sizes gputypes.BlasGeometrySizeDescriptors) (*resource.Blas, error) {
	d = orZero(d)
	if d.released.Load() {
		return nil, core.ErrReleased
	}
	if !d.beginChildCreation() {
		return nil, core.ErrReleased
	}
	coreBlas, err := d.core.CreateBlas(desc, sizes)
	if err != nil {
		d.endChildCreation()
		return nil, err
	}

	blasRef := core.NewResourceRef("Blas:"+coreBlas.Label(), nil)
	coreBlas.Ref = blasRef
	blas := resource.NewBlas(coreBlas)
	committed, ok := d.commitChildCreation(core.ChildKindBlas, coreBlas.Label(), blas)
	if !ok {
		blas.SettleChild()
		blas.DestroyChildHAL()
		d.endChildCreation()
		return nil, core.ErrReleased
	}
	blasRef.SetOnZero(func() {
		d.core.DestroyChild(committed, false, 0, "Blas")
	})
	blas.SetChildHandle(committed)
	return blas, nil
}

// CreateTlas creates a top-level acceleration structure with
// desc.MaxInstances empty instance slots. Requires FeatureRayQuery.
//
// Matches Rust wgpu's Device::create_tlas.
func (d *Device) CreateTlas(desc *gputypes.CreateTlasDescriptor) (*resource.Tlas, error) {
	d = orZero(d)
	if d.released.Load() {
		return nil, core.ErrReleased
	}
	if !d.beginChildCreation() {
		return nil, core.ErrReleased
	}
	coreTlas, err := d.core.CreateTlas(desc)
	if err != nil {
		d.endChildCreation()
		return nil, err
	}

	tlasRef := core.NewResourceRef("Tlas:"+coreTlas.Label(), nil)
	coreTlas.Ref = tlasRef
	tlas := resource.NewTlas(coreTlas)
	committed, ok := d.commitChildCreation(core.ChildKindTlas, coreTlas.Label(), tlas)
	if !ok {
		tlas.SettleChild()
		tlas.DestroyChildHAL()
		d.endChildCreation()
		return nil, core.ErrReleased
	}
	tlasRef.SetOnZero(func() {
		d.core.DestroyChild(committed, false, 0, "Tlas")
	})
	tlas.SetChildHandle(committed)
	return tlas, nil
}

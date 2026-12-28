//go:build !rust && !(js && wasm)

package wgpu

import (
	"errors"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/hal"
	"github.com/gogpu/wgpu/internal/wgputestbridge"
)

func init() {
	wgputestbridge.Register(newTestDeviceFactory())
	wgputestbridge.RegisterHALDeviceAccessor(func(device any) any {
		d, ok := device.(*Device)
		if !ok {
			return nil
		}
		return d.halDevice()
	})
	wgputestbridge.RegisterSurvivorsAccessor(wgputestSurvivorsAccessor)
	wgputestbridge.RegisterDeviceFromHALFactory(func(halDevice, halQueue any, features gputypes.Features, limits gputypes.Limits, label string) (any, error) {
		hd, ok := halDevice.(hal.Device)
		if !ok || hd == nil {
			return nil, errors.New("wgpu: halDevice is not a HAL device")
		}
		hq, ok := halQueue.(hal.Queue)
		if !ok || hq == nil {
			return nil, errors.New("wgpu: halQueue is not a HAL queue")
		}
		return newDeviceFromHAL(hd, hq, features, limits, label), nil
	})
}

// wgputestSurvivorsAccessor is the root side of the survivor diagnostic:
// unwrap the opaque *wgpu.Device the bridge receives and hand the core sweep
// report to the bridge. A named function rather than an init closure keeps
// the public package free of logic (ADR-070 public-layer rule).
func wgputestSurvivorsAccessor(device any) []wgputestbridge.Survivor {
	d, ok := device.(*Device)
	if !ok || d == nil || d.impl == nil || d.impl.Core() == nil {
		return nil
	}
	return wgputestbridge.SurvivorsFromCore(d.impl.Core().ReleaseSurvivors())
}

// newTestDeviceFactory constructs the wgpu Device for package wgputest around
// a private HAL backend instance that wgputest opened. The wgpu core and its
// validation are unchanged; the recorder is attached at the public API.
//
// The root package does not import a backend for this: it builds the device
// through the wgputest bridge, so a test binary that imports wgputest gets the
// device it asked for and nothing else.
func newTestDeviceFactory() wgputestbridge.Factory {
	return func(opts *wgputestbridge.Options) (any, any, func(), error) {
		halDevice, ok := opts.Device.(hal.Device)
		if !ok || halDevice == nil {
			return nil, nil, nil, errors.New("wgputest: no HAL device")
		}
		halQueue, ok := opts.Queue.(hal.Queue)
		if !ok || halQueue == nil {
			return nil, nil, nil, errors.New("wgputest: no HAL queue")
		}
		hooks := wgputestbridge.NewHooks(opts.Observer, opts.Faults)
		device := newDeviceFromHAL(halDevice, halQueue, opts.Features, opts.Limits, opts.Label)
		device.impl.SetTestHooks(hooks)
		device.queue.impl.SetTestHooks(hooks)
		return device, device.queue, func() { device.Release() }, nil
	}
}

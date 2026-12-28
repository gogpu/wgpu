//go:build !(js && wasm)

package core

import (
	"sync/atomic"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/hal"
)

// childDestroyRaceDevice records whether a child HAL destroy was called after
// the HAL device was destroyed. It embeds mockHALDevice for the rest of the
// hal.Device surface and overrides every child destroy method.
type childDestroyRaceDevice struct {
	mockHALDevice
	destroyed   atomic.Bool
	postDestroy atomic.Bool
}

func (d *childDestroyRaceDevice) noteChildDestroy() {
	if d.destroyed.Load() {
		d.postDestroy.Store(true)
	}
}

func (d *childDestroyRaceDevice) Destroy() { d.destroyed.Store(true) }
func (d *childDestroyRaceDevice) DestroyBuffer(hal.Buffer) {
	d.noteChildDestroy()
}
func (d *childDestroyRaceDevice) DestroyTexture(hal.Texture) {
	d.noteChildDestroy()
}
func (d *childDestroyRaceDevice) DestroySampler(hal.Sampler) {
	d.noteChildDestroy()
}
func (d *childDestroyRaceDevice) DestroyBindGroupLayout(hal.BindGroupLayout) {
	d.noteChildDestroy()
}
func (d *childDestroyRaceDevice) DestroyPipelineLayout(hal.PipelineLayout) {
	d.noteChildDestroy()
}
func (d *childDestroyRaceDevice) DestroyBindGroup(hal.BindGroup) {
	d.noteChildDestroy()
}
func (d *childDestroyRaceDevice) DestroyShaderModule(hal.ShaderModule) {
	d.noteChildDestroy()
}
func (d *childDestroyRaceDevice) DestroyRenderPipeline(hal.RenderPipeline) {
	d.noteChildDestroy()
}
func (d *childDestroyRaceDevice) DestroyComputePipeline(hal.ComputePipeline) {
	d.noteChildDestroy()
}
func (d *childDestroyRaceDevice) DestroyQuerySet(hal.QuerySet) {
	d.noteChildDestroy()
}

// TestChildDestroyDoesNotRaceDeviceDestroy pins the core child-destroy TOCTOU:
// a child destroy that passed its device-alive check must not call the HAL
// destroy after Device.Destroy snatched and destroyed the HAL device. The
// hook pauses each child destroy immediately before it takes the snatch write
// lock, so the device destroy runs in the exact window.
func TestChildDestroyDoesNotRaceDeviceDestroy(t *testing.T) {
	cases := []struct {
		name  string
		build func(*Device) func()
	}{
		{"Buffer", func(dev *Device) func() {
			return NewBuffer(mockBuffer{}, dev, gputypes.BufferUsageVertex, 4, "b").Destroy
		}},
		{"Texture", func(dev *Device) func() {
			return NewTexture(mockTexture{}, dev, gputypes.TextureFormatRGBA8Unorm,
				gputypes.TextureDimension2D, gputypes.TextureUsageTextureBinding,
				gputypes.Extent3D{Width: 1, Height: 1, DepthOrArrayLayers: 1}, 1, 1, "t").Destroy
		}},
		{"Sampler", func(dev *Device) func() {
			return NewSampler(mockSampler{}, dev, "s").Destroy
		}},
		{"BindGroupLayout", func(dev *Device) func() {
			return NewBindGroupLayout(mockBindGroupLayout{}, dev, nil, "bgl").Destroy
		}},
		{"PipelineLayout", func(dev *Device) func() {
			return NewPipelineLayout(mockPipelineLayout{}, dev, 0, "pl").Destroy
		}},
		{"BindGroup", func(dev *Device) func() {
			return NewBindGroup(mockBindGroup{}, dev, "bg").Destroy
		}},
		{"ShaderModule", func(dev *Device) func() {
			return NewShaderModule(mockShaderModule{}, dev, "sm").Destroy
		}},
		{"RenderPipeline", func(dev *Device) func() {
			return NewRenderPipeline(mockRenderPipeline{}, dev, "rp", nil).Destroy
		}},
		{"ComputePipeline", func(dev *Device) func() {
			return NewComputePipeline(mockComputePipeline{}, dev, "cp").Destroy
		}},
		{"QuerySet", func(dev *Device) func() {
			return NewQuerySet(nil, dev, hal.QueryTypeOcclusion, 1, "qs").Destroy
		}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			halDevice := &childDestroyRaceDevice{}
			device := NewDevice(halDevice, &Adapter{}, 0, gputypes.Limits{}, "race")
			destroy := tc.build(device)

			entered := make(chan struct{})
			unblock := make(chan struct{})
			testHookBeforeChildDestroyLock = func() {
				close(entered)
				<-unblock
			}
			t.Cleanup(func() { testHookBeforeChildDestroyLock = nil })

			done := make(chan struct{})
			go func() {
				defer close(done)
				destroy()
			}()
			<-entered

			// The device destroy must be able to run while the child destroy
			// is paused: neither path may hold a lock the other needs.
			device.Destroy()
			close(unblock)
			<-done

			if halDevice.postDestroy.Load() {
				t.Fatalf("%s: HAL destroy ran after the HAL device was destroyed", tc.name)
			}
		})
	}
}

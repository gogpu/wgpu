//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package software

import (
	"runtime"
	"testing"
	"time"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/hal"
)

// These tests pin the software device registry's destroy contract: a resource
// the application released (and the core HAL-destroyed) must leave the device's
// lookup maps, or its Go storage stays reachable forever. P1-CORE-046 / #460:
// the registries are long-lived (one per HAL device), so an entry that survives
// destroy is a per-frame heap leak.

func newRegistryTestBuffer(t *testing.T, d *Device) *Buffer {
	t.Helper()
	hb, err := d.CreateBuffer(&hal.BufferDescriptor{
		Size:  4096,
		Usage: gputypes.BufferUsageCopySrc | gputypes.BufferUsageCopyDst,
	})
	if err != nil {
		t.Fatalf("CreateBuffer: %v", err)
	}
	return hb.(*Buffer)
}

func newRegistryTestView(t *testing.T, d *Device) *TextureView {
	t.Helper()
	ht, err := d.CreateTexture(&hal.TextureDescriptor{
		Size:          hal.Extent3D{Width: 64, Height: 64, DepthOrArrayLayers: 1},
		Format:        gputypes.TextureFormatRGBA8Unorm,
		Usage:         gputypes.TextureUsageTextureBinding | gputypes.TextureUsageRenderAttachment,
		MipLevelCount: 1,
		SampleCount:   1,
		Dimension:     gputypes.TextureDimension2D,
	})
	if err != nil {
		t.Fatalf("CreateTexture: %v", err)
	}
	hv, err := d.CreateTextureView(ht, nil)
	if err != nil {
		t.Fatalf("CreateTextureView: %v", err)
	}
	return hv.(*TextureView)
}

func TestDestroyBufferRemovesFromRegistry(t *testing.T) {
	d := &Device{}
	b := newRegistryTestBuffer(t, d)
	handle := b.NativeHandle()
	if _, ok := d.buffers[handle]; !ok {
		t.Fatal("precondition: a created buffer is not in the device registry")
	}

	d.DestroyBuffer(b)

	if _, ok := d.buffers[handle]; ok {
		t.Fatal("DestroyBuffer left the buffer in the device registry: the released buffer stays reachable with its data")
	}
	if got := d.lookupBuffer(handle); got != nil {
		t.Fatal("a destroyed buffer still resolves through the device registry")
	}
}

func TestDestroyTextureViewRemovesFromRegistry(t *testing.T) {
	d := &Device{}
	v := newRegistryTestView(t, d)
	handle := v.NativeHandle()
	if _, ok := d.textureViews[handle]; !ok {
		t.Fatal("precondition: a created texture view is not in the device registry")
	}

	d.DestroyTextureView(v)

	if _, ok := d.textureViews[handle]; ok {
		t.Fatal("DestroyTextureView left the view in the device registry: the released view keeps its parent texture's pixels reachable")
	}
	if got := d.lookupTextureView(handle); got != nil {
		t.Fatal("a destroyed texture view still resolves through the device registry")
	}
}

func TestDestroySamplerRemovesFromRegistry(t *testing.T) {
	d := &Device{}
	hs, err := d.CreateSampler(&hal.SamplerDescriptor{})
	if err != nil {
		t.Fatalf("CreateSampler: %v", err)
	}
	s := hs.(*SamplerResource)
	handle := uintptr(s.id)
	if _, ok := d.samplers[handle]; !ok {
		t.Fatal("precondition: a created sampler is not in the device registry")
	}

	d.DestroySampler(hs)

	if _, ok := d.samplers[handle]; ok {
		t.Fatal("DestroySampler left the sampler in the device registry")
	}
	if got := d.lookupSampler(handle); got != nil {
		t.Fatal("a destroyed sampler still resolves through the device registry")
	}
}

// armBufferFinalizer creates a buffer, arms a finalizer on it, destroys it and
// drops the caller's references. It returns the channel the finalizer closes.
// The create/destroy sequence lives in its own function so no local of the
// caller keeps the buffer alive: only the device registry can.
func armBufferFinalizer(d *Device) (<-chan struct{}, error) {
	hb, err := d.CreateBuffer(&hal.BufferDescriptor{
		Size:  4096,
		Usage: gputypes.BufferUsageCopySrc,
	})
	if err != nil {
		return nil, err
	}
	done := make(chan struct{})
	b := hb.(*Buffer)
	runtime.SetFinalizer(b, func(*Buffer) { close(done) })
	d.DestroyBuffer(hb)
	return done, nil
}

func TestDestroyedBufferIsCollectable(t *testing.T) {
	d := &Device{}
	done, err := armBufferFinalizer(d)
	if err != nil {
		t.Fatalf("armBufferFinalizer: %v", err)
	}

	for i := 0; i < 200; i++ {
		runtime.GC()
		select {
		case <-done:
			runtime.KeepAlive(d)
			return
		default:
		}
		time.Sleep(time.Millisecond)
	}
	runtime.KeepAlive(d)
	t.Fatal("a destroyed buffer was never finalized while the device stays alive: the device registry retains it")
}

func TestDeviceDestroyClearsRegistries(t *testing.T) {
	d := &Device{}
	newRegistryTestBuffer(t, d)
	newRegistryTestView(t, d)
	if _, err := d.CreateSampler(&hal.SamplerDescriptor{}); err != nil {
		t.Fatalf("CreateSampler: %v", err)
	}

	d.Destroy()

	if n := len(d.buffers); n != 0 {
		t.Errorf("Device.Destroy left %d buffer(s) registered", n)
	}
	if n := len(d.textureViews); n != 0 {
		t.Errorf("Device.Destroy left %d texture view(s) registered", n)
	}
	if n := len(d.samplers); n != 0 {
		t.Errorf("Device.Destroy left %d sampler(s) registered", n)
	}
}

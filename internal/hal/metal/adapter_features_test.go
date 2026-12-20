// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build darwin && !(js && wasm)

package metal

import (
	"testing"

	"github.com/gogpu/gputypes"
)

// TestAdapterFeaturesNoTimestampQuery keeps TimestampQuery off until Metal
// query sets exist: CreateQuerySet returns hal.ErrTimestampsNotSupported, so
// offering the feature would let a device enable it and then fail every
// timestamp query set (FEAT-QUERY-METAL-001).
func TestAdapterFeaturesNoTimestampQuery(t *testing.T) {
	if adapterFeatures().Contains(gputypes.FeatureTimestampQuery) {
		t.Error("Metal advertises TimestampQuery but cannot create timestamp query sets")
	}
}

// TestAdapterFeaturesRayTracingGate pins that FeatureRayQuery follows the
// device capability and is not offered unconditionally.
func TestAdapterFeaturesRayTracingGate(t *testing.T) {
	without := adapterFeaturesWithRayTracing(false)
	if without.Contains(gputypes.FeatureRayQuery) {
		t.Error("FeatureRayQuery offered without ray-tracing support")
	}
	if !without.Contains(gputypes.FeatureDepthClipControl) || !without.Contains(gputypes.FeatureTextureCompressionBC) {
		t.Error("base Metal features missing")
	}
	with := adapterFeaturesWithRayTracing(true)
	if !with.Contains(gputypes.FeatureRayQuery) {
		t.Error("FeatureRayQuery missing with ray-tracing support")
	}
}

// TestAdapterRayTracingFeatureMatchesDevice checks the live enumeration
// against the device's own selectors: FeatureRayQuery is offered exactly when
// DeviceSupportsRayTracing says so, and an adapter without ray tracing refuses
// a device that requests it. On a paravirtual CI runner this proves the
// negative gate; on a real Mac it proves the positive one.
func TestAdapterRayTracingFeatureMatchesDevice(t *testing.T) {
	inst, err := NewBackend().CreateInstance(nil)
	if err != nil {
		t.Fatalf("CreateInstance: %v", err)
	}
	adapters := inst.EnumerateAdapters(nil)
	if len(adapters) == 0 {
		skipWithoutMetal(t, "no Metal device available")
	}
	for _, exposed := range adapters {
		adapter, ok := exposed.Adapter.(*Adapter)
		if !ok {
			t.Fatalf("adapter type %T, want *metal.Adapter", exposed.Adapter)
		}
		supported := DeviceSupportsRayTracing(adapter.raw)
		if adapter.supportsRayTracing != supported {
			t.Errorf("adapter.supportsRayTracing = %v, DeviceSupportsRayTracing = %v", adapter.supportsRayTracing, supported)
		}
		if got := exposed.Features.Contains(gputypes.FeatureRayQuery); got != supported {
			t.Errorf("features.FeatureRayQuery = %v, device supports ray tracing = %v", got, supported)
		}
		if !supported {
			_, err := exposed.Adapter.Open(gputypes.Features(gputypes.FeatureRayQuery), gputypes.DefaultLimits())
			if err == nil {
				t.Error("Open(FeatureRayQuery) succeeded on a device without ray tracing")
			}
		}
	}
}

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build !(js && wasm)

package vulkan

import (
	"slices"
	"testing"
	"unsafe"

	"github.com/gogpu/wgpu/internal/hal/vulkan/vk"
)

func TestSubmitScratchTimelineReuse(t *testing.T) {
	var s submitScratch
	// Increase counts to turn an old timeline slot into a binary slot,
	// exceed both inline arrays, then return to an empty wait list.
	for i, tc := range []struct {
		waits  uint32
		binary int
	}{{0, 0}, {1, 2}, {4, 4}, {7, 8}, {0, 1}, {2, 3}} {
		s.info.WaitSemaphoreCount = tc.waits
		signals := s.signals[:0]
		for j := range tc.binary {
			signals = append(signals, vk.Semaphore(j+1))
		}
		value := uint64(100 + i)
		s.addTimeline(signals, 99, value)
		if s.info.PNext != (*uintptr)(unsafe.Pointer(&s.timeline)) || s.timeline.SType != vk.StructureTypeTimelineSemaphoreSubmitInfo {
			t.Fatal("missing timeline chain")
		}
		if s.timeline.WaitSemaphoreValueCount != tc.waits || (s.timeline.PWaitSemaphoreValues == nil) != (tc.waits == 0) {
			t.Fatalf("stale wait info for %+v", tc)
		}
		for _, v := range unsafe.Slice(s.timeline.PWaitSemaphoreValues, tc.waits) {
			if v != 0 {
				t.Fatal("nonzero binary wait")
			}
		}
		n := s.info.SignalSemaphoreCount
		if n != uint32(tc.binary+1) || s.timeline.SignalSemaphoreValueCount != n {
			t.Fatalf("signal count mismatch for %+v", tc)
		}
		sems := unsafe.Slice(s.info.PSignalSemaphores, n)
		values := unsafe.Slice(s.timeline.PSignalSemaphoreValues, n)
		if !slices.Equal(sems[:tc.binary], signals) || sems[tc.binary] != 99 || values[tc.binary] != value {
			t.Fatalf("invalid signals or timeline value for %+v", tc)
		}
		for _, v := range values[:tc.binary] {
			if v != 0 {
				t.Fatalf("stale timeline value %d for %+v", v, tc)
			}
		}
		s.reset()
		if s.info != (vk.SubmitInfo{}) || s.timeline != (vk.TimelineSemaphoreSubmitInfo{}) {
			t.Fatal("submit scratch retained borrowed pointers")
		}
	}
}

func TestSubmitScratchInlineAllocations(t *testing.T) {
	var s submitScratch
	allocs := testing.AllocsPerRun(100, func() {
		s.info.WaitSemaphoreCount = 4
		s.addTimeline(s.signals[:4], 99, 42)
		s.reset()
	})
	if allocs != 0 {
		t.Fatalf("inline timeline submit allocated %v times, want 0", allocs)
	}
}

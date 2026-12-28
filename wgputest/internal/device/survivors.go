// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package device

import (
	"github.com/gogpu/wgpu"
	"github.com/gogpu/wgpu/internal/wgputestbridge"
)

// VisitSurvivors calls emit for each survivor of d's Release sweep in report
// order. It does nothing when the device has no report or this build keeps no
// registry. The public package supplies the typed sink, so the mapping loop
// stays out of the public layer.
func VisitSurvivors(d *wgpu.Device, emit func(kind uint8, label string)) {
	for _, s := range wgputestbridge.Survivors(d) {
		emit(uint8(s.Kind), s.Label)
	}
}

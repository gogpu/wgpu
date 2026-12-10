//go:build !(js && wasm)

package vulkan

import (
	"testing"

	"github.com/gogpu/wgpu/internal/hal/vulkan/vk"
)

// TestLimitsWorkgroupsPerDimensionIsTheSmallest checks that the one WebGPU
// limit covers every dispatch dimension: NVIDIA and Intel ANV report
// 2^31-1 in X but 65535 in Y and Z.
func TestLimitsWorkgroupsPerDimensionIsTheSmallest(t *testing.T) {
	for _, counts := range [][3]uint32{
		{2147483647, 65535, 65535},
		{65535, 2147483647, 65535},
		{65535, 65535, 1024},
	} {
		props := &vk.PhysicalDeviceProperties{Limits: vk.PhysicalDeviceLimits{MaxComputeWorkGroupCount: counts}}
		want := min(counts[0], counts[1], counts[2])
		if got := limitsFromProps(props).MaxComputeWorkgroupsPerDimension; got != want {
			t.Errorf("MaxComputeWorkGroupCount %v: MaxComputeWorkgroupsPerDimension = %d, want %d", counts, got, want)
		}
	}
}

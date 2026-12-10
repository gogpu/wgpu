//go:build !(js && wasm)

package vulkan

import (
	"github.com/gogpu/wgpu/internal/hal"
	"github.com/gogpu/wgpu/internal/hal/vulkan/vk"
	"github.com/gogpu/wgpu/internal/indirect"
)

type vulkanIndirectCountBuffers struct {
	indirect *Buffer
	count    *Buffer
}

type vulkanIndirectCountNativeCmd func(
	cmd vk.CommandBuffer,
	indirect vk.Buffer,
	offset vk.DeviceSize,
	count vk.Buffer,
	countOffset vk.DeviceSize,
	maxDrawCount uint32,
)

func loadDrawIndirectCountProcs(device *Device) {
	if device == nil || !device.supportsDrawIndirectCount || device.cmds == nil {
		return
	}
	device.hasDrawIndirectCount, device.hasDrawIndexedIndirectCount = device.cmds.HasDrawIndirectCount()
}

func (e *RenderPassEncoder) vulkanIndirectCountBuffers(
	buffer, countBuffer hal.Buffer,
	maxDrawCount uint32,
) (vulkanIndirectCountBuffers, bool) {
	buf, ok := buffer.(*Buffer)
	countBuf, countOK := countBuffer.(*Buffer)
	if !ok || !countOK || e.encoder.active == 0 || maxDrawCount == 0 {
		return vulkanIndirectCountBuffers{}, false
	}
	return vulkanIndirectCountBuffers{indirect: buf, count: countBuf}, true
}

func (e *RenderPassEncoder) drawIndirectCount(
	buffer hal.Buffer, offset uint64,
	countBuffer hal.Buffer, countOffset uint64,
	maxDrawCount uint32,
	recordStride uint32,
	nativeCmd vulkanIndirectCountNativeCmd,
) {
	bufs, ok := e.vulkanIndirectCountBuffers(buffer, countBuffer, maxDrawCount)
	if !ok {
		return
	}
	if !indirect.RangeFits(bufs.indirect.size, offset, uint64(recordStride), maxDrawCount) {
		return
	}
	if countOffset+4 > bufs.count.size {
		return
	}
	// Without the entry point nothing is drawn. Drawing maxDrawCount records
	// instead would ignore the count buffer: a quietly wrong draw. The
	// adapter offers the feature only with the entry points loaded and core
	// requires the feature, so this is a driver that advertises
	// drawIndirectCount and returns no address for the command.
	if nativeCmd == nil {
		return
	}
	nativeCmd(e.encoder.active, bufs.indirect.handle, vk.DeviceSize(offset), bufs.count.handle, vk.DeviceSize(countOffset), maxDrawCount)
}

//go:build !(js && wasm)

package core

import (
	"sync"

	"github.com/gogpu/wgpu/internal/core/track"
)

// Command-buffer trackers are reused across command encoders. Each encoder
// used to allocate a texture and a buffer tracker (eight allocations), and
// grow them up to the tracker index of every resource it touched; a reused
// tracker keeps that storage. A tracker goes back to the pool only from
// CoreCommandBuffer.ReleaseTrackers, after the queue has merged it into the
// device trackers and the spent command buffer has dropped it; Reset empties
// it in time proportional to the resources it tracked. Trackers of command
// buffers that are never submitted are left to the garbage collector.
//
// Reference: wgpu-core keeps no such pool (its trackers are rebuilt per
// command buffer); this mirrors how the HAL encoders themselves are pooled.
var (
	encoderTextureTrackerPool = sync.Pool{
		New: func() any { return track.NewEncoderTextureTracker() },
	}
	encoderBufferTrackerPool = sync.Pool{
		New: func() any { return track.NewEncoderBufferTracker() },
	}
)

// newCommandBufferMutable returns the mutable state of a new command encoder
// with empty trackers taken from the pools.
func newCommandBufferMutable() *CommandBufferMutable {
	textures, _ := encoderTextureTrackerPool.Get().(*track.EncoderTextureTracker)
	if textures == nil {
		textures = track.NewEncoderTextureTracker()
	}
	buffers, _ := encoderBufferTrackerPool.Get().(*track.EncoderBufferTracker)
	if buffers == nil {
		buffers = track.NewEncoderBufferTracker()
	}
	return &CommandBufferMutable{
		textureTracker: textures,
		bufferTracker:  buffers,
	}
}

// recycleTrackers empties m's trackers, returns them to the pools and drops
// m's references to them. The caller guarantees nothing else references them.
func (m *CommandBufferMutable) recycleTrackers() {
	if m == nil {
		return
	}
	if t := m.textureTracker; t != nil {
		m.textureTracker = nil
		t.Reset()
		encoderTextureTrackerPool.Put(t)
	}
	if t := m.bufferTracker; t != nil {
		m.bufferTracker = nil
		t.Reset()
		encoderBufferTrackerPool.Put(t)
	}
}

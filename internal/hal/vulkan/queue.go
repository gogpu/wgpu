//go:build !(js && wasm)

// Copyright 2025 The GoGPU Authors
// SPDX-License-Identifier: MIT

package vulkan

import (
	"fmt"
	"image"
	"slices"
	"sync"
	"time"
	"unsafe"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/hal"
	"github.com/gogpu/wgpu/internal/hal/vulkan/vk"
)

// cmdBufferPool reuses slices of vk.CommandBuffer handles across Submit calls.
// Without pooling, every Submit allocates a new []vk.CommandBuffer on the heap
// (1-8 elements per frame at 60+ FPS = 60-480 allocations/second).
var cmdBufferPool = sync.Pool{
	New: func() any {
		s := make([]vk.CommandBuffer, 0, 8)
		return &s
	},
}

// relaySemaphores enforces GPU-side ordering between consecutive vkQueueSubmit calls.
//
// The wgpu_hal Queue trait (lib.rs:1059-1068) promises that if two calls to Submit
// are ordered, the first submission finishes on the GPU before the second begins.
// Vulkan only guarantees that submissions START in order, not that they finish in order.
// Relay semaphores close this gap by chaining a wait-then-signal dependency between
// every pair of consecutive submissions.
//
// We alternate between two binary semaphores instead of reusing one. This works around
// Mesa ANV driver bug #5508 (https://gitlab.freedesktop.org/mesa/mesa/-/issues/5508)
// where a single binary semaphore waited and signaled in consecutive submissions hangs.
// The bug is fixed in Mesa, but the workaround should be retained until at least Oct 2026.
//
// Reference: Rust wgpu-hal vulkan/mod.rs:526-598.
type relaySemaphores struct {
	// wait is the semaphore the next submission should wait on before beginning
	// execution on the GPU. Zero for the first submission (no dependency yet).
	wait vk.Semaphore

	// signal is the semaphore the next submission should signal when it finishes
	// execution on the GPU. Always valid (non-zero).
	signal vk.Semaphore
}

// newRelaySemaphores creates the initial relay state with one binary semaphore.
// The first submission will signal this semaphore without waiting on anything.
func newRelaySemaphores(cmds *vk.Commands, device vk.Device) (*relaySemaphores, error) {
	createInfo := vk.SemaphoreCreateInfo{
		SType: vk.StructureTypeSemaphoreCreateInfo,
	}
	var sem vk.Semaphore
	result := cmds.CreateSemaphore(device, &createInfo, nil, &sem)
	if result != vk.Success {
		return nil, fmt.Errorf("vulkan: vkCreateSemaphore (relay 1) failed: %d", result)
	}
	return &relaySemaphores{
		wait:   0, // first submission has no predecessor to wait on
		signal: sem,
	}, nil
}

// advance returns the (wait, signal) semaphores for the current submission and
// prepares the state for the next one.
//
// State machine:
//
//	Submit 1: returns (0, sem1) — no wait, signal sem1.    State becomes (sem1, sem2).
//	Submit 2: returns (sem1, sem2) — wait sem1, signal sem2. State becomes (sem2, sem1) [swap].
//	Submit 3: returns (sem2, sem1) — wait sem2, signal sem1. State becomes (sem1, sem2) [swap].
//	...alternating indefinitely.
//
// The second semaphore is created on demand (during the transition from first to second
// submission) to avoid allocating a semaphore that might never be needed.
func (r *relaySemaphores) advance(cmds *vk.Commands, device vk.Device) (wait, signal vk.Semaphore, err error) {
	// Capture current state for the caller.
	wait = r.wait
	signal = r.signal

	if r.wait == 0 {
		// First submission just happened. The second submission should wait on
		// what we just signaled, and signal a new semaphore.
		r.wait = r.signal
		createInfo := vk.SemaphoreCreateInfo{
			SType: vk.StructureTypeSemaphoreCreateInfo,
		}
		var sem2 vk.Semaphore
		result := cmds.CreateSemaphore(device, &createInfo, nil, &sem2)
		if result != vk.Success {
			return 0, 0, fmt.Errorf("vulkan: vkCreateSemaphore (relay 2) failed: %d", result)
		}
		r.signal = sem2
	} else {
		// Subsequent submissions: swap wait and signal so the next submission
		// waits on what this one signals, and signals the one this one waited on.
		r.wait, r.signal = r.signal, r.wait
	}

	return wait, signal, nil
}

// destroy releases both relay semaphores.
func (r *relaySemaphores) destroy(cmds *vk.Commands, device vk.Device) {
	if r.wait != 0 {
		cmds.DestroySemaphore(device, r.wait, nil)
		r.wait = 0
	}
	if r.signal != 0 {
		cmds.DestroySemaphore(device, r.signal, nil)
		r.signal = 0
	}
}

// submitScratch belongs to one queue under q.mu. Three swapchains, the
// relay and a timeline signal fit inline. Larger submits use append's
// normal growth and matching dynamically sized timeline value arrays.
type submitScratch struct {
	waits        [4]vk.Semaphore
	stages       [4]vk.PipelineStageFlags
	signals      [5]vk.Semaphore
	waitValues   [4]uint64
	signalValues [5]uint64
	timeline     vk.TimelineSemaphoreSubmitInfo
	info         vk.SubmitInfo
}

// reset drops pointers into the command buffer pool and overflow slices
// as soon as the submit call returns, including on errors.
func (s *submitScratch) reset() {
	s.info = vk.SubmitInfo{}
	s.timeline = vk.TimelineSemaphoreSubmitInfo{}
}

// Queue implements hal.Queue for Vulkan.
type Queue struct {
	scratch     submitScratch
	handle      vk.Queue
	device      *Device
	familyIndex uint32
	relay       *relaySemaphores
	mu          sync.Mutex // Protects Submit() and Present() from concurrent access

	// activeSwapchains are the swapchains with an image acquired and not yet
	// presented or discarded, in acquire order. Set by AcquireTexture, used by
	// Submit for synchronization. A frame drawn into several windows holds
	// several at once.
	activeSwapchains []*Swapchain

	// BUG-WGPU-VK-005: Offscreen submit semaphore suppression.
	// When swapchainSuppressed is true, Submit skips swapchain semaphore binding.
	// savedSwapchains holds the active swapchains for restoration.
	// Same pattern as VK-004 (WriteTexture) but caller-controlled.
	swapchainSuppressed bool
	savedSwapchains     []*Swapchain
}

func validateSwapchainSubmission(swapchain *Swapchain, device *Device) error {
	if swapchain == nil {
		return nil
	}
	if swapchain.device != device {
		return fmt.Errorf("vulkan: active swapchain belongs to a different device")
	}
	if swapchain.destroyed {
		return fmt.Errorf("vulkan: active swapchain has been destroyed")
	}
	if swapchain.broken {
		if swapchain.failureErr != nil {
			return fmt.Errorf("vulkan: active swapchain is broken: %w", swapchain.failureErr)
		}
		return fmt.Errorf("vulkan: active swapchain is broken")
	}
	if !swapchain.imageAcquired {
		return fmt.Errorf("vulkan: no swapchain image acquired for submission")
	}
	if swapchain.currentAcquireIdx < 0 || swapchain.currentAcquireIdx >= len(swapchain.acquireSemaphores) || swapchain.currentAcquireIdx >= len(swapchain.acquireFenceValues) {
		return fmt.Errorf("vulkan: swapchain acquire semaphore state is inconsistent")
	}
	if swapchain.currentImage >= uint32(len(swapchain.presentPools)) {
		return fmt.Errorf("vulkan: swapchain present image index is out of range")
	}
	return nil
}

// activateSwapchain records that swapchain has acquired an image whose
// acquire semaphore no submit has waited on yet. q.mu is held.
func (q *Queue) activateSwapchain(swapchain *Swapchain) {
	swapchain.acquireUsed = false
	if !slices.Contains(q.activeSwapchains, swapchain) {
		q.activeSwapchains = append(q.activeSwapchains, swapchain)
	}
}

// deactivateSwapchain forgets swapchain's acquired image once it is
// presented, discarded or retired. q.mu is held.
func (q *Queue) deactivateSwapchain(swapchain *Swapchain) {
	swapchain.acquireUsed = false
	q.activeSwapchains = slices.DeleteFunc(q.activeSwapchains, func(active *Swapchain) bool { return active == swapchain })
}

// markSwapchainsBroken marks each of swapchains broken with err.
func markSwapchainsBroken(swapchains []*Swapchain, err error) {
	for _, swapchain := range swapchains {
		swapchain.markBroken(err)
	}
}

func (q *Queue) advanceRelay(swapchains []*Swapchain) (wait, signal vk.Semaphore, err error) {
	if q.relay == nil {
		return 0, 0, nil
	}
	wait, signal, err = q.relay.advance(q.device.cmds, q.device.handle)
	if err == nil {
		return wait, signal, nil
	}
	err = fmt.Errorf("vulkan: relay semaphore advance: %w", err)
	markSwapchainsBroken(swapchains, err)
	return 0, 0, err
}

// addTimeline appends the single timeline signal. The binary semaphore
// values are zero. A previous submit may have placed its timeline value
// in what is now a binary slot.
func (s *submitScratch) addTimeline(signals []vk.Semaphore, semaphore vk.Semaphore, value uint64) {
	signals = append(signals, semaphore)
	s.info.SignalSemaphoreCount = uint32(len(signals))
	s.info.PSignalSemaphores = &signals[0]
	values := s.signalValues[:]
	if len(signals) > len(values) {
		values = make([]uint64, len(signals))
	} else {
		clear(values[:len(signals)-1])
	}
	values[len(signals)-1] = value
	s.timeline = vk.TimelineSemaphoreSubmitInfo{
		SType:                     vk.StructureTypeTimelineSemaphoreSubmitInfo,
		SignalSemaphoreValueCount: s.info.SignalSemaphoreCount,
		PSignalSemaphoreValues:    &values[0],
	}
	if n := s.info.WaitSemaphoreCount; n > 0 {
		// Only binary semaphores are waited on. These values stay zero.
		waits := s.waitValues[:]
		if n > uint32(len(waits)) {
			waits = make([]uint64, n)
		}
		s.timeline.WaitSemaphoreValueCount = n
		s.timeline.PWaitSemaphoreValues = &waits[0]
	}
	s.info.PNext = (*uintptr)(unsafe.Pointer(&s.timeline))
}

func (q *Queue) submitTimeline(
	signalSems []vk.Semaphore,
	swapchains []*Swapchain,
	signalValue uint64,
) (uint64, error) {
	q.scratch.addTimeline(signalSems, q.device.timelineFence.timelineSemaphore, signalValue)
	result := vkQueueSubmit(q, 1, &q.scratch.info, vk.Fence(0))
	if result != vk.Success {
		err := mapVulkanResult("vkQueueSubmit", result)
		markSwapchainsBroken(swapchains, err)
		return 0, err
	}
	return signalValue, nil
}

// Submit submits command buffers to the GPU.
// Returns a monotonically increasing submission index for tracking completion.
// The HAL internally manages fence/timeline semaphore synchronization.
//
// VK-SYNC-001: Every submission chains through relay semaphores to guarantee
// GPU-side execution ordering between consecutive vkQueueSubmit calls.
func (q *Queue) Submit(commandBuffers []hal.CommandBuffer) (uint64, error) {
	q.mu.Lock()
	defer q.mu.Unlock()

	if len(commandBuffers) == 0 {
		return 0, nil
	}

	// Convert command buffers to Vulkan handles.
	// Use sync.Pool to avoid per-frame heap allocation (VK-PERF-001).
	pooledSlice := cmdBufferPool.Get().(*[]vk.CommandBuffer)
	vkCmdBuffers := (*pooledSlice)[:0]
	for _, cb := range commandBuffers {
		vkCB, ok := cb.(*CommandBuffer)
		if !ok {
			*pooledSlice = vkCmdBuffers
			cmdBufferPool.Put(pooledSlice)
			return 0, fmt.Errorf("vulkan: command buffer is not a Vulkan command buffer")
		}
		vkCmdBuffers = append(vkCmdBuffers, vkCB.handle)
	}
	defer func() {
		*pooledSlice = vkCmdBuffers[:0]
		cmdBufferPool.Put(pooledSlice)
	}()
	return q.submitLocked(vkCmdBuffers, q.activeSwapchains)
}

// submitLocked submits vkCmdBuffers, which must not be empty, with the
// acquire wait, present signal, relay and fence tracking that Submit
// describes, for each of swapchains. q.mu is held.
func (q *Queue) submitLocked(vkCmdBuffers []vk.CommandBuffer, swapchains []*Swapchain) (uint64, error) {
	for _, swapchain := range swapchains {
		if err := validateSwapchainSubmission(swapchain, q.device); err != nil {
			return 0, err
		}
	}

	// Wait: each swapchain's acquire, and the relay. Signal: a present
	// semaphore per swapchain, the relay, and the timeline semaphore that
	// submitTimeline adds. The backing arrays hold a frame of up to three
	// windows without allocating.
	var consumedBacking [3]*Swapchain
	waitSems := q.scratch.waits[:0]
	waitStages := q.scratch.stages[:0]
	signalSems := q.scratch.signals[:0]
	consumed := consumedBacking[:0]

	// ADR-058: Acquire wait and present signal are now SEPARATE concerns.
	//
	// Acquire wait: ONCE per frame (first submit only). The acquire semaphore is
	// signaled by vkAcquireNextImageKHR and must be waited on exactly once.
	//
	// Present signal: EVERY submit that has an active swapchain. Each submit
	// allocates a new semaphore from the per-image pool. Present waits on ALL
	// accumulated semaphores, ensuring every submission completes before display.
	// This fixes g3d#22: multiple submits per frame with only the first signaling
	// present caused a race where present didn't wait for later submissions.
	//
	// Both apply to every active swapchain: a frame drawn into several windows
	// acquires them all before its submit, and presents each after it.
	// Validate the acquire semaphores before any of them is marked used: a
	// swapchain that cannot join this submission must fail alone rather than
	// leave the swapchains before it waiting on a submit that never happens.
	for _, swapchain := range swapchains {
		if !swapchain.acquireUsed && swapchain.currentAcquireSem == 0 {
			err := fmt.Errorf("vulkan: active swapchain acquire semaphore is invalid")
			swapchain.markBroken(err)
			return 0, err
		}
	}
	for _, swapchain := range swapchains {
		if swapchain.acquireUsed {
			continue
		}
		waitSems = append(waitSems, swapchain.currentAcquireSem)
		waitStages = append(waitStages, vk.PipelineStageFlags(vk.PipelineStageColorAttachmentOutputBit))
		swapchain.acquireUsed = true
		consumed = append(consumed, swapchain)
	}
	for _, swapchain := range swapchains {
		presentSem, err := swapchain.allocPresentSemaphore()
		if err != nil {
			// The submission is half-built: the acquires above are marked used
			// and the present semaphores already allocated will never be
			// signaled. A surface left that way would present forever on a
			// semaphore nothing signals, so every swapchain of this submit
			// fails closed instead.
			markSwapchainsBroken(swapchains, err)
			return 0, err
		}
		signalSems = append(signalSems, presentSem)
	}

	// VK-SYNC-001: Add relay semaphores for GPU-side submission ordering.
	// This ensures that barriers from one submission are visible to the next
	// (required by the wgpu_hal Queue trait, not guaranteed by Vulkan spec).
	relayWait, relaySignal, err := q.advanceRelay(swapchains)
	if err != nil {
		return 0, err
	}
	if relayWait != 0 {
		waitSems = append(waitSems, relayWait)
		waitStages = append(waitStages, vk.PipelineStageFlags(vk.PipelineStageTopOfPipeBit))
	}
	if relaySignal != 0 {
		signalSems = append(signalSems, relaySignal)
	}

	submitInfo := &q.scratch.info
	defer q.scratch.reset()
	*submitInfo = vk.SubmitInfo{
		SType:              vk.StructureTypeSubmitInfo,
		CommandBufferCount: uint32(len(vkCmdBuffers)),
		PCommandBuffers:    &vkCmdBuffers[0],
	}
	if len(waitSems) > 0 {
		submitInfo.WaitSemaphoreCount = uint32(len(waitSems))
		submitInfo.PWaitSemaphores = &waitSems[0]
		submitInfo.PWaitDstStageMask = &waitStages[0]
	}
	if len(signalSems) > 0 {
		submitInfo.SignalSemaphoreCount = uint32(len(signalSems))
		submitInfo.PSignalSemaphores = &signalSems[0]
	}

	signalValue := q.device.timelineFence.nextSignalValue()

	// VK-IMPL-004: Record which submission consumed each acquire semaphore,
	// for the pre-acquire wait.
	for _, swapchain := range consumed {
		swapchain.acquireFenceValues[swapchain.currentAcquireIdx] = signalValue
	}

	if q.device.timelineFence.isTimeline {
		return q.submitTimeline(signalSems, swapchains, signalValue)
	}

	// Binary path (VK-IMPL-003): Get a fence from the pool to track this submission.
	// BUG-GOGPU-004 FIX: Always use pool fence directly — single vkQueueSubmit per frame.
	// Previously, user-provided fences caused a double submit (real + empty for pool tracking).
	// Now the HAL manages fences internally, eliminating the double submit entirely.
	pool := q.device.timelineFence.pool
	poolFence, err := pool.signal(q.device.cmds, q.device.handle, signalValue)
	if err != nil {
		err = fmt.Errorf("vulkan: Submit fencePool signal: %w", err)
		markSwapchainsBroken(swapchains, err)
		return 0, err
	}

	// Single vkQueueSubmit with pool fence — no more double submit.
	result := vkQueueSubmit(q, 1, submitInfo, poolFence)
	if result != vk.Success {
		err := mapVulkanResult("vkQueueSubmit", result)
		markSwapchainsBroken(swapchains, err)
		return 0, err
	}
	return signalValue, nil
}

// PollCompleted returns the highest submission index known to be completed by the GPU.
// Non-blocking.
func (q *Queue) PollCompleted() uint64 {
	q.mu.Lock()
	defer q.mu.Unlock()

	if q.device.timelineFence.isTimeline {
		// Timeline path: query the semaphore counter value.
		var value uint64
		result := q.device.cmds.GetSemaphoreCounterValue(q.device.handle, q.device.timelineFence.timelineSemaphore, &value)
		if result == vk.Success {
			if value > q.device.timelineFence.lastCompleted {
				q.device.timelineFence.lastCompleted = value
			}
			return value
		}
		return q.device.timelineFence.lastCompleted
	}

	// Binary path: poll fences in the pool.
	pool := q.device.timelineFence.pool
	pool.maintain(q.device.cmds, q.device.handle)
	q.device.timelineFence.lastCompleted = pool.lastCompleted
	return pool.lastCompleted
}

// SubmitForPresent submits command buffers with swapchain synchronization:
// they wait on swapchain's acquire, if no submit has yet, and signal one of its
// present semaphores.
//
// VK-SYNC-001: Every submission chains through relay semaphores to guarantee
// GPU-side execution ordering between consecutive vkQueueSubmit calls.
func (q *Queue) SubmitForPresent(commandBuffers []hal.CommandBuffer, swapchain *Swapchain) error {
	q.mu.Lock()
	defer q.mu.Unlock()

	if len(commandBuffers) == 0 {
		return nil
	}
	if swapchain == nil {
		return fmt.Errorf("vulkan: swapchain is nil")
	}

	// Convert command buffers to Vulkan handles.
	// Use sync.Pool to avoid per-frame heap allocation (VK-PERF-001).
	pooledSlice := cmdBufferPool.Get().(*[]vk.CommandBuffer)
	vkCmdBuffers := (*pooledSlice)[:0]
	defer func() {
		*pooledSlice = vkCmdBuffers[:0]
		cmdBufferPool.Put(pooledSlice)
	}()
	for _, cb := range commandBuffers {
		vkCB, ok := cb.(*CommandBuffer)
		if !ok {
			return fmt.Errorf("vulkan: command buffer is not a Vulkan command buffer")
		}
		vkCmdBuffers = append(vkCmdBuffers, vkCB.handle)
	}

	// Record the swapchain on the queue only after the submit succeeded: a
	// rejected swapchain must not poison every later Submit, which validates
	// every active swapchain.
	if _, err := q.submitLocked(vkCmdBuffers, []*Swapchain{swapchain}); err != nil {
		return err
	}
	if !slices.Contains(q.activeSwapchains, swapchain) {
		q.activeSwapchains = append(q.activeSwapchains, swapchain)
	}
	return nil
}

// WriteBuffer writes data to a buffer immediately.
// Uses fence-based synchronization instead of vkQueueWaitIdle to avoid
// stalling the entire GPU pipeline. Only waits for the last queue submission
// to complete, which per Khronos benchmarks improves frame times by ~22%.
//
// Both paths use the unified deviceFence: timeline semaphore (VK-IMPL-001)
// or binary fence pool (VK-IMPL-003).
func (q *Queue) WriteBuffer(buffer hal.Buffer, offset uint64, data []byte) error {
	vkBuffer, ok := buffer.(*Buffer)
	if !ok || vkBuffer.memory == nil {
		return fmt.Errorf("vulkan: WriteBuffer: invalid buffer")
	}

	// Wait for the last queue submission to complete before CPU writes.
	// This prevents race conditions where GPU reads stale/partial data.
	q.waitForGPU()

	// Buffer must be mapped (host-visible) for direct CPU writes.
	// Device-local buffers require staging at the public API level.
	if vkBuffer.memory.MappedPtr == 0 {
		return fmt.Errorf("vulkan: WriteBuffer: buffer is not mapped")
	}

	// Bounds check: verify the write fits within the mapped region (BUG-VK-001).
	// Without this, a partial/failed vkAllocateMemory that returned a too-small
	// mapping would cause SIGSEGV in copyToMappedMemory.
	if vkBuffer.memory.MappedSize > 0 && offset+uint64(len(data)) > vkBuffer.memory.MappedSize {
		return fmt.Errorf("vulkan: WriteBuffer: write of %d bytes at offset %d exceeds mapped size %d (BUG-VK-001)",
			len(data), offset, vkBuffer.memory.MappedSize)
	}

	// Direct copy using Vulkan mapped memory from vkMapMemory.
	// Use copyToMappedMemory to avoid go vet false positive about unsafe.Pointer.
	copyToMappedMemory(vkBuffer.memory.MappedPtr, offset, data)

	// Flush mapped memory to ensure GPU sees CPU writes.
	// Only needed for non-coherent memory. (BUG-VK-009 Fix 2/5)
	if !vkBuffer.memory.IsCoherent {
		alignedOffset, alignedSize := q.device.alignedMappedRange(vkBuffer.memory.Offset, vkBuffer.memory.Size)
		memRange := vk.MappedMemoryRange{
			SType:  vk.StructureTypeMappedMemoryRange,
			Memory: vkBuffer.memory.Memory,
			Offset: alignedOffset,
			Size:   alignedSize,
		}
		result := q.device.cmds.FlushMappedMemoryRanges(q.device.handle, 1, &memRange)
		if result != vk.Success {
			return fmt.Errorf("vulkan: WriteBuffer: FlushMappedMemoryRanges failed: %d", result)
		}
	}
	return nil
}

// WriteTexture writes data to a texture immediately.
// Returns an error if any step fails (VK-003: no more silent error swallowing).
func (q *Queue) WriteTexture(dst *hal.ImageCopyTexture, data []byte, layout *hal.ImageDataLayout, size *hal.Extent3D) error {
	if dst == nil || dst.Texture == nil || len(data) == 0 || size == nil {
		return fmt.Errorf("vulkan: WriteTexture: invalid arguments")
	}

	vkTexture, ok := dst.Texture.(*Texture)
	if !ok || vkTexture == nil {
		return fmt.Errorf("vulkan: WriteTexture: invalid texture type")
	}

	// Create staging buffer
	stagingDesc := &hal.BufferDescriptor{
		Label: "staging-buffer-for-texture",
		Size:  uint64(len(data)),
		Usage: gputypes.BufferUsageCopySrc | gputypes.BufferUsageMapWrite,
	}

	stagingBuffer, err := q.device.CreateBuffer(stagingDesc)
	if err != nil {
		return fmt.Errorf("vulkan: WriteTexture: CreateBuffer failed: %w", err)
	}
	defer q.device.DestroyBuffer(stagingBuffer)

	// Copy data to staging buffer
	vkStaging, ok := stagingBuffer.(*Buffer)
	if !ok || vkStaging.memory == nil || vkStaging.memory.MappedPtr == 0 {
		return fmt.Errorf("vulkan: WriteTexture: staging buffer not mapped")
	}
	copyToMappedMemory(vkStaging.memory.MappedPtr, 0, data)

	// Create one-shot command buffer
	cmdEncoder, err := q.device.CreateCommandEncoder(&hal.CommandEncoderDescriptor{
		Label: "texture-upload-encoder",
	})
	if err != nil {
		return fmt.Errorf("vulkan: WriteTexture: CreateCommandEncoder failed: %w", err)
	}

	encoder, ok := cmdEncoder.(*CommandEncoder)
	if !ok {
		return fmt.Errorf("vulkan: WriteTexture: unexpected encoder type")
	}

	// Begin recording
	if err := encoder.BeginEncoding("texture-upload"); err != nil {
		return fmt.Errorf("vulkan: WriteTexture: BeginEncoding failed: %w", err)
	}

	// Transition texture to transfer destination layout
	encoder.TransitionTextures([]hal.TextureBarrier{
		{
			Texture: dst.Texture,
			Usage: hal.TextureUsageTransition{
				OldUsage: 0,
				NewUsage: gputypes.TextureUsageCopyDst,
			},
		},
	})

	// Copy from staging buffer to texture
	bytesPerRow := layout.BytesPerRow
	if bytesPerRow == 0 {
		// Calculate based on format and width
		bytesPerRow = size.Width * 4 // Assume 4 bytes per pixel for RGBA
	}

	rowsPerImage := layout.RowsPerImage
	if rowsPerImage == 0 {
		rowsPerImage = size.Height
	}

	regions := []hal.BufferTextureCopy{
		{
			BufferLayout: hal.ImageDataLayout{
				Offset:       layout.Offset,
				BytesPerRow:  bytesPerRow,
				RowsPerImage: rowsPerImage,
			},
			TextureBase: hal.ImageCopyTexture{
				Texture:  dst.Texture,
				MipLevel: dst.MipLevel,
				Origin: hal.Origin3D{
					X: dst.Origin.X,
					Y: dst.Origin.Y,
					Z: dst.Origin.Z,
				},
				Aspect: dst.Aspect,
			},
			Size: hal.Extent3D{
				Width:              size.Width,
				Height:             size.Height,
				DepthOrArrayLayers: size.DepthOrArrayLayers,
			},
		},
	}

	encoder.CopyBufferToTexture(stagingBuffer, dst.Texture, regions)

	// Transition texture to shader read layout
	encoder.TransitionTextures([]hal.TextureBarrier{
		{
			Texture: dst.Texture,
			Usage: hal.TextureUsageTransition{
				OldUsage: gputypes.TextureUsageCopyDst,
				NewUsage: gputypes.TextureUsageTextureBinding,
			},
		},
	})

	// End recording and submit
	cmdBuffer, err := encoder.EndEncoding()
	if err != nil {
		return fmt.Errorf("vulkan: WriteTexture: EndEncoding failed: %w", err)
	}

	// VK-004: Staging uploads must NOT consume swapchain semaphores.
	// When WriteTexture is called between BeginFrame/EndFrame (e.g., in onDraw),
	// the active swapchains' acquire semaphores must be preserved for the render pass
	// Submit, not consumed by this staging upload. Temporarily clear activeSwapchains
	// so the internal Submit runs without render-pass synchronization.
	q.mu.Lock()
	savedSwapchains := q.activeSwapchains
	q.activeSwapchains = nil
	q.mu.Unlock()
	defer func() {
		q.mu.Lock()
		q.activeSwapchains = savedSwapchains
		q.mu.Unlock()
	}()

	// Submit and wait for completion — WriteTexture must block because
	// the staging buffer data must be fully uploaded before return.
	subIdx, err := q.Submit([]hal.CommandBuffer{cmdBuffer})
	if err != nil {
		return fmt.Errorf("vulkan: WriteTexture: Submit failed: %w", err)
	}

	// Wait for the submission to complete (60 second timeout).
	timeoutNs := uint64(60 * time.Second)
	if waitErr := q.device.timelineFence.waitForValue(q.device.cmds, q.device.handle, subIdx, timeoutNs); waitErr != nil {
		hal.Logger().Warn("vulkan: WriteTexture: wait failed", "err", waitErr)
	}

	// Free command buffer back to pool after GPU finishes
	q.device.FreeCommandBuffer(cmdBuffer)

	hal.Logger().Debug("vulkan: WriteTexture completed",
		"width", size.Width,
		"height", size.Height,
		"dataSize", len(data),
	)

	return nil
}

// waitForGPU waits for the latest GPU submission to complete.
// Both paths use the unified deviceFence: timeline semaphore (VK-IMPL-001)
// or binary fence pool (VK-IMPL-003).
func (q *Queue) waitForGPU() {
	timeoutNs := uint64(60 * time.Second)
	_ = q.device.timelineFence.waitForLatest(q.device.cmds, q.device.handle, timeoutNs)
}

// Present presents a surface texture to the screen.
//
// damageRects is an optional list of rectangles (physical pixels, top-left
// origin) indicating which surface regions changed this frame. When non-empty
// and VK_KHR_incremental_present is supported, the rects are chained into
// VkPresentInfoKHR.PNext as a compositor hint. When empty or the extension
// is unavailable, the present path is identical to a full-surface present.
func (q *Queue) Present(surface hal.Surface, _ hal.SurfaceTexture, damageRects []image.Rectangle) error {
	q.mu.Lock()
	defer q.mu.Unlock()

	vkSurface, ok := surface.(*Surface)
	if !ok {
		return fmt.Errorf("vulkan: surface is not a Vulkan surface")
	}

	if vkSurface.swapchain == nil {
		return fmt.Errorf("vulkan: surface not configured")
	}

	swapchain := vkSurface.swapchain
	var err error
	if slices.Contains(q.activeSwapchains, swapchain) && !swapchain.acquireUsed {
		err = q.submitPresentBarrier(swapchain)
	}
	if err == nil {
		err = swapchain.present(q, damageRects)
	}
	q.deactivateSwapchain(swapchain)
	return err
}

// submitPresentBarrier submits the transition of swapchain's current image to
// PRESENT_SRC_KHR as the submit that waits on its acquire semaphore, for an
// image acquired and presented with no submission between them: WebGPU
// presents a surface texture nothing was drawn into, and Vulkan presents an
// image only after a submit has waited on its acquire semaphore. A failure
// breaks the swapchain. q.mu is held.
func (q *Queue) submitPresentBarrier(swapchain *Swapchain) error {
	if err := q.submitPresentBarrierLocked(swapchain); err != nil {
		swapchain.markBroken(fmt.Errorf("vulkan: present barrier submit failed: %w", err))
		return err
	}
	return nil
}

// submitPresentBarrierLocked records the transition of swapchain's current
// image to PRESENT_SRC_KHR and submits it through the queue's tracked
// submission path, so acquireNextImage can wait for the barrier's fence value
// before it resets the command pool the barrier was recorded in.
//
// The submission waits on the swapchain's acquire semaphore only if no earlier
// submit consumed it: a frame whose submission never touched the swapchain
// image reaches this path with the acquire already consumed, and must not wait
// on it again. Rust wgpu-core routes the present transition through the queue's
// pending writes the same way (queue.rs, prepare_surface_texture_for_present).
// q.mu is held.
func (q *Queue) submitPresentBarrierLocked(swapchain *Swapchain) error {
	cmdBuf, err := swapchain.recordPresentBarrier()
	if err != nil {
		return err
	}
	fenceValue, err := q.submitLocked([]vk.CommandBuffer{cmdBuf}, []*Swapchain{swapchain})
	if err != nil {
		return err
	}
	swapchain.barrierPending = true
	swapchain.barrierFenceValue = fenceValue
	swapchain.imageLayouts[swapchain.currentImage] = vk.ImageLayoutPresentSrcKhr
	return nil
}

// GetTimestampPeriod returns the timestamp period in nanoseconds per tick.
// Queried from VkPhysicalDeviceLimits.TimestampPeriod at device init.
// Intel typically 1.0, AMD/NVIDIA vary.
func (q *Queue) GetTimestampPeriod() float32 {
	return q.device.timestampPeriod
}

// SupportsCommandBufferCopies returns true for Vulkan.
// Vulkan uses command buffers for copy operations — PendingWrites batches them.
func (q *Queue) SupportsCommandBufferCopies() bool {
	return true
}

// SetSwapchainSuppressed temporarily disables swapchain semaphore binding
// for subsequent Submit calls. Used for offscreen renders that must not
// consume acquire/present semaphores intended for the compositor submit.
//
// BUG-WGPU-VK-005: When ui uses RepaintBoundary with GPU texture caching,
// there are two Submit calls per frame (offscreen + compositor). Without
// suppression, the first (offscreen) submit hijacks swapchain semaphores,
// leaving the compositor submit without synchronization -> race -> flickering.
//
// When suppressed is true: saves activeSwapchains, then clears them.
// When suppressed is false: restores saved values.
//
// Same save/restore pattern as VK-004 in WriteTexture.
func (q *Queue) SetSwapchainSuppressed(suppressed bool) {
	q.mu.Lock()
	defer q.mu.Unlock()

	if suppressed {
		// Save current swapchain state and suppress semaphore binding.
		q.savedSwapchains = q.activeSwapchains
		q.activeSwapchains = nil
		q.swapchainSuppressed = true
	} else if q.swapchainSuppressed {
		// Restore saved swapchain state so the next Submit (compositor)
		// correctly binds acquire/present semaphores.
		q.activeSwapchains = q.savedSwapchains
		q.savedSwapchains = nil
		q.swapchainSuppressed = false
	}
}

// Vulkan function wrapper

func vkQueueSubmit(q *Queue, submitCount uint32, submits *vk.SubmitInfo, fence vk.Fence) vk.Result {
	return q.device.cmds.QueueSubmit(q.handle, submitCount, submits, fence)
}

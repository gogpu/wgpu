//go:build !rust && !(js && wasm)

package queue

import (
	"errors"
	"fmt"
	"slices"
	"sync"
	"sync/atomic"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/core"
	"github.com/gogpu/wgpu/internal/core/track"
	"github.com/gogpu/wgpu/internal/encoder"
	"github.com/gogpu/wgpu/internal/hal"
	"github.com/gogpu/wgpu/internal/loststate"
	"github.com/gogpu/wgpu/internal/pendingwrites"
	"github.com/gogpu/wgpu/internal/resource"
)

// Queue handles command submission and data transfers.
//
// Queue is safe for concurrent use from multiple goroutines. All mutating
// operations (Submit, WriteBuffer, WriteTexture) are serialized via an
// internal mutex, matching Rust wgpu-core which uses RwLock::write() on
// device.fence + device.command_indices during submit (queue.rs:1171-1173).
//
// It is the domain's implementation (ADR-070 S9): the root package keeps the
// public Queue as a declaration layer over it, and every method here takes
// internal handles, so the root converts at its boundary.
type Queue struct {
	mu sync.Mutex // serializes Submit, WriteBuffer, WriteTexture (Rust wgpu parity)

	hal hal.Queue

	// device is the seam view of the device the queue submits through: its
	// core state, encoder pool, user command encoders and the stencil upload.
	// A seam value, not the device itself, because the device stays in the
	// root package until S11; a nil value keeps meaning "no device" for the
	// nil checks below.
	device DeviceHost

	pending *pendingwrites.Writes

	// test, when non-nil, records the public calls for package wgputest.
	test core.TestHooks

	// lastSubmissionIndex is the most recent submission index returned by
	// hal.Queue.Submit(). Used by DestroyQueue to conservatively defer
	// resource destruction until after the latest known submission completes.
	// Atomic: written by Submit (under mu), read by onZero callbacks which
	// may fire during Triage while Queue.mu is held. Using atomic avoids
	// deadlock: Submit→Triage→onZero→lastSubmissionIndex→mu (ADR-056).
	lastSubmissionIndex atomic.Uint64

	// transits hold the barrier ("transit") encoders recorded by the current
	// Submit, one per command buffer that needs barriers. Deferred recycling
	// happens in postSubmit with the ACTUAL submission index (not the stale
	// lastSubmissionIndex); a failed HAL submit releases them at once.
	transits []transitRecording

	// submitList is the HAL command buffer list assembleSubmission fills,
	// kept between Submits so each one does not allocate a new list. Only
	// submitLocked uses it, with mu held. No HAL Submit keeps the list past
	// the call, and its entries are cleared after each use so a spent list
	// does not pin command buffers.
	submitList []hal.CommandBuffer

	// writeDst, writeLayout and writeSize hold the HAL form of the write
	// writeTextureLocked passes down, so the pointers the HAL takes point
	// here instead of at three new heap objects per call. Only
	// writeTextureLocked uses them, with mu held. Every backend and the
	// pending writes read them during the call and keep copies, never the
	// pointers; writeDst's texture is cleared after each write.
	writeDst    hal.ImageCopyTexture
	writeLayout hal.ImageDataLayout
	writeSize   hal.Extent3D
}

// transitRecording is one barrier command buffer and the pooled encoder that
// recorded it.
type transitRecording struct {
	encoder hal.CommandEncoder
	cmdBuf  hal.CommandBuffer
}

// New returns a queue that submits through halQ and batches writes in pending.
// A nil pending is a queue that writes through the HAL directly (GLES and the
// software backend). The device the queue records against is attached with
// SetDevice once the device exists, because the device holds the queue.
func New(halQ hal.Queue, pending *pendingwrites.Writes) *Queue {
	return &Queue{hal: halQ, pending: pending}
}

// SetDevice attaches the device the queue submits through. The root package
// calls it once, right after both the device and its queue exist.
func (q *Queue) SetDevice(h DeviceHost) {
	if q != nil {
		q.device = h
	}
}

// SetTestHooks attaches the wgputest recorder to the queue. A nil hook is the
// plain production queue.
func (q *Queue) SetTestHooks(hooks core.TestHooks) {
	if q != nil {
		q.test = hooks
	}
}

// markDeviceLost latches a driver-initiated device loss on the device the
// queue submits through. It only QUEUES the delivery — the observing entry
// point drains it with dispatchDevicePending after releasing q.mu (C4).
// Nil-safe: a queue without a device (a fixture) records nothing.
func (q *Queue) markDeviceLost(message string) {
	if q == nil || q.device == nil {
		return
	}
	q.device.Core().MarkLost(loststate.ReasonUnknown, message)
}

// dispatchDevicePending delivers the device callbacks the queue's recording
// paths queued and invokes them. Call it only with q.mu released: a lost
// callback may re-enter read-only device accessors.
func (q *Queue) dispatchDevicePending() {
	if q == nil || q.device == nil {
		return
	}
	q.device.Core().DispatchPending()
}

// Submit submits command buffers for execution. Non-blocking.
// Returns a submission index that can be used with Poll() to track completion.
// Command buffers are owned by the caller — free them after Poll confirms completion.
//
// If there are pending WriteBuffer/WriteTexture operations, they are flushed
// and prepended before the user command buffers in a single HAL submit.
func (q *Queue) Submit(commandBuffers []*encoder.CommandBuffer) (uint64, error) {
	if q == nil || q.hal == nil {
		return 0, fmt.Errorf("wgpu: queue not available")
	}
	index, err := q.submitUnderLock(commandBuffers)
	// Deliver the device callbacks this submit recorded (a HAL submit error
	// that wraps hal.ErrDeviceLost, a submit-class validation report) only
	// AFTER q.mu is released: a lost callback may re-enter read-only device
	// accessors, and no callback may run under a queue lock (C4, D6).
	q.dispatchDevicePending()
	return index, err
}

// submitUnderLock is Submit's locked region: the unlock is deferred, so a panic
// inside the submission cannot leave the queue locked, and the caller dispatches
// only after this returns with the lock released (review P3-5).
func (q *Queue) submitUnderLock(commandBuffers []*encoder.CommandBuffer) (uint64, error) {
	q.mu.Lock()
	defer q.mu.Unlock()
	index, err := q.submitLocked(commandBuffers)
	if err == nil && q.test != nil {
		q.test.Submitted(index, len(commandBuffers))
	}
	return index, err
}

// submitLocked is Submit with q.mu held. Queue.WriteTexture calls it for the
// command buffer of a stencil upload blit.
func (q *Queue) submitLocked(commandBuffers []*encoder.CommandBuffer) (uint64, error) {
	if q.hal == nil {
		return 0, fmt.Errorf("wgpu: queue not available")
	}

	// Validate user command buffers before closing the pending-write encoder.
	// A validation error leaves buffered writes intact for a later valid Submit
	// and cannot strand an ended internal command buffer. The error also enters
	// the device's error-scope sink through the submit-class seam (stage A3):
	// explicitly this class, never widened out of the encoder funnel.
	for i, cb := range commandBuffers {
		if cb == nil {
			err := fmt.Errorf("wgpu: command buffer at index %d is nil", i)
			if q.device != nil {
				q.device.ReportSubmitValidationError(err.Error())
			}
			return 0, err
		}
		if err := validateCommandBufferForSubmit(cb, i); err != nil {
			if q.device != nil {
				q.device.ReportSubmitValidationError(err.Error())
			}
			return 0, err
		}
	}
	blasDependencies, err := q.validateAccelerationStructureActions(commandBuffers)
	if err != nil {
		q.device.ReportSubmitValidationError(err.Error())
		return 0, err
	}
	if err := q.setAccelerationStructureDependencies(commandBuffers, blasDependencies); err != nil {
		return 0, err
	}

	// Flush pending writes (the domain takes its own lock), then go on to
	// HAL submit without it.
	var pendingCmdBuf hal.CommandBuffer
	var flushedEncoder hal.CommandEncoder
	var flushedDstTextures []hal.Texture
	var flushedDstRefs []*core.ResourceRef

	if q.pending != nil {
		var err error
		pendingCmdBuf, flushedEncoder, flushedDstTextures, flushedDstRefs, err = q.pending.Flush()
		if err != nil {
			return 0, fmt.Errorf("wgpu: flush pending writes: %w", err)
		}
	}

	allBuffers, err := q.assembleSubmission(pendingCmdBuf, commandBuffers)
	if err != nil {
		if q.pending != nil && pendingCmdBuf != nil {
			q.pending.CancelFlush(pendingCmdBuf, flushedEncoder, flushedDstTextures, flushedDstRefs)
		}
		return 0, err
	}

	subIdx, err := q.hal.Submit(allBuffers)
	q.recycleSubmitList(allBuffers)
	if err != nil {
		// The device tracker already holds the usages these command buffers
		// would have left, and their barriers are dropped with the transits.
		// Rust wgpu-core does the same (queue.rs merges the trackers before
		// raw submit and does not roll back): a HAL submit fails on out of
		// memory or a lost device, and the device is not expected to recover.
		q.releaseTransits()
		if q.pending != nil && pendingCmdBuf != nil {
			q.pending.CancelFlush(pendingCmdBuf, flushedEncoder, flushedDstTextures, flushedDstRefs)
		}
		// A submit error that wraps hal.ErrDeviceLost IS the driver loss (DX12
		// wraps the sentinel in deviceRemovedError): latch it first-wins (D5).
		// Only queued here — Submit drains it after q.mu is released (C4).
		if errors.Is(err, hal.ErrDeviceLost) {
			q.markDeviceLost(err.Error())
		}
		return 0, fmt.Errorf("wgpu: submit failed: %w", err)
	}

	// Track the latest submission index for deferred resource destruction.
	q.lastSubmissionIndex.Store(subIdx)

	// Record inflight resources and clean up completed ones.
	// dstTextures/dstBuffers prevent premature Release (BUG-DX12-006: use-after-free).
	if q.pending != nil {
		// The HAL poll stays outside the pending-writes lock; RecordSubmission
		// takes it once for the inflight entry, the belt index and the recycle.
		q.pending.RecordSubmission(subIdx, q.hal.PollCompleted(),
			pendingCmdBuf, flushedEncoder, flushedDstTextures, flushedDstRefs)
	}

	// Post-submit bookkeeping: track refs, recycle encoders, triage destroys.
	q.postSubmit(subIdx, commandBuffers)
	// The submission now holds the commands' references: drop the frontend's
	// own ones.
	releaseSubmittedInternal(commandBuffers)

	// Auto-poll pending buffer map requests after each Submit. Mirrors
	// Rust wgpu-core queue.rs:1429 which calls maintain() at the tail
	// of queue_submit. Non-blocking — drains whatever has already
	// completed so beginner code paths that read a buffer right after a
	// Submit see the mapping resolve without having to call Device.Poll
	// explicitly. (FEAT-WGPU-MAPPING-001)
	if q.device != nil && q.device.Core() != nil && q.device.Core().HasPendingMaps() {
		q.device.Core().PollMaps(q.hal.PollCompleted())
	}

	return subIdx, nil
}

// postSubmit handles bookkeeping after a successful HAL submit:
// 1. Tracks Clone'd ResourceRefs for Drop on GPU completion (Phase 2)
// 2. Schedules HAL encoder recycling via DestroyQueue (BUG-DX12-004)
// 3. Triages deferred resource destructions
func (q *Queue) postSubmit(subIdx uint64, commandBuffers []*encoder.CommandBuffer) {
	// Mark all command buffers as submitted to prevent double-submit (VAL-A6),
	// drop the encode-time reference sets, and release the usage trackers the
	// queue has already merged into the device trackers (injectBarriers during
	// assembleSubmission). This runs before the DestroyQueue lookup below: the
	// HAL submit has already succeeded, so these buffers are spent whether or
	// not there is a queue to triage. A spent buffer cannot be resubmitted, so
	// nothing reads its trackers again; dropping them keeps a retained
	// submitted handle from pinning them (P1-CORE-046).
	for _, cb := range commandBuffers {
		if cb != nil {
			cb.MarkSubmitted()
			cb.DropTrackers()
		}
	}

	dq := q.destroyQueue()
	if dq == nil {
		return
	}

	// Collect tracked refs from command buffers and associate with this submission.
	// Phase 2: per-command-buffer resource tracking — refs are Drop'd when GPU completes.
	var allRefs []*core.ResourceRef
	for _, cb := range commandBuffers {
		if cb != nil {
			allRefs = append(allRefs, cb.TakeTrackedRefs()...)
		}
	}
	if len(allRefs) > 0 {
		dq.TrackSubmission(subIdx, allRefs)
	}

	// Free acceleration structure scratch and staging buffers after the GPU
	// completes this submission (Rust TempResource).
	for _, cb := range commandBuffers {
		if cb == nil {
			continue
		}
		if destroy := cb.Core().TakeTempBufferDestroyer(); destroy != nil {
			dq.Defer(subIdx, "ASTempBuffers", destroy)
		}
	}

	// Schedule HAL encoder recycling after GPU completion (BUG-DX12-004).
	// Each command buffer carries the HAL encoder that produced it. After the
	// GPU finishes this submission, the encoder is reset via ResetAll (which
	// resets the DX12 ID3D12CommandAllocator or Vulkan VkCommandPool) and
	// returned to the device's encoder pool for reuse.
	//
	// For multi-CB encoders, ALL HAL command buffers must be passed to
	// ResetAll so the underlying pool/allocator can reclaim them all.
	//
	// Matches Rust wgpu-core's CommandAllocator::release_encoder pattern where
	// encoders travel: CommandEncoder -> CommandBuffer -> EncoderInFlight -> pool.
	for _, cb := range commandBuffers {
		if cb == nil {
			continue
		}
		halEnc := cb.TakeHALEncoder() // ownership moves to deferred callback
		if halEnc == nil {
			continue
		}
		halCmdBufs := cb.HALBufferList() // all CBs from this encoder

		pool := q.device.EncoderPool()
		dq.Defer(subIdx, "CmdEncoder", func() {
			halEnc.ResetAll(halCmdBufs)
			pool.Release(halEnc)
		})
	}

	// ADR-060: Defer transit encoder recycling with the CURRENT submission
	// index (not the stale lastSubmissionIndex set before hal.Submit).
	for _, t := range q.transits {
		halEnc := t.encoder
		barrierBuf := t.cmdBuf
		pool := q.device.EncoderPool()
		dq.Defer(subIdx, "BarrierEncoder", func() {
			halEnc.ResetAll([]hal.CommandBuffer{barrierBuf})
			pool.Release(halEnc)
		})
	}
	q.transits = q.transits[:0]

	// Triage deferred resource destructions from the DestroyQueue.
	// Resources whose GPU submissions have completed are now safe to destroy.
	dq.Triage(q.hal.PollCompleted())
}

// Poll returns the last completed submission index. Non-blocking.
// All submissions with index <= the returned value have been completed by the GPU.
func (q *Queue) Poll() uint64 {
	if q == nil || q.hal == nil {
		return 0
	}
	return q.hal.PollCompleted()
}

// WriteBuffer writes data to a buffer.
// If PendingWrites batching is enabled (DX12/Vulkan/Metal), the write is
// recorded into a shared command encoder and flushed on the next Submit.
// For GLES/Software backends, the write is performed immediately.
//
// MapWrite buffers (upload heap on DX12, host-visible on Vulkan) are written
// directly via HAL without staging — GPU copy into upload heap is undefined
// behavior on DX12 (upload heap is GENERIC_READ, read-only to GPU).
// See BUG-DX12-003.
//
// Validation (VAL-A1, WebGPU spec §21.1):
//   - Buffer must not be currently mapped
//   - Buffer must have CopyDst usage
//   - offset must be 4-byte aligned
//   - data size must be 4-byte aligned
//   - offset + data size must not exceed buffer size
//
// Matches Rust wgpu-core queue.rs:647-672 (validate_write_buffer_impl).
func (q *Queue) WriteBuffer(buffer *resource.Buffer, offset uint64, data []byte) error {
	if q == nil {
		return fmt.Errorf("wgpu: WriteBuffer: queue or buffer is nil")
	}
	if q.test != nil {
		if err := q.test.FaultWriteBuffer(); err != nil {
			return err
		}
	}
	q.mu.Lock()
	defer q.mu.Unlock()

	if q.hal == nil || buffer == nil {
		return fmt.Errorf("wgpu: WriteBuffer: queue or buffer is nil")
	}

	// --- VAL-A1: bounds + state validation (before HAL access) ---

	// 1. Buffer must not be mapped (write to mapped buffer = data race).
	// Rust: !matches!(&*buffer.map_state.lock(), BufferMapState::Idle)
	if buffer.MapState() != resource.MapStateUnmapped {
		return fmt.Errorf("wgpu: WriteBuffer: buffer is currently mapped")
	}

	// 2. Buffer must have COPY_DST usage.
	// Rust: buffer.check_usage(wgt::BufferUsages::COPY_DST)
	if buffer.Usage()&gputypes.BufferUsageCopyDst == 0 {
		return fmt.Errorf("wgpu: WriteBuffer: buffer missing CopyDst usage")
	}

	// 3. Offset must be 4-byte aligned (COPY_BUFFER_ALIGNMENT = 4).
	// Rust: buffer_offset % wgt::COPY_BUFFER_ALIGNMENT != 0
	if offset%4 != 0 {
		return fmt.Errorf("wgpu: WriteBuffer: offset %d not 4-byte aligned", offset)
	}

	// 4. Data size must be 4-byte aligned.
	// Rust: buffer_size.get() % wgt::COPY_BUFFER_ALIGNMENT != 0
	dataSize := uint64(len(data))
	if dataSize%4 != 0 {
		return fmt.Errorf("wgpu: WriteBuffer: data size %d not 4-byte aligned", dataSize)
	}

	// 5. Write must not exceed buffer bounds.
	// Rust: buffer_offset + buffer_size.get() > buffer.size
	if offset+dataSize > buffer.Size() {
		return fmt.Errorf("wgpu: WriteBuffer: offset %d + size %d exceeds buffer size %d", offset, dataSize, buffer.Size())
	}

	// --- end VAL-A1 ---

	halBuffer := buffer.HALBuffer()
	if halBuffer == nil {
		return fmt.Errorf("wgpu: WriteBuffer: no HAL buffer")
	}

	// Always route through PendingWrites staging belt when available.
	// Rust wgpu-core write_buffer() (queue.rs:549) ALWAYS creates a StagingBuffer,
	// even for MapWrite buffers. Data is immutable in staging until GPU completion.
	// This prevents data races when CPU overwrites while GPU reads (BUG-METAL-001).
	//
	// DX12: MapWrite buffers now use HEAP_TYPE_CUSTOM with WRITE_COMBINE + COMMON
	// state (matching Rust suballocation.rs:437), allowing CopyBufferRegion as dst.
	if q.pending != nil {
		index := track.InvalidTrackerIndex
		coreBuf := buffer.CoreBuffer()
		if td := coreBuf.TrackingData(); td != nil {
			index = td.Index()
		}
		return q.pending.WriteBuffer(coreBuf.Ref, halBuffer, index, offset, data)
	}

	return q.hal.WriteBuffer(halBuffer, offset, data)
}

// WriteTexture writes data to a texture.
// If PendingWrites batching is enabled (DX12/Vulkan/Metal), the write is
// recorded into a shared command encoder and flushed on the next Submit.
// Resource barriers are computed from the texture's tracked CurrentUsage().
// For GLES/Software backends, the write is performed immediately via HAL.
func (q *Queue) WriteTexture(dst *ImageCopyTexture, data []byte, layout *ImageDataLayout, size *Extent3D) error {
	if q == nil || q.hal == nil || dst == nil {
		return fmt.Errorf("wgpu: WriteTexture: queue or destination is nil")
	}
	if dst.Texture != nil && dst.Texture.ResolveHAL() == nil {
		return core.ErrReleased
	}
	if dst.Texture == nil {
		return fmt.Errorf("wgpu: WriteTexture: destination texture is invalid")
	}
	if layout == nil {
		return fmt.Errorf("wgpu: WriteTexture: layout is nil")
	}
	if size == nil {
		return fmt.Errorf("wgpu: WriteTexture: size is nil")
	}

	// Validation reads only the texture and the write description, so it runs
	// BEFORE q.mu is taken: the stencil path below creates and finishes a
	// command encoder, and both a budget report and the encoder finish dispatch
	// device callbacks, which must never run under a queue lock (C4; review
	// P2-2 found this hole on the previously all-locked path).
	skip, err := validateTextureWrite(dst, data, layout, size)
	if err != nil {
		return fmt.Errorf("wgpu: WriteTexture: %w", err)
	}
	if skip {
		return nil
	}

	var werr error
	if dst.Texture.NeedsStencilBlit(dst.Aspect) {
		if serr := q.writeStencil(dst, data, layout, size); serr != nil {
			werr = fmt.Errorf("wgpu: WriteTexture: %w", core.StencilCopyNeedsBlitError(dst.Texture.Format(), serr))
		}
	} else {
		werr = q.writeTextureUnderLock(dst, data, layout, size)
	}
	// A stencil upload submits through this queue, so a driver loss recorded
	// there is delivered only now, after q.mu is released (C4).
	q.dispatchDevicePending()
	return werr
}

// writeTextureUnderLock runs the validated upload — into the pending writes
// (DX12/Vulkan/Metal) or at once through the HAL — with q.mu held. The unlock
// is deferred, so a panic cannot leave the queue locked (review P3-5).
func (q *Queue) writeTextureUnderLock(dst *ImageCopyTexture, data []byte, layout *ImageDataLayout, size *Extent3D) error {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.writeTextureLocked(dst, data, layout, size)
}

// submitOneUnderLock submits one internal command buffer under q.mu, with the
// same deferred unlock as writeTextureUnderLock.
func (q *Queue) submitOneUnderLock(cb *encoder.CommandBuffer) error {
	q.mu.Lock()
	defer q.mu.Unlock()
	_, err := q.submitLocked([]*encoder.CommandBuffer{cb})
	return err
}

// writeTextureLocked writes a validated upload with q.mu held: into the
// pending writes (DX12/Vulkan/Metal) or at once through the HAL.
func (q *Queue) writeTextureLocked(dst *ImageCopyTexture, data []byte, layout *ImageDataLayout, size *Extent3D) error {
	halDst := dst.toHALInto(&q.writeDst)
	q.writeLayout = layout.toHAL()
	q.writeSize = size.toHAL()

	var err error
	if q.pending != nil {
		err = q.pending.WriteTexture(dst.Texture, halDst, data, &q.writeLayout, &q.writeSize)
	} else {
		err = q.hal.WriteTexture(halDst, data, &q.writeLayout, &q.writeSize)
	}
	// Drop the texture reference so the idle queue does not pin it.
	q.writeDst.Texture = nil
	return err
}

// stencilUploadLabel is the debug label of the encoder the queue records the
// stencil blit in. The payload creates its own objects under the same label
// (internal/stencilblit's), so the debug view of an upload reads as one unit.
const stencilUploadLabel = "stencil upload"

// writeStencil writes a validated upload into the stencil of a
// combined depth-stencil format the backend cannot write: the data goes into a
// staging R8Uint texture like any upload, and the blit that draws it into the
// stencil (stencilblit.Upload) is submitted at once, after the writes before
// it, as Dawn's OpenGL queue does
// (src/dawn/native/opengl/QueueGL.cpp WriteTextureImpl: WriteTextureImpl into
// an R8Uint texture, BlitR8ToStencil into a new encoder, APISubmit).
//
// Only the staging write and the blit's submit are ordered under q.mu. The
// encoder creation, recording and finish run OUTSIDE it: a command-buffer
// budget report and the finish's pending-callback drain both dispatch device
// callbacks, and no callback may run under a queue lock (C4; review P2-2).
func (q *Queue) writeStencil(dst *ImageCopyTexture, data []byte, layout *ImageDataLayout, size *Extent3D) error {
	d := q.device
	if d == nil {
		return core.ErrReleased
	}
	u, err := d.NewStencilUpload(dst.Texture, dst.MipLevel, gputypes.Origin3D(dst.Origin), gputypes.Extent3D(*size))
	if err != nil {
		return err
	}
	enc, err := d.CreateCommandEncoder(stencilUploadLabel)
	if err != nil {
		u.Staging().Release()
		return err
	}
	// The encoder owns the staging texture from here on: every exit below
	// discards, releases or submits it.
	enc.Own(u.Staging())
	temp := ImageCopyTexture{Texture: u.Staging(), Aspect: gputypes.TextureAspectAll}
	if err := q.writeTextureUnderLock(&temp, data, layout, size); err != nil {
		enc.DiscardEncoding()
		return fmt.Errorf("staging upload: %w", err)
	}
	if err := u.Record(enc.BlitRecorder()); err != nil {
		enc.DiscardEncoding()
		return err
	}
	cb, err := enc.Finish()
	if err != nil {
		return err
	}
	if err := q.submitOneUnderLock(cb); err != nil {
		cb.Release()
		return err
	}
	return nil
}

// validateTextureWrite checks a WriteTexture upload as Rust wgpu-core
// device/queue.rs write_texture_inner does: core.ValidateTextureWrite (usage,
// copy range, aspect, format, sample count, data layout against the data
// length) and the depth/stencil downlevel flag. An upload into a combined
// format's stencil aspect that the backend cannot write is valid here and
// lowered after validation (core.Device.StencilUploadNeedsBlit). skip reports
// a valid upload of size zero, which Rust drops before any side effect. A
// texture without a core texture (test stubs) is not validated.
func validateTextureWrite(dst *ImageCopyTexture, data []byte, layout *ImageDataLayout, size *Extent3D) (skip bool, err error) {
	if view, ok := dst.Texture.CoreTexture().CopyView(dst.MipLevel, gputypes.Origin3D(dst.Origin), dst.Aspect); ok {
		texelLayout := core.TexelCopyBufferLayout{
			Offset:       layout.Offset,
			BytesPerRow:  layout.BytesPerRow,
			RowsPerImage: layout.RowsPerImage,
		}
		if err := core.ValidateTextureWrite(view, texelLayout, uint64(len(data)), gputypes.Extent3D(*size)); err != nil {
			return false, err
		}
		if err := dst.Texture.CoreTexture().Device().RequireDepthTextureAndBufferCopies(view.Format); err != nil {
			return false, err
		}
	}
	return core.IsEmptyExtent(gputypes.Extent3D(*size)), nil
}

// SetSwapchainSuppressed temporarily disables swapchain semaphore binding
// for subsequent Submit calls. Used for offscreen renders (e.g., RepaintBoundary)
// that must not consume acquire/present semaphores intended for the compositor
// submit.
//
// BUG-WGPU-VK-005: When rendering to an offscreen texture before compositing
// to the swapchain surface, the offscreen submit must not hijack swapchain
// semaphores. Without suppression, the compositor submit runs without GPU-side
// synchronization, causing a race condition (flickering).
//
// Call with true before offscreen submits, false after:
//
//	queue.SetSwapchainSuppressed(true)
//	defer queue.SetSwapchainSuppressed(false)
//	queue.Submit(offscreenCmds...)
//
// Only meaningful on Vulkan — other backends are no-ops.
func (q *Queue) SetSwapchainSuppressed(suppressed bool) {
	if q != nil && q.hal != nil {
		q.hal.SetSwapchainSuppressed(suppressed)
	}
}

// LastSubmissionIndex returns the most recent submission index.
// Used by resource Release() and onZero callbacks to schedule deferred destruction.
// Lock-free via atomic — safe to call from onZero callbacks during Triage
// while Queue.mu is held by Submit. ADR-056 deadlock fix.
func (q *Queue) LastSubmissionIndex() uint64 {
	if q == nil {
		return 0
	}
	return q.lastSubmissionIndex.Load()
}

// GetTimestampPeriod returns the number of nanoseconds per timestamp query
// tick, as Rust wgpu's Queue::get_timestamp_period: multiply the difference
// of two resolved timestamps by it to get nanoseconds. It returns 1.0 when
// the queue has no backend.
func (q *Queue) GetTimestampPeriod() float32 {
	if q == nil || q.hal == nil {
		return 1.0
	}
	return q.hal.GetTimestampPeriod()
}

// HALQueue returns the queue's HAL queue, or nil when it has none. The root
// package reads it for the device's maintenance and present paths.
func (q *Queue) HALQueue() hal.Queue {
	if q == nil {
		return nil
	}
	return q.hal
}

// Pending returns the queue's pending-write batch, or nil when the backend
// writes through the HAL directly.
func (q *Queue) Pending() *pendingwrites.Writes {
	if q == nil {
		return nil
	}
	return q.pending
}

// Maintain recycles the staging buffers of completed submissions up to
// completed. It is what the root device calls after a WaitIdle, so retired
// batches do not outlive the wait.
func (q *Queue) Maintain(completed uint64) {
	if q == nil || q.pending == nil {
		return
	}
	q.pending.Maintain(completed)
}

// Release releases the queue's resources: the pending-write batch and the
// encoders it holds. It is a drop, not a destroy: the HAL queue belongs to
// the device.
func (q *Queue) Release() {
	if q == nil || q.pending == nil {
		return
	}
	q.pending.Destroy()
	q.pending = nil
}

// destroyQueue returns the device's DestroyQueue, or nil if unavailable.
func (q *Queue) destroyQueue() *core.DestroyQueue {
	if q.device != nil && q.device.Core() != nil {
		return q.device.Core().DestroyQueueRef()
	}
	return nil
}

// validateCommandBufferForSubmit checks that a command buffer and all its
// referenced resources are in a valid state for submission.
//
// This is the Go equivalent of Rust wgpu-core's validate_command_buffer
// (device/queue.rs:1764-1828). It checks:
//   - Command buffer has not already been submitted (double-submit prevention)
//   - All referenced buffers are not destroyed
//   - All referenced buffers are not mapped (mapped buffer in GPU commands = data race)
//   - All referenced textures are not destroyed
//
// Destroyed is not released: Release() is a drop, and the command buffer's
// references keep released resources alive until the work completes
// (P1-CORE-020).
//
// The index parameter identifies which command buffer in the Submit() call
// failed validation, for clearer error messages.
func validateCommandBufferForSubmit(cb *encoder.CommandBuffer, index int) error {
	// 1. Check double-submit.
	if cb.IsSubmitted() {
		return fmt.Errorf("wgpu: Submit: command buffer at index %d: %w",
			index, core.ErrSubmitCommandBufferInvalid)
	}

	// 2. Check referenced buffers (matches Rust queue.rs:1780-1787).
	for buf := range cb.UsedBuffers() {
		if err := validateSubmitBuffer(buf, index); err != nil {
			return err
		}
	}

	// 3. Check referenced textures (matches Rust queue.rs:1791-1808).
	for tex := range cb.UsedTextures() {
		if err := validateSubmitTexture(tex, index); err != nil {
			return err
		}
	}

	// 4. Check the resources bound by every bind group, as Rust's
	// bind_group.try_raw does (queue.rs:2171-2180). A bind group already holds
	// boundBuffers and boundTextures from CreateBindGroup, so passes track only
	// the group itself and this walk reaches the rest — no per-draw fan-out
	// needed. Release() never mutates those slices, so they stay walkable after
	// the group itself is released.
	//
	// The bind group's own Release is not checked: it is a drop, and the
	// command buffer holds the group's reference until its submission
	// completes (P1-CORE-020).
	for bg := range cb.UsedBindGroups() {
		for _, buf := range bg.BoundBuffers() {
			if err := validateSubmitBufferCore(buf, index); err != nil {
				return err
			}
		}
		for _, tex := range bg.BoundTextures() {
			if err := validateSubmitTexture(tex, index); err != nil {
				return err
			}
		}
	}

	// 5. Check the query sets the command buffer writes or resolves, as Rust's
	// query_set.try_raw does (queue.rs:2167-2168). Release() is a drop: the
	// command buffer holds the set's reference until its submission completes
	// (P1-CORE-021). Only a query set whose HAL query set is gone fails.
	for qs := range cb.UsedQuerySets() {
		if qs.Core() == nil || qs.Core().IsDestroyed() {
			return fmt.Errorf("wgpu: Submit: command buffer at index %d references destroyed query set: %w",
				index, core.ErrSubmitQuerySetDestroyed)
		}
	}

	return nil
}

// validateSubmitBuffer checks that a buffer is neither destroyed nor mapped,
// as Rust's buffer.check_destroyed and the BufferMapState::Idle check do
// (queue.rs:2135-2142). Release() alone is a drop: the command buffer holds a
// reference that keeps the HAL buffer alive (P1-CORE-020). The buffer is
// destroyed only when its HAL buffer is gone: one without a reference count is
// destroyed by Release itself. Callers never pass nil: trackBuffer skips nil
// and collectBindGroupResources only records non-nil entries.
func validateSubmitBuffer(buf *resource.Buffer, index int) error {
	if buf == nil {
		return nil
	}
	return validateSubmitBufferCore(buf, index)
}

func validateSubmitBufferCore(buf *resource.Buffer, index int) error {
	coreBuf := buf.CoreBuffer()
	if buf.IsReleased() &&
		(coreBuf == nil || coreBuf.Ref == nil || coreBuf.IsDestroyed()) {
		return fmt.Errorf("wgpu: Submit: command buffer at index %d references destroyed buffer %q: %w",
			index, buf.Label(), core.ErrSubmitBufferDestroyed)
	}
	// Check mapped state.
	// Rust: BufferMapState::Idle is the only valid state for submit.
	if buf.MapState() != resource.MapStateUnmapped {
		return fmt.Errorf("wgpu: Submit: command buffer at index %d references mapped buffer %q: %w",
			index, buf.Label(), core.ErrSubmitBufferMapped)
	}
	return nil
}

// validateSubmitTexture checks that the work recorded against a texture can
// still run (Texture.recordedHAL), as Rust's texture.try_inner does
// (queue.rs:2146-2147). A released texture passes while the command buffer's
// reference keeps it alive (P1-CORE-020). Callers never pass nil:
// trackTexture skips nil and collectBindGroupResources only records non-nil
// entries.
func validateSubmitTexture(tex *resource.Texture, index int) error {
	if tex.RecordedHAL() == nil {
		return fmt.Errorf("wgpu: Submit: command buffer at index %d references destroyed texture: %w",
			index, core.ErrSubmitTextureDestroyed)
	}
	return nil
}

// assembleSubmission builds the HAL command buffer list of one Submit:
//
//	[pending writes, transit(cb₁), cb₁…, transit(cb₂), cb₂…]
//
// The pending-writes batch runs first; its queue writes already moved their
// destinations to COPY_DST in the device tracker. Then, for each command
// buffer in submission order, its usages are merged into the device tracker
// and the resulting barriers are recorded into a transit command buffer placed
// directly before it — so a transition out of a state left by an earlier
// command buffer (or by the pending writes) runs after that work, never
// before it (#371).
//
// Each CommandBuffer may hold several HAL command buffers from multi-CB
// recording (OpenPass/CloseCB/CloseAndSwap/CloseAndPushFront); they are
// submitted together in order.
//
// Reference: wgpu-core device/queue.rs submit — per baked command buffer an
// "(wgpu internal) Transit" pass with insert_barriers_from_device_tracker,
// close_and_push_front (queue.rs:1637-1674); pending writes inserted at
// index 0 (queue.rs:1909-1912).
//
// The list is q.submitList, reused across Submits: the caller hands it back
// with recycleSubmitList once the HAL submit returns.
func (q *Queue) assembleSubmission(pendingCmdBuf hal.CommandBuffer, commandBuffers []*encoder.CommandBuffer) ([]hal.CommandBuffer, error) {
	allBuffers := slices.Grow(q.submitList[:0], 1+2*len(commandBuffers))
	if pendingCmdBuf != nil {
		allBuffers = append(allBuffers, pendingCmdBuf)
	}
	for i, cb := range commandBuffers {
		transit, err := q.injectBarriers(commandBuffers[i : i+1])
		if err != nil {
			q.releaseTransits()
			q.recycleSubmitList(allBuffers)
			return nil, fmt.Errorf("wgpu: submit barrier injection: %w", err)
		}
		if transit != nil {
			allBuffers = append(allBuffers, transit)
		}
		allBuffers = append(allBuffers, cb.HALBufferList()...)
	}
	return allBuffers, nil
}

// recycleSubmitList clears a list assembleSubmission returned and keeps its
// backing array for the next Submit. The HAL submit has returned by then and
// no backend keeps the list, so only the command buffer references need
// dropping.
func (q *Queue) recycleSubmitList(list []hal.CommandBuffer) {
	clear(list)
	q.submitList = list[:0]
}

// releaseTransits returns the transit encoders of a Submit that never reached
// the GPU to the pool.
func (q *Queue) releaseTransits() {
	for _, t := range q.transits {
		t.encoder.ResetAll([]hal.CommandBuffer{t.cmdBuf})
		q.device.EncoderPool().Release(t.encoder)
	}
	q.transits = q.transits[:0]
}

// injectBarriers merges the given command buffers' texture and buffer usages
// into the device-level DeviceTracker and records any resulting transitions
// into a new transit command buffer. Returns the transit CB (or nil if no
// transitions are needed). Submit calls it once per command buffer
// (assembleSubmission) and places the transit directly before it.
//
// The HAL encoder used for the transit CB is kept in q.transits and recycled
// via the DestroyQueue after GPU completion (postSubmit), matching the
// encoder lifecycle of user command encoders.
//
// Reference: wgpu-core command/mod.rs insert_barriers_from_device_tracker
func (q *Queue) injectBarriers(commandBuffers []*encoder.CommandBuffer) (hal.CommandBuffer, error) {
	if q.device == nil || q.device.Core() == nil {
		return nil, nil //nolint:nilnil // no device = no barriers needed
	}
	tracker := q.device.Core().Tracker()
	if tracker == nil {
		return nil, nil //nolint:nilnil // no tracker = no barriers needed
	}

	// Merge each command buffer's textureScope into the device tracker,
	// accumulating all pending transitions.
	texTransitions := mergeTextureScopes(tracker, commandBuffers)

	// Merge each command buffer's bufferScope into the device tracker,
	// accumulating all pending buffer transitions.
	bufTransitions := mergeBufferScopes(tracker, commandBuffers)

	if len(texTransitions) == 0 && len(bufTransitions) == 0 {
		return nil, nil //nolint:nilnil // no transitions = no barriers needed
	}

	// Acquire an encoder from the device pool and record the barriers.
	if q.device.EncoderPool() == nil {
		return nil, nil //nolint:nilnil // no pool = cannot create barrier CB
	}

	// Build resolvers that map TrackerIndex -> hal resource from all
	// resources referenced by the submitted command buffers. Only the
	// barrier recording reads them, so a submission with no transitions (the
	// common steady-state case) does not build them. They read the resources'
	// own HAL handles and tracker indices, which the merges above do not
	// change, so building them after the merges resolves the same handles.
	texResolver := buildTrackerIndexResolver(commandBuffers)
	bufResolver := buildBufferTrackerIndexResolver(commandBuffers)
	return q.recordAndTrackAllBarriers(texTransitions, bufTransitions, texResolver, bufResolver)
}

// buildTrackerIndexResolver walks all textures referenced by the submitted
// command buffers and builds a mapping from TrackerIndex to hal.Texture.
// Includes both directly used textures and those bound via bind groups.
func buildTrackerIndexResolver(commandBuffers []*encoder.CommandBuffer) map[track.TrackerIndex]hal.Texture {
	resolver := make(map[track.TrackerIndex]hal.Texture)
	for _, cb := range commandBuffers {
		if cb == nil {
			continue
		}
		collectTextureIndices(resolver, cb.UsedTextures())
		for bg := range cb.UsedBindGroups() {
			if bg == nil {
				continue
			}
			collectBoundTextureIndices(resolver, bg.BoundTextures())
		}
	}
	return resolver
}

// collectTextureIndices adds TrackerIndex -> hal.Texture entries from
// the used textures map.
func collectTextureIndices(resolver map[track.TrackerIndex]hal.Texture, used map[*resource.Texture]struct{}) {
	for tex := range used {
		addTrackedTexture(resolver, tex)
	}
}

// collectBoundTextureIndices adds TrackerIndex -> hal.Texture entries from
// bind group bound textures.
func collectBoundTextureIndices(resolver map[track.TrackerIndex]hal.Texture, bound []*resource.Texture) {
	for _, tex := range bound {
		addTrackedTexture(resolver, tex)
	}
}

// addTrackedTexture adds a single texture to the resolver if it has a
// valid coreTexture and TrackerIndex.
func addTrackedTexture(resolver map[track.TrackerIndex]hal.Texture, tex *resource.Texture) {
	if tex == nil || tex.CoreTexture() == nil {
		return
	}
	td := tex.CoreTexture().TrackingData()
	if td == nil || !td.Index().IsValid() {
		return
	}
	if _, exists := resolver[td.Index()]; exists {
		return
	}
	// recordedHAL, not resolveHAL: a texture released after recording still
	// needs its submit-time barriers (P1-CORE-020).
	if halTex := tex.RecordedHAL(); halTex != nil {
		resolver[td.Index()] = halTex
	}
}

// mergeTextureScopes merges each command buffer's textureScope into the
// device tracker, returning all pending transitions.
func mergeTextureScopes(tracker *core.DeviceTracker, commandBuffers []*encoder.CommandBuffer) []track.TexturePendingTransition {
	var allTransitions []track.TexturePendingTransition
	for _, cb := range commandBuffers {
		if cb == nil || cb.Core() == nil {
			continue
		}
		scope := cb.Core().TextureScope()
		if scope == nil || scope.IsEmpty() {
			continue
		}
		transitions := tracker.MergeTextureScope(scope)
		allTransitions = append(allTransitions, transitions...)
	}
	return allTransitions
}

// mergeBufferScopes merges each command buffer's bufferScope into the
// device tracker, returning all pending buffer transitions.
func mergeBufferScopes(tracker *core.DeviceTracker, commandBuffers []*encoder.CommandBuffer) []track.PendingTransition {
	var allTransitions []track.PendingTransition
	for _, cb := range commandBuffers {
		if cb == nil || cb.Core() == nil {
			continue
		}
		scope := cb.Core().BufferScope()
		if scope == nil {
			continue
		}
		transitions := tracker.MergeBufferScope(scope)
		allTransitions = append(allTransitions, transitions...)
	}
	return allTransitions
}

// buildBufferTrackerIndexResolver walks all buffers referenced by the
// submitted command buffers and builds a mapping from TrackerIndex to
// hal.Buffer.
func buildBufferTrackerIndexResolver(commandBuffers []*encoder.CommandBuffer) map[track.TrackerIndex]hal.Buffer {
	resolver := make(map[track.TrackerIndex]hal.Buffer)
	for _, cb := range commandBuffers {
		if cb == nil {
			continue
		}
		for buf := range cb.UsedBuffers() {
			addTrackedBuffer(resolver, buf)
		}
		for bg := range cb.UsedBindGroups() {
			if bg == nil {
				continue
			}
			for _, buf := range bg.BoundBuffers() {
				addTrackedBufferCore(resolver, buf)
			}
		}
	}
	return resolver
}

// addTrackedBuffer adds a single buffer to the resolver if it has a
// valid core buffer and TrackerIndex.
func addTrackedBuffer(resolver map[track.TrackerIndex]hal.Buffer, buf *resource.Buffer) {
	if buf == nil {
		return
	}
	addTrackedBufferCore(resolver, buf)
}

func addTrackedBufferCore(resolver map[track.TrackerIndex]hal.Buffer, buf *resource.Buffer) {
	if buf == nil {
		return
	}
	coreBuf := buf.CoreBuffer()
	if coreBuf == nil {
		return
	}
	td := coreBuf.TrackingData()
	if td == nil || !td.Index().IsValid() {
		return
	}
	if _, exists := resolver[td.Index()]; exists {
		return
	}
	if halBuf := buf.HALBuffer(); halBuf != nil {
		resolver[td.Index()] = halBuf
	}
}

// recordAndTrackAllBarriers acquires an encoder from the pool, records
// both texture and buffer barriers, and schedules the encoder for
// recycling after GPU completion.
func (q *Queue) recordAndTrackAllBarriers(
	texTransitions []track.TexturePendingTransition,
	bufTransitions []track.PendingTransition,
	texResolver map[track.TrackerIndex]hal.Texture,
	bufResolver map[track.TrackerIndex]hal.Buffer,
) (hal.CommandBuffer, error) {
	texResolveFunc := func(idx track.TrackerIndex) hal.Texture {
		return texResolver[idx]
	}
	bufResolveFunc := func(idx track.TrackerIndex) hal.Buffer {
		return bufResolver[idx]
	}
	halEnc, err := q.device.EncoderPool().Acquire()
	if err != nil {
		return nil, fmt.Errorf("acquire barrier encoder: %w", err)
	}
	barrierCB, err := core.BarrierCBFromAllTransitions(
		halEnc, texTransitions, bufTransitions, texResolveFunc, bufResolveFunc,
	)
	if err != nil {
		halEnc.DiscardEncoding()
		q.device.EncoderPool().Release(halEnc)
		return nil, fmt.Errorf("record barriers: %w", err)
	}

	// Keep the encoder for deferred recycling. The actual Defer call happens
	// in postSubmit with the CURRENT submission index (not the stale
	// lastSubmissionIndex that was set before hal.Submit).
	q.transits = append(q.transits, transitRecording{encoder: halEnc, cmdBuf: barrierCB})

	return barrierCB, nil
}

// releaseSubmittedInternal releases the frontend's own resources of every
// submitted command buffer, once the submission holds their references.
//
// It lives here, next to its only caller, rather than with the command buffer
// implementation: a free function over the implementation handle cannot live
// in the root package, which reaches the queue through this domain.
func releaseSubmittedInternal(commandBuffers []*encoder.CommandBuffer) {
	for _, cb := range commandBuffers {
		if cb != nil {
			cb.ReleaseInternal()
		}
	}
}

// validateAccelerationStructureActions validates the acceleration structure
// builds and uses of the command buffers of a Submit call, in submission
// order, assigning build indices (Rust validate_acceleration_structure_actions).
// Runs after every command buffer passed validateCommandBufferForSubmit, so a
// rejected Submit assigns no build index.
//
// The result holds the BLASes each command buffer reads through a TLAS, or is
// nil if there are none. The command buffers keep them alive until the GPU is
// done.
func (q *Queue) validateAccelerationStructureActions(commandBuffers []*encoder.CommandBuffer) ([][]*core.Blas, error) {
	if q.device == nil || q.device.Core() == nil {
		return nil, nil
	}
	coreBuffers := make([]*core.CoreCommandBuffer, 0, len(commandBuffers))
	for _, cb := range commandBuffers {
		coreBuffers = append(coreBuffers, cb.Core())
	}
	dependencies, err := q.device.Core().ValidateAccelerationStructureActions(coreBuffers)
	if err != nil {
		return nil, fmt.Errorf("wgpu: Submit: %w", err)
	}
	for i, blases := range dependencies {
		for _, blas := range blases {
			commandBuffers[i].AdoptRef(blas.Ref)
		}
	}
	return dependencies, nil
}

// setAccelerationStructureDependencies tells a backend that needs it which
// BLASes each command buffer reads through a TLAS.
func (q *Queue) setAccelerationStructureDependencies(commandBuffers []*encoder.CommandBuffer, dependencies [][]*core.Blas) error {
	setter, ok := q.hal.(hal.AccelerationStructureDependencySetter)
	if !ok {
		return nil
	}
	for i, blases := range dependencies {
		if len(blases) == 0 {
			continue
		}
		if err := setter.SetAccelerationStructureDependencies(commandBuffers[i].HALBufferList(), q.device.Core().RawBlases(blases)); err != nil {
			return fmt.Errorf("wgpu: Submit: %w", err)
		}
	}
	return nil
}

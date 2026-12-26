//go:build !rust && !(js && wasm)

package pendingwrites

import (
	"fmt"
	"sync"

	"github.com/gogpu/wgpu/internal/core"
	"github.com/gogpu/wgpu/internal/core/track"
	"github.com/gogpu/wgpu/internal/hal"
	"github.com/gogpu/wgpu/internal/resource"
	"github.com/gogpu/wgpu/internal/staging"
)

// Writes accumulates WriteBuffer operations into a
// single HAL command encoder. The accumulated commands are flushed as a single
// batch when the user calls Queue.Submit(), prepended before user command
// buffers. This eliminates per-write GPU submits and matches Rust wgpu-core's
// PendingWrites architecture.
//
// Encoder lifecycle (matching Rust wgpu-core CommandAllocator):
// Encoders are acquired from the encoder pool and returned after GPU completion.
// While one encoder records new copy commands, the previous one may be in-flight
// on the GPU. When the GPU completes, the inflight encoder is reset via ResetAll
// and returned to the pool. This avoids creating new DX12 command allocators or
// Vulkan command pools every frame, enabling maxFramesInFlight=2 on DX12.
//
// For GLES and Software backends (which use direct API calls, not command
// encoders for writes), Writes delegates directly to the HAL queue.
type Writes struct {
	mu sync.Mutex

	// halDevice is used to create staging buffers.
	halDevice hal.Device

	// halQueue is the underlying HAL queue for direct-write backends.
	halQueue hal.Queue

	// pool is a reference to the shared device-level encoder pool.
	// Not owned by Writes — owned by Device. destroy() clears the
	// reference without destroying the pool. nil for non-batching backends.
	pool core.HalEncoderPool

	// belt manages reusable staging buffer chunks for zero-allocation
	// buffer writes. nil for non-batching backends.
	belt *staging.Belt

	// textureOffsetAlignment is the alignment of a texture write's staging
	// offset: the row pitch alignment, or the backend's
	// hal.Alignments.BufferCopyOffset where that is larger (512 on D3D12,
	// D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT).
	textureOffsetAlignment uint64

	// encoder is the shared command encoder for recording copy commands.
	// nil until the first write in a batch. Acquired from pool by activate().
	encoder hal.CommandEncoder

	// isRecording is true when encoder has had BeginEncoding called.
	isRecording bool

	// lastSubmitted is the index of the queue's last submission, which
	// RecordSubmission gets.
	lastSubmitted uint64

	// staging holds staging buffers that must remain alive until the GPU
	// completes the submission that references them. Moved to inflight on flush.
	staging []hal.Buffer

	// copyRegion is a pre-allocated single-element BufferCopy slice used by
	// WriteBuffer to avoid heap escape when calling CopyBufferToBuffer through
	// the hal.CommandEncoder interface. Reused across writes within a frame.
	copyRegion [1]hal.BufferCopy

	// tracker is the device-level resource tracker. Every batched write moves
	// its destination to COPY_DST in it and records the returned barrier
	// before the copy, as Rust wgpu-core does (queue.rs write_staging_buffer_impl,
	// write_texture). nil only for Writes built by hand in unit tests;
	// destinations without a valid tracker index are not tracked either.
	tracker *core.DeviceTracker

	// dstBuffers tracks buffers that have pending writes, keyed by HAL buffer.
	dstBuffers map[hal.Buffer]struct{}

	// dstRefs are the references this batch holds on its destination buffers
	// and textures, one per resource: they keep each destination alive while
	// the batch is recorded and, after flush(), until the GPU completes the
	// submission (BUG-DX12-006). Rust wgpu-core PendingWrites holds an Arc of
	// each destination the same way (device/queue.rs insert_buffer,
	// insert_texture). Writes without a reference (HAL-level tests, the
	// ownerless writeTexture) record none.
	dstRefs []*core.ResourceRef

	// dstTextures tracks textures that have pending writes. The wrapper list
	// preserves every public lifetime that contributed commands for the raw
	// texture. This matters for swapchains, which may reuse the same HAL texture
	// across acquisitions: every recorded acquisition must still be live when
	// the batch is flushed.
	dstTextures map[hal.Texture][]*resource.Texture

	// inflight tracks staging buffers and encoders from previous submissions,
	// keyed by submission index. Cleaned up when PollCompleted advances past them.
	inflight []inflightSubmission

	// usesBatching is true for DX12/Vulkan/Metal (command-buffer-based
	// copy backends). false for GLES/Software (direct API writes).
	// Set once at creation, never changes.
	usesBatching bool

	// alignBuf is a reusable scratch buffer for row-pitch alignment in writeTexture.
	// Grown on demand; never shrunk. Eliminates per-upload make() when texture row
	// stride is not a multiple of pendingWritesRowPitchAlignment.
	// Access is safe because writeTexture always holds pw.mu.
	alignBuf []byte
}

// inflightSubmission tracks resources from a single submission that must
// remain alive until the GPU completes that submission.
type inflightSubmission struct {
	submissionIndex uint64
	staging         []hal.Buffer
	cmdBuf          hal.CommandBuffer  // pending writes command buffer (consumed by ResetAll)
	encoder         hal.CommandEncoder // encoder to reset+release after completion (nil if not pooled)
	// dstTextures and dstBuffers hold references to destination resources used by
	// CopyBufferToTexture/CopyBufferToBuffer in this submission. This prevents
	// premature Release() from destroying D3D12 resources while the GPU is still
	// executing commands that reference them. Root cause of DX12 TDR (BUG-DX12-006).
	// dstRefs (Writes.dstRefs) are dropped once the encoder is reset.
	dstTextures []hal.Texture
	dstRefs     []*core.ResourceRef
}

// New creates a Writes for the given HAL device and queue.
// For batching backends (DX12/Vulkan/Metal), pool is the shared device-level
// encoder pool (same pool used by CreateCommandEncoder). This matches Rust
// wgpu-core which uses a single device.command_allocator for both user command
// encoders and internal PendingWrites (queue.rs:1373). pool may be nil for
// non-batching backends (GLES/Software).
//
// The staging belt's maxStagingBufferSize is automatically queried from the HAL
// device via the optional hal.MaxStagingBufferSizer interface (BUG-VK-001).
// For Vulkan, this returns min(64MB, maxMemoryAllocationSize). For backends
// that do not implement the interface, the default 64MB cap is used.
//
// tracker is the device tracker that batched writes update (nil in unit tests
// that do not exercise barriers). alignments are the adapter's
// (hal.Capabilities.AlignmentsMask); texture writes place their staging at
// alignments.BufferCopyOffset, as Rust wgpu-core places a write_texture's.
func New(halDevice hal.Device, halQueue hal.Queue, pool core.HalEncoderPool, tracker *core.DeviceTracker, alignments hal.Alignments) *Writes {
	pw := &Writes{
		halDevice:              halDevice,
		halQueue:               halQueue,
		tracker:                tracker,
		dstBuffers:             make(map[hal.Buffer]struct{}),
		dstTextures:            make(map[hal.Texture][]*resource.Texture),
		usesBatching:           halQueue.SupportsCommandBufferCopies(),
		textureOffsetAlignment: max(pendingWritesRowPitchAlignment, alignments.BufferCopyOffset),
	}
	if pw.usesBatching {
		pw.pool = pool
		// Query the device for its maximum staging buffer allocation size.
		// Vulkan devices report min(64MB, maxMemoryAllocationSize) to prevent
		// vkAllocateMemory from silently failing on oversized requests (BUG-VK-001).
		// Other backends return 0 (use default 64MB), which is safe.
		var maxStaging uint64
		if sizer, ok := halDevice.(hal.MaxStagingBufferSizer); ok {
			maxStaging = sizer.MaxStagingBufferSize()
		}
		pw.belt = staging.New(halDevice, halQueue, 0, 0, maxStaging)
	}
	return pw
}

// WriteBuffer records a buffer write. For batching backends, creates a staging
// buffer, copies data via CPU, and records CopyBufferToBuffer into the shared
// encoder. For direct-write backends, delegates to halQueue.WriteBuffer.
//
// index is the buffer's device-tracker index: the buffer moves to COPY_DST in
// the device tracker and the barrier from its previous state is recorded
// before the copy, so the copy is ordered after earlier GPU work on the buffer
// (#371). The buffer stays in COPY_DST after the flush; the next command
// buffer's submit-time transit moves it into its first pass usage.
//
// The first time the buffer is written in the current batch, ref, the
// buffer's reference, is cloned: the recorded copy keeps the buffer alive
// until the batch is discarded, or until the GPU completes the submission
// that carries it. ref is nil only in HAL-level tests.
func (pw *Writes) WriteBuffer(ref *core.ResourceRef, buffer hal.Buffer, index track.TrackerIndex, offset uint64, data []byte) error {
	pw.mu.Lock()
	defer pw.mu.Unlock()

	if !pw.usesBatching {
		return pw.halQueue.WriteBuffer(buffer, offset, data)
	}

	dataLen := uint64(len(data))
	if dataLen == 0 {
		return nil
	}

	// Allocate from staging belt (ring-buffer of reusable chunks).
	// Zero heap allocations in steady state — chunks are pre-allocated
	// and recycled after GPU completion. Matches Rust wgpu StagingBelt.
	alloc, err := pw.belt.Allocate(dataLen, data)
	if err != nil {
		return fmt.Errorf("wgpu: pending writes: staging belt allocate: %w", err)
	}

	// Activate encoder (lazy creation + BeginEncoding).
	enc, err := pw.activate()
	if err != nil {
		return fmt.Errorf("wgpu: pending writes: activate encoder: %w", err)
	}

	// Order the copy after the buffer's previous use (Rust: set_single COPY_DST
	// + transition_buffers before copy_buffer_to_buffer, queue.rs:919-950).
	if transition, ok := pw.setBufferCopyDst(index); ok {
		barrier := [1]hal.BufferBarrier{transition.IntoHAL(buffer)}
		enc.TransitionBuffers(barrier[:])
	}

	// Check if the allocation was chunked (BUG-VK-001).
	// For chunked writes, we issue one CopyBufferToBuffer per chunk at
	// the correct destination offset. Each chunk has its own staging buffer.
	if chunks := pw.belt.TakeChunkedAllocations(); len(chunks) > 1 {
		dstOffset := offset
		for _, chunk := range chunks {
			copyRegion := [1]hal.BufferCopy{{
				SrcOffset: chunk.Offset,
				DstOffset: dstOffset,
				Size:      chunk.Size,
			}}
			enc.CopyBufferToBuffer(chunk.Buffer, buffer, copyRegion[:])
			dstOffset += chunk.Size
		}
	} else {
		// Normal (non-chunked) path: single CopyBufferToBuffer.
		// Use pre-allocated pw.copyRegion to avoid heap escape through interface call.
		pw.copyRegion[0] = hal.BufferCopy{
			SrcOffset: alloc.Offset,
			DstOffset: offset,
			Size:      dataLen,
		}
		enc.CopyBufferToBuffer(alloc.Buffer, buffer, pw.copyRegion[:])
	}

	// Keep the destination alive until the submission completes.
	if _, already := pw.dstBuffers[buffer]; !already {
		pw.dstBuffers[buffer] = struct{}{}
		pw.holdRef(ref)
	}

	return nil
}

// setBufferCopyDst moves a buffer to COPY_DST in the device tracker and returns
// the barrier from its previous state. No barrier when the buffer is not
// tracked (no tracker, or no valid index). Must be called with pw.mu held.
func (pw *Writes) setBufferCopyDst(index track.TrackerIndex) (track.PendingTransition, bool) {
	if pw.tracker == nil || !index.IsValid() {
		return track.PendingTransition{}, false
	}
	return pw.tracker.SetSingleBuffer(index, track.BufferUsesCopyDst)
}

// textureTrackerIndex returns the device-tracker index of a public texture, or
// InvalidTrackerIndex when it has none.
func textureTrackerIndex(owner *resource.Texture) track.TrackerIndex {
	if owner == nil || owner.CoreTexture() == nil || owner.CoreTexture().TrackingData() == nil {
		return track.InvalidTrackerIndex
	}
	return owner.CoreTexture().TrackingData().Index()
}

// pendingWritesRowPitchAlignment is the row pitch alignment used for staging
// buffer-to-texture copies. 256 bytes is safe for all batching backends:
// DX12 requires D3D12_TEXTURE_DATA_PITCH_ALIGNMENT (256), Vulkan benefits
// from optimalBufferCopyRowPitchAlignment (typically 256), and Metal has no
// requirement but 256 is recommended.
const pendingWritesRowPitchAlignment = 256

// writeTexture records a texture write. Creates a staging buffer with proper
// row pitch alignment, copies data via CPU, and records CopyBufferToTexture
// into the shared encoder.
//
// Barriers: before the copy the whole texture moves from its device-tracker
// state to COPY_DST (Rust wgpu-core write_texture: set_single(COPY_DST) +
// transition_textures, queue.rs:1197-1210). The transition out of COPY_DST is
// recorded by flush(). This ownerless form has no tracker index and records
// no barrier; Queue.WriteTexture uses WriteTexture.
func (pw *Writes) writeTexture(
	dst *hal.ImageCopyTexture,
	data []byte,
	layout *hal.ImageDataLayout,
	size *hal.Extent3D,
) error {
	return pw.WriteTexture(nil, dst, data, layout, size)
}

// WriteTexture records a texture write and retains the public wrapper whose
// lifetime authorized it. Queue.WriteTexture supplies owner; the ownerless
// form above remains available to focused HAL-level tests.
func (pw *Writes) WriteTexture(
	owner *resource.Texture,
	dst *hal.ImageCopyTexture,
	data []byte,
	layout *hal.ImageDataLayout,
	size *hal.Extent3D,
) error {
	pw.mu.Lock()
	defer pw.mu.Unlock()

	if !pw.usesBatching {
		return pw.halQueue.WriteTexture(dst, data, layout, size)
	}

	if len(data) == 0 {
		return nil
	}

	// Host-writable textures (Metal Shared on Apple Silicon UMA) accept direct
	// CPU writes without staging buffers or GPU copy commands. Bypass the
	// staging belt to avoid allocating ~width*height*4 bytes per frame.
	// The CPU write lands at once, so it keeps queue order only when nothing
	// before it can still reach the texture: no copy in the belt waits for
	// the next submit, and the GPU has completed every submission. Otherwise
	// a clear or draw already submitted, or a copy waiting in the belt, would
	// land after it. (PollCompleted is an atomic load on Metal.)
	if hw, ok := dst.Texture.(interface{ IsHostWritable() bool }); ok && hw.IsHostWritable() &&
		!pw.isRecording && pw.halQueue.PollCompleted() >= pw.lastSubmitted {
		return pw.halQueue.WriteTexture(dst, data, layout, size)
	}

	// Calculate aligned row pitch.
	bytesPerRow := layout.BytesPerRow
	if bytesPerRow == 0 {
		bytesPerRow = uint32(len(data)) //nolint:gosec // data length fits uint32 for textures
	}

	alignedBytesPerRow := alignUp(bytesPerRow, pendingWritesRowPitchAlignment)

	rowsPerImage := layout.RowsPerImage
	if rowsPerImage == 0 {
		rowsPerImage = size.Height
	}

	depthOrLayers := size.DepthOrArrayLayers
	if depthOrLayers == 0 {
		depthOrLayers = 1
	}

	stagingSize := uint64(alignedBytesPerRow) * uint64(rowsPerImage) * uint64(depthOrLayers)

	// A write larger than one staging buffer is split into bands of rows, each
	// with its own staging buffer and copy.
	var alloc staging.Allocation
	var bands []textureBand
	var err error
	if stagingSize > pw.belt.MaxStagingBufferSize {
		bands, err = pw.stageTextureBands(dst, data, layout, size, bytesPerRow, alignedBytesPerRow, textureBlockHeight(owner))
	} else {
		// CPU copy with row pitch alignment. Returns data directly when no padding needed,
		// otherwise writes into pw.alignBuf (grown on demand, never shrunk, reused each call).
		stagingData := alignTextureDataInto(&pw.alignBuf, data, layout.Offset, bytesPerRow, alignedBytesPerRow, rowsPerImage, depthOrLayers, stagingSize)

		// Allocate from staging belt (ring-buffer of reusable chunks), at an
		// offset the backend can copy into a texture from: D3D12 cannot place a
		// footprint at an offset that is not a multiple of 512, and the copy
		// would be dropped.
		alloc, err = pw.belt.AllocateAligned(stagingSize, pw.textureOffsetAlignment, stagingData)
	}
	if err != nil {
		return fmt.Errorf("wgpu: pending writes: staging belt allocate texture: %w", err)
	}

	// Activate encoder.
	enc, err := pw.activate()
	if err != nil {
		return fmt.Errorf("wgpu: pending writes: activate encoder: %w", err)
	}

	// Transition the whole texture from its device-tracker state to
	// COPY_DST, each subresource from its own; a barrier from the real
	// previous layout keeps earlier contents (a partial atlas update must not
	// start from UNDEFINED).
	if idx := textureTrackerIndex(owner); pw.tracker != nil && idx.IsValid() {
		var transitionStorage [1]track.TexturePendingTransition
		var barrierStorage [1]hal.TextureBarrier
		barriers := barrierStorage[:0]
		for _, transition := range pw.tracker.AppendSingleTexture(transitionStorage[:0], idx, track.TextureSelector{}, track.TextureUsesCopyDst) {
			barriers = append(barriers, transition.IntoHAL(dst.Texture))
		}
		if len(barriers) > 0 {
			enc.TransitionTextures(barriers)
		}
	}

	if bands != nil {
		for i := range bands {
			enc.CopyBufferToTexture(bands[i].buffer, dst.Texture, bands[i].region[:])
		}
	} else {
		// Record copy command (stack-allocate to avoid slice heap escape).
		texCopy := [1]hal.BufferTextureCopy{{
			BufferLayout: hal.ImageDataLayout{
				Offset:       alloc.Offset,
				BytesPerRow:  alignedBytesPerRow,
				RowsPerImage: rowsPerImage,
			},
			TextureBase: *dst,
			Size:        *size,
		}}
		enc.CopyBufferToTexture(alloc.Buffer, dst.Texture, texCopy[:])
	}

	// Track destination texture. AddPendingRef prevents premature Destroy (BUG-DX12-006).
	// Staging buffer is managed by the belt (not tracked individually).
	owners, already := pw.dstTextures[dst.Texture]
	if !already {
		dst.Texture.AddPendingRef()
	}
	if owner != nil && !containsTextureOwner(owners, owner) {
		owners = append(owners, owner)
		pw.holdRef(owner.Ref())
	}
	pw.dstTextures[dst.Texture] = owners

	return nil
}

// textureBlockHeight returns the block height in texels of owner's format, or
// 1 when owner is nil or the format is not block compressed.
func textureBlockHeight(owner *resource.Texture) uint32 {
	if owner == nil {
		return 1
	}
	if _, h := owner.Format().BlockDimensions(); h > 0 {
		return h
	}
	return 1
}

// textureBand is the part of a texture write that one staging buffer holds.
type textureBand struct {
	buffer hal.Buffer
	region [1]hal.BufferTextureCopy
}

// stageTextureBands stages a texture write that is larger than the belt's
// MaxStagingBufferSize. Each band holds as many whole images (array layers or
// depth slices) as fit in one staging buffer, or as many block rows of one
// image when an image does not fit. Must be called with pw.mu held.
func (pw *Writes) stageTextureBands(
	dst *hal.ImageCopyTexture,
	data []byte,
	layout *hal.ImageDataLayout,
	size *hal.Extent3D,
	bytesPerRow, alignedBytesPerRow, blockHeight uint32,
) ([]textureBand, error) {
	copyRows := (size.Height + blockHeight - 1) / blockHeight
	rowsPerImage := layout.RowsPerImage
	if rowsPerImage == 0 {
		rowsPerImage = copyRows
	}
	images := max(size.DepthOrArrayLayers, 1)

	maxRows := pw.belt.MaxStagingBufferSize / uint64(alignedBytesPerRow)
	if maxRows == 0 {
		return nil, fmt.Errorf("row of %d bytes exceeds the maximum staging buffer size %d", alignedBytesPerRow, pw.belt.MaxStagingBufferSize)
	}
	bandImages, bandRows := uint32(1), copyRows
	if maxRows >= uint64(rowsPerImage) {
		bandImages = uint32(min(maxRows/uint64(rowsPerImage), uint64(images))) //nolint:gosec // at most images
	} else {
		bandRows = uint32(min(maxRows, uint64(copyRows))) //nolint:gosec // at most copyRows
	}

	bands := []textureBand{}
	for image := uint32(0); image < images; image += bandImages {
		depth := min(bandImages, images-image)
		for row := uint32(0); row < copyRows; row += bandRows {
			rows := min(bandRows, copyRows-row)
			bandRowsPerImage := rows
			if depth > 1 {
				bandRowsPerImage = rowsPerImage
			}
			srcOffset := layout.Offset + (uint64(image)*uint64(rowsPerImage)+uint64(row))*uint64(bytesPerRow)
			stagingSize := uint64(alignedBytesPerRow) * uint64(bandRowsPerImage) * uint64(depth)
			stagingData := alignTextureDataInto(&pw.alignBuf, data, srcOffset, bytesPerRow, alignedBytesPerRow, bandRowsPerImage, depth, stagingSize)
			alloc, err := pw.belt.AllocateAligned(stagingSize, pw.textureOffsetAlignment, stagingData)
			if err != nil {
				return nil, err
			}

			base := *dst
			base.Origin.Y += row * blockHeight
			base.Origin.Z += image
			bands = append(bands, textureBand{
				buffer: alloc.Buffer,
				region: [1]hal.BufferTextureCopy{{
					BufferLayout: hal.ImageDataLayout{
						Offset:       alloc.Offset,
						BytesPerRow:  alignedBytesPerRow,
						RowsPerImage: bandRowsPerImage,
					},
					TextureBase: base,
					Size: hal.Extent3D{
						Width:              size.Width,
						Height:             min(rows*blockHeight, size.Height-row*blockHeight),
						DepthOrArrayLayers: depth,
					},
				}},
			})
		}
	}
	return bands, nil
}

func containsTextureOwner(owners []*resource.Texture, target *resource.Texture) bool {
	for _, owner := range owners {
		if owner == target {
			return true
		}
	}
	return false
}

// copyTextureDataAligned copies texture data with row pitch alignment padding.
// If no padding is needed (alignedBytesPerRow == bytesPerRow), it returns the
// data from srcOffset on, at most stagingSize bytes, without a copy.
// Callers that can supply a reusable scratch buffer should use alignTextureDataInto
// to avoid per-call heap allocation.
func copyTextureDataAligned(data []byte, srcOffset uint64, bytesPerRow, alignedBytesPerRow, rowsPerImage, depthOrLayers uint32, stagingSize uint64) []byte {
	if alignedBytesPerRow == bytesPerRow {
		return stagingSource(data, srcOffset, stagingSize)
	}
	aligned := make([]byte, stagingSize)
	alignTextureRowsInto(aligned, data, srcOffset, bytesPerRow, alignedBytesPerRow, rowsPerImage, depthOrLayers)
	return aligned
}

// alignTextureDataInto is the zero-allocation variant of copyTextureDataAligned.
// If no padding is needed it returns the data from srcOffset on, at most
// stagingSize bytes (no copy). Otherwise it grows *buf to stagingSize (never
// shrinks) and copies rows with padding into it.
func alignTextureDataInto(buf *[]byte, data []byte, srcOffset uint64, bytesPerRow, alignedBytesPerRow, rowsPerImage, depthOrLayers uint32, stagingSize uint64) []byte {
	if alignedBytesPerRow == bytesPerRow {
		return stagingSource(data, srcOffset, stagingSize)
	}
	if uint64(cap(*buf)) < stagingSize {
		*buf = make([]byte, stagingSize)
	} else {
		*buf = (*buf)[:stagingSize]
	}
	alignTextureRowsInto(*buf, data, srcOffset, bytesPerRow, alignedBytesPerRow, rowsPerImage, depthOrLayers)
	return *buf
}

// stagingSource returns the bytes of data that a staging region of
// stagingSize bytes holds when its rows keep the data's pitch: those from
// srcOffset on, at most stagingSize of them. The staging belt writes the
// whole slice into the region, so a longer slice would spill into the next
// allocation, and the copy reads the region from its start, so the bytes
// before the layout offset must not be in it (Rust wgpu-core
// queue.rs write_texture, "copy aligned": data[offset..][..stage_size]).
func stagingSource(data []byte, srcOffset, stagingSize uint64) []byte {
	if srcOffset >= uint64(len(data)) {
		return nil
	}
	src := data[srcOffset:]
	if uint64(len(src)) > stagingSize {
		src = src[:stagingSize]
	}
	return src
}

// alignTextureRowsInto copies the rows of data, from srcOffset on and
// bytesPerRow apart, into aligned at alignedBytesPerRow apart, rowsPerImage
// rows per image. WebGPU sizes the data of a copy to end at the last byte of
// the last row of the last image (offset + bytesPerRow * rowsPerImage *
// (layers-1) + bytesPerRow * (rows-1) + bytesInLastRow), so that row may be
// shorter than bytesPerRow and the padding rows after it may be absent: the
// copy takes what the data holds and stops at its end, never reading past it.
// The rows of every earlier image are complete, since the next image follows
// them.
func alignTextureRowsInto(aligned, data []byte, srcOffset uint64, bytesPerRow, alignedBytesPerRow, rowsPerImage, depthOrLayers uint32) {
	src := stagingSource(data, srcOffset, uint64(len(data)))
	rows := uint64(rowsPerImage) * uint64(depthOrLayers)
	for row := uint64(0); row < rows; row++ {
		srcRowStart := row * uint64(bytesPerRow)
		if srcRowStart >= uint64(len(src)) {
			return
		}
		n := min(uint64(bytesPerRow), uint64(len(src))-srcRowStart)
		dstRowStart := row * uint64(alignedBytesPerRow)
		copy(aligned[dstRowStart:dstRowStart+n], src[srcRowStart:srcRowStart+n])
	}
}

// alignUp rounds n up to the nearest multiple of alignment.
func alignUp(n, alignment uint32) uint32 {
	if alignment == 0 {
		return n
	}
	return (n + alignment - 1) / alignment * alignment
}

// activate lazily begins encoding on the shared command encoder.
// Acquires an encoder from the pool if none exists. Must be called with pw.mu held.
func (pw *Writes) activate() (hal.CommandEncoder, error) {
	if pw.isRecording {
		return pw.encoder, nil
	}

	if pw.encoder == nil {
		enc, err := pw.pool.Acquire()
		if err != nil {
			return nil, fmt.Errorf("acquire encoder from pool: %w", err)
		}
		pw.encoder = enc
	}

	if err := pw.encoder.BeginEncoding("(wgpu internal) pending writes"); err != nil {
		return nil, fmt.Errorf("begin encoding: %w", err)
	}

	pw.isRecording = true
	return pw.encoder, nil
}

// Flush closes the pending command encoder and returns the command buffer to
// prepend before user command buffers, with the encoder and the destination
// references to track as one submission. It returns zero values when nothing
// was recorded. Thread-safe: it takes the pending-writes lock itself, which is
// the lock callers took around flush() before the domain became internal (S8).
func (pw *Writes) Flush() (hal.CommandBuffer, hal.CommandEncoder, []hal.Texture, []*core.ResourceRef, error) {
	pw.mu.Lock()
	defer pw.mu.Unlock()
	return pw.flush()
}

// flush closes the pending command encoder and returns a command buffer to
// prepend before user command buffers. Returns nil if no writes were recorded.
// The encoder is detached for inflight tracking — after GPU completion,
// maintain() calls ResetAll and returns it to the pool.
// Must be called with pw.mu held.
func (pw *Writes) flush() (hal.CommandBuffer, hal.CommandEncoder, []hal.Texture, []*core.ResourceRef, error) {
	if !pw.isRecording {
		return nil, nil, nil, nil, nil
	}

	// Queue writes are recorded lazily, so a surface acquisition can retire
	// between WriteTexture and Submit. Revalidate every contributing wrapper
	// before any command buffer reaches HAL. The raw texture comparison also
	// protects against a wrapper being rebound to a different resource. A
	// texture released after its write still receives it: the pending write
	// holds its reference (P1-CORE-020), so recordedHAL, not resolveHAL.
	for raw, owners := range pw.dstTextures {
		for _, owner := range owners {
			if owner.RecordedHAL() != raw {
				pw.discardRecording()
				return nil, nil, nil, nil, fmt.Errorf("wgpu: pending writes: destination texture retired before submit: %w", core.ErrReleased)
			}
		}
	}

	// Written resources stay in COPY_DST, as Rust wgpu-core leaves them: the
	// device tracker records that state, and the submit-time transit of the
	// next command buffer moves each one into the usage its first pass gives
	// it (vertex/index/indirect buffers and bind group resources are in the
	// pass usage scopes, P1-CORE-010).
	cmdBuf, err := pw.encoder.EndEncoding()
	if err != nil {
		pw.discardRecording()
		return nil, nil, nil, nil, fmt.Errorf("wgpu: pending writes: end encoding: %w", err)
	}

	// Move resources out for inflight tracking.
	// dstTextures/dstBuffers hold references to prevent premature Release (BUG-DX12-006).
	flushedEncoder := pw.encoder

	// Finish the staging belt — moves active chunks to closed.
	// Belt is the sole owner of all staging resources (chunks + oversized).
	// recall() handles destruction after GPU completion — no double-destroy.
	if pw.belt != nil {
		pw.belt.Finish(0) // submissionIndex set by caller via SetLastSubmissionIndex
	}

	var flushedDstTextures []hal.Texture
	for tex := range pw.dstTextures {
		flushedDstTextures = append(flushedDstTextures, tex)
	}
	flushedRefs := pw.dstRefs
	pw.dstRefs = nil
	pw.isRecording = false
	pw.encoder = nil

	// PERF-PW-001: reuse map buckets instead of allocating new maps each flush.
	// clear() zeros values and deletes all keys but keeps allocated hash table
	// buckets, so subsequent inserts in the next batch don't trigger growth allocations.
	clear(pw.dstBuffers)
	clear(pw.dstTextures)

	return cmdBuf, flushedEncoder, flushedDstTextures, flushedRefs, nil
}

// discardRecording abandons the current batch and restores every resource to
// its pre-batch ownership state. The encoding is discarded and the encoder
// reset before the destination references drop, as Rust wgpu-core's Drop for
// PendingWrites discards the encoding before its dst_buffers drop: dropping
// the last reference destroys the buffer, which an open D3D12 command list
// must not outlive. Must be called with pw.mu held.
func (pw *Writes) discardRecording() {
	if pw.encoder != nil {
		if pw.isRecording {
			pw.encoder.DiscardEncoding()
		}
		pw.encoder.ResetAll(nil)
		if pw.pool != nil {
			pw.pool.Release(pw.encoder)
		} else {
			pw.encoder.Destroy()
		}
	}

	for raw := range pw.dstTextures {
		raw.DecPendingRef()
	}
	dropRefs(pw.dstRefs)
	pw.dstRefs = nil
	if pw.belt != nil {
		pw.belt.DiscardActive()
	}

	pw.isRecording = false
	pw.encoder = nil
	clear(pw.dstBuffers)
	clear(pw.dstTextures)
}

// CancelFlush releases a batch that was closed by Flush but rejected by HAL
// Submit. Thread-safe: it takes the pending-writes lock itself.
func (pw *Writes) CancelFlush(cmdBuf hal.CommandBuffer, encoder hal.CommandEncoder, dstTextures []hal.Texture, dstRefs []*core.ResourceRef) {
	pw.mu.Lock()
	defer pw.mu.Unlock()
	pw.cancelFlush(cmdBuf, encoder, dstTextures, dstRefs)
}

// cancelFlush releases a batch that was closed but rejected by HAL Submit.
// The destination references drop after the encoder is reset. Must be called
// with pw.mu held.
func (pw *Writes) cancelFlush(cmdBuf hal.CommandBuffer, encoder hal.CommandEncoder, dstTextures []hal.Texture, dstRefs []*core.ResourceRef) {
	if pw.belt != nil {
		pw.belt.DiscardLastClosed()
	}
	for _, texture := range dstTextures {
		texture.DecPendingRef()
	}
	if encoder != nil {
		encoder.ResetAll([]hal.CommandBuffer{cmdBuf})
		if pw.pool != nil {
			pw.pool.Release(encoder)
		} else {
			encoder.Destroy()
		}
	} else if cmdBuf != nil {
		pw.halDevice.FreeCommandBuffer(cmdBuf)
	}
	dropRefs(dstRefs)
}

// holdRef clones ref, a destination's reference, for the current batch.
// Must be called with pw.mu held.
func (pw *Writes) holdRef(ref *core.ResourceRef) {
	if ref != nil {
		ref.Clone()
		pw.dstRefs = append(pw.dstRefs, ref)
	}
}

// dropRefs drops the destination references a batch held.
func dropRefs(refs []*core.ResourceRef) {
	for _, ref := range refs {
		ref.Drop()
	}
}

// maintain frees staging buffers and returns encoders to the pool from
// completed submissions. Must be called with pw.mu held.
func (pw *Writes) maintain(completedIndex uint64) {
	// Recycle staging belt chunks from completed submissions.
	if pw.belt != nil {
		pw.belt.Recall(completedIndex)
	}

	// Find the cutoff point — all submissions with index <= completedIndex are done.
	cutoff := 0
	for i := range pw.inflight {
		sub := &pw.inflight[i]
		if sub.submissionIndex > completedIndex {
			break
		}
		cutoff = i + 1
		// Destroy oversized staging buffers from completed submission.
		for _, buf := range sub.staging {
			pw.halDevice.DestroyBuffer(buf)
		}
		// Release pending refs on destination textures/buffers (BUG-DX12-006).
		// This allows deferred Destroy to proceed now that GPU is done.
		for _, tex := range sub.dstTextures {
			tex.DecPendingRef()
		}
		// Reset the encoder and return it to the pool.
		if sub.encoder != nil && sub.cmdBuf != nil {
			sub.encoder.ResetAll([]hal.CommandBuffer{sub.cmdBuf})
			pw.pool.Release(sub.encoder)
		} else if sub.cmdBuf != nil {
			pw.halDevice.FreeCommandBuffer(sub.cmdBuf)
		}
		dropRefs(sub.dstRefs)
		sub.dstRefs = nil
	}

	if cutoff > 0 {
		pw.inflight = pw.inflight[cutoff:]
	}
}

// RecordSubmission records a completed HAL submit in one critical section: the
// inflight entry for the resources the flushed batch holds, the staging belt's
// real submission index, and the recycle of everything the GPU has completed
// up to completedIndex. completedIndex is the caller's PollCompleted result,
// taken before the call so the HAL poll stays outside this lock. Thread-safe:
// it takes the pending-writes lock itself.
func (pw *Writes) RecordSubmission(subIdx, completedIndex uint64, cmdBuf hal.CommandBuffer, encoder hal.CommandEncoder, dstTextures []hal.Texture, dstRefs []*core.ResourceRef) {
	pw.mu.Lock()
	defer pw.mu.Unlock()

	// dstTextures/dstBuffers prevent premature Release (BUG-DX12-006:
	// use-after-free): the submission holds them until GPU completion.
	if cmdBuf != nil || dstTextures != nil {
		pw.inflight = append(pw.inflight, inflightSubmission{
			submissionIndex: subIdx,
			staging:         nil, // staging managed by belt
			cmdBuf:          cmdBuf,
			encoder:         encoder,
			dstTextures:     dstTextures,
			dstRefs:         dstRefs,
		})
	}
	pw.lastSubmitted = subIdx
	// The belt's finish() ran during Flush, before Submit knew the index.
	if pw.belt != nil {
		pw.belt.SetLastSubmissionIndex(subIdx)
	}
	pw.maintain(completedIndex)
}

// Maintain recycles everything the GPU has completed up to completedIndex.
// Thread-safe: it takes the pending-writes lock itself.
func (pw *Writes) Maintain(completedIndex uint64) {
	pw.mu.Lock()
	defer pw.mu.Unlock()
	pw.maintain(completedIndex)
}

// HasPendingWork returns true if there are buffered writes waiting to be flushed.
func (pw *Writes) HasPendingWork() bool {
	pw.mu.Lock()
	defer pw.mu.Unlock()
	return pw.isRecording
}

// BeltStats returns the staging belt's statistics, zero when the backend does
// not batch. Thread-safe; the surface-lifetime test reads it through here.
func (pw *Writes) BeltStats() staging.Stats {
	pw.mu.Lock()
	defer pw.mu.Unlock()
	if pw.belt == nil {
		return staging.Stats{}
	}
	return pw.belt.Stats()
}

// Destroy releases all resources held by Writes. Thread-safe: it takes
// the pending-writes lock itself.
func (pw *Writes) Destroy() {
	pw.mu.Lock()
	defer pw.mu.Unlock()

	// Discard any in-progress encoding and balance its pending references.
	pw.discardRecording()

	// Destroy pending staging buffers.
	for _, buf := range pw.staging {
		pw.halDevice.DestroyBuffer(buf)
	}
	pw.staging = nil

	// Destroy inflight staging buffers, command buffers, and encoders.
	for i := range pw.inflight {
		sub := &pw.inflight[i]
		for _, buf := range sub.staging {
			pw.halDevice.DestroyBuffer(buf)
		}
		if sub.encoder != nil {
			// Encoder owns the command buffer's resources. Destroy releases both.
			if pw.pool != nil {
				pw.pool.Retire(sub.encoder)
			} else {
				sub.encoder.Destroy()
			}
		} else if sub.cmdBuf != nil {
			pw.halDevice.FreeCommandBuffer(sub.cmdBuf)
		}
		for _, tex := range sub.dstTextures {
			tex.DecPendingRef()
		}
		dropRefs(sub.dstRefs)
	}
	pw.inflight = nil

	// Destroy the staging belt (releases all chunk buffers).
	if pw.belt != nil {
		pw.belt.Destroy()
	}

	// Clear pool reference — pool is owned by Device, not Writes.
	// Device.Release() destroys the shared pool after Writes.Destroy().
	pw.pool = nil

	pw.dstBuffers = nil
	pw.dstTextures = nil
}

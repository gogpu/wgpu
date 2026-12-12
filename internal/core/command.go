//go:build !(js && wasm)

package core

import (
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/core/track"
	"github.com/gogpu/wgpu/internal/hal"
)

// ComputePassDescriptor describes how to create a compute pass.
type ComputePassDescriptor struct {
	// Label is an optional debug name for the compute pass.
	Label string

	// TimestampWrites are timestamp queries to write at pass boundaries (optional).
	TimestampWrites *ComputePassTimestampWrites
}

// ComputePassTimestampWrites describes timestamp query writes for a compute pass.
type ComputePassTimestampWrites struct {
	// QuerySet is the query set to write timestamps to.
	QuerySet QuerySetID

	// BeginningOfPassWriteIndex is the query index for pass start.
	// Use nil to skip.
	BeginningOfPassWriteIndex *uint32

	// EndOfPassWriteIndex is the query index for pass end.
	// Use nil to skip.
	EndOfPassWriteIndex *uint32
}

// =============================================================================
// HAL-Integrated Command Encoder (CORE-005)
// =============================================================================

// CommandEncoderStatus represents the current state of a command encoder.
//
// State machine transitions:
//
//	Recording -> (BeginRenderPass/BeginComputePass) -> Locked
//	Locked    -> (EndRenderPass/EndComputePass)     -> Recording
//	Recording -> Finish()                           -> Finished
//	Finished  -> (submitted to queue)               -> Consumed
//	Any state -> (error)                            -> Error
type CommandEncoderStatus int32

const (
	// CommandEncoderStatusRecording - ready to record commands.
	CommandEncoderStatusRecording CommandEncoderStatus = iota

	// CommandEncoderStatusLocked - a pass is in progress.
	CommandEncoderStatusLocked

	// CommandEncoderStatusFinished - encoding complete, ready for submit.
	CommandEncoderStatusFinished

	// CommandEncoderStatusError - an error occurred.
	CommandEncoderStatusError

	// CommandEncoderStatusConsumed - submitted to queue.
	CommandEncoderStatusConsumed
)

// Common state names shared between CommandEncoderStatus and CommandEncoderPassState.
const (
	stateRecording = "Recording"
	stateFinished  = "Finished"
	stateError     = "Error"
)

// String returns a human-readable representation of the status.
func (s CommandEncoderStatus) String() string {
	switch s {
	case CommandEncoderStatusRecording:
		return stateRecording
	case CommandEncoderStatusLocked:
		return "Locked"
	case CommandEncoderStatusFinished:
		return stateFinished
	case CommandEncoderStatusError:
		return stateError
	case CommandEncoderStatusConsumed:
		return "Consumed"
	default:
		return fmt.Sprintf("Unknown(%d)", s)
	}
}

// CommandBufferMutable holds mutable state during encoding.
//
// This tracks resources used within a command buffer for validation
// and synchronization purposes.
type CommandBufferMutable struct {
	// textureTracker records, for every texture this command buffer uses,
	// the first usage (start) and the current usage (end). It never reports
	// usage conflicts: conflicts only exist inside one usage scope (a render
	// pass or a single copy command), which is validated separately. Between
	// usage scopes the tracker yields the transitions to record. At submit the
	// device TextureTracker emits barriers into the start states and adopts
	// the end states.
	//
	// Reference: wgpu-core command/mod.rs CommandBufferMutable.trackers.textures
	textureTracker *track.EncoderTextureTracker

	// bufferTracker is the buffer counterpart of textureTracker.
	//
	// Reference: wgpu-core command/mod.rs CommandBufferMutable.trackers.buffers
	bufferTracker *track.EncoderBufferTracker

	// activePass is the current pass encoder (if any).
	// This is either *CoreRenderPassEncoder or *CoreComputePassEncoder.
	activePass any
}

// BufferUses tracks how a buffer is used within a command buffer.
type BufferUses uint32

const (
	// BufferUsesNone indicates no usage.
	BufferUsesNone BufferUses = 0
	// BufferUsesVertex indicates vertex buffer usage.
	BufferUsesVertex BufferUses = 1 << iota
	// BufferUsesIndex indicates index buffer usage.
	BufferUsesIndex
	// BufferUsesUniform indicates uniform buffer usage.
	BufferUsesUniform
	// BufferUsesStorage indicates storage buffer usage.
	BufferUsesStorage
	// BufferUsesIndirect indicates indirect buffer usage.
	BufferUsesIndirect
	// BufferUsesCopySrc indicates copy source usage.
	BufferUsesCopySrc
	// BufferUsesCopyDst indicates copy destination usage.
	BufferUsesCopyDst
)

// TextureUses tracks how a texture is used within a command buffer.
type TextureUses uint32

const (
	// TextureUsesNone indicates no usage.
	TextureUsesNone TextureUses = 0
	// TextureUsesSampled indicates sampled texture usage.
	TextureUsesSampled TextureUses = 1 << iota
	// TextureUsesStorage indicates storage texture usage.
	TextureUsesStorage
	// TextureUsesRenderAttachment indicates render attachment usage.
	TextureUsesRenderAttachment
	// TextureUsesCopySrc indicates copy source usage.
	TextureUsesCopySrc
	// TextureUsesCopyDst indicates copy destination usage.
	TextureUsesCopyDst
)

// CoreCommandEncoder records GPU commands for submission.
//
// This is the HAL-integrated command encoder that bridges core command
// recording to HAL command encoders. The state machine ensures commands
// are recorded in the correct order and validates encoder state transitions.
//
// Multi-CB support: A single CoreCommandEncoder can produce multiple HAL
// command buffers via OpenPass/CloseCB/CloseAndSwap/CloseAndPushFront.
// All CBs are submitted together in one HAL queue submit, enabling
// barrier CB insertion before/after render pass CBs in the same submit.
//
// Reference: Rust wgpu-core InnerCommandEncoder (command/mod.rs:530-738)
// which holds a Vec<CommandBuffer> list, not just one.
//
// CoreCommandEncoder is thread-safe for concurrent access.
type CoreCommandEncoder struct {
	// raw is the HAL encoder wrapped for safe destruction.
	raw *Snatchable[hal.CommandEncoder]

	// device is the parent device.
	device *Device

	// status is the current encoder status (atomic for lock-free reads).
	status atomic.Int32

	// mu protects mutable state.
	mu sync.Mutex

	// mutable holds the mutable encoding state.
	mutable *CommandBufferMutable

	// error holds the error that caused the Error state.
	error error

	// label is the debug label for this encoder.
	label string

	// cbList accumulates command buffers from multiple open/close cycles.
	// All CBs in this list are submitted together in one HAL queue submit.
	// This enables inserting barrier CBs before/after render pass CBs.
	//
	// Reference: Rust wgpu-core InnerCommandEncoder.list (command/mod.rs:551)
	cbList []hal.CommandBuffer

	// cbListOpen is true when the HAL encoder is in the "recording" state
	// for a multi-CB pass (opened via OpenPass). When false, the encoder
	// is between passes and not recording.
	//
	// Reference: Rust wgpu-core InnerCommandEncoder.is_open (command/mod.rs:561)
	cbListOpen bool

	// halOpen is true while the HAL encoder has an open recording. The
	// creator begins the first recording; a render pass that needs barriers
	// ahead of it closes the recording, and the next command opens one
	// lazily (recordingLocked).
	halOpen bool

	// cbDirty is true once a command has been recorded into the open
	// recording. A render pass starts a new recording when the current one
	// is dirty, so the pass's command buffer holds only the pass and a
	// transit command buffer can be inserted before it.
	cbDirty bool

	// multiRecording is true when the HAL encoder may begin several
	// recordings before ResetAll: pool-managed encoders
	// (CreateCommandEncoderWithHAL), whose command buffers ResetAll
	// reclaims, on a backend whose encoder records transitions
	// (hal.Capabilities.RecordsTransitions). A backend that records none
	// (Metal, software, noop) never splits, because a transit recording would
	// hold nothing and each recording costs an uncompleted command buffer on
	// such a backend (P1-MTL-008, issue #428). For a standalone encoder render
	// passes never split the recording either, so barriers for resources first
	// bound inside a render pass are left to the submit-time barrier.
	multiRecording bool
}

// CreateCommandEncoder creates a new command encoder on this device.
//
// The encoder is created in the Recording state, ready to record commands.
//
// Parameters:
//   - label: Debug label for the encoder.
//
// Returns the encoder and nil on success.
// Returns nil and an error if the device is destroyed or HAL creation fails.
func (d *Device) CreateCommandEncoder(label string) (*CoreCommandEncoder, error) {
	// 1. Check device validity
	if err := d.checkValid(); err != nil {
		return nil, err
	}

	// 2. Acquire snatch guard for HAL access
	guard := d.snatchLock.Read()
	defer guard.Release()

	halDevice := d.raw.Get(guard)
	if halDevice == nil {
		return nil, ErrDeviceDestroyed
	}

	// 3. Create HAL command encoder
	halEncoder, err := (*halDevice).CreateCommandEncoder(&hal.CommandEncoderDescriptor{
		Label: label,
	})
	if err != nil {
		return nil, &CreateCommandEncoderError{
			Kind:     CreateCommandEncoderErrorHAL,
			Label:    label,
			HALError: err,
		}
	}

	// 4. Begin encoding
	if err := halEncoder.BeginEncoding(label); err != nil {
		return nil, &CreateCommandEncoderError{
			Kind:     CreateCommandEncoderErrorHAL,
			Label:    label,
			HALError: fmt.Errorf("failed to begin encoding: %w", err),
		}
	}

	// 5. Create core encoder
	enc := &CoreCommandEncoder{
		raw:     NewSnatchable(halEncoder),
		device:  d,
		mutable: newCommandBufferMutable(),
		label:   label,
		halOpen: true,
		// A standalone encoder is never split whatever the backend records:
		// nothing reclaims its intermediate command buffers (only pooled
		// encoders go through the pool's ResetAll).
		multiRecording: false,
	}
	enc.status.Store(int32(CommandEncoderStatusRecording))

	trackResource(uintptr(unsafe.Pointer(enc)), "CommandEncoder") //nolint:gosec // debug tracking uses pointer as unique ID
	return enc, nil
}

// CreateCommandEncoderWithHAL creates a core command encoder using a pre-existing
// HAL encoder that is already in recording state (BeginEncoding already called).
// This is used by the public API encoder pool to reuse HAL encoders across frames,
// matching Rust wgpu-core's CommandAllocator pattern where encoders are acquired
// from a pool rather than created fresh each time.
//
// The caller is responsible for ensuring the HAL encoder is valid and recording.
func (d *Device) CreateCommandEncoderWithHAL(halEncoder hal.CommandEncoder, label string) (*CoreCommandEncoder, error) {
	if err := d.checkValid(); err != nil {
		return nil, err
	}

	enc := &CoreCommandEncoder{
		raw:     NewSnatchable(halEncoder),
		device:  d,
		mutable: newCommandBufferMutable(),
		label:   label,
		halOpen: true,
		// Pooled, so its command buffers are reclaimed by ResetAll; it still
		// splits only on a backend whose encoder records transitions.
		multiRecording: d.recordsTransitions(),
	}
	enc.status.Store(int32(CommandEncoderStatusRecording))

	trackResource(uintptr(unsafe.Pointer(enc)), "CommandEncoder") //nolint:gosec // debug tracking uses pointer as unique ID
	return enc, nil
}

// recordsTransitions reports whether this device's HAL command encoder records
// buffer and texture transitions into the command buffer (hal.Capabilities.
// RecordsTransitions). When it does not, a transit recording would hold
// nothing, so the core keeps one recording per encoder (P1-MTL-008, issue
// #428). Mock adapters without HAL capabilities record nothing.
func (d *Device) recordsTransitions() bool {
	if d == nil || d.adapter == nil || d.adapter.halCapabilities == nil {
		return false
	}
	return d.adapter.halCapabilities.RecordsTransitions
}

// TakeHALEncoder extracts the HAL command encoder from this core encoder,
// removing it from snatchable ownership. This is used by the encoder pool
// to reclaim the HAL encoder after Finish() for recycling. The HAL encoder
// is returned to the pool after GPU completion and ResetAll.
//
// Must be called after Finish() (encoder in Finished state). Returns nil if
// the encoder has already been snatched or was never set.
//
// It takes e.mu, not the device's exclusive snatch guard: every reader of
// e.raw (recordingLocked and its callers, DiscardHAL, BeginRenderPass,
// Finish, OpenPass, CloseCB, CloseAndSwap, CloseAndPushFront, CloseIfOpen,
// transitionRenderPassScopeLocked, FlushDispatch) holds e.mu for as long as
// it uses the HAL encoder, so e.mu excludes them just as well, without
// stalling every goroutine recording on the device on each Finish. Nothing
// else snatches e.raw, and taking the HAL encoder calls into no HAL device,
// so device destruction needs no exclusion from it.
func (e *CoreCommandEncoder) TakeHALEncoder() hal.CommandEncoder {
	e.mu.Lock()
	defer e.mu.Unlock()

	ptr := e.raw.take()
	if ptr == nil {
		return nil
	}
	return *ptr
}

// RawEncoder returns the underlying HAL command encoder for recording
// commands directly. If a render pass closed the previous recording, a new
// one is begun first, and the recording is marked as holding commands.
// Returns nil if the encoder has been snatched, the device is destroyed, or a
// new recording cannot be begun (the encoder is then in the Error state).
func (e *CoreCommandEncoder) RawEncoder() hal.CommandEncoder {
	e.mu.Lock()
	defer e.unlockAndDispatch()
	guard := e.device.snatchLock.Read()
	defer guard.Release()
	halEncoder, err := e.recordingLocked(guard)
	if err != nil {
		return nil
	}
	e.cbDirty = true
	return halEncoder
}

// RequireUnlocked is the encoder state check of a command recorded on the
// encoder itself (a copy, a clear, a query resolve). While a render or compute
// pass is open the encoder is locked, and such a command invalidates it and
// records nothing; Finish then reports the EncoderStateError. It returns false
// when the command must not be recorded. Rust wgpu-core's
// CommandEncoderStatus::record_with does the same (EncoderStateError::Locked).
// WebGPU spec: "validate the encoder state".
func (e *CoreCommandEncoder) RequireUnlocked(operation string) bool {
	e.mu.Lock()
	defer e.unlockAndDispatch()
	if e.Status() != CommandEncoderStatusLocked {
		return true
	}
	e.setError(e.statusError(operation))
	return false
}

// recordingLocked returns the HAL encoder with an open recording, beginning
// one if a render pass closed the previous recording (Rust
// InnerCommandEncoder::open). Caller must hold e.mu.
func (e *CoreCommandEncoder) recordingLocked(guard SnatchGuard) (hal.CommandEncoder, error) {
	halEncoder := e.raw.Get(guard)
	if halEncoder == nil {
		return nil, ErrResourceDestroyed
	}
	if e.halOpen {
		return *halEncoder, nil
	}
	if status := e.Status(); status != CommandEncoderStatusRecording && status != CommandEncoderStatusLocked {
		return nil, e.statusError("record")
	}
	if err := (*halEncoder).BeginEncoding(e.label); err != nil {
		e.setError(err)
		return nil, err
	}
	e.halOpen = true
	e.cbListOpen = true
	e.cbDirty = false
	return *halEncoder, nil
}

// closeRecordingLocked ends the open recording, if any, and appends it to the
// command buffer list. Caller must hold e.mu.
func (e *CoreCommandEncoder) closeRecordingLocked(halEncoder hal.CommandEncoder) error {
	if !e.halOpen {
		return nil
	}
	cmdBuffer, err := halEncoder.EndEncoding()
	if err != nil {
		return err
	}
	e.cbList = append(e.cbList, cmdBuffer)
	e.halOpen = false
	e.cbListOpen = false
	e.cbDirty = false
	return nil
}

// DiscardHAL discards the open recording, if any, and returns the command
// buffers already closed by render pass splits, for an encoder that will not
// be submitted (DiscardEncoding, or after Finish failed). The caller passes
// them to the HAL encoder's ResetAll so the encoder reclaims them. The encoder
// must not be used afterwards.
func (e *CoreCommandEncoder) DiscardHAL() []hal.CommandBuffer {
	e.mu.Lock()
	defer e.mu.Unlock()
	guard := e.device.snatchLock.Read()
	defer guard.Release()
	if halEncoder := e.raw.Get(guard); halEncoder != nil && e.halOpen {
		(*halEncoder).DiscardEncoding()
	}
	e.halOpen = false
	e.cbListOpen = false
	list := e.cbList
	e.cbList = nil
	return list
}

// Status returns the current encoder status.
func (e *CoreCommandEncoder) Status() CommandEncoderStatus {
	return CommandEncoderStatus(e.status.Load())
}

// Label returns the encoder's debug label.
func (e *CoreCommandEncoder) Label() string {
	return e.label
}

// Device returns the parent device.
func (e *CoreCommandEncoder) Device() *Device {
	return e.device
}

// Mutable returns the mutable encoding state. This is exposed for testing
// and for advanced usage where the buffer/texture scopes need to be accessed
// directly (e.g., by the public API layer for bind group tracking).
func (e *CoreCommandEncoder) Mutable() *CommandBufferMutable {
	return e.mutable
}

// TextureScope returns the command buffer's texture tracker (first and last
// usage of every texture, see CommandBufferMutable.textureTracker). Returns
// nil if mutable is nil.
func (m *CommandBufferMutable) TextureScope() *track.EncoderTextureTracker {
	if m == nil {
		return nil
	}
	return m.textureTracker
}

// BufferScope returns the command buffer's buffer tracker. Returns nil if
// mutable is nil.
func (m *CommandBufferMutable) BufferScope() *track.EncoderBufferTracker {
	if m == nil {
		return nil
	}
	return m.bufferTracker
}

// Error returns the error that caused the Error state, or nil.
func (e *CoreCommandEncoder) Error() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.error
}

// BeginRenderPass begins a render pass.
//
// The encoder must be in the Recording state.
// After this call, the encoder transitions to the Locked state.
//
// Returns the render pass encoder and nil on success.
// Returns nil and an error if the encoder is not in Recording state.
func (e *CoreCommandEncoder) BeginRenderPass(desc *RenderPassDescriptor) (*CoreRenderPassEncoder, error) {
	e.mu.Lock()
	defer e.unlockAndDispatch()

	if e.Status() != CommandEncoderStatusRecording {
		return nil, e.statusError("begin render pass")
	}

	// Validate descriptor
	if desc == nil {
		err := fmt.Errorf("render pass descriptor is nil")
		e.setError(err)
		return nil, err
	}

	// Validate MRT rules: attachment count, sample count consistency,
	// dimension consistency. This produces the RenderPassContext used
	// for draw-time pipeline compatibility checks.
	passCtx, valErr := ValidateRenderPassDescriptor(desc, e.device.Limits)
	if valErr != nil {
		e.setError(valErr)
		return nil, valErr
	}
	if tw := desc.TimestampWrites; tw != nil {
		if err := ValidatePassTimestampWrites(e.device, tw.QuerySet,
			tw.BeginningOfPassWriteIndex, tw.EndOfPassWriteIndex, "BeginRenderPass"); err != nil {
			e.setError(err)
			return nil, err
		}
	}

	// The pass is one usage scope: validate its attachments against each
	// other before anything is recorded. Usages by earlier commands of this
	// encoder belong to other usage scopes and never conflict with the pass.
	attachments, scopeErr := buildRenderPassAttachmentScope(desc)
	if scopeErr != nil {
		e.setError(scopeErr)
		return nil, scopeErr
	}

	// Convert to HAL descriptor
	halDesc := e.convertRenderPassDescriptor(desc)

	// Get HAL encoder
	guard := e.device.snatchLock.Read()
	defer guard.Release()

	halEncoder := e.raw.Get(guard)
	if halEncoder == nil {
		err := ErrResourceDestroyed
		e.setError(err)
		return nil, err
	}

	// Give the pass a recording of its own when earlier commands share the
	// current one, so the barriers for resources bound inside the pass can
	// go into a transit command buffer placed before it (see EndRenderPass).
	//
	// Reference: wgpu-core command/render.rs (encoder.close_if_open +
	// encoder.open_pass before the pass is recorded)
	if e.multiRecording && e.cbDirty {
		if err := e.closeRecordingLocked(*halEncoder); err != nil {
			e.setError(err)
			return nil, err
		}
	}
	raw, err := e.recordingLocked(guard)
	if err != nil {
		return nil, err
	}

	// Transition attachments from their state after earlier commands of this
	// encoder (e.g. CopyDst after an upload) into their pass state. Must be
	// recorded before the HAL pass begins.
	e.transitionRenderPassAttachments(raw, attachments, guard)

	// Begin HAL render pass
	halPass := raw.BeginRenderPass(halDesc)
	e.cbDirty = true

	// Transition to locked state
	e.status.Store(int32(CommandEncoderStatusLocked))

	pass := &CoreRenderPassEncoder{
		raw:         halPass,
		encoder:     e,
		device:      e.device,
		label:       desc.Label,
		passContext: passCtx,
		scope:       newRenderPassUsageScope(attachments),
	}
	e.mutable.activePass = pass

	return pass, nil
}

// EndRenderPass ends the current render pass.
//
// The encoder must be in the Locked state with an active render pass.
// After this call, the encoder transitions back to the Recording state.
//
// This is called internally by CoreRenderPassEncoder.End().
func (e *CoreCommandEncoder) EndRenderPass(pass *CoreRenderPassEncoder) error {
	e.mu.Lock()
	defer e.unlockAndDispatch()

	if e.Status() != CommandEncoderStatusLocked {
		return e.statusError("end render pass")
	}
	if e.mutable.activePass != pass {
		return fmt.Errorf("wrong pass being ended")
	}

	// End HAL render pass (already called by CoreRenderPassEncoder.End())

	// Apply the pass's usage scope (attachments, vertex/index buffers, bind
	// group resources) to the command buffer trackers and record the
	// resulting barriers ahead of the pass.
	if err := e.transitionRenderPassScopeLocked(pass); err != nil {
		e.setError(err)
		return err
	}

	// Return to recording state
	e.status.Store(int32(CommandEncoderStatusRecording))
	e.mutable.activePass = nil

	return nil
}

// BeginComputePass begins a compute pass.
//
// The encoder must be in the Recording state.
// After this call, the encoder transitions to the Locked state.
//
// Returns the compute pass encoder and nil on success.
// Returns nil and an error if the encoder is not in Recording state.
func (e *CoreCommandEncoder) BeginComputePass(desc *CoreComputePassDescriptor) (*CoreComputePassEncoder, error) {
	e.mu.Lock()
	defer e.unlockAndDispatch()

	if e.Status() != CommandEncoderStatusRecording {
		return nil, e.statusError("begin compute pass")
	}

	var writes *CoreComputePassTimestampWrites
	if desc != nil {
		writes = desc.TimestampWrites
	}
	if writes != nil {
		if err := ValidatePassTimestampWrites(e.device, writes.QuerySet,
			writes.BeginningOfPassWriteIndex, writes.EndOfPassWriteIndex, "BeginComputePass"); err != nil {
			e.setError(err)
			return nil, err
		}
	}

	// Get HAL encoder
	guard := e.device.snatchLock.Read()
	defer guard.Release()

	halEncoder, err := e.recordingLocked(guard)
	if err != nil {
		e.setError(err)
		return nil, err
	}

	// Convert to HAL descriptor
	halDesc := &hal.ComputePassDescriptor{}
	if desc != nil {
		halDesc.Label = desc.Label
	}
	if writes != nil {
		raw := writes.QuerySet.Raw(guard)
		if raw == nil {
			err := ErrResourceDestroyed
			e.setError(err)
			return nil, err
		}
		halDesc.TimestampWrites = &hal.ComputePassTimestampWrites{
			QuerySet:                  raw,
			BeginningOfPassWriteIndex: writes.BeginningOfPassWriteIndex,
			EndOfPassWriteIndex:       writes.EndOfPassWriteIndex,
		}
	}

	// Begin HAL compute pass
	halPass := halEncoder.BeginComputePass(halDesc)
	e.cbDirty = true

	// Transition to locked state
	e.status.Store(int32(CommandEncoderStatusLocked))

	pass := &CoreComputePassEncoder{
		raw:           halPass,
		encoder:       e,
		device:        e.device,
		dispatchScope: newPassUsageScope(),
	}
	e.mutable.activePass = pass

	return pass, nil
}

// EndComputePass ends the current compute pass.
//
// The encoder must be in the Locked state with an active compute pass.
// After this call, the encoder transitions back to the Recording state.
//
// This is called internally by CoreComputePassEncoder.End().
func (e *CoreCommandEncoder) EndComputePass(pass *CoreComputePassEncoder) error {
	e.mu.Lock()
	defer e.mu.Unlock()

	if e.Status() != CommandEncoderStatusLocked {
		return e.statusError("end compute pass")
	}
	if e.mutable.activePass != pass {
		return fmt.Errorf("wrong pass being ended")
	}

	// End HAL compute pass (already called by CoreComputePassEncoder.End())

	// Return to recording state
	e.status.Store(int32(CommandEncoderStatusRecording))
	e.mutable.activePass = nil

	return nil
}

// Finish completes encoding and returns a command buffer.
//
// The encoder must be in the Recording state (not in a pass).
// After this call, the encoder transitions to the Finished state.
//
// If multiple command buffers were accumulated via OpenPass/CloseCB/
// CloseAndSwap/CloseAndPushFront, the current open recording (if any)
// is closed first via CloseIfOpen, and ALL accumulated CBs are included
// in the returned CoreCommandBuffer. If no multi-CB passes were used,
// the encoder ends the single recording and returns a single CB (backward
// compatible).
//
// Returns the command buffer and nil on success.
// Returns nil and an error if the encoder is not in Recording state.
func (e *CoreCommandEncoder) Finish() (*CoreCommandBuffer, error) {
	e.mu.Lock()
	defer e.unlockAndDispatch()

	if e.Status() != CommandEncoderStatusRecording {
		return nil, e.statusError("finish")
	}

	// Get HAL encoder
	guard := e.device.snatchLock.Read()
	defer guard.Release()

	halEncoder := e.raw.Get(guard)
	if halEncoder == nil {
		return nil, ErrResourceDestroyed
	}

	// Multi-CB path: close any open recording and collect all CBs.
	if len(e.cbList) > 0 || e.cbListOpen {
		if err := e.closeIfOpenLocked(*halEncoder); err != nil {
			e.setError(err)
			return nil, err
		}

		e.status.Store(int32(CommandEncoderStatusFinished))
		untrackResource(uintptr(unsafe.Pointer(e))) //nolint:gosec // debug tracking uses pointer as unique ID

		cb := &CoreCommandBuffer{
			device:     e.device,
			mutable:    e.mutable,
			label:      e.label,
			halBuffers: e.cbList,
		}
		// Set raw to the first CB for backward compatibility with Raw().
		if len(e.cbList) > 0 {
			cb.raw = e.cbList[0]
		}
		e.cbList = nil
		// The command buffer owns the trackers now. Dropping the encoder's
		// reference keeps a retained finished encoder from pinning them; a
		// finished encoder cannot record again (every path checks its status).
		e.mutable = nil
		return cb, nil
	}

	// Single-CB path (backward compatible): end the one recording.
	if !e.halOpen {
		return nil, fmt.Errorf("core: finish: the encoder has no open recording")
	}
	halCmdBuffer, err := (*halEncoder).EndEncoding()
	if err != nil {
		e.setError(err)
		return nil, err
	}

	// Transition to finished
	e.status.Store(int32(CommandEncoderStatusFinished))

	untrackResource(uintptr(unsafe.Pointer(e))) //nolint:gosec // debug tracking uses pointer as unique ID

	cb := &CoreCommandBuffer{
		raw:     halCmdBuffer,
		single:  [1]hal.CommandBuffer{halCmdBuffer},
		device:  e.device,
		mutable: e.mutable,
		label:   e.label,
	}
	// The command buffer owns the trackers now; see the multi-CB path above.
	e.mutable = nil
	return cb, nil
}

// =============================================================================
// Multi-CB Encoder Methods (Rust InnerCommandEncoder parity)
// =============================================================================

// OpenPass starts recording a new command buffer for a render or compute pass.
// If a recording is already open, it is closed first (CloseIfOpen pattern).
// The label is passed to HAL BeginEncoding.
//
// This enables the multi-CB pattern where barrier CBs are inserted before/after
// render pass CBs within the same encoder, all submitted together.
//
// The encoder must be in the Recording state (not in a pass or finished).
//
// Reference: Rust wgpu-core InnerCommandEncoder::open_pass (command/mod.rs:711-723)
func (e *CoreCommandEncoder) OpenPass(label string) error {
	e.mu.Lock()
	defer e.unlockAndDispatch()

	if e.Status() != CommandEncoderStatusRecording {
		return e.statusError("open pass")
	}

	guard := e.device.snatchLock.Read()
	defer guard.Release()

	halEncoder := e.raw.Get(guard)
	if halEncoder == nil {
		return ErrResourceDestroyed
	}

	// Close any open recording before starting a new one.
	if err := e.closeIfOpenLocked(*halEncoder); err != nil {
		e.setError(err)
		return err
	}

	// Begin recording a new command buffer.
	e.cbListOpen = true
	e.halOpen = true
	if err := (*halEncoder).BeginEncoding(label); err != nil {
		e.cbListOpen = false
		e.halOpen = false
		e.setError(err)
		return err
	}

	return nil
}

// CloseCB ends the current command buffer recording and pushes it to the
// end of the CB list. The HAL encoder transitions to the closed state.
//
// The encoder must have an open recording (cbListOpen == true).
//
// Reference: Rust wgpu-core InnerCommandEncoder::close (command/mod.rs:641-650)
func (e *CoreCommandEncoder) CloseCB() error {
	e.mu.Lock()
	defer e.unlockAndDispatch()

	if !e.cbListOpen {
		return fmt.Errorf("core: CloseCB: no command buffer is currently open")
	}

	guard := e.device.snatchLock.Read()
	defer guard.Release()

	halEncoder := e.raw.Get(guard)
	if halEncoder == nil {
		return ErrResourceDestroyed
	}

	halCmdBuffer, err := (*halEncoder).EndEncoding()
	if err != nil {
		e.setError(err)
		return err
	}

	e.cbList = append(e.cbList, halCmdBuffer)
	e.cbListOpen = false
	e.halOpen = false
	return nil
}

// CloseAndSwap ends the current CB and inserts it BEFORE the last element
// in the CB list. This is used for inserting barrier CBs before render pass
// CBs: the render pass CB is already at the end of the list, and the barrier
// CB needs to go right before it.
//
// The encoder must have an open recording AND at least one CB already in the list.
//
// Reference: Rust wgpu-core InnerCommandEncoder::close_and_swap (command/mod.rs:599-607)
func (e *CoreCommandEncoder) CloseAndSwap() error {
	e.mu.Lock()
	defer e.unlockAndDispatch()

	if !e.cbListOpen {
		return fmt.Errorf("core: CloseAndSwap: no command buffer is currently open")
	}
	if len(e.cbList) == 0 {
		return fmt.Errorf("core: CloseAndSwap: CB list is empty, need at least one CB to swap before")
	}

	guard := e.device.snatchLock.Read()
	defer guard.Release()

	halEncoder := e.raw.Get(guard)
	if halEncoder == nil {
		return ErrResourceDestroyed
	}

	halCmdBuffer, err := (*halEncoder).EndEncoding()
	if err != nil {
		e.setError(err)
		return err
	}

	// Insert before the last element: [A, B, C] -> [A, B, NEW, C]
	// Matches Rust: self.list.insert(self.list.len() - 1, new)
	insertPos := len(e.cbList) - 1
	e.cbList = append(e.cbList, nil)                   // grow by one
	copy(e.cbList[insertPos+1:], e.cbList[insertPos:]) // shift last element right
	e.cbList[insertPos] = halCmdBuffer

	e.cbListOpen = false
	e.halOpen = false
	return nil
}

// CloseAndPushFront ends the current CB and inserts it at position 0 in the
// CB list. This is used for submit-time device tracker barriers that must
// execute before all other commands in the submission.
//
// The encoder must have an open recording.
//
// Reference: Rust wgpu-core InnerCommandEncoder::close_and_push_front (command/mod.rs:620-628)
func (e *CoreCommandEncoder) CloseAndPushFront() error {
	e.mu.Lock()
	defer e.unlockAndDispatch()

	if !e.cbListOpen {
		return fmt.Errorf("core: CloseAndPushFront: no command buffer is currently open")
	}

	guard := e.device.snatchLock.Read()
	defer guard.Release()

	halEncoder := e.raw.Get(guard)
	if halEncoder == nil {
		return ErrResourceDestroyed
	}

	halCmdBuffer, err := (*halEncoder).EndEncoding()
	if err != nil {
		e.setError(err)
		return err
	}

	// Insert at position 0: [A, B] -> [NEW, A, B]
	// Matches Rust: self.list.insert(0, new)
	e.cbList = append([]hal.CommandBuffer{halCmdBuffer}, e.cbList...)

	e.cbListOpen = false
	e.halOpen = false
	return nil
}

// CloseIfOpen closes the current CB if one is being recorded, appending it
// to the end of the CB list. If no recording is open, this is a no-op.
//
// This is safe to call at any time and is used by Finish() to finalize
// any open recording before returning the accumulated CB list.
//
// Reference: Rust wgpu-core InnerCommandEncoder::close_if_open (command/mod.rs:662-671)
func (e *CoreCommandEncoder) CloseIfOpen() error {
	e.mu.Lock()
	defer e.mu.Unlock()

	guard := e.device.snatchLock.Read()
	defer guard.Release()

	halEncoder := e.raw.Get(guard)
	if halEncoder == nil {
		if e.cbListOpen {
			return ErrResourceDestroyed
		}
		return nil
	}

	return e.closeIfOpenLocked(*halEncoder)
}

// closeIfOpenLocked is the lock-free inner implementation of CloseIfOpen.
// Caller must hold e.mu and provide a valid HAL encoder.
func (e *CoreCommandEncoder) closeIfOpenLocked(halEncoder hal.CommandEncoder) error {
	if !e.cbListOpen {
		return nil
	}

	halCmdBuffer, err := halEncoder.EndEncoding()
	if err != nil {
		return err
	}

	e.cbList = append(e.cbList, halCmdBuffer)
	e.cbListOpen = false
	e.halOpen = false
	return nil
}

// CBListLen returns the number of command buffers accumulated so far.
// This is useful for testing and debugging.
func (e *CoreCommandEncoder) CBListLen() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return len(e.cbList)
}

// IsCBOpen returns whether a command buffer is currently being recorded
// in the multi-CB path. This is useful for testing.
func (e *CoreCommandEncoder) IsCBOpen() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.cbListOpen
}

// MarkConsumed marks the encoder as consumed after submission.
//
// This is called by the queue after successful submission.
func (e *CoreCommandEncoder) MarkConsumed() {
	e.status.Store(int32(CommandEncoderStatusConsumed))
}

// SetError records a deferred error on this encoder.
//
// The error transitions the encoder to the Error state and will be returned
// by Finish(). This implements the WebGPU deferred error pattern where
// encoding-phase errors are collected and surfaced at Finish() time.
func (e *CoreCommandEncoder) SetError(err error) {
	e.mu.Lock()
	defer e.unlockAndDispatch()
	e.setError(err)
}

// unlockAndDispatch releases the encoder lock and then delivers the device
// callbacks the recording reported, with no encoder lock held (C4). It is the
// deferred counterpart of `defer e.mu.Unlock()` on every entry point that can
// reach setError: registered FIRST, so it runs AFTER any later-registered
// snatch-guard release — the callback never runs under e.mu or a core lock. A
// lost callback may re-enter read-only device accessors (LostInfo, Features),
// which is exactly what invoking it under this lock would forbid.
func (e *CoreCommandEncoder) unlockAndDispatch() {
	e.mu.Unlock()
	e.dispatchPending()
}

// dispatchPending delivers the device callbacks queued while the encoder
// recorded. Nil-safe: an encoder built without a device (tests) has nothing to
// deliver.
func (e *CoreCommandEncoder) dispatchPending() {
	if e == nil || e.device == nil {
		return
	}
	e.device.DispatchPending()
}

// setError transitions to error state. Caller must hold e.mu.
func (e *CoreCommandEncoder) setError(err error) {
	e.error = err
	e.status.Store(int32(CommandEncoderStatusError))
	// Report the deferred error to the device's error scope sink
	// (error-scope reshape, stage A2): the operation fails NOW while recording,
	// even though the error is surfaced by Finish later. The scope manager keeps
	// the first matching error per open scope; errors raised outside any scope
	// stay uncaptured by design.
	if e.device != nil {
		e.device.reportError(deferredEncoderErrorFilter(err), err.Error())
	}
}

// deferredEncoderErrorFilter classifies an encoding error for the device's
// error scope sink. Almost every encoding error is a validation error. A HAL
// command-buffer budget exhaustion is internal-class: the device is healthy,
// only this encoder ran out of its backend's budget, and submitting or
// dropping the encoder frees it (P1-MTL-008, issue #428). The device-lost
// idiom is a separate, deliberate classification and is never borrowed here.
func deferredEncoderErrorFilter(err error) ErrorFilter {
	if errors.Is(err, hal.ErrCommandBufferBudget) {
		return ErrorFilterInternal
	}
	return ErrorFilterValidation
}

// statusError returns an error for invalid status.
// When the encoder is in the Error state, the deferred error is attached
// as the Cause so that errors.Is/errors.As work through the chain.
func (e *CoreCommandEncoder) statusError(operation string) error {
	ese := &EncoderStateError{
		Operation: operation,
		Status:    e.Status(),
	}
	if e.Status() == CommandEncoderStatusError {
		ese.Cause = e.error
	}
	return ese
}

// copyDepthSlice returns a copy of a color attachment's depth slice, so the
// HAL descriptor does not alias memory the caller may reuse after
// BeginRenderPass returns. nil stays nil; every other value, 0xFFFFFFFF
// included, is kept as given.
func copyDepthSlice(slice *uint32) *uint32 {
	if slice == nil {
		return nil
	}
	v := *slice
	return &v
}

// convertRenderPassDescriptor converts a core descriptor to HAL descriptor.
func (e *CoreCommandEncoder) convertRenderPassDescriptor(desc *RenderPassDescriptor) *hal.RenderPassDescriptor {
	halDesc := &hal.RenderPassDescriptor{
		Label: desc.Label,
	}

	// Convert color attachments
	for _, ca := range desc.ColorAttachments {
		halCA := hal.RenderPassColorAttachment{
			LoadOp:     ca.LoadOp,
			StoreOp:    ca.StoreOp,
			ClearValue: ca.ClearValue,
			DepthSlice: copyDepthSlice(ca.DepthSlice),
		}
		if ca.View != nil {
			halCA.View = ca.View.HAL
		}
		if ca.ResolveTarget != nil {
			halCA.ResolveTarget = ca.ResolveTarget.HAL
		}
		halDesc.ColorAttachments = append(halDesc.ColorAttachments, halCA)
	}

	// Convert depth/stencil attachment if present
	if desc.DepthStencilAttachment != nil {
		halDS := &hal.RenderPassDepthStencilAttachment{
			DepthLoadOp:       desc.DepthStencilAttachment.DepthLoadOp,
			DepthStoreOp:      desc.DepthStencilAttachment.DepthStoreOp,
			DepthClearValue:   desc.DepthStencilAttachment.DepthClearValue,
			DepthReadOnly:     desc.DepthStencilAttachment.DepthReadOnly,
			StencilLoadOp:     desc.DepthStencilAttachment.StencilLoadOp,
			StencilStoreOp:    desc.DepthStencilAttachment.StencilStoreOp,
			StencilClearValue: desc.DepthStencilAttachment.StencilClearValue,
			StencilReadOnly:   desc.DepthStencilAttachment.StencilReadOnly,
		}
		// A read-only aspect has no load or store op in WebGPU: the pass
		// keeps its contents. The HAL gets Load and Store for it; without
		// them the backends saw a zero (undefined) load op and discarded
		// the depth (P1-DX12-056).
		//
		// Reference: Rust wgpu-core command/render.rs ResolvedPassChannel
		// (ReadOnly => LoadOp::Load, StoreOp::Store).
		if halDS.DepthReadOnly {
			halDS.DepthLoadOp, halDS.DepthStoreOp = gputypes.LoadOpLoad, gputypes.StoreOpStore
		}
		if halDS.StencilReadOnly {
			halDS.StencilLoadOp, halDS.StencilStoreOp = gputypes.LoadOpLoad, gputypes.StoreOpStore
		}
		if desc.DepthStencilAttachment.View != nil {
			halDS.View = desc.DepthStencilAttachment.View.HAL
		}
		halDesc.DepthStencilAttachment = halDS
	}

	if writes := desc.TimestampWrites; writes != nil && writes.QuerySet != nil {
		guard := e.device.snatchLock.Read()
		raw := writes.QuerySet.Raw(guard)
		guard.Release()
		if raw != nil {
			halDesc.TimestampWrites = &hal.RenderPassTimestampWrites{
				QuerySet:                  raw,
				BeginningOfPassWriteIndex: writes.BeginningOfPassWriteIndex,
				EndOfPassWriteIndex:       writes.EndOfPassWriteIndex,
			}
		}
	}

	return halDesc
}

// renderPassAttachmentScope is the texture part of one render pass's usage
// scope, built from the pass attachments, plus the attachment views by
// tracker index so transitions can be resolved to HAL textures.
type renderPassAttachmentScope struct {
	scope *track.TextureUsageScope

	// views holds the first attachment view of each texture, in attachment
	// order. A pass has a few attachments, so a list searched in order beats
	// a map; it starts in viewsBuf and grows past it only for passes with
	// many attachments.
	views    []renderPassAttachmentView
	viewsBuf [4]renderPassAttachmentView

	// resolveView is the descriptor's ResolveAttachmentTexture, nil for
	// the views' parent textures.
	resolveView func(view *TextureView) hal.Texture
}

// renderPassAttachmentView is an attachment view and the tracker index of its
// texture.
type renderPassAttachmentView struct {
	index track.TrackerIndex
	view  *TextureView
}

// buildRenderPassAttachmentScope builds the usage scope of a render pass from
// its attachments: color attachments and resolve targets as COLOR_TARGET,
// the depth/stencil attachment as DEPTH_STENCIL_WRITE (or _READ when both
// aspects are read-only).
//
// A render pass is ONE usage scope: incompatible usages of the same texture
// inside this pass (for example the same texture as color and depth/stencil
// attachment) are a validation error. Usages by earlier commands of the
// encoder are a different usage scope and are not checked here.
//
// Reference: wgpu-core command/render.rs RenderPassInfo::start
// (scope.textures.merge_single for each attachment)
func buildRenderPassAttachmentScope(desc *RenderPassDescriptor) (*renderPassAttachmentScope, error) {
	pass := &renderPassAttachmentScope{
		scope:       track.NewTextureUsageScope(),
		resolveView: desc.ResolveAttachmentTexture,
	}
	pass.views = pass.viewsBuf[:0]
	for i := range desc.ColorAttachments {
		ca := &desc.ColorAttachments[i]
		if err := pass.add(ca.View, track.TextureUsesColorTarget); err != nil {
			return nil, fmt.Errorf("color attachment %d: %w", i, err)
		}
		if err := pass.add(ca.ResolveTarget, track.TextureUsesColorTarget); err != nil {
			return nil, fmt.Errorf("resolve target %d: %w", i, err)
		}
	}
	if ds := desc.DepthStencilAttachment; ds != nil {
		if err := pass.add(ds.View, depthStencilUsage(ds)); err != nil {
			return nil, fmt.Errorf("depth/stencil attachment: %w", err)
		}
	}
	return pass, nil
}

// add merges one attachment view into the pass scope. Views without a parent
// texture or without a valid tracker index are not tracked.
func (p *renderPassAttachmentScope) add(view *TextureView, usage track.TextureUses) error {
	if view == nil || view.Parent == nil {
		return nil
	}
	td := view.Parent.TrackingData()
	if td == nil || !td.Index().IsValid() {
		return nil
	}
	subresources := view.Parent.Subresources(view.BaseMipLevel, view.MipLevelCount, view.BaseArrayLayer, view.ArrayLayerCount)
	if err := p.scope.SetSubresourceUsage(td.Index(), subresources, usage); err != nil {
		return withTextureLabel(err, view.Parent)
	}
	if p.view(td.Index()) == nil {
		p.views = append(p.views, renderPassAttachmentView{index: td.Index(), view: view})
	}
	return nil
}

// view returns the attachment view of the texture of tracker index index, or
// nil if no attachment is a view of it.
func (p *renderPassAttachmentScope) view(index track.TrackerIndex) *TextureView {
	for i := range p.views {
		if p.views[i].index == index {
			return p.views[i].view
		}
	}
	return nil
}

// resolveTexture returns the HAL texture of the attachment of tracker index
// index, or nil if there is none or it is gone.
func (p *renderPassAttachmentScope) resolveTexture(index track.TrackerIndex, guard SnatchGuard) hal.Texture {
	view := p.view(index)
	if view == nil {
		return nil
	}
	return p.resolveViewTexture(view, guard)
}

// resolveViewTexture returns the HAL texture an attachment view renders
// into, or nil if it is gone.
func (p *renderPassAttachmentScope) resolveViewTexture(view *TextureView, guard SnatchGuard) hal.Texture {
	if p.resolveView != nil {
		return p.resolveView(view)
	}
	return view.Parent.Raw(guard)
}

// transitionRenderPassAttachments applies the pass's attachment scope to the
// command buffer tracker and records the resulting transitions on the HAL
// encoder. It must run before the HAL render pass begins: barriers cannot be
// recorded inside a render pass.
//
// Reference: wgpu-core command/render.rs (pass scope merged into the command
// buffer tracker, barriers recorded ahead of the pass)
func (e *CoreCommandEncoder) transitionRenderPassAttachments(
	halEncoder hal.CommandEncoder,
	pass *renderPassAttachmentScope,
	guard SnatchGuard,
) {
	if e.mutable == nil || e.mutable.textureTracker == nil {
		return
	}
	transitions := e.mutable.textureTracker.SetFromScope(pass.scope)
	if len(transitions) == 0 {
		return
	}
	barriers := make([]hal.TextureBarrier, 0, len(transitions))
	for _, transition := range transitions {
		halTexture := pass.resolveTexture(transition.Index, guard)
		if halTexture == nil {
			continue
		}
		barriers = append(barriers, transition.IntoHAL(halTexture))
	}
	if len(barriers) > 0 {
		halEncoder.TransitionTextures(barriers)
	}
}

// depthStencilUsage returns the appropriate texture usage for a depth/stencil
// attachment. When both depth and stencil aspects are read-only, it returns
// DEPTH_STENCIL_READ; otherwise DEPTH_STENCIL_WRITE.
//
// Reference: Rust wgpu-core command/render.rs depth stencil usage selection
func depthStencilUsage(ds *RenderPassDepthStencilAttachment) track.TextureUses {
	if ds.DepthReadOnly && ds.StencilReadOnly {
		return track.TextureUsesDepthStencilRead
	}
	return track.TextureUsesDepthStencilWrite
}

// RecordTextureTransition records a texture barrier the caller has already
// encoded explicitly on the HAL encoder (public CommandEncoder.
// TransitionTextures) over every subresource of texture; see
// RecordTextureSubresourceTransition.
func (e *CoreCommandEncoder) RecordTextureTransition(texture *Texture, oldUsage, newUsage gputypes.TextureUsage) {
	e.RecordTextureSubresourceTransition(texture, hal.TextureRange{}, oldUsage, newUsage)
}

// RecordTextureSubresourceTransition records a texture barrier the caller
// has already encoded explicitly on the HAL encoder (public CommandEncoder.
// TransitionTextures) over the subresources of subresources. The command
// buffer tracker adopts newUsage as their current state, so later commands
// transition from the state the explicit barrier left them in instead of
// repeating that barrier. For each of them used for the first time in the
// command buffer, oldUsage is the state the command buffer expects on entry
// (its start state).
//
// Textures without valid tracking data are skipped.
//
// Reference: wgpu-core command/transition_resources.rs (explicit transitions
// go through the command buffer tracker)
func (e *CoreCommandEncoder) RecordTextureSubresourceTransition(texture *Texture, subresources hal.TextureRange, oldUsage, newUsage gputypes.TextureUsage) {
	if e.mutable == nil || e.mutable.textureTracker == nil || texture == nil {
		return
	}
	td := texture.TrackingData()
	if td == nil || !td.Index().IsValid() {
		return
	}
	depthStencil := texture.Format().IsDepthStencil()
	selector := texture.Subresources(subresources.BaseMipLevel, subresources.MipLevelCount,
		subresources.BaseArrayLayer, subresources.ArrayLayerCount)
	e.mutable.textureTracker.RecordSubresourceTransition(td.Index(), selector,
		track.TextureUsesFromUsage(oldUsage, depthStencil),
		track.TextureUsesFromUsage(newUsage, depthStencil))
}

// =============================================================================
// Core Render Pass Encoder
// =============================================================================

// RenderPassDescriptor describes a render pass.
type RenderPassDescriptor struct {
	// Label is an optional debug name.
	Label string

	// ColorAttachments are the color render targets.
	ColorAttachments []RenderPassColorAttachment

	// DepthStencilAttachment is the depth/stencil target (optional).
	DepthStencilAttachment *RenderPassDepthStencilAttachment

	// TimestampWrites are timestamp queries to write at pass boundaries (optional).
	TimestampWrites *RenderPassTimestampWrites

	// ResolveAttachmentTexture returns the HAL texture an attachment view
	// renders into. It is used for the transitions recorded before the pass
	// begins (for example CopyDst -> ColorTarget when an earlier command of
	// the same encoder uploaded into the attachment). Optional: when nil,
	// the view parent's own HAL handle (Texture.Raw) is used. The public API
	// sets it because a borrowed surface texture shares one core Texture
	// across all swapchain images.
	ResolveAttachmentTexture func(view *TextureView) hal.Texture
}

// RenderPassColorAttachment describes a color attachment.
type RenderPassColorAttachment struct {
	// View is the texture view to render to.
	View *TextureView

	// ResolveTarget is the MSAA resolve target (optional).
	ResolveTarget *TextureView

	// DepthSlice is the slice of a 3D view to render to (WebGPU
	// GPURenderPassColorAttachment.depthSlice). Required for a 3D view, where
	// it must be less than the depth of the view's base mip level; must be nil
	// for any other view. Every non-nil value is validated, including
	// 0xFFFFFFFF (webgpu.h WGPU_DEPTH_SLICE_UNDEFINED): only nil means
	// undefined.
	DepthSlice *uint32

	// LoadOp specifies what to do at pass start.
	LoadOp gputypes.LoadOp

	// StoreOp specifies what to do at pass end.
	StoreOp gputypes.StoreOp

	// ClearValue is the clear color (used if LoadOp is Clear).
	ClearValue gputypes.Color
}

// RenderPassDepthStencilAttachment describes a depth/stencil attachment.
type RenderPassDepthStencilAttachment struct {
	// View is the texture view to use.
	View *TextureView

	// DepthLoadOp specifies what to do with depth at pass start.
	DepthLoadOp gputypes.LoadOp

	// DepthStoreOp specifies what to do with depth at pass end.
	DepthStoreOp gputypes.StoreOp

	// DepthClearValue is the depth clear value.
	DepthClearValue float32

	// DepthReadOnly makes the depth aspect read-only.
	DepthReadOnly bool

	// StencilLoadOp specifies what to do with stencil at pass start.
	StencilLoadOp gputypes.LoadOp

	// StencilStoreOp specifies what to do with stencil at pass end.
	StencilStoreOp gputypes.StoreOp

	// StencilClearValue is the stencil clear value.
	StencilClearValue uint32

	// StencilReadOnly makes the stencil aspect read-only.
	StencilReadOnly bool
}

// RenderPassTimestampWrites describes timestamp queries at render pass boundaries.
type RenderPassTimestampWrites struct {
	// QuerySet is the timestamp query set that receives the writes.
	QuerySet *QuerySet

	// BeginningOfPassWriteIndex is the query index to write at pass start.
	// If nil, no timestamp is written at the beginning of the pass.
	BeginningOfPassWriteIndex *uint32

	// EndOfPassWriteIndex is the query index to write at pass end.
	// If nil, no timestamp is written at the end of the pass.
	EndOfPassWriteIndex *uint32
}

// CoreRenderPassEncoder records render commands within a pass.
//
// This is the HAL-integrated render pass encoder that bridges core
// render commands to HAL render pass encoder.
type CoreRenderPassEncoder struct {
	// raw is the HAL render pass encoder.
	raw hal.RenderPassEncoder

	// encoder is the parent command encoder.
	encoder *CoreCommandEncoder

	// device is the parent device.
	device *Device

	// label is the render pass's debug label, from the descriptor. Validation
	// errors of pass commands carry it (Rust wgpu-core RenderPass::label).
	label string

	// pipeline is the currently bound render pipeline.
	pipeline *RenderPipeline

	// ended indicates whether End() has been called.
	ended bool

	// passContext stores the resolved attachment configuration of this
	// render pass. Used for draw-time validation: when SetPipeline is
	// called, the pipeline's passContext is checked against this to
	// ensure format and sample count compatibility.
	//
	// Matches Rust wgpu-core command/render.rs RenderPassInfo.context.
	passContext *RenderPassContext

	// scope is this render pass's usage scope: the attachments (merged at
	// BeginRenderPass), vertex and index buffers, and the resources of every
	// bind group set in the pass. Conflicts are validated inside the pass
	// only; on End the scope is applied to the command buffer's trackers.
	//
	// Reference: wgpu-core command/render.rs State.scope (UsageScope per pass)
	scope *passUsageScope
}

// RawPass returns the underlying HAL render pass encoder for direct HAL access.
func (p *CoreRenderPassEncoder) RawPass() hal.RenderPassEncoder {
	return p.raw
}

// PassContext returns the attachment formats and sample count of this render
// pass, or nil if they are unknown. A render bundle executed in the pass must
// match them (Rust wgpu-core command/render.rs execute_bundle).
func (p *CoreRenderPassEncoder) PassContext() *RenderPassContext {
	return p.passContext
}

// Device returns the parent device. The pass validation that needs the
// device's limits (SetBindGroup's dynamic-offset checks) reads them here, so
// the recorders never reach back through the public device wrapper.
func (p *CoreRenderPassEncoder) Device() *Device {
	return p.device
}

// recordBufferUsage records a buffer usage in this render pass's usage scope.
// Buffers without valid tracking data are skipped. Returns an error if the
// buffer already has an incompatible usage in this pass.
//
// Reference: wgpu-core command/render.rs (scope.buffers.merge_single)
func (p *CoreRenderPassEncoder) recordBufferUsage(buffer *Buffer, usage track.BufferUses) error {
	if p.scope == nil {
		return nil
	}
	return p.scope.addBuffer(buffer, usage)
}

// recordIndirectUsage records the INDIRECT usage of the argument (and count)
// buffers of an indirect draw in this pass's usage scope, so a buffer written
// earlier (for example by Queue.WriteBuffer) is transitioned before the pass.
// A conflict is recorded on the encoder.
//
// Reference: wgpu-core command/render.rs multi_draw_indirect
// (state.scope.buffers.merge_single(indirect_buffer, BufferUses::INDIRECT))
func (p *CoreRenderPassEncoder) recordIndirectUsage(op string, buffers ...*Buffer) {
	for _, buffer := range buffers {
		if err := p.recordBufferUsage(buffer, track.BufferUsesIndirect); err != nil {
			p.encoder.SetError(fmt.Errorf("%s: %w", op, err))
			return
		}
	}
}

// SetPipeline sets the render pipeline.
//
// Draw-time validation (WebGPU spec §10.3): the pipeline's fragment target
// count, formats, and sample count must match the current render pass's
// color attachments. If they do not match, a validation error is recorded
// on the parent command encoder.
//
// Matches Rust wgpu-core command/render.rs set_pipeline → context.check_compatible.
func (p *CoreRenderPassEncoder) SetPipeline(pipeline *RenderPipeline) {
	if p.ended {
		return
	}

	// Draw-time validation: pipeline pass context must be compatible
	// with the render pass context.
	if pipeline != nil && pipeline.PassContext() != nil && p.passContext != nil {
		if err := p.passContext.CheckCompatible(pipeline.PassContext(), pipeline.label); err != nil {
			p.encoder.SetError(fmt.Errorf("SetPipeline: %w", err))
			return
		}
	}

	p.pipeline = pipeline
	// Note: HAL SetPipeline pending (requires core.RenderPipeline with HAL).
	// if p.raw != nil && pipeline.Raw() != nil {
	//     p.raw.SetPipeline(pipeline.Raw())
	// }
}

// SetVertexBuffer sets a vertex buffer.
func (p *CoreRenderPassEncoder) SetVertexBuffer(slot uint32, buffer *Buffer, offset uint64) {
	if p.ended {
		return
	}
	// Record the usage in this pass's usage scope (vertex buffers are
	// read-only); it reaches the command buffer tracker on End.
	if buffer != nil {
		if err := p.recordBufferUsage(buffer, track.BufferUsesVertex); err != nil {
			p.encoder.SetError(fmt.Errorf("SetVertexBuffer slot %d: %w", slot, err))
		}
	}
	if p.raw != nil && buffer != nil {
		guard := p.device.snatchLock.Read()
		defer guard.Release()
		halBuffer := buffer.Raw(guard)
		if halBuffer != nil {
			p.raw.SetVertexBuffer(slot, halBuffer, offset)
		}
	}
}

// SetIndexBuffer sets the index buffer.
func (p *CoreRenderPassEncoder) SetIndexBuffer(buffer *Buffer, format gputypes.IndexFormat, offset uint64) {
	if p.ended {
		return
	}
	// Record the usage in this pass's usage scope (index buffers are
	// read-only); it reaches the command buffer tracker on End.
	if buffer != nil {
		if err := p.recordBufferUsage(buffer, track.BufferUsesIndex); err != nil {
			p.encoder.SetError(fmt.Errorf("SetIndexBuffer: %w", err))
		}
	}
	if p.raw != nil && buffer != nil {
		guard := p.device.snatchLock.Read()
		defer guard.Release()
		halBuffer := buffer.Raw(guard)
		if halBuffer != nil {
			p.raw.SetIndexBuffer(halBuffer, format, offset)
		}
	}
}

// SetViewport sets the viewport.
//
// The viewport is validated as the WebGPU spec requires
// (GPURenderPassEncoder.setViewport valid usage, spec/index.bs:13695-13708).
// An invalid viewport is not recorded: it puts the encoder into its deferred
// error state, which End and Finish report.
//
// Reference: wgpu-core command/render.rs:2986-3026 (set_viewport).
func (p *CoreRenderPassEncoder) SetViewport(vp gputypes.Viewport) {
	if p.ended {
		return
	}
	if err := validateViewport(vp, p.device.Limits.MaxTextureDimension2D, p.label); err != nil {
		p.encoder.SetError(fmt.Errorf("SetViewport: %w", err))
		return
	}
	if p.raw != nil {
		p.raw.SetViewport(vp)
	}
}

// SetScissorRect sets the scissor rectangle.
func (p *CoreRenderPassEncoder) SetScissorRect(rect gputypes.ScissorRect) {
	if p.ended {
		return
	}
	if p.raw != nil {
		p.raw.SetScissorRect(rect)
	}
}

// SetBlendConstant sets the blend constant color.
func (p *CoreRenderPassEncoder) SetBlendConstant(color *gputypes.Color) {
	if p.ended {
		return
	}
	if p.raw != nil {
		p.raw.SetBlendConstant(color)
	}
}

// SetStencilReference sets the stencil reference value.
func (p *CoreRenderPassEncoder) SetStencilReference(reference uint32) {
	if p.ended {
		return
	}
	if p.raw != nil {
		p.raw.SetStencilReference(reference)
	}
}

// Draw draws primitives.
func (p *CoreRenderPassEncoder) Draw(args gputypes.DrawArgs) {
	if p.ended {
		return
	}
	if p.raw != nil {
		p.raw.Draw(args)
	}
}

// DrawIndexed draws indexed primitives.
func (p *CoreRenderPassEncoder) DrawIndexed(args gputypes.DrawIndexedArgs) {
	if p.ended {
		return
	}
	if p.raw != nil {
		p.raw.DrawIndexed(args)
	}
}

// DrawIndirect draws primitives with GPU-generated parameters.
func (p *CoreRenderPassEncoder) DrawIndirect(buffer *Buffer, offset uint64) {
	p.MultiDrawIndirect(buffer, offset, 1)
}

func (p *CoreRenderPassEncoder) MultiDrawIndirect(buffer *Buffer, offset uint64, drawCount uint32) {
	if p.ended || drawCount == 0 {
		return
	}
	p.recordIndirectUsage("DrawIndirect", buffer)
	if p.raw != nil && buffer != nil {
		guard := p.device.snatchLock.Read()
		defer guard.Release()
		halBuffer := buffer.Raw(guard)
		if halBuffer != nil {
			p.raw.DrawIndirect(halBuffer, offset, drawCount)
		}
	}
}

// DrawIndexedIndirect draws one indexed primitive with GPU-generated parameters.
func (p *CoreRenderPassEncoder) DrawIndexedIndirect(buffer *Buffer, offset uint64) {
	p.MultiDrawIndexedIndirect(buffer, offset, 1)
}

// MultiDrawIndexedIndirect draws consecutive indexed primitives with
// GPU-generated parameters.
func (p *CoreRenderPassEncoder) MultiDrawIndexedIndirect(buffer *Buffer, offset uint64, drawCount uint32) {
	if p.ended || drawCount == 0 {
		return
	}
	p.recordIndirectUsage("DrawIndexedIndirect", buffer)
	if p.raw != nil && buffer != nil {
		guard := p.device.snatchLock.Read()
		defer guard.Release()
		halBuffer := buffer.Raw(guard)
		if halBuffer != nil {
			p.raw.DrawIndexedIndirect(halBuffer, offset, drawCount)
		}
	}
}

// DrawIndirectCount draws primitives with a GPU-provided draw count.
func (p *CoreRenderPassEncoder) DrawIndirectCount(
	indirectBuffer *Buffer, indirectOffset uint64,
	countBuffer *Buffer, countOffset uint64, maxDrawCount uint32,
) {
	p.forwardIndirectCount(indirectBuffer, countBuffer, indirectOffset, countOffset, maxDrawCount,
		func(halIndirect, halCount hal.Buffer, indirectOffset, countOffset uint64, maxDrawCount uint32) {
			p.raw.DrawIndirectCount(halIndirect, indirectOffset, halCount, countOffset, maxDrawCount)
		})
}

// DrawIndexedIndirectCount draws indexed primitives with a GPU-provided draw count.
func (p *CoreRenderPassEncoder) DrawIndexedIndirectCount(
	indirectBuffer *Buffer, indirectOffset uint64,
	countBuffer *Buffer, countOffset uint64, maxDrawCount uint32,
) {
	p.forwardIndirectCount(indirectBuffer, countBuffer, indirectOffset, countOffset, maxDrawCount,
		func(halIndirect, halCount hal.Buffer, indirectOffset, countOffset uint64, maxDrawCount uint32) {
			p.raw.DrawIndexedIndirectCount(halIndirect, indirectOffset, halCount, countOffset, maxDrawCount)
		})
}

// End ends the render pass.
func (p *CoreRenderPassEncoder) End() error {
	if p.ended {
		return nil
	}
	p.ended = true

	if p.raw != nil {
		p.raw.End()
	}

	return p.encoder.EndRenderPass(p)
}

// =============================================================================
// Core Compute Pass Encoder
// =============================================================================

// CoreComputePassDescriptor describes a compute pass for HAL-integrated API.
type CoreComputePassDescriptor struct {
	// Label is an optional debug name.
	Label string

	// TimestampWrites are the timestamp queries written at the pass
	// boundaries (optional; needs FeatureTimestampQuery).
	TimestampWrites *CoreComputePassTimestampWrites
}

// CoreComputePassTimestampWrites describes timestamp queries at compute pass
// boundaries.
type CoreComputePassTimestampWrites struct {
	// QuerySet is the timestamp query set that receives the writes.
	QuerySet *QuerySet

	// BeginningOfPassWriteIndex is the query index to write at pass start.
	// If nil, no timestamp is written at the beginning of the pass.
	BeginningOfPassWriteIndex *uint32

	// EndOfPassWriteIndex is the query index to write at pass end.
	// If nil, no timestamp is written at the end of the pass.
	EndOfPassWriteIndex *uint32
}

// CoreComputePassEncoder records compute commands within a pass.
//
// This is the HAL-integrated compute pass encoder that bridges core
// compute commands to HAL compute pass encoder.
type CoreComputePassEncoder struct {
	// raw is the HAL compute pass encoder.
	raw hal.ComputePassEncoder

	// encoder is the parent command encoder.
	encoder *CoreCommandEncoder

	// device is the parent device.
	device *Device

	// pipeline is the currently bound compute pipeline.
	pipeline *ComputePipeline

	// ended indicates whether End() has been called.
	ended bool

	// dispatchScope is the usage scope of the next dispatch, reused (cleared)
	// for every dispatch.
	//
	// Reference: wgpu-core command/compute.rs State.pass.scope
	dispatchScope *passUsageScope
}

// RawPass returns the underlying HAL compute pass encoder for direct HAL access.
func (p *CoreComputePassEncoder) RawPass() hal.ComputePassEncoder {
	return p.raw
}

// Device returns the parent device. The pass validation that needs the
// device's limits (the dispatch workgroup-count gate) and its indirect
// validation resources reads them here, so the recorders never reach back
// through the public device wrapper (the CoreRenderPassEncoder.Device
// precedent).
func (p *CoreComputePassEncoder) Device() *Device {
	return p.device
}

// ReplaceRawPass replaces the underlying HAL compute pass encoder.
// Used by indirect dispatch validation which ends/re-begins the HAL pass
// to insert barriers between the validation dispatch and the user dispatch.
// The caller is responsible for ensuring the old pass was properly ended.
func (p *CoreComputePassEncoder) ReplaceRawPass(newPass hal.ComputePassEncoder) {
	p.raw = newPass
}

// SetPipeline sets the compute pipeline.
func (p *CoreComputePassEncoder) SetPipeline(pipeline *ComputePipeline) {
	if p.ended {
		return
	}
	p.pipeline = pipeline
	// Note: HAL SetPipeline pending (requires core.ComputePipeline with HAL).
}

// Dispatch dispatches compute work.
func (p *CoreComputePassEncoder) Dispatch(x, y, z uint32) {
	if p.ended {
		return
	}
	if p.raw != nil {
		p.raw.Dispatch(x, y, z)
	}
}

// DispatchIndirect dispatches compute work with GPU-generated parameters.
func (p *CoreComputePassEncoder) DispatchIndirect(buffer *Buffer, offset uint64) {
	if p.ended {
		return
	}
	if p.raw != nil && buffer != nil {
		guard := p.device.snatchLock.Read()
		defer guard.Release()
		halBuffer := buffer.Raw(guard)
		if halBuffer != nil {
			p.raw.DispatchIndirect(halBuffer, offset)
		}
	}
}

// End ends the compute pass.
func (p *CoreComputePassEncoder) End() error {
	if p.ended {
		return nil
	}
	p.ended = true

	if p.raw != nil {
		p.raw.End()
	}

	return p.encoder.EndComputePass(p)
}

// =============================================================================
// Core Command Buffer
// =============================================================================

// CoreCommandBuffer is a finished command recording ready for submission.
//
// This is created by CoreCommandEncoder.Finish() and can be submitted
// to a queue for execution.
//
// A CoreCommandBuffer may contain multiple HAL command buffers when the
// encoder used multi-CB recording (OpenPass/CloseCB/CloseAndSwap/CloseAndPushFront).
// All CBs are submitted together in one HAL queue submit call.
//
// Reference: Rust wgpu-core BakedCommands.encoder.list (command/mod.rs:742-749)
type CoreCommandBuffer struct {
	// raw is the primary HAL command buffer (first in the list, or the only one).
	// Maintained for backward compatibility with Raw().
	raw hal.CommandBuffer

	// halBuffers holds all HAL command buffers when multi-CB recording was used.
	// nil for single-CB recording (common case). When non-nil, raw equals halBuffers[0].
	//
	// Reference: Rust wgpu-core InnerCommandEncoder.list (command/mod.rs:551)
	halBuffers []hal.CommandBuffer

	// single backs the list HalBufferList returns for single-CB recording, so
	// the common case returns a slice of it instead of allocating one per
	// call. Finish sets it together with raw; it is never written again.
	single [1]hal.CommandBuffer

	// device is the parent device.
	device *Device

	// mutable holds the resource tracking state from encoding.
	mutable *CommandBufferMutable

	// label is the debug label.
	label string
}

// Raw returns the primary underlying HAL command buffer.
// For multi-CB encoders, this returns the first CB in the list.
// Use HalBufferList() to get all CBs for submission.
func (cb *CoreCommandBuffer) Raw() hal.CommandBuffer {
	return cb.raw
}

// HalBufferList returns all HAL command buffers in submission order.
// For single-CB recording (the common case), this returns a single-element
// slice containing Raw(). For multi-CB recording, returns all accumulated CBs.
//
// This is used by Queue.Submit() to flatten multiple CBs from a single
// encoder into the combined submission list.
//
// The returned slice is shared with the command buffer, as the multi-CB list
// always was: callers must not modify it.
//
// Reference: Rust wgpu-core BakedCommands.encoder.list
func (cb *CoreCommandBuffer) HalBufferList() []hal.CommandBuffer {
	if len(cb.halBuffers) > 0 {
		return cb.halBuffers
	}
	if cb.raw == nil {
		return nil
	}
	if cb.single[0] != nil {
		return cb.single[:]
	}
	return []hal.CommandBuffer{cb.raw}
}

// Device returns the parent device.
func (cb *CoreCommandBuffer) Device() *Device {
	return cb.device
}

// Label returns the debug label.
func (cb *CoreCommandBuffer) Label() string {
	return cb.label
}

// TextureScope returns the command buffer's texture tracker: the first and
// the last usage of every texture the command buffer uses. At submit time it
// is merged into the device-level TextureTracker (DeviceTracker.
// MergeTextureScope), which emits barriers into the first usages and adopts
// the last usages.
//
// Returns nil if the command buffer has no tracker (e.g. ID-based API).
func (cb *CoreCommandBuffer) TextureScope() *track.EncoderTextureTracker {
	if cb.mutable == nil {
		return nil
	}
	return cb.mutable.textureTracker
}

// BufferScope returns the command buffer's buffer tracker (first and last
// usage of every buffer). See TextureScope.
//
// Returns nil if the command buffer has no tracker (e.g. ID-based API).
func (cb *CoreCommandBuffer) BufferScope() *track.EncoderBufferTracker {
	if cb.mutable == nil {
		return nil
	}
	return cb.mutable.bufferTracker
}

// ReleaseTrackers drops the command buffer's reference to the encoding-time
// usage trackers. The queue calls it after merging them into the device
// trackers: a submitted command buffer cannot be resubmitted, so nothing reads
// them again, and a retained submitted handle must not pin the encoder's two
// trackers (P1-CORE-046). After this, TextureScope and BufferScope answer nil.
//
// Reference: wgpu-core consumes a baked command buffer's trackers on submit
// (device/queue.rs merges them into the device tracker; the command buffer is
// spent), it never keeps them reachable through the submitted object.
//
// The trackers go back to the encoder tracker pools (see tracker_pool.go).
// Calling it again does nothing.
func (cb *CoreCommandBuffer) ReleaseTrackers() {
	cb.mutable.recycleTrackers()
	cb.mutable = nil
}

// =============================================================================
// ID-Based API (Backward Compatibility)
// =============================================================================

// ComputePassEncoder records compute commands within a compute pass.
// It wraps hal.ComputePassEncoder with validation and ID-based resource lookup.
type ComputePassEncoder struct {
	raw    hal.ComputePassEncoder
	device *Device
	ended  bool
}

// SetPipeline sets the active compute pipeline for subsequent dispatch calls.
// The pipeline must have been created on the same device as this encoder.
//
// Returns an error if the pipeline ID is invalid.
func (e *ComputePassEncoder) SetPipeline(pipeline ComputePipelineID) error {
	if e.ended {
		return fmt.Errorf("compute pass has already ended")
	}

	hub := GetGlobal().Hub()
	rawPipeline, err := hub.GetComputePipeline(pipeline)
	if err != nil {
		return fmt.Errorf("invalid compute pipeline: %w", err)
	}

	// Note: HAL integration pending. When core.ComputePipeline has HAL,
	// convert rawPipeline to hal.ComputePipeline and call e.raw.SetPipeline.
	_ = rawPipeline
	// e.raw.SetPipeline(halPipeline)

	return nil
}

// SetBindGroup sets a bind group for the given index.
// The bind group provides resources (buffers, textures, samplers) to shaders.
//
// Parameters:
//   - index: The bind group index (0, 1, 2, or 3).
//   - group: The bind group ID to bind.
//   - offsets: Dynamic offsets for dynamic uniform/storage buffers (can be nil).
//
// Returns an error if the bind group ID is invalid or if the encoder has ended.
func (e *ComputePassEncoder) SetBindGroup(index uint32, group BindGroupID, offsets []uint32) error {
	if e.ended {
		return fmt.Errorf("compute pass has already ended")
	}

	// WebGPU spec: max 4 bind groups (0-3)
	if index > 3 {
		return fmt.Errorf("bind group index %d exceeds maximum (3)", index)
	}

	hub := GetGlobal().Hub()
	rawGroup, err := hub.GetBindGroup(group)
	if err != nil {
		return fmt.Errorf("invalid bind group: %w", err)
	}

	// Note: HAL integration pending. When core.BindGroup has HAL,
	// convert rawGroup to hal.BindGroup and call e.raw.SetBindGroup.
	_ = rawGroup
	// e.raw.SetBindGroup(index, halGroup, offsets)

	return nil
}

// Dispatch dispatches compute work.
// This executes the compute shader with the specified number of workgroups.
//
// Parameters:
//   - x, y, z: The number of workgroups to dispatch in each dimension.
//
// Each workgroup runs the compute shader's workgroup_size threads.
// The total threads = x * y * z * workgroup_size.
//
// Note: This method does not return an error. Dispatch errors are deferred
// to command buffer submission time, matching the WebGPU error model.
func (e *ComputePassEncoder) Dispatch(x, y, z uint32) {
	if e.ended {
		// Record error for deferred validation
		return
	}

	if e.raw != nil {
		e.raw.Dispatch(x, y, z)
	}
}

// DispatchIndirect dispatches compute work with GPU-generated parameters.
// The dispatch parameters are read from the specified buffer.
//
// Parameters:
//   - buffer: The buffer containing DispatchIndirectArgs at the given offset.
//   - offset: The byte offset into the buffer (must be 4-byte aligned).
//
// The buffer must contain the following structure at the offset:
//
//	struct DispatchIndirectArgs {
//	    x: u32,     // Number of workgroups in X
//	    y: u32,     // Number of workgroups in Y
//	    z: u32,     // Number of workgroups in Z
//	}
//
// Returns an error if the buffer ID is invalid or the offset is not aligned.
func (e *ComputePassEncoder) DispatchIndirect(buffer BufferID, offset uint64) error {
	if e.ended {
		return fmt.Errorf("compute pass has already ended")
	}

	// Indirect dispatch requires 4-byte alignment
	if offset%4 != 0 {
		return fmt.Errorf("indirect dispatch offset must be 4-byte aligned, got %d", offset)
	}

	hub := GetGlobal().Hub()
	rawBuffer, err := hub.GetBuffer(buffer)
	if err != nil {
		return fmt.Errorf("invalid buffer: %w", err)
	}

	// Note: HAL integration pending. When core.Buffer lookup returns HAL buffer,
	// convert rawBuffer to hal.Buffer and call e.raw.DispatchIndirect.
	_ = rawBuffer
	// e.raw.DispatchIndirect(halBuffer, offset)

	return nil
}

// End finishes the compute pass.
// After this call, the encoder cannot be used again.
// Any subsequent method calls will return errors.
func (e *ComputePassEncoder) End() {
	if e.ended {
		return
	}

	e.ended = true

	if e.raw != nil {
		e.raw.End()
	}
}

// CommandEncoderState tracks the state of a command encoder.
type CommandEncoderState int

const (
	// CommandEncoderStateRecording means the encoder is actively recording commands.
	CommandEncoderStateRecording CommandEncoderState = iota

	// CommandEncoderStateEnded means the encoder has finished and produced a command buffer.
	CommandEncoderStateEnded

	// CommandEncoderStateError means the encoder encountered an error.
	CommandEncoderStateError
)

// CommandEncoderImpl provides command encoder functionality.
// It wraps hal.CommandEncoder with validation and ID-based resource lookup.
type CommandEncoderImpl struct {
	raw    hal.CommandEncoder
	device *Device
	state  CommandEncoderState
	label  string
}

// BeginComputePass begins a new compute pass within this command encoder.
// The returned ComputePassEncoder is used to record compute commands.
//
// Parameters:
//   - desc: Optional descriptor with label and timestamp writes.
//     Pass nil for default settings.
//
// The compute pass must be ended with End() before:
//   - Beginning another pass (compute or render)
//   - Finishing the command encoder
//
// Returns the compute pass encoder and any error encountered.
func (e *CommandEncoderImpl) BeginComputePass(desc *ComputePassDescriptor) (*ComputePassEncoder, error) {
	if e.state != CommandEncoderStateRecording {
		return nil, fmt.Errorf("command encoder is not in recording state")
	}

	// Convert core descriptor to HAL descriptor
	halDesc := &hal.ComputePassDescriptor{}
	if desc != nil {
		halDesc.Label = desc.Label

		if desc.TimestampWrites != nil {
			// Note: QuerySet HAL integration pending.
			// Skipping timestamp writes until core.QuerySet has HAL.
			halDesc.TimestampWrites = nil
		}
	}

	// Begin the compute pass on the underlying HAL encoder
	var rawPass hal.ComputePassEncoder
	if e.raw != nil {
		rawPass = e.raw.BeginComputePass(halDesc)
	}

	return &ComputePassEncoder{
		raw:    rawPass,
		device: e.device,
		ended:  false,
	}, nil
}

// DeviceCreateCommandEncoder creates a new command encoder for recording GPU commands.
// This is the entry point for recording command buffers.
//
// Parameters:
//   - id: The device ID to create the encoder on.
//   - label: Optional debug label for the encoder.
//
// Returns the command encoder ID and any error encountered.
func DeviceCreateCommandEncoder(id DeviceID, label string) (CommandEncoderID, error) {
	hub := GetGlobal().Hub()

	// Verify the device exists
	_, err := hub.GetDevice(id)
	if err != nil {
		return CommandEncoderID{}, fmt.Errorf("invalid device: %w", err)
	}

	// Create a placeholder command encoder
	// In a full implementation, this would create the HAL command encoder
	encoder := CommandEncoder{}
	encoderID := hub.RegisterCommandEncoder(encoder)

	return encoderID, nil
}

// CommandEncoderFinish finishes recording and returns a command buffer.
// The command encoder cannot be used after this call.
//
// Parameters:
//   - id: The command encoder ID to finish.
//
// Returns the command buffer ID and any error encountered.
func CommandEncoderFinish(id CommandEncoderID) (CommandBufferID, error) {
	hub := GetGlobal().Hub()

	// Verify the encoder exists
	_, err := hub.GetCommandEncoder(id)
	if err != nil {
		return CommandBufferID{}, fmt.Errorf("invalid command encoder: %w", err)
	}

	// Note: This is the ID-based API. HAL integration is in CoreCommandEncoder.Finish().

	// Create a placeholder command buffer (ID-based API does not have HAL).
	cmdBuffer := CommandBuffer{}
	cmdBufferID := hub.RegisterCommandBuffer(cmdBuffer)

	// Unregister the encoder (it's consumed)
	_, _ = hub.UnregisterCommandEncoder(id)

	return cmdBufferID, nil
}

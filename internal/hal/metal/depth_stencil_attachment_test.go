//go:build darwin && !(js && wasm)

package metal

import (
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/hal"
)

// TestDepthStencilAttachmentAspects: a view is attached for the aspects its
// format has. Metal's validation aborts the process when a depth-only texture
// is the stencil attachment, or a stencil-only one the depth attachment.
func TestDepthStencilAttachmentAspects(t *testing.T) {
	device, queue := newMetalTextureCopyTestDevice(t)
	for _, c := range []struct {
		format         gputypes.TextureFormat
		depth, stencil bool
	}{
		{gputypes.TextureFormatDepth32Float, true, false},
		{gputypes.TextureFormatStencil8, false, true},
		{gputypes.TextureFormatDepth32FloatStencil8, true, true},
	} {
		texture, err := device.CreateTexture(&hal.TextureDescriptor{
			Size:          hal.Extent3D{Width: 4, Height: 4, DepthOrArrayLayers: 1},
			MipLevelCount: 1, SampleCount: 1,
			Dimension: gputypes.TextureDimension2D,
			Format:    c.format,
			Usage:     gputypes.TextureUsageRenderAttachment,
		})
		if err != nil {
			t.Fatalf("%v: CreateTexture: %v", c.format, err)
		}
		view, err := device.CreateTextureView(texture, &hal.TextureViewDescriptor{})
		if err != nil {
			t.Fatalf("%v: CreateTextureView: %v", c.format, err)
		}
		encoder, err := device.CreateCommandEncoder(&hal.CommandEncoderDescriptor{})
		if err != nil {
			t.Fatalf("%v: CreateCommandEncoder: %v", c.format, err)
		}
		if err := encoder.BeginEncoding("aspects"); err != nil {
			t.Fatalf("%v: BeginEncoding: %v", c.format, err)
		}
		pass := encoder.BeginRenderPass(&hal.RenderPassDescriptor{
			DepthStencilAttachment: &hal.RenderPassDepthStencilAttachment{
				View:        view,
				DepthLoadOp: gputypes.LoadOpClear, DepthStoreOp: gputypes.StoreOpStore, DepthClearValue: 1,
				StencilLoadOp: gputypes.LoadOpClear, StencilStoreOp: gputypes.StoreOpStore,
			},
		}).(*RenderPassEncoder)
		attached := func(name string) bool {
			return MsgSend(MsgSend(pass.descriptor, Sel(name)), Sel("texture")) != 0
		}
		if got := attached("depthAttachment"); got != c.depth {
			t.Errorf("%v: depth attached %v, want %v", c.format, got, c.depth)
		}
		if got := attached("stencilAttachment"); got != c.stencil {
			t.Errorf("%v: stencil attached %v, want %v", c.format, got, c.stencil)
		}
		pass.End()
		rtSubmitWait(t, device, queue, encoder.(*CommandEncoder))
		view.Destroy()
		texture.Destroy()
	}
}

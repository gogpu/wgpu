//go:build !rust && !(js && wasm)

package encoder

import (
	"fmt"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu/internal/core"
	"github.com/gogpu/wgpu/internal/hal"
	"github.com/gogpu/wgpu/internal/resource"
)

// namedHALTexture is a HAL texture with an identity, so a test can tell
// which texture a lookup returned.
type namedHALTexture struct {
	hal.Texture
	name string
}

// TestConvertRenderPassDescResolvesAttachments checks the core descriptor
// built for a pass with more attachments than the conversion keeps inline:
// every attachment is converted in order, and ResolveAttachmentTexture maps
// each converted view to the HAL texture of its own parent texture handle.
func TestConvertRenderPassDescResolvesAttachments(t *testing.T) {
	device, view := newTestCoreDevice(t)
	newTexture := func(name string) (*resource.TextureView, hal.Texture) {
		coreTex := core.NewTexture(
			testHALTexture{}, device,
			gputypes.TextureFormatRGBA8Unorm, gputypes.TextureDimension2D,
			gputypes.TextureUsageRenderAttachment,
			gputypes.Extent3D{Width: 1, Height: 1, DepthOrArrayLayers: 1},
			1, 1, name,
		)
		t.Cleanup(coreTex.Destroy)
		raw := namedHALTexture{name: name}
		texture := resource.NewTexture(raw, view, gputypes.TextureFormatRGBA8Unorm, nil, coreTex)
		return newTestTextureView(t, device, view, texture), raw
	}

	const colors = 3
	desc := &RenderPassDescriptor{Label: "many"}
	var want []hal.Texture
	for i := 0; i < colors; i++ {
		color, colorRaw := newTexture(fmt.Sprintf("color%d", i))
		target, targetRaw := newTexture(fmt.Sprintf("resolve%d", i))
		desc.ColorAttachments = append(desc.ColorAttachments, RenderPassColorAttachment{
			View: color, ResolveTarget: target, LoadOp: gputypes.LoadOpClear,
		})
		want = append(want, colorRaw, targetRaw)
	}
	depth, depthRaw := newTexture("depth")
	desc.DepthStencilAttachment = &RenderPassDepthStencilAttachment{View: depth, DepthReadOnly: true}
	want = append(want, depthRaw)

	coreDesc := convertRenderPassDesc(desc)
	if coreDesc.Label != "many" {
		t.Errorf("Label = %q, want %q", coreDesc.Label, "many")
	}
	if len(coreDesc.ColorAttachments) != colors {
		t.Fatalf("%d color attachments, want %d", len(coreDesc.ColorAttachments), colors)
	}
	got := make([]hal.Texture, 0, len(want))
	for i, ca := range coreDesc.ColorAttachments {
		if ca.LoadOp != gputypes.LoadOpClear {
			t.Errorf("color attachment %d: LoadOp = %v, want clear", i, ca.LoadOp)
		}
		got = append(got, coreDesc.ResolveAttachmentTexture(ca.View), coreDesc.ResolveAttachmentTexture(ca.ResolveTarget))
	}
	ds := coreDesc.DepthStencilAttachment
	if ds == nil || !ds.DepthReadOnly {
		t.Fatalf("depth/stencil attachment = %+v, want the read-only depth view", ds)
	}
	got = append(got, coreDesc.ResolveAttachmentTexture(ds.View))
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("attachment view %d resolves to %v, want %v", i, got[i], want[i])
		}
	}
	if tex := coreDesc.ResolveAttachmentTexture(&core.TextureView{}); tex != nil {
		t.Errorf("a view the conversion did not create resolves to %v, want nil", tex)
	}
}

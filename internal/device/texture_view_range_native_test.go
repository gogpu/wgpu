//go:build !(js && wasm) && !rust

package device

import (
	"testing"

	"github.com/gogpu/wgpu/internal/hal"
)

// A texture without a core texture (a surface texture) has no recorded
// shape to check a view against, so the range check accepts the view and
// leaves it to the backend.
func TestValidateTextureViewRangeWithoutCoreTexture(t *testing.T) {
	if err := validateTextureViewRange(nil, &hal.TextureViewDescriptor{BaseMipLevel: 7}); err != nil {
		t.Errorf("validateTextureViewRange without a core texture = %v, want nil", err)
	}
}

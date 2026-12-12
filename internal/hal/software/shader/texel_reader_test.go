//go:build !(js && wasm)

package shader

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/gogpu/gputypes"
)

// TestUnorm8TableMatchesDivision checks the 8-bit unorm table exhaustively
// against the float64 division every unorm channel was decoded with: the
// same float32, bit for bit, for each of the 256 values, through getChannel
// as a texel read reaches it.
func TestUnorm8TableMatchesDivision(t *testing.T) {
	layout := texelLayout{channels: 1, bytes: 1, kind: texelUnorm}
	for i := range 256 {
		want := float32(float64(uint32(i)) / float64(uint32(1)<<8-1))
		got := getChannel([]byte{byte(i)}, layout)
		if math.Float32bits(got) != math.Float32bits(want) {
			t.Fatalf("unorm8 %d = %v (%#x), want %v (%#x)", i, got, math.Float32bits(got), want, math.Float32bits(want))
		}
	}
}

// TestTexelReaderMatchesReadTexel checks that a texelReader, which looks the
// layout up once, reads every texel of every sampled format as readTexel
// does, out-of-bounds coordinates, the legacy format 0 and a stencil view
// included.
func TestTexelReaderMatchesReadTexel(t *testing.T) {
	const w, h = 3, 2
	rng := rand.New(rand.NewPCG(1, 2))
	check := func(tex *Texture2D) {
		t.Helper()
		rd := newTexelReader(tex)
		for y := -1; y <= h; y++ {
			for x := -1; x <= w; x++ {
				got, want := rd.read(x, y), readTexel(tex, x, y)
				for c := range got {
					// Compare bits: a NaN channel (a float format's random
					// bits) must decode to the same NaN.
					if math.Float32bits(got[c]) != math.Float32bits(want[c]) {
						t.Fatalf("format %d bpp %d aspect %d texel (%d, %d) = %v, want %v",
							tex.Format, tex.BytesPerPixel, tex.Aspect, x, y, got, want)
					}
				}
			}
		}
	}
	randomData := func(n int) []byte {
		b := make([]byte, n)
		for i := range b {
			b[i] = byte(rng.Uint32())
		}
		return b
	}
	for f := range sampledLayouts {
		tex := &Texture2D{Width: w, Height: h, Format: uint32(f)}
		bpp := tex.texelSize()
		tex.BytesPerPixel = uint32(bpp)
		tex.Data = randomData(w * h * bpp)
		check(tex)
	}
	for _, bpp := range []uint32{1, 2, 4} {
		check(&Texture2D{Width: w, Height: h, BytesPerPixel: bpp, Data: randomData(w * h * int(bpp))})
	}
	check(&Texture2D{
		Width: w, Height: h, Format: uint32(gputypes.TextureFormatDepth24PlusStencil8),
		Aspect: uint32(gputypes.TextureAspectStencilOnly), BytesPerPixel: DepthStencilTexelSize,
		Data: randomData(w * h * DepthStencilTexelSize),
	})
	// A short buffer: the texels past its end read zero.
	check(&Texture2D{Width: w, Height: h, Format: uint32(gputypes.TextureFormatRGBA8Unorm), BytesPerPixel: 4, Data: randomData(10)})
	// A compressed format has no per-texel layout and takes readTexel's path.
	check(&Texture2D{Width: 4, Height: 4, Format: uint32(gputypes.TextureFormatBC1RGBAUnorm), Data: randomData(8)})
}

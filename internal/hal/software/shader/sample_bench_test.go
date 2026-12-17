//go:build !(js && wasm)

package shader

import (
	"testing"

	"github.com/gogpu/gputypes"
)

// BenchmarkSampleLinearRGBA8 takes one bilinear sample of a 256x256 RGBA8
// texture per op, at coordinates that walk the image: the texel fetches of a
// textured fragment.
func BenchmarkSampleLinearRGBA8(b *testing.B) {
	const size = 256
	tex := &Texture2D{
		Width: size, Height: size, Format: uint32(gputypes.TextureFormatRGBA8Unorm),
		BytesPerPixel: 4, Data: make([]byte, size*size*4),
	}
	for i := range tex.Data {
		tex.Data[i] = byte(i * 7)
	}
	samp := &Sampler{MinFilter: FilterLinear, MagFilter: FilterLinear, WrapU: WrapClampToEdge, WrapV: WrapClampToEdge}
	var sink Vec4
	b.ReportAllocs()
	b.ResetTimer()
	for i := range b.N {
		u := float32(i%997) / 997
		v := float32(i%991) / 991
		r := sampleLevel(tex, samp, FilterLinear, 0, Vec4{u, v, 0, 0}, [3]int{})
		sink[0] += r[0]
	}
	_ = sink
}

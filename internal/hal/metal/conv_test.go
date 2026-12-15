// Copyright 2025 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build darwin && !(js && wasm)

package metal

import (
	"testing"

	"github.com/gogpu/gputypes"
)

// TestColorWriteMaskToMTL checks the channel mapping for every one of the 16
// masks against MTLColorWriteMask's own values (Red=8, Green=4, Blue=2,
// Alpha=1, Apple MTLRenderPipelineColorAttachmentDescriptor.writeMask): a
// raw cast of the gputypes bits swaps red with alpha and green with blue.
func TestColorWriteMaskToMTL(t *testing.T) {
	single := []struct {
		in   gputypes.ColorWriteMask
		want MTLColorWriteMask
	}{
		{gputypes.ColorWriteMaskNone, 0},
		{gputypes.ColorWriteMaskRed, 8},
		{gputypes.ColorWriteMaskGreen, 4},
		{gputypes.ColorWriteMaskBlue, 2},
		{gputypes.ColorWriteMaskAlpha, 1},
		{gputypes.ColorWriteMaskAll, 0xF},
	}
	for _, c := range single {
		if got := colorWriteMaskToMTL(c.in); got != c.want {
			t.Errorf("colorWriteMaskToMTL(%#x) = %#x, want %#x", uint32(c.in), uint32(got), uint32(c.want))
		}
	}
	for m := gputypes.ColorWriteMask(0); m <= gputypes.ColorWriteMaskAll; m++ {
		var want MTLColorWriteMask
		for _, ch := range single[1:5] {
			if m&ch.in != 0 {
				want |= ch.want
			}
		}
		if got := colorWriteMaskToMTL(m); got != want {
			t.Errorf("colorWriteMaskToMTL(%#x) = %#x, want %#x", uint32(m), uint32(got), uint32(want))
		}
	}
}

// TestTextureFormatToMTL tests texture format conversions to Metal pixel formats.
func TestTextureFormatToMTL(t *testing.T) {
	tests := []struct {
		name   string
		format gputypes.TextureFormat
		expect MTLPixelFormat
	}{
		// 8-bit formats
		{"R8Unorm", gputypes.TextureFormatR8Unorm, MTLPixelFormatR8Unorm},
		{"R8Snorm", gputypes.TextureFormatR8Snorm, MTLPixelFormatR8Snorm},
		{"R8Uint", gputypes.TextureFormatR8Uint, MTLPixelFormatR8Uint},
		{"R8Sint", gputypes.TextureFormatR8Sint, MTLPixelFormatR8Sint},

		// 16-bit formats
		{"R16Uint", gputypes.TextureFormatR16Uint, MTLPixelFormatR16Uint},
		{"R16Sint", gputypes.TextureFormatR16Sint, MTLPixelFormatR16Sint},
		{"R16Float", gputypes.TextureFormatR16Float, MTLPixelFormatR16Float},
		{"RG8Unorm", gputypes.TextureFormatRG8Unorm, MTLPixelFormatRG8Unorm},
		{"RG8Snorm", gputypes.TextureFormatRG8Snorm, MTLPixelFormatRG8Snorm},
		{"RG8Uint", gputypes.TextureFormatRG8Uint, MTLPixelFormatRG8Uint},
		{"RG8Sint", gputypes.TextureFormatRG8Sint, MTLPixelFormatRG8Sint},

		// 32-bit formats
		{"R32Uint", gputypes.TextureFormatR32Uint, MTLPixelFormatR32Uint},
		{"R32Sint", gputypes.TextureFormatR32Sint, MTLPixelFormatR32Sint},
		{"R32Float", gputypes.TextureFormatR32Float, MTLPixelFormatR32Float},
		{"RG16Uint", gputypes.TextureFormatRG16Uint, MTLPixelFormatRG16Uint},
		{"RG16Sint", gputypes.TextureFormatRG16Sint, MTLPixelFormatRG16Sint},
		{"RG16Float", gputypes.TextureFormatRG16Float, MTLPixelFormatRG16Float},
		{"RGBA8Unorm", gputypes.TextureFormatRGBA8Unorm, MTLPixelFormatRGBA8Unorm},
		{"RGBA8UnormSrgb", gputypes.TextureFormatRGBA8UnormSrgb, MTLPixelFormatRGBA8UnormSRGB},
		{"RGBA8Snorm", gputypes.TextureFormatRGBA8Snorm, MTLPixelFormatRGBA8Snorm},
		{"RGBA8Uint", gputypes.TextureFormatRGBA8Uint, MTLPixelFormatRGBA8Uint},
		{"RGBA8Sint", gputypes.TextureFormatRGBA8Sint, MTLPixelFormatRGBA8Sint},
		{"BGRA8Unorm", gputypes.TextureFormatBGRA8Unorm, MTLPixelFormatBGRA8Unorm},
		{"BGRA8UnormSrgb", gputypes.TextureFormatBGRA8UnormSrgb, MTLPixelFormatBGRA8UnormSRGB},

		// Packed formats
		{"RGB10A2Unorm", gputypes.TextureFormatRGB10A2Unorm, MTLPixelFormatRGB10A2Unorm},
		{"RGB10A2Uint", gputypes.TextureFormatRGB10A2Uint, MTLPixelFormatRGB10A2Uint},
		{"RG11B10Ufloat", gputypes.TextureFormatRG11B10Ufloat, MTLPixelFormatRG11B10Float},
		{"RGB9E5Ufloat", gputypes.TextureFormatRGB9E5Ufloat, MTLPixelFormatRGB9E5Float},

		// 64-bit formats
		{"RG32Uint", gputypes.TextureFormatRG32Uint, MTLPixelFormatRG32Uint},
		{"RG32Sint", gputypes.TextureFormatRG32Sint, MTLPixelFormatRG32Sint},
		{"RG32Float", gputypes.TextureFormatRG32Float, MTLPixelFormatRG32Float},
		{"RGBA16Uint", gputypes.TextureFormatRGBA16Uint, MTLPixelFormatRGBA16Uint},
		{"RGBA16Sint", gputypes.TextureFormatRGBA16Sint, MTLPixelFormatRGBA16Sint},
		{"RGBA16Float", gputypes.TextureFormatRGBA16Float, MTLPixelFormatRGBA16Float},

		// 128-bit formats
		{"RGBA32Uint", gputypes.TextureFormatRGBA32Uint, MTLPixelFormatRGBA32Uint},
		{"RGBA32Sint", gputypes.TextureFormatRGBA32Sint, MTLPixelFormatRGBA32Sint},
		{"RGBA32Float", gputypes.TextureFormatRGBA32Float, MTLPixelFormatRGBA32Float},

		// Depth/stencil formats
		{"Depth16Unorm", gputypes.TextureFormatDepth16Unorm, MTLPixelFormatDepth16Unorm},
		{"Depth32Float", gputypes.TextureFormatDepth32Float, MTLPixelFormatDepth32Float},
		{"Depth24Plus", gputypes.TextureFormatDepth24Plus, MTLPixelFormatDepth32Float},
		{"Depth24PlusStencil8", gputypes.TextureFormatDepth24PlusStencil8, MTLPixelFormatDepth32FloatStencil8},
		{"Depth32FloatStencil8", gputypes.TextureFormatDepth32FloatStencil8, MTLPixelFormatDepth32FloatStencil8},
		{"Stencil8", gputypes.TextureFormatStencil8, MTLPixelFormatStencil8},

		// Unknown format
		{"Unknown", gputypes.TextureFormat(65535), MTLPixelFormatInvalid},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := textureFormatToMTL(tt.format)
			if got != tt.expect {
				t.Errorf("textureFormatToMTL(%v) = %v, want %v", tt.format, got, tt.expect)
			}
		})
	}
}

// TestCompressedTextureFormatToMTL checks every block-compressed row against
// the raw MTLPixelFormat value, typed here from metal-rs v0.33.0
// src/constants.rs rather than through the package constants, so a wrong
// constant fails the test as well as a wrong row. The pairing follows Rust
// wgpu-hal src/metal/adapter.rs map_format (ETC2 RGBA8 is Metal's EAC_RGBA8).
func TestCompressedTextureFormatToMTL(t *testing.T) {
	tests := []struct {
		format gputypes.TextureFormat
		want   MTLPixelFormat
	}{
		{gputypes.TextureFormatBC1RGBAUnorm, 130},
		{gputypes.TextureFormatBC1RGBAUnormSrgb, 131},
		{gputypes.TextureFormatBC2RGBAUnorm, 132},
		{gputypes.TextureFormatBC2RGBAUnormSrgb, 133},
		{gputypes.TextureFormatBC3RGBAUnorm, 134},
		{gputypes.TextureFormatBC3RGBAUnormSrgb, 135},
		{gputypes.TextureFormatBC4RUnorm, 140},
		{gputypes.TextureFormatBC4RSnorm, 141},
		{gputypes.TextureFormatBC5RGUnorm, 142},
		{gputypes.TextureFormatBC5RGSnorm, 143},
		{gputypes.TextureFormatBC6HRGBFloat, 150},
		{gputypes.TextureFormatBC6HRGBUfloat, 151},
		{gputypes.TextureFormatBC7RGBAUnorm, 152},
		{gputypes.TextureFormatBC7RGBAUnormSrgb, 153},
		{gputypes.TextureFormatEACR11Unorm, 170},
		{gputypes.TextureFormatEACR11Snorm, 172},
		{gputypes.TextureFormatEACRG11Unorm, 174},
		{gputypes.TextureFormatEACRG11Snorm, 176},
		{gputypes.TextureFormatETC2RGBA8Unorm, 178},
		{gputypes.TextureFormatETC2RGBA8UnormSrgb, 179},
		{gputypes.TextureFormatETC2RGB8Unorm, 180},
		{gputypes.TextureFormatETC2RGB8UnormSrgb, 181},
		{gputypes.TextureFormatETC2RGB8A1Unorm, 182},
		{gputypes.TextureFormatETC2RGB8A1UnormSrgb, 183},
		{gputypes.TextureFormatASTC4x4UnormSrgb, 186},
		{gputypes.TextureFormatASTC5x4UnormSrgb, 187},
		{gputypes.TextureFormatASTC5x5UnormSrgb, 188},
		{gputypes.TextureFormatASTC6x5UnormSrgb, 189},
		{gputypes.TextureFormatASTC6x6UnormSrgb, 190},
		{gputypes.TextureFormatASTC8x5UnormSrgb, 192},
		{gputypes.TextureFormatASTC8x6UnormSrgb, 193},
		{gputypes.TextureFormatASTC8x8UnormSrgb, 194},
		{gputypes.TextureFormatASTC10x5UnormSrgb, 195},
		{gputypes.TextureFormatASTC10x6UnormSrgb, 196},
		{gputypes.TextureFormatASTC10x8UnormSrgb, 197},
		{gputypes.TextureFormatASTC10x10UnormSrgb, 198},
		{gputypes.TextureFormatASTC12x10UnormSrgb, 199},
		{gputypes.TextureFormatASTC12x12UnormSrgb, 200},
		{gputypes.TextureFormatASTC4x4Unorm, 204},
		{gputypes.TextureFormatASTC5x4Unorm, 205},
		{gputypes.TextureFormatASTC5x5Unorm, 206},
		{gputypes.TextureFormatASTC6x5Unorm, 207},
		{gputypes.TextureFormatASTC6x6Unorm, 208},
		{gputypes.TextureFormatASTC8x5Unorm, 210},
		{gputypes.TextureFormatASTC8x6Unorm, 211},
		{gputypes.TextureFormatASTC8x8Unorm, 212},
		{gputypes.TextureFormatASTC10x5Unorm, 213},
		{gputypes.TextureFormatASTC10x6Unorm, 214},
		{gputypes.TextureFormatASTC10x8Unorm, 215},
		{gputypes.TextureFormatASTC10x10Unorm, 216},
		{gputypes.TextureFormatASTC12x10Unorm, 217},
		{gputypes.TextureFormatASTC12x12Unorm, 218},
	}
	for _, tt := range tests {
		if got := textureFormatToMTL(tt.format); got != tt.want {
			t.Errorf("textureFormatToMTL(%s) = %d, want %d", tt.format, got, tt.want)
		}
	}
	// Every compressed format gputypes knows must have a row: the table above
	// and gputypes' own list must not drift apart. gputypes numbers the BC,
	// ETC2/EAC and ASTC formats as one contiguous run.
	seen := make(map[gputypes.TextureFormat]bool, len(tests))
	for _, tt := range tests {
		seen[tt.format] = true
	}
	for format := gputypes.TextureFormatBC1RGBAUnorm; format <= gputypes.TextureFormatASTC12x12UnormSrgb; format++ {
		if format.IsCompressed() && !seen[format] {
			t.Errorf("compressed format %s has no row in this table", format)
		}
	}
}

// TestAdapterFeatureFormatsMap checks that every format of a compression
// feature the adapter offers has a Metal pixel format: an offered feature
// whose format maps to Invalid fails CreateTexture on every device.
func TestAdapterFeatureFormatsMap(t *testing.T) {
	features := adapterFeatures()
	families := []struct {
		feature gputypes.Feature
		first   gputypes.TextureFormat
		last    gputypes.TextureFormat
	}{
		{gputypes.FeatureTextureCompressionBC, gputypes.TextureFormatBC1RGBAUnorm, gputypes.TextureFormatBC7RGBAUnormSrgb},
		{gputypes.FeatureTextureCompressionETC2, gputypes.TextureFormatETC2RGB8Unorm, gputypes.TextureFormatEACRG11Snorm},
		{gputypes.FeatureTextureCompressionASTC, gputypes.TextureFormatASTC4x4Unorm, gputypes.TextureFormatASTC12x12UnormSrgb},
	}
	for _, family := range families {
		if !features.Contains(family.feature) {
			continue
		}
		for format := family.first; format <= family.last; format++ {
			if textureFormatToMTL(format) == MTLPixelFormatInvalid {
				t.Errorf("adapter offers %v but %s has no Metal pixel format", family.feature, format)
			}
		}
	}
}

// TestTextureUsageToMTL tests texture usage flag conversions.
func TestTextureUsageToMTL(t *testing.T) {
	tests := []struct {
		name   string
		usage  gputypes.TextureUsage
		expect MTLTextureUsage
	}{
		{"CopySrc", gputypes.TextureUsageCopySrc, MTLTextureUsageShaderRead},
		{"CopyDst", gputypes.TextureUsageCopyDst, MTLTextureUsageShaderRead},
		{"TextureBinding", gputypes.TextureUsageTextureBinding, MTLTextureUsageShaderRead},
		{"StorageBinding", gputypes.TextureUsageStorageBinding, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite},
		{"RenderAttachment", gputypes.TextureUsageRenderAttachment, MTLTextureUsageRenderTarget},
		{
			"CopySrc and TextureBinding",
			gputypes.TextureUsageCopySrc | gputypes.TextureUsageTextureBinding,
			MTLTextureUsageShaderRead,
		},
		{
			"All",
			gputypes.TextureUsageCopySrc | gputypes.TextureUsageCopyDst | gputypes.TextureUsageTextureBinding | gputypes.TextureUsageStorageBinding | gputypes.TextureUsageRenderAttachment,
			MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget,
		},
		{"None defaults to Unknown", gputypes.TextureUsage(0), MTLTextureUsageUnknown},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := textureUsageToMTL(gputypes.TextureFormatRGBA8Unorm, tt.usage)
			if got != tt.expect {
				t.Errorf("textureUsageToMTL(%v) = %v, want %v", tt.usage, got, tt.expect)
			}
		})
	}
}

// TestTextureUsagePixelFormatView checks that only the combined depth/stencil
// formats get PixelFormatView (Rust wgpu-hal src/metal/conv.rs
// map_texture_usage), whatever the WebGPU usage.
func TestTextureUsagePixelFormatView(t *testing.T) {
	tests := []struct {
		format gputypes.TextureFormat
		want   bool
	}{
		{gputypes.TextureFormatDepth24PlusStencil8, true},
		{gputypes.TextureFormatDepth32FloatStencil8, true},
		{gputypes.TextureFormatDepth24Plus, false},
		{gputypes.TextureFormatDepth32Float, false},
		{gputypes.TextureFormatStencil8, false},
		{gputypes.TextureFormatRGBA8Unorm, false},
	}
	for _, tt := range tests {
		for _, usage := range []gputypes.TextureUsage{0, gputypes.TextureUsageRenderAttachment | gputypes.TextureUsageTextureBinding} {
			got := textureUsageToMTL(tt.format, usage)&MTLTextureUsagePixelFormatView != 0
			if got != tt.want {
				t.Errorf("textureUsageToMTL(%s, %v) PixelFormatView = %t, want %t", tt.format, usage, got, tt.want)
			}
		}
	}
}

// TestTextureStorageMode verifies the GPU-family-aware storage mode selection
// that prevents SIGABRT on Intel Mac MSAA textures (issue #271).
//
// Intel integrated GPUs report hasUnifiedMemory=true but do NOT belong to
// MTLGPUFamilyApple1. Using MTLStorageModeShared for multisample textures on
// these GPUs triggers a Metal validation error / SIGABRT. The fix uses
// isAppleGPU (MTLGPUFamilyApple1 membership) instead of hasUnifiedMemory.
func TestTextureStorageMode(t *testing.T) {
	tests := []struct {
		name         string
		isAppleGPU   bool
		sampleCount  uint32
		wantMode     MTLStorageMode
		wantIsShared bool
	}{
		{"Apple GPU single-sample", true, 1, MTLStorageModeShared, true},
		{"Apple GPU multisample 4x", true, 4, MTLStorageModePrivate, false},
		{"Apple GPU multisample 8x", true, 8, MTLStorageModePrivate, false},
		{"non-Apple GPU single-sample", false, 1, MTLStorageModePrivate, false},
		{"non-Apple GPU multisample 4x", false, 4, MTLStorageModePrivate, false},
		{"Apple GPU zero-sample (treated as single)", true, 0, MTLStorageModeShared, true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gotMode, gotShared := textureStorageMode(tt.isAppleGPU, tt.sampleCount)
			if gotMode != tt.wantMode {
				t.Errorf("textureStorageMode(%v, %d) mode = %v, want %v",
					tt.isAppleGPU, tt.sampleCount, gotMode, tt.wantMode)
			}
			if gotShared != tt.wantIsShared {
				t.Errorf("textureStorageMode(%v, %d) isShared = %v, want %v",
					tt.isAppleGPU, tt.sampleCount, gotShared, tt.wantIsShared)
			}
		})
	}
}

// TestTextureTypeFromDimension tests texture type from dimension conversions.
func TestTextureTypeFromDimension(t *testing.T) {
	tests := []struct {
		name        string
		dimension   gputypes.TextureDimension
		sampleCount uint32
		depth       uint32
		expect      MTLTextureType
	}{
		{"1D", gputypes.TextureDimension1D, 1, 1, MTLTextureType1D},
		{"1DArray", gputypes.TextureDimension1D, 1, 3, MTLTextureType1DArray},
		{"2D", gputypes.TextureDimension2D, 1, 1, MTLTextureType2D},
		{"2DArray", gputypes.TextureDimension2D, 1, 3, MTLTextureType2DArray},
		{"2DMultisample", gputypes.TextureDimension2D, 4, 1, MTLTextureType2DMultisample},
		{"3D", gputypes.TextureDimension3D, 1, 1, MTLTextureType3D},
		{"Unknown defaults to 2D", gputypes.TextureDimension(99), 1, 1, MTLTextureType2D},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := textureTypeFromDimension(tt.dimension, tt.sampleCount, tt.depth)
			if got != tt.expect {
				t.Errorf("textureTypeFromDimension(%v, %d, %d) = %v, want %v",
					tt.dimension, tt.sampleCount, tt.depth, got, tt.expect)
			}
		})
	}
}

// TestTextureViewDimensionToMTL tests texture view dimension conversions.
func TestTextureViewDimensionToMTL(t *testing.T) {
	tests := []struct {
		name      string
		dimension gputypes.TextureViewDimension
		expect    MTLTextureType
	}{
		{"1D", gputypes.TextureViewDimension1D, MTLTextureType1D},
		{"2D", gputypes.TextureViewDimension2D, MTLTextureType2D},
		{"2DArray", gputypes.TextureViewDimension2DArray, MTLTextureType2DArray},
		{"Cube", gputypes.TextureViewDimensionCube, MTLTextureTypeCube},
		{"CubeArray", gputypes.TextureViewDimensionCubeArray, MTLTextureTypeCubeArray},
		{"3D", gputypes.TextureViewDimension3D, MTLTextureType3D},
		{"Unknown defaults to 2D", gputypes.TextureViewDimension(99), MTLTextureType2D},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := textureViewDimensionToMTL(tt.dimension)
			if got != tt.expect {
				t.Errorf("textureViewDimensionToMTL(%v) = %v, want %v", tt.dimension, got, tt.expect)
			}
		})
	}
}

// TestFilterModeToMTL tests filter mode conversions.
func TestFilterModeToMTL(t *testing.T) {
	tests := []struct {
		name   string
		mode   gputypes.FilterMode
		expect MTLSamplerMinMagFilter
	}{
		{"Nearest", gputypes.FilterModeNearest, MTLSamplerMinMagFilterNearest},
		{"Linear", gputypes.FilterModeLinear, MTLSamplerMinMagFilterLinear},
		{"Unknown defaults to Nearest", gputypes.FilterMode(99), MTLSamplerMinMagFilterNearest},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := filterModeToMTL(tt.mode)
			if got != tt.expect {
				t.Errorf("filterModeToMTL(%v) = %v, want %v", tt.mode, got, tt.expect)
			}
		})
	}
}

// TestMipmapFilterModeToMTL tests mipmap filter mode conversions.
func TestMipmapFilterModeToMTL(t *testing.T) {
	tests := []struct {
		name   string
		mode   gputypes.FilterMode
		expect MTLSamplerMipFilter
	}{
		{"Nearest", gputypes.FilterModeNearest, MTLSamplerMipFilterNearest},
		{"Linear", gputypes.FilterModeLinear, MTLSamplerMipFilterLinear},
		{"Unknown defaults to NotMipmapped", gputypes.FilterMode(99), MTLSamplerMipFilterNotMipmapped},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := mipmapFilterModeToMTL(tt.mode)
			if got != tt.expect {
				t.Errorf("mipmapFilterModeToMTL(%v) = %v, want %v", tt.mode, got, tt.expect)
			}
		})
	}
}

// TestAddressModeToMTL tests address mode conversions.
func TestAddressModeToMTL(t *testing.T) {
	tests := []struct {
		name   string
		mode   gputypes.AddressMode
		expect MTLSamplerAddressMode
	}{
		{"ClampToEdge", gputypes.AddressModeClampToEdge, MTLSamplerAddressModeClampToEdge},
		{"Repeat", gputypes.AddressModeRepeat, MTLSamplerAddressModeRepeat},
		{"MirrorRepeat", gputypes.AddressModeMirrorRepeat, MTLSamplerAddressModeMirrorRepeat},
		{"Unknown defaults to ClampToEdge", gputypes.AddressMode(99), MTLSamplerAddressModeClampToEdge},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := addressModeToMTL(tt.mode)
			if got != tt.expect {
				t.Errorf("addressModeToMTL(%v) = %v, want %v", tt.mode, got, tt.expect)
			}
		})
	}
}

// TestCompareFunctionToMTL tests compare function conversions.
func TestCompareFunctionToMTL(t *testing.T) {
	tests := []struct {
		name   string
		fn     gputypes.CompareFunction
		expect MTLCompareFunction
	}{
		{"Never", gputypes.CompareFunctionNever, MTLCompareFunctionNever},
		{"Less", gputypes.CompareFunctionLess, MTLCompareFunctionLess},
		{"Equal", gputypes.CompareFunctionEqual, MTLCompareFunctionEqual},
		{"LessEqual", gputypes.CompareFunctionLessEqual, MTLCompareFunctionLessEqual},
		{"Greater", gputypes.CompareFunctionGreater, MTLCompareFunctionGreater},
		{"NotEqual", gputypes.CompareFunctionNotEqual, MTLCompareFunctionNotEqual},
		{"GreaterEqual", gputypes.CompareFunctionGreaterEqual, MTLCompareFunctionGreaterEqual},
		{"Always", gputypes.CompareFunctionAlways, MTLCompareFunctionAlways},
		{"Unknown defaults to Always", gputypes.CompareFunction(99), MTLCompareFunctionAlways},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := compareFunctionToMTL(tt.fn)
			if got != tt.expect {
				t.Errorf("compareFunctionToMTL(%v) = %v, want %v", tt.fn, got, tt.expect)
			}
		})
	}
}

// TestStencilOperationToMTL guards the WebGPU→Metal stencil-op mapping. The two
// enums use different numeric values (WebGPU Keep=1, Metal Keep=0), so this must
// be an explicit table — a missing/incorrect entry silently disables stencil ops
// (the macOS rounded-UI-renders-as-squares regression).
func TestStencilOperationToMTL(t *testing.T) {
	tests := []struct {
		name   string
		op     gputypes.StencilOperation
		expect MTLStencilOperation
	}{
		{"Keep", gputypes.StencilOperationKeep, MTLStencilOperationKeep},
		{"Zero", gputypes.StencilOperationZero, MTLStencilOperationZero},
		{"Replace", gputypes.StencilOperationReplace, MTLStencilOperationReplace},
		{"Invert", gputypes.StencilOperationInvert, MTLStencilOperationInvert},
		{"IncrementClamp", gputypes.StencilOperationIncrementClamp, MTLStencilOperationIncrementClamp},
		{"DecrementClamp", gputypes.StencilOperationDecrementClamp, MTLStencilOperationDecrementClamp},
		{"IncrementWrap", gputypes.StencilOperationIncrementWrap, MTLStencilOperationIncrementWrap},
		{"DecrementWrap", gputypes.StencilOperationDecrementWrap, MTLStencilOperationDecrementWrap},
		{"Unknown defaults to Keep", gputypes.StencilOperation(99), MTLStencilOperationKeep},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := stencilOperationToMTL(tt.op)
			if got != tt.expect {
				t.Errorf("stencilOperationToMTL(%v) = %v, want %v", tt.op, got, tt.expect)
			}
		})
	}
}

// TestPrimitiveTopologyToMTL tests primitive topology conversions.
func TestPrimitiveTopologyToMTL(t *testing.T) {
	tests := []struct {
		name     string
		topology gputypes.PrimitiveTopology
		expect   MTLPrimitiveType
	}{
		{"PointList", gputypes.PrimitiveTopologyPointList, MTLPrimitiveTypePoint},
		{"LineList", gputypes.PrimitiveTopologyLineList, MTLPrimitiveTypeLine},
		{"LineStrip", gputypes.PrimitiveTopologyLineStrip, MTLPrimitiveTypeLineStrip},
		{"TriangleList", gputypes.PrimitiveTopologyTriangleList, MTLPrimitiveTypeTriangle},
		{"TriangleStrip", gputypes.PrimitiveTopologyTriangleStrip, MTLPrimitiveTypeTriangleStrip},
		{"Unknown defaults to Triangle", gputypes.PrimitiveTopology(99), MTLPrimitiveTypeTriangle},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := primitiveTopologyToMTL(tt.topology)
			if got != tt.expect {
				t.Errorf("primitiveTopologyToMTL(%v) = %v, want %v", tt.topology, got, tt.expect)
			}
		})
	}
}

// TestBlendFactorToMTL tests blend factor conversions.
func TestBlendFactorToMTL(t *testing.T) {
	tests := []struct {
		name   string
		factor gputypes.BlendFactor
		expect MTLBlendFactor
	}{
		{"Zero", gputypes.BlendFactorZero, MTLBlendFactorZero},
		{"One", gputypes.BlendFactorOne, MTLBlendFactorOne},
		{"Src", gputypes.BlendFactorSrc, MTLBlendFactorSourceColor},
		{"OneMinusSrc", gputypes.BlendFactorOneMinusSrc, MTLBlendFactorOneMinusSourceColor},
		{"SrcAlpha", gputypes.BlendFactorSrcAlpha, MTLBlendFactorSourceAlpha},
		{"OneMinusSrcAlpha", gputypes.BlendFactorOneMinusSrcAlpha, MTLBlendFactorOneMinusSourceAlpha},
		{"Dst", gputypes.BlendFactorDst, MTLBlendFactorDestinationColor},
		{"OneMinusDst", gputypes.BlendFactorOneMinusDst, MTLBlendFactorOneMinusDestinationColor},
		{"DstAlpha", gputypes.BlendFactorDstAlpha, MTLBlendFactorDestinationAlpha},
		{"OneMinusDstAlpha", gputypes.BlendFactorOneMinusDstAlpha, MTLBlendFactorOneMinusDestinationAlpha},
		{"SrcAlphaSaturated", gputypes.BlendFactorSrcAlphaSaturated, MTLBlendFactorSourceAlphaSaturated},
		{"Constant", gputypes.BlendFactorConstant, MTLBlendFactorBlendColor},
		{"OneMinusConstant", gputypes.BlendFactorOneMinusConstant, MTLBlendFactorOneMinusBlendColor},
		{"Unknown defaults to One", gputypes.BlendFactor(99), MTLBlendFactorOne},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := blendFactorToMTL(tt.factor)
			if got != tt.expect {
				t.Errorf("blendFactorToMTL(%v) = %v, want %v", tt.factor, got, tt.expect)
			}
		})
	}
}

// TestBlendOperationToMTL tests blend operation conversions.
func TestBlendOperationToMTL(t *testing.T) {
	tests := []struct {
		name   string
		op     gputypes.BlendOperation
		expect MTLBlendOperation
	}{
		{"Add", gputypes.BlendOperationAdd, MTLBlendOperationAdd},
		{"Subtract", gputypes.BlendOperationSubtract, MTLBlendOperationSubtract},
		{"ReverseSubtract", gputypes.BlendOperationReverseSubtract, MTLBlendOperationReverseSubtract},
		{"Min", gputypes.BlendOperationMin, MTLBlendOperationMin},
		{"Max", gputypes.BlendOperationMax, MTLBlendOperationMax},
		{"Unknown defaults to Add", gputypes.BlendOperation(99), MTLBlendOperationAdd},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := blendOperationToMTL(tt.op)
			if got != tt.expect {
				t.Errorf("blendOperationToMTL(%v) = %v, want %v", tt.op, got, tt.expect)
			}
		})
	}
}

// TestLoadOpToMTL tests load operation conversions.
func TestLoadOpToMTL(t *testing.T) {
	tests := []struct {
		name   string
		op     gputypes.LoadOp
		expect MTLLoadAction
	}{
		{"Clear", gputypes.LoadOpClear, MTLLoadActionClear},
		{"Load", gputypes.LoadOpLoad, MTLLoadActionLoad},
		{"Unknown defaults to DontCare", gputypes.LoadOp(99), MTLLoadActionDontCare},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := loadOpToMTL(tt.op)
			if got != tt.expect {
				t.Errorf("loadOpToMTL(%v) = %v, want %v", tt.op, got, tt.expect)
			}
		})
	}
}

// TestStoreOpToMTL tests store operation conversions.
func TestStoreOpToMTL(t *testing.T) {
	tests := []struct {
		name   string
		op     gputypes.StoreOp
		expect MTLStoreAction
	}{
		{"Store", gputypes.StoreOpStore, MTLStoreActionStore},
		{"Discard", gputypes.StoreOpDiscard, MTLStoreActionDontCare},
		{"Unknown defaults to Store", gputypes.StoreOp(99), MTLStoreActionStore},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := storeOpToMTL(tt.op)
			if got != tt.expect {
				t.Errorf("storeOpToMTL(%v) = %v, want %v", tt.op, got, tt.expect)
			}
		})
	}
}

// TestCullModeToMTL tests cull mode conversions.
func TestCullModeToMTL(t *testing.T) {
	tests := []struct {
		name   string
		mode   gputypes.CullMode
		expect MTLCullMode
	}{
		{"None", gputypes.CullModeNone, MTLCullModeNone},
		{"Front", gputypes.CullModeFront, MTLCullModeFront},
		{"Back", gputypes.CullModeBack, MTLCullModeBack},
		{"Unknown defaults to None", gputypes.CullMode(99), MTLCullModeNone},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := cullModeToMTL(tt.mode)
			if got != tt.expect {
				t.Errorf("cullModeToMTL(%v) = %v, want %v", tt.mode, got, tt.expect)
			}
		})
	}
}

// TestFrontFaceToMTL tests front face conversions.
func TestFrontFaceToMTL(t *testing.T) {
	tests := []struct {
		name   string
		face   gputypes.FrontFace
		expect MTLWinding
	}{
		{"CCW", gputypes.FrontFaceCCW, MTLWindingCounterClockwise},
		{"CW", gputypes.FrontFaceCW, MTLWindingClockwise},
		{"Unknown defaults to CCW", gputypes.FrontFace(99), MTLWindingCounterClockwise},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := frontFaceToMTL(tt.face)
			if got != tt.expect {
				t.Errorf("frontFaceToMTL(%v) = %v, want %v", tt.face, got, tt.expect)
			}
		})
	}
}

// TestIndexFormatToMTL tests index format conversions.
func TestIndexFormatToMTL(t *testing.T) {
	tests := []struct {
		name   string
		format gputypes.IndexFormat
		expect MTLIndexType
	}{
		{"Uint16", gputypes.IndexFormatUint16, MTLIndexTypeUInt16},
		{"Uint32", gputypes.IndexFormatUint32, MTLIndexTypeUInt32},
		{"Unknown defaults to Uint32", gputypes.IndexFormat(99), MTLIndexTypeUInt32},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := indexFormatToMTL(tt.format)
			if got != tt.expect {
				t.Errorf("indexFormatToMTL(%v) = %v, want %v", tt.format, got, tt.expect)
			}
		})
	}
}

// TestMTLVertexFormatValues pins constants to the values in Apple's
// MTLVertexFormat enum: the symbolic checks of TestVertexFormatToMTL cannot
// see a wrong value. UInt1010102Normalized was 40, which is Metal's signed
// Int1010102Normalized.
func TestMTLVertexFormatValues(t *testing.T) {
	for _, tt := range []struct {
		name string
		got  MTLVertexFormat
		want NSUInteger
	}{
		{"UChar4Normalized", MTLVertexFormatUChar4Normalized, 9},
		{"Half2", MTLVertexFormatHalf2, 25},
		{"Float4", MTLVertexFormatFloat4, 31},
		{"UInt4", MTLVertexFormatUInt4, 39},
		{"Int1010102Normalized", MTLVertexFormatInt1010102Normalized, 40},
		{"UInt1010102Normalized", MTLVertexFormatUInt1010102Normalized, 41},
	} {
		if NSUInteger(tt.got) != tt.want {
			t.Errorf("MTLVertexFormat%s = %d, want %d", tt.name, tt.got, tt.want)
		}
	}
}

// TestVertexFormatToMTL tests vertex format conversions.
func TestVertexFormatToMTL(t *testing.T) {
	tests := []struct {
		name   string
		format gputypes.VertexFormat
		expect MTLVertexFormat
	}{
		// 8-bit formats
		{"Uint8x2", gputypes.VertexFormatUint8x2, MTLVertexFormatUChar2},
		{"Uint8x4", gputypes.VertexFormatUint8x4, MTLVertexFormatUChar4},
		{"Sint8x2", gputypes.VertexFormatSint8x2, MTLVertexFormatChar2},
		{"Sint8x4", gputypes.VertexFormatSint8x4, MTLVertexFormatChar4},
		{"Unorm8x2", gputypes.VertexFormatUnorm8x2, MTLVertexFormatUChar2Normalized},
		{"Unorm8x4", gputypes.VertexFormatUnorm8x4, MTLVertexFormatUChar4Normalized},
		{"Snorm8x2", gputypes.VertexFormatSnorm8x2, MTLVertexFormatChar2Normalized},
		{"Snorm8x4", gputypes.VertexFormatSnorm8x4, MTLVertexFormatChar4Normalized},

		// 16-bit formats
		{"Uint16x2", gputypes.VertexFormatUint16x2, MTLVertexFormatUShort2},
		{"Uint16x4", gputypes.VertexFormatUint16x4, MTLVertexFormatUShort4},
		{"Sint16x2", gputypes.VertexFormatSint16x2, MTLVertexFormatShort2},
		{"Sint16x4", gputypes.VertexFormatSint16x4, MTLVertexFormatShort4},
		{"Unorm16x2", gputypes.VertexFormatUnorm16x2, MTLVertexFormatUShort2Normalized},
		{"Unorm16x4", gputypes.VertexFormatUnorm16x4, MTLVertexFormatUShort4Normalized},
		{"Snorm16x2", gputypes.VertexFormatSnorm16x2, MTLVertexFormatShort2Normalized},
		{"Snorm16x4", gputypes.VertexFormatSnorm16x4, MTLVertexFormatShort4Normalized},
		{"Float16x2", gputypes.VertexFormatFloat16x2, MTLVertexFormatHalf2},
		{"Float16x4", gputypes.VertexFormatFloat16x4, MTLVertexFormatHalf4},

		// 32-bit formats
		{"Float32", gputypes.VertexFormatFloat32, MTLVertexFormatFloat},
		{"Float32x2", gputypes.VertexFormatFloat32x2, MTLVertexFormatFloat2},
		{"Float32x3", gputypes.VertexFormatFloat32x3, MTLVertexFormatFloat3},
		{"Float32x4", gputypes.VertexFormatFloat32x4, MTLVertexFormatFloat4},
		{"Uint32", gputypes.VertexFormatUint32, MTLVertexFormatUInt},
		{"Uint32x2", gputypes.VertexFormatUint32x2, MTLVertexFormatUInt2},
		{"Uint32x3", gputypes.VertexFormatUint32x3, MTLVertexFormatUInt3},
		{"Uint32x4", gputypes.VertexFormatUint32x4, MTLVertexFormatUInt4},
		{"Sint32", gputypes.VertexFormatSint32, MTLVertexFormatInt},
		{"Sint32x2", gputypes.VertexFormatSint32x2, MTLVertexFormatInt2},
		{"Sint32x3", gputypes.VertexFormatSint32x3, MTLVertexFormatInt3},
		{"Sint32x4", gputypes.VertexFormatSint32x4, MTLVertexFormatInt4},

		// Packed formats
		{"Unorm1010102", gputypes.VertexFormatUnorm1010102, MTLVertexFormatUInt1010102Normalized},

		// Unknown format
		{"Unknown", gputypes.VertexFormat(255), MTLVertexFormatInvalid},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := vertexFormatToMTL(tt.format)
			if got != tt.expect {
				t.Errorf("vertexFormatToMTL(%v) = %v, want %v", tt.format, got, tt.expect)
			}
		})
	}
}

// TestVertexStepModeToMTL tests vertex step mode conversions.
func TestVertexStepModeToMTL(t *testing.T) {
	tests := []struct {
		name   string
		mode   gputypes.VertexStepMode
		expect MTLVertexStepFunction
	}{
		{"Vertex", gputypes.VertexStepModeVertex, MTLVertexStepFunctionPerVertex},
		{"Instance", gputypes.VertexStepModeInstance, MTLVertexStepFunctionPerInstance},
		{"Unknown defaults to PerVertex", gputypes.VertexStepMode(99), MTLVertexStepFunctionPerVertex},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := vertexStepModeToMTL(tt.mode)
			if got != tt.expect {
				t.Errorf("vertexStepModeToMTL(%v) = %v, want %v", tt.mode, got, tt.expect)
			}
		})
	}
}

func TestDepthClipModeToMTL(t *testing.T) {
	if got := depthClipModeToMTL(false); got != MTLDepthClipModeClip {
		t.Errorf("depthClipModeToMTL(false) = %v, want MTLDepthClipModeClip", got)
	}
	if got := depthClipModeToMTL(true); got != MTLDepthClipModeClamp {
		t.Errorf("depthClipModeToMTL(true) = %v, want MTLDepthClipModeClamp", got)
	}
}

func TestFixedSampleMask(t *testing.T) {
	tests := []struct {
		name string
		ms   gputypes.MultisampleState
		want uint32
		none bool
	}{
		{"one sample", gputypes.MultisampleState{Count: 1, Mask: 0x1}, 0, true},
		{"unset mask", gputypes.MultisampleState{Count: 4}, 0, true},
		{"all ones", gputypes.MultisampleState{Count: 4, Mask: 0xFFFFFFFF}, 0, true},
		{"every sample of 4", gputypes.MultisampleState{Count: 4, Mask: 0xF}, 0, true},
		{"one sample of 4", gputypes.MultisampleState{Count: 4, Mask: 0x8}, 0x8, false},
		{"two samples of 4", gputypes.MultisampleState{Count: 4, Mask: 0x3}, 0x3, false},
		{"bits past the sample count", gputypes.MultisampleState{Count: 4, Mask: 0xF1}, 0x1, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := fixedSampleMask(tt.ms)
			switch {
			case tt.none && got != nil:
				t.Errorf("fixedSampleMask = %#x, want none", *got)
			case !tt.none && got == nil:
				t.Errorf("fixedSampleMask = none, want %#x", tt.want)
			case !tt.none && *got != tt.want:
				t.Errorf("fixedSampleMask = %#x, want %#x", *got, tt.want)
			}
		})
	}
}

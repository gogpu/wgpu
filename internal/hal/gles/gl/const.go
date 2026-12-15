//go:build !(js && wasm)

// Copyright 2025 The GoGPU Authors
// SPDX-License-Identifier: MIT

// Package gl provides OpenGL constants and types for the GLES backend.
package gl

// OpenGL ES 3.0 / OpenGL 3.3 constants.
// These are the subset needed for WebGPU implementation.
// OpenGL constants use ALL_CAPS by industry convention.
//
//nolint:revive
const (
	// Boolean values
	FALSE = 0
	TRUE  = 1

	// Data types
	BYTE              = 0x1400
	UNSIGNED_BYTE     = 0x1401
	SHORT             = 0x1402
	UNSIGNED_SHORT    = 0x1403
	INT               = 0x1404
	UNSIGNED_INT      = 0x1405
	FLOAT             = 0x1406
	HALF_FLOAT        = 0x140B
	UNSIGNED_INT_24_8 = 0x84FA

	FLOAT_32_UNSIGNED_INT_24_8_REV = 0x8DAD

	// Errors
	NO_ERROR                      = 0
	INVALID_ENUM                  = 0x0500
	INVALID_VALUE                 = 0x0501
	INVALID_OPERATION             = 0x0502
	OUT_OF_MEMORY                 = 0x0505
	INVALID_FRAMEBUFFER_OPERATION = 0x0506

	// Capabilities
	BLEND        = 0x0BE2
	CULL_FACE    = 0x0B44
	DEPTH_TEST   = 0x0B71
	DITHER       = 0x0BD0
	SCISSOR_TEST = 0x0C11
	STENCIL_TEST = 0x0B90

	// Capabilities of the render pipeline state: polygon offset, multisample
	// coverage, primitive restart and depth clamp.
	POLYGON_OFFSET_FILL           = 0x8037
	SAMPLE_ALPHA_TO_COVERAGE      = 0x809E
	SAMPLE_MASK                   = 0x8E51
	PRIMITIVE_RESTART_FIXED_INDEX = 0x8D69
	PRIMITIVE_RESTART             = 0x8F9D // GL 3.1, with glPrimitiveRestartIndex
	DEPTH_CLAMP                   = 0x864F
	TEXTURE_CUBE_MAP_SEAMLESS     = 0x884F

	// FRAMEBUFFER_SRGB enables the sRGB encode of writes and blends to sRGB
	// attachments on desktop GL (3.0 core). OpenGL ES always encodes and has
	// no such capability.
	FRAMEBUFFER_SRGB = 0x8DB9

	// FIRST_VERTEX_CONVENTION makes flat varyings take the first vertex of a
	// primitive (glProvokingVertex, desktop GL 3.2 core). GL's default is the
	// last vertex.
	FIRST_VERTEX_CONVENTION = 0x8E4D

	// Buffer targets
	ARRAY_BUFFER              = 0x8892
	ELEMENT_ARRAY_BUFFER      = 0x8893
	UNIFORM_BUFFER            = 0x8A11
	COPY_READ_BUFFER          = 0x8F36
	COPY_WRITE_BUFFER         = 0x8F37
	PIXEL_PACK_BUFFER         = 0x88EB
	PIXEL_UNPACK_BUFFER       = 0x88EC
	TRANSFORM_FEEDBACK_BUFFER = 0x8C8E

	// Buffer access modes
	READ_ONLY  = 0x88B8
	WRITE_ONLY = 0x88B9
	READ_WRITE = 0x88BA

	// Buffer usage
	STREAM_DRAW  = 0x88E0
	STREAM_READ  = 0x88E1
	STREAM_COPY  = 0x88E2
	STATIC_DRAW  = 0x88E4
	STATIC_READ  = 0x88E5
	STATIC_COPY  = 0x88E6
	DYNAMIC_DRAW = 0x88E8
	DYNAMIC_READ = 0x88E9
	DYNAMIC_COPY = 0x88EA

	// Buffer mapping access flags (GL 3.0+ / ES 3.0+), taken by
	// glMapBufferRange. The old glMapBuffer takes the READ_ONLY/WRITE_ONLY
	// access enums instead, which OpenGL ES does not have:
	// glMapBufferRange is the only mapping entry point there.
	MAP_READ_BIT              = 0x0001
	MAP_WRITE_BIT             = 0x0002
	MAP_INVALIDATE_RANGE_BIT  = 0x0004
	MAP_INVALIDATE_BUFFER_BIT = 0x0008
	MAP_FLUSH_EXPLICIT_BIT    = 0x0010
	MAP_UNSYNCHRONIZED_BIT    = 0x0020

	// Texture units
	TEXTURE0 = 0x84C0

	// Texture targets
	TEXTURE_2D                  = 0x0DE1
	TEXTURE_3D                  = 0x806F
	TEXTURE_2D_ARRAY            = 0x8C1A
	TEXTURE_2D_MULTISAMPLE      = 0x9100
	TEXTURE_CUBE_MAP_ARRAY      = 0x9009
	TEXTURE_CUBE_MAP            = 0x8513
	TEXTURE_CUBE_MAP_POSITIVE_X = 0x8515
	TEXTURE_CUBE_MAP_NEGATIVE_X = 0x8516
	TEXTURE_CUBE_MAP_POSITIVE_Y = 0x8517
	TEXTURE_CUBE_MAP_NEGATIVE_Y = 0x8518
	TEXTURE_CUBE_MAP_POSITIVE_Z = 0x8519
	TEXTURE_CUBE_MAP_NEGATIVE_Z = 0x851A

	// Texture parameters
	TEXTURE_MAG_FILTER     = 0x2800
	TEXTURE_MIN_FILTER     = 0x2801
	TEXTURE_WRAP_S         = 0x2802
	TEXTURE_WRAP_T         = 0x2803
	TEXTURE_WRAP_R         = 0x8072
	TEXTURE_MIN_LOD        = 0x813A
	TEXTURE_MAX_LOD        = 0x813B
	TEXTURE_COMPARE_MODE   = 0x884C
	TEXTURE_COMPARE_FUNC   = 0x884D
	COMPARE_REF_TO_TEXTURE = 0x884E
	TEXTURE_BASE_LEVEL     = 0x813C
	TEXTURE_MAX_LEVEL      = 0x813D
	TEXTURE_MAX_ANISOTROPY = 0x84FE
	// DEPTH_STENCIL_TEXTURE_MODE selects the aspect a depth-stencil texture
	// samples: DEPTH_COMPONENT or STENCIL_INDEX (ES 3.1, GL 4.3).
	DEPTH_STENCIL_TEXTURE_MODE = 0x90EA

	// Texture filter modes
	NEAREST                = 0x2600
	LINEAR                 = 0x2601
	NEAREST_MIPMAP_NEAREST = 0x2700
	LINEAR_MIPMAP_NEAREST  = 0x2701
	NEAREST_MIPMAP_LINEAR  = 0x2702
	LINEAR_MIPMAP_LINEAR   = 0x2703

	// Texture wrap modes
	REPEAT          = 0x2901
	CLAMP_TO_EDGE   = 0x812F
	MIRRORED_REPEAT = 0x8370

	// Pixel formats
	STENCIL_INDEX     = 0x1901
	DEPTH_COMPONENT   = 0x1902
	RED               = 0x1903
	RG                = 0x8227
	RGB               = 0x1907
	RGBA              = 0x1908
	DEPTH_STENCIL     = 0x84F9
	RED_INTEGER       = 0x8D94
	RG_INTEGER        = 0x8228
	RGB_INTEGER       = 0x8D98
	RGBA_INTEGER      = 0x8D99
	BGRA              = 0x80E1
	DEPTH_COMPONENT16 = 0x81A5
	DEPTH_COMPONENT24 = 0x81A6
	DEPTH_COMPONENT32 = 0x81A7
	DEPTH24_STENCIL8  = 0x88F0

	DEPTH_COMPONENT32F = 0x8CAC
	STENCIL_INDEX8     = 0x8D48

	// Internal formats
	R8                = 0x8229
	R16F              = 0x822D
	R32F              = 0x822E
	RG8               = 0x822B
	RG16F             = 0x822F
	RG32F             = 0x8230
	RGB8              = 0x8051
	RGBA8             = 0x8058
	SRGB8             = 0x8C41
	SRGB8_ALPHA8      = 0x8C43
	RGB16F            = 0x881B
	RGBA16F           = 0x881A
	RGB32F            = 0x8815
	RGBA32F           = 0x8814
	R8I               = 0x8231
	R8UI              = 0x8232
	R16I              = 0x8233
	R16UI             = 0x8234
	R32I              = 0x8235
	R32UI             = 0x8236
	RG8I              = 0x8237
	RG8UI             = 0x8238
	RG16I             = 0x8239
	RG16UI            = 0x823A
	RG32I             = 0x823B
	RG32UI            = 0x823C
	RGBA8I            = 0x8D8E
	RGBA8UI           = 0x8D7C
	RGBA16I           = 0x8D88
	RGBA16UI          = 0x8D76
	RGBA32I           = 0x8D82
	RGBA32UI          = 0x8D70
	DEPTH32F_STENCIL8 = 0x8CAD
	R8_SNORM          = 0x8F94
	RG8_SNORM         = 0x8F95
	RGBA8_SNORM       = 0x8F97
	R16               = 0x822A
	RG16              = 0x822C
	RGBA16            = 0x805B
	R16_SNORM         = 0x8F98
	RG16_SNORM        = 0x8F99
	RGBA16_SNORM      = 0x8F9B
	RGB10_A2          = 0x8059
	RGB10_A2UI        = 0x906F
	R11F_G11F_B10F    = 0x8C3A
	RGB9_E5           = 0x8C3D

	// Compressed internal formats: S3TC/DXT (EXT_texture_compression_s3tc,
	// EXT_texture_sRGB / EXT_texture_compression_s3tc_srgb), RGTC (GL 3.0,
	// EXT_texture_compression_rgtc), BPTC (GL 4.2, ARB/EXT_texture_compression_bptc),
	// ETC2/EAC (ES 3.0, ARB_ES3_compatibility) and ASTC (KHR_texture_compression_astc_ldr).
	COMPRESSED_RGBA_S3TC_DXT1_EXT             = 0x83F1
	COMPRESSED_RGBA_S3TC_DXT3_EXT             = 0x83F2
	COMPRESSED_RGBA_S3TC_DXT5_EXT             = 0x83F3
	COMPRESSED_SRGB_ALPHA_S3TC_DXT1_EXT       = 0x8C4D
	COMPRESSED_SRGB_ALPHA_S3TC_DXT3_EXT       = 0x8C4E
	COMPRESSED_SRGB_ALPHA_S3TC_DXT5_EXT       = 0x8C4F
	COMPRESSED_RED_RGTC1                      = 0x8DBB
	COMPRESSED_SIGNED_RED_RGTC1               = 0x8DBC
	COMPRESSED_RG_RGTC2                       = 0x8DBD
	COMPRESSED_SIGNED_RG_RGTC2                = 0x8DBE
	COMPRESSED_RGBA_BPTC_UNORM                = 0x8E8C
	COMPRESSED_SRGB_ALPHA_BPTC_UNORM          = 0x8E8D
	COMPRESSED_RGB_BPTC_SIGNED_FLOAT          = 0x8E8E
	COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT        = 0x8E8F
	COMPRESSED_R11_EAC                        = 0x9270
	COMPRESSED_SIGNED_R11_EAC                 = 0x9271
	COMPRESSED_RG11_EAC                       = 0x9272
	COMPRESSED_SIGNED_RG11_EAC                = 0x9273
	COMPRESSED_RGB8_ETC2                      = 0x9274
	COMPRESSED_SRGB8_ETC2                     = 0x9275
	COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2  = 0x9276
	COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2 = 0x9277
	COMPRESSED_RGBA8_ETC2_EAC                 = 0x9278
	COMPRESSED_SRGB8_ALPHA8_ETC2_EAC          = 0x9279
	COMPRESSED_RGBA_ASTC_4x4_KHR              = 0x93B0
	COMPRESSED_RGBA_ASTC_5x4_KHR              = 0x93B1
	COMPRESSED_RGBA_ASTC_5x5_KHR              = 0x93B2
	COMPRESSED_RGBA_ASTC_6x5_KHR              = 0x93B3
	COMPRESSED_RGBA_ASTC_6x6_KHR              = 0x93B4
	COMPRESSED_RGBA_ASTC_8x5_KHR              = 0x93B5
	COMPRESSED_RGBA_ASTC_8x6_KHR              = 0x93B6
	COMPRESSED_RGBA_ASTC_8x8_KHR              = 0x93B7
	COMPRESSED_RGBA_ASTC_10x5_KHR             = 0x93B8
	COMPRESSED_RGBA_ASTC_10x6_KHR             = 0x93B9
	COMPRESSED_RGBA_ASTC_10x8_KHR             = 0x93BA
	COMPRESSED_RGBA_ASTC_10x10_KHR            = 0x93BB
	COMPRESSED_RGBA_ASTC_12x10_KHR            = 0x93BC
	COMPRESSED_RGBA_ASTC_12x12_KHR            = 0x93BD
	COMPRESSED_SRGB8_ALPHA8_ASTC_4x4_KHR      = 0x93D0
	COMPRESSED_SRGB8_ALPHA8_ASTC_5x4_KHR      = 0x93D1
	COMPRESSED_SRGB8_ALPHA8_ASTC_5x5_KHR      = 0x93D2
	COMPRESSED_SRGB8_ALPHA8_ASTC_6x5_KHR      = 0x93D3
	COMPRESSED_SRGB8_ALPHA8_ASTC_6x6_KHR      = 0x93D4
	COMPRESSED_SRGB8_ALPHA8_ASTC_8x5_KHR      = 0x93D5
	COMPRESSED_SRGB8_ALPHA8_ASTC_8x6_KHR      = 0x93D6
	COMPRESSED_SRGB8_ALPHA8_ASTC_8x8_KHR      = 0x93D7
	COMPRESSED_SRGB8_ALPHA8_ASTC_10x5_KHR     = 0x93D8
	COMPRESSED_SRGB8_ALPHA8_ASTC_10x6_KHR     = 0x93D9
	COMPRESSED_SRGB8_ALPHA8_ASTC_10x8_KHR     = 0x93DA
	COMPRESSED_SRGB8_ALPHA8_ASTC_10x10_KHR    = 0x93DB
	COMPRESSED_SRGB8_ALPHA8_ASTC_12x10_KHR    = 0x93DC
	COMPRESSED_SRGB8_ALPHA8_ASTC_12x12_KHR    = 0x93DD

	// Packed pixel types
	UNSIGNED_INT_2_10_10_10_REV  = 0x8368
	UNSIGNED_INT_10F_11F_11F_REV = 0x8C3B
	UNSIGNED_INT_5_9_9_9_REV     = 0x8C3E

	// Shader types
	FRAGMENT_SHADER = 0x8B30
	VERTEX_SHADER   = 0x8B31
	COMPUTE_SHADER  = 0x91B9

	// Shader parameters
	COMPILE_STATUS       = 0x8B81
	LINK_STATUS          = 0x8B82
	INFO_LOG_LENGTH      = 0x8B84
	ACTIVE_UNIFORMS      = 0x8B86
	ACTIVE_ATTRIBUTES    = 0x8B89
	SHADER_SOURCE_LENGTH = 0x8B88

	// Draw modes
	POINTS         = 0x0000
	LINES          = 0x0001
	LINE_LOOP      = 0x0002
	LINE_STRIP     = 0x0003
	TRIANGLES      = 0x0004
	TRIANGLE_STRIP = 0x0005
	TRIANGLE_FAN   = 0x0006

	// Blend factors
	ZERO                     = 0
	ONE                      = 1
	SRC_COLOR                = 0x0300
	ONE_MINUS_SRC_COLOR      = 0x0301
	SRC_ALPHA                = 0x0302
	ONE_MINUS_SRC_ALPHA      = 0x0303
	DST_ALPHA                = 0x0304
	ONE_MINUS_DST_ALPHA      = 0x0305
	DST_COLOR                = 0x0306
	ONE_MINUS_DST_COLOR      = 0x0307
	SRC_ALPHA_SATURATE       = 0x0308
	CONSTANT_COLOR           = 0x8001
	ONE_MINUS_CONSTANT_COLOR = 0x8002
	CONSTANT_ALPHA           = 0x8003
	ONE_MINUS_CONSTANT_ALPHA = 0x8004

	// Blend equations
	FUNC_ADD              = 0x8006
	FUNC_SUBTRACT         = 0x800A
	FUNC_REVERSE_SUBTRACT = 0x800B
	MIN                   = 0x8007
	MAX                   = 0x8008

	// Depth functions
	NEVER    = 0x0200
	LESS     = 0x0201
	EQUAL    = 0x0202
	LEQUAL   = 0x0203
	GREATER  = 0x0204
	NOTEQUAL = 0x0205
	GEQUAL   = 0x0206
	ALWAYS   = 0x0207

	// Stencil operations
	KEEP      = 0x1E00
	REPLACE   = 0x1E01
	INCR      = 0x1E02
	DECR      = 0x1E03
	INVERT    = 0x150A
	INCR_WRAP = 0x8507
	DECR_WRAP = 0x8508

	// Face culling
	FRONT          = 0x0404
	BACK           = 0x0405
	FRONT_AND_BACK = 0x0408
	CW             = 0x0900
	CCW            = 0x0901

	// Framebuffer
	FRAMEBUFFER              = 0x8D40
	FRAMEBUFFER_BINDING      = 0x8CA6
	READ_FRAMEBUFFER         = 0x8CA8
	DRAW_FRAMEBUFFER         = 0x8CA9
	RENDERBUFFER             = 0x8D41
	COLOR_ATTACHMENT0        = 0x8CE0
	DEPTH_ATTACHMENT         = 0x8D00
	STENCIL_ATTACHMENT       = 0x8D20
	DEPTH_STENCIL_ATTACHMENT = 0x821A
	FRAMEBUFFER_COMPLETE     = 0x8CD5

	// Pixel storage
	PACK_ALIGNMENT   = 0x0D05
	UNPACK_ALIGNMENT = 0x0CF5

	// Clear bits
	COLOR_BUFFER_BIT   = 0x00004000
	DEPTH_BUFFER_BIT   = 0x00000100
	STENCIL_BUFFER_BIT = 0x00000400

	// Clear buffer target (for glClearBufferfv/iv/uiv)
	COLOR = 0x1800

	// Get parameters
	VENDOR                           = 0x1F00
	RENDERER                         = 0x1F01
	VERSION                          = 0x1F02
	SHADING_LANGUAGE_VERSION         = 0x8B8C
	EXTENSIONS                       = 0x1F03
	NUM_EXTENSIONS                   = 0x821D
	MAX_TEXTURE_SIZE                 = 0x0D33
	MAX_3D_TEXTURE_SIZE              = 0x8073
	MAX_TEXTURE_IMAGE_UNITS          = 0x8872
	MAX_ARRAY_TEXTURE_LAYERS         = 0x88FF
	MAX_VERTEX_ATTRIBS               = 0x8869
	MAX_VERTEX_ATTRIB_BINDINGS       = 0x82DA
	MAX_VERTEX_ATTRIB_STRIDE         = 0x82E5
	MAX_VERTEX_UNIFORM_COMPONENTS    = 0x8B4A
	MAX_FRAGMENT_UNIFORM_COMPONENTS  = 0x8B49
	MAX_VERTEX_UNIFORM_BLOCKS        = 0x8A2B
	MAX_FRAGMENT_UNIFORM_BLOCKS      = 0x8A2D
	MAX_UNIFORM_BUFFER_BINDINGS      = 0x8A2F
	MAX_UNIFORM_BLOCK_SIZE           = 0x8A30
	UNIFORM_BUFFER_OFFSET_ALIGNMENT  = 0x8A34
	MAX_COMBINED_TEXTURE_IMAGE_UNITS = 0x8B4D
	MAX_COLOR_ATTACHMENTS            = 0x8CDF
	MAX_DRAW_BUFFERS                 = 0x8824
	MAX_RENDERBUFFER_SIZE            = 0x84E8
	MAX_SAMPLES                      = 0x8D57
	MAX_ELEMENT_INDEX                = 0x8D6B
	MAX_VARYING_COMPONENTS           = 0x8B4B

	// Shader storage buffer (GL 4.3+ / ES 3.1+)
	MAX_VERTEX_SHADER_STORAGE_BLOCKS       = 0x90D6
	MAX_FRAGMENT_SHADER_STORAGE_BLOCKS     = 0x90DA
	MAX_COMPUTE_SHADER_STORAGE_BLOCKS      = 0x90DB
	MAX_SHADER_STORAGE_BLOCK_SIZE          = 0x90DE
	SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT = 0x90DF
	MAX_VERTEX_IMAGE_UNIFORMS              = 0x90CA
	MAX_FRAGMENT_IMAGE_UNIFORMS            = 0x90CE

	// Compute shader parameters (GL 4.3+ / ES 3.1+)
	MAX_COMPUTE_SHARED_MEMORY_SIZE = 0x8262

	// Anisotropic filtering
	MAX_TEXTURE_MAX_ANISOTROPY = 0x84FF

	// VAO
	VERTEX_ARRAY_BINDING = 0x85B5

	// Sync objects
	SYNC_GPU_COMMANDS_COMPLETE = 0x9117
	ALREADY_SIGNALED           = 0x911A
	TIMEOUT_EXPIRED            = 0x911B
	CONDITION_SATISFIED        = 0x911C
	WAIT_FAILED                = 0x911D
	SYNC_FLUSH_COMMANDS_BIT    = 0x00000001
	TIMEOUT_IGNORED            = 0xFFFFFFFFFFFFFFFF

	// Compute shader constants (OpenGL ES 3.1+ / OpenGL 4.3+)
	MAX_COMPUTE_WORK_GROUP_COUNT       = 0x91BE
	MAX_COMPUTE_WORK_GROUP_SIZE        = 0x91BF
	MAX_COMPUTE_WORK_GROUP_INVOCATIONS = 0x90EB

	// Memory barrier bits (OpenGL ES 3.1+ / OpenGL 4.2+)
	VERTEX_ATTRIB_ARRAY_BARRIER_BIT = 0x00000001
	ELEMENT_ARRAY_BARRIER_BIT       = 0x00000002
	UNIFORM_BARRIER_BIT             = 0x00000004
	TEXTURE_FETCH_BARRIER_BIT       = 0x00000008
	SHADER_IMAGE_ACCESS_BARRIER_BIT = 0x00000020
	COMMAND_BARRIER_BIT             = 0x00000040
	PIXEL_BUFFER_BARRIER_BIT        = 0x00000080
	TEXTURE_UPDATE_BARRIER_BIT      = 0x00000100
	BUFFER_UPDATE_BARRIER_BIT       = 0x00000200
	FRAMEBUFFER_BARRIER_BIT         = 0x00000400
	TRANSFORM_FEEDBACK_BARRIER_BIT  = 0x00000800
	ATOMIC_COUNTER_BARRIER_BIT      = 0x00001000
	SHADER_STORAGE_BARRIER_BIT      = 0x00002000
	ALL_BARRIER_BITS                = 0xFFFFFFFF

	// Indirect dispatch buffer (OpenGL ES 3.1+ / OpenGL 4.3+)
	DISPATCH_INDIRECT_BUFFER = 0x90EE

	// Indirect draw buffer (OpenGL ES 3.1+ / OpenGL 4.0+)
	DRAW_INDIRECT_BUFFER = 0x8F3F

	// Shader storage buffer (OpenGL ES 3.1+ / OpenGL 4.3+)
	SHADER_STORAGE_BUFFER = 0x90D2

	// Query objects (GL 3.3+ / GL_EXT_disjoint_timer_query)
	TIMESTAMP    = 0x8E28
	QUERY_RESULT = 0x8866

	// Sync object status (GL 3.2+)
	SIGNALED    = 0x9119
	SYNC_STATUS = 0x9114

	// Pixel storage (GL 3.0+ / ES 3.0+)
	UNPACK_ROW_LENGTH   = 0x0CF2
	UNPACK_IMAGE_HEIGHT = 0x806E
)

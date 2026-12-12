# Codegen input: lists only differences, which the codegen merges. See codegen/README.md.
"""Complete documentation for the wgpu API.

This defines the base API docs. Backends add docs to their added/changed elements. This file was first populated with Claude AI, which was fed the Typescript definition ('index.d.ts' with docstrings).
"""

from markers import Enum, Flag, Struct

class BufferUsage(Flag):
    """Bit flags describing how a GPUBuffer can be used. Combine them with the bitwise OR operator.

    The usage is set when creating the buffer (see the usage field of structs.BufferDescriptor) and cannot be changed afterwards.
    Using a buffer in a way that was not declared here results in a validation error.

    Attributes:
        MAP_READ: The buffer can be mapped for reading by the CPU (see flags.MapMode.READ). Can only be combined with COPY_DST.
        MAP_WRITE: The buffer can be mapped for writing by the CPU (see flags.MapMode.WRITE). Can only be combined with COPY_SRC.
        COPY_SRC: The buffer can be the source of a copy operation, e.g. the source of GPUCommandEncoder.copy_buffer_to_buffer().
        COPY_DST: The buffer can be the destination of a copy or write operation, e.g. GPUQueue.write_buffer() or GPUCommandEncoder.clear_buffer().
        INDEX: The buffer can be used as an index buffer, see GPURenderCommandsMixin.set_index_buffer().
        VERTEX: The buffer can be used as a vertex buffer, see GPURenderCommandsMixin.set_vertex_buffer().
        UNIFORM: The buffer can be bound as a uniform buffer, see enums.BufferBindingType.uniform.
        STORAGE: The buffer can be bound as a storage buffer, see enums.BufferBindingType.storage.
        INDIRECT: The buffer can be used to source indirect draw or dispatch parameters, e.g. GPURenderCommandsMixin.draw_indirect().
        QUERY_RESOLVE: The buffer can be the destination of GPUCommandEncoder.resolve_query_set().
    """

class MapMode(Flag):
    """Bit flags that specify whether a buffer is mapped for reading or writing.

    Used in the mode argument of the GPUBuffer.map_async() method. The mode must match the
    flags.BufferUsage of the buffer: READ requires flags.BufferUsage.MAP_READ, WRITE requires flags.BufferUsage.MAP_WRITE.

    Attributes:
        READ: Map the buffer for reading. Requires the buffer to have flags.BufferUsage.MAP_READ.
        WRITE: Map the buffer for writing. Requires the buffer to have flags.BufferUsage.MAP_WRITE.
    """

class TextureUsage(Flag):
    """Bit flags describing how a GPUTexture can be used. Combine them with the bitwise OR operator.

    The usage is set when creating the texture (see the usage field of structs.TextureDescriptor).
    Texture views can restrict the usage further (see the usage field of structs.TextureViewDescriptor).

    Attributes:
        COPY_SRC: The texture can be the source of a copy operation, e.g. GPUCommandEncoder.copy_texture_to_buffer().
        COPY_DST: The texture can be the destination of a copy or write operation, e.g. GPUQueue.write_texture().
        TEXTURE_BINDING: The texture can be bound for sampling in a shader, see structs.TextureBindingLayout.
        STORAGE_BINDING: The texture can be bound as a storage texture in a shader, see structs.StorageTextureBindingLayout.
        RENDER_ATTACHMENT: The texture can be used as a color or depth/stencil attachment in a render pass, see structs.RenderPassDescriptor.
        TRANSIENT_ATTACHMENT: The texture is a transient attachment: its contents only live for the duration of a render pass and may never be written to memory. Must be combined with RENDER_ATTACHMENT only, and used with enums.StoreOp.discard.
    """

class ShaderStage(Flag):
    """Bit flags that specify in which shader stages a resource is visible.

    Used in the visibility field of structs.BindGroupLayoutEntry.

    Attributes:
        VERTEX: The vertex shader stage.
        FRAGMENT: The fragment shader stage.
        COMPUTE: The compute shader stage.
    """

class ColorWrite(Flag):
    """Bit flags that specify which color channels of a render target are written to.

    Used in the write_mask field of structs.ColorTargetState.

    Attributes:
        RED: Write the red channel.
        GREEN: Write the green channel.
        BLUE: Write the blue channel.
        ALPHA: Write the alpha channel.
        ALL: Write all channels (RED, GREEN, BLUE and ALPHA).
    """

class PowerPreference(Enum):
    """Hint for which kind of adapter to select.

    Used in the power_preference field of structs.RequestAdapterOptions. This is only a hint;
    the implementation may ignore it.

    Attributes:
        low_power: Prefer an adapter that uses little power, e.g. an integrated GPU.
        high_performance: Prefer an adapter with the highest performance, e.g. a discrete GPU.
    """

class FeatureName(Enum):
    """Names of optional features that an adapter may support and a device may request.

    Available features can be inspected via the features property of GPUAdapter. Features
    are enabled by listing them in the required_features field of structs.DeviceDescriptor.
    The features of the device are available via the features property of GPUDevice.

    Attributes:
        core_features_and_limits: Indicates that the adapter supports the core WebGPU features and limits (as opposed to compatibility mode).
        depth_clip_control: Allows disabling depth clipping, see the unclipped_depth field of structs.PrimitiveState.
        depth32float_stencil8: Enables enums.TextureFormat.depth32float_stencil8.
        texture_compression_bc: Enables the BC (S3TC, RGTC, BPTC) compressed texture formats, e.g. enums.TextureFormat.bc1_rgba_unorm.
        texture_compression_bc_sliced_d3: Allows the BC compressed formats to be used with enums.TextureDimension.d3 textures. Requires enums.FeatureName.texture_compression_bc.
        texture_compression_etc2: Enables the ETC2 and EAC compressed texture formats, e.g. enums.TextureFormat.etc2_rgb8unorm.
        texture_compression_astc: Enables the ASTC compressed texture formats, e.g. enums.TextureFormat.astc_4x4_unorm.
        texture_compression_astc_sliced_d3: Allows the ASTC compressed formats to be used with enums.TextureDimension.d3 textures. Requires enums.FeatureName.texture_compression_astc.
        timestamp_query: Enables timestamp queries, see enums.QueryType.timestamp and structs.RenderPassTimestampWrites.
        indirect_first_instance: Allows a non-zero first_instance in indirect draw commands, e.g. GPURenderCommandsMixin.draw_indirect().
        shader_f16: Allows the use of the f16 type in WGSL shaders (the enable f16 directive).
        rg11b10ufloat_renderable: Allows enums.TextureFormat.rg11b10ufloat to be used as a render attachment, with blending and multisampling.
        bgra8unorm_storage: Allows enums.TextureFormat.bgra8unorm to be used as a storage texture.
        float32_filterable: Allows 32-bit float textures to be filtered, i.e. used with a filtering sampler.
        float32_blendable: Allows 32-bit float color attachments to be used with blending.
        clip_distances: Allows the clip_distances built-in in WGSL vertex shaders, for user-defined clip planes.
        dual_source_blending: Allows blending with a second fragment shader output, see enums.BlendFactor.src1.
        subgroups: Allows the use of subgroup operations in WGSL shaders.
        texture_formats_tier1: Enables additional texture format capabilities, including the 16-bit normalized formats (e.g. enums.TextureFormat.r16unorm), and more storage and render support for existing formats.
        texture_formats_tier2: Enables further texture format capabilities, such as read-write storage access for more formats. Requires enums.FeatureName.texture_formats_tier1.
        primitive_index: Allows the primitive_index built-in in WGSL fragment shaders.
        texture_component_swizzle: Allows swizzling the components of a texture view, see the swizzle field of structs.TextureViewDescriptor.
    """

class BufferMapState(Enum):
    """The mapping state of a GPUBuffer, available via the map_state property of GPUBuffer.

    Attributes:
        unmapped: The buffer is not mapped; it can be used by the GPU.
        pending: A GPUBuffer.map_async() call is in progress but has not yet completed.
        mapped: The buffer is mapped and its memory can be accessed using GPUBuffer.get_mapped_range().
    """

class TextureDimension(Enum):
    """The dimensionality of a GPUTexture.

    Used in the dimension field of structs.TextureDescriptor.

    Attributes:
        d1: A one-dimensional texture, with only a width.
        d2: A two-dimensional texture, with width and height. Also used for 2D array textures and cube maps (via layers).
        d3: A three-dimensional (volume) texture, with width, height and depth.
    """

class TextureViewDimension(Enum):
    """The dimensionality of a GPUTextureView, i.e. how a texture is interpreted when bound to a shader.

    Used in the dimension field of structs.TextureViewDescriptor and the view_dimension field of
    structs.TextureBindingLayout and structs.StorageTextureBindingLayout.

    Attributes:
        d1: A one-dimensional view; corresponds to texture_1d in WGSL.
        d2: A two-dimensional view of a single layer; corresponds to texture_2d in WGSL.
        d2_array: A view of an array of 2D layers; corresponds to texture_2d_array in WGSL.
        cube: A cube map view consisting of six 2D layers; corresponds to texture_cube in WGSL.
        cube_array: A view of an array of cube maps (a multiple of six layers); corresponds to texture_cube_array in WGSL.
        d3: A three-dimensional view; corresponds to texture_3d in WGSL.
    """

class TextureAspect(Enum):
    """Which aspect (part) of a texture a view or copy operation refers to.

    This is mostly relevant for depth-stencil formats, which have separate depth and stencil aspects.

    Attributes:
        all: All available aspects of the texture format.
        stencil_only: Only the stencil aspect of a depth-stencil format.
        depth_only: Only the depth aspect of a depth-stencil format.
    """

class TextureFormat(Enum):
    """The pixel format of a GPUTexture.

    Names are of the form: channels, bit size per channel, and a type suffix.
    The suffixes mean: unorm = unsigned normalized (0..1), snorm = signed normalized (-1..1),
    uint/sint = unsigned/signed integer, float = floating point, and srgb = the color
    is stored in sRGB and automatically converted to linear when sampled (and back when written).
    Some formats require a feature (see enums.FeatureName), and not all formats can be used with all usages (see flags.TextureUsage).

    Attributes:
        r8unorm: One channel (red), 8-bit unsigned normalized.
        r8snorm: One channel (red), 8-bit signed normalized.
        r8uint: One channel (red), 8-bit unsigned integer.
        r8sint: One channel (red), 8-bit signed integer.
        r16unorm: One channel (red), 16-bit unsigned normalized. Requires enums.FeatureName.texture_formats_tier1.
        r16snorm: One channel (red), 16-bit signed normalized. Requires enums.FeatureName.texture_formats_tier1.
        r16uint: One channel (red), 16-bit unsigned integer.
        r16sint: One channel (red), 16-bit signed integer.
        r16float: One channel (red), 16-bit floating point.
        rg8unorm: Two channels (red, green), 8-bit unsigned normalized each.
        rg8snorm: Two channels (red, green), 8-bit signed normalized each.
        rg8uint: Two channels (red, green), 8-bit unsigned integer each.
        rg8sint: Two channels (red, green), 8-bit signed integer each.
        r32uint: One channel (red), 32-bit unsigned integer.
        r32sint: One channel (red), 32-bit signed integer.
        r32float: One channel (red), 32-bit floating point.
        rg16unorm: Two channels (red, green), 16-bit unsigned normalized each. Requires enums.FeatureName.texture_formats_tier1.
        rg16snorm: Two channels (red, green), 16-bit signed normalized each. Requires enums.FeatureName.texture_formats_tier1.
        rg16uint: Two channels (red, green), 16-bit unsigned integer each.
        rg16sint: Two channels (red, green), 16-bit signed integer each.
        rg16float: Two channels (red, green), 16-bit floating point each.
        rgba8unorm: Four channels (red, green, blue, alpha), 8-bit unsigned normalized each.
        rgba8unorm_srgb: Four channels (RGBA), 8-bit unsigned normalized each, with sRGB encoding of the color channels.
        rgba8snorm: Four channels (RGBA), 8-bit signed normalized each.
        rgba8uint: Four channels (RGBA), 8-bit unsigned integer each.
        rgba8sint: Four channels (RGBA), 8-bit signed integer each.
        bgra8unorm: Four channels in blue, green, red, alpha order, 8-bit unsigned normalized each. Often the preferred canvas format, see GPU.get_preferred_canvas_format().
        bgra8unorm_srgb: Four channels in BGRA order, 8-bit unsigned normalized each, with sRGB encoding of the color channels.
        rgb9e5ufloat: Packed 32-bit format with three 9-bit unsigned float mantissas (RGB) and a shared 5-bit exponent. Not renderable.
        rgb10a2uint: Packed 32-bit format with 10-bit unsigned integer RGB channels and a 2-bit unsigned integer alpha.
        rgb10a2unorm: Packed 32-bit format with 10-bit unsigned normalized RGB channels and a 2-bit unsigned normalized alpha.
        rg11b10ufloat: Packed 32-bit format with unsigned floating point R and G (11 bits each) and B (10 bits). Renderable only with enums.FeatureName.rg11b10ufloat_renderable.
        rg32uint: Two channels (red, green), 32-bit unsigned integer each.
        rg32sint: Two channels (red, green), 32-bit signed integer each.
        rg32float: Two channels (red, green), 32-bit floating point each.
        rgba16unorm: Four channels (RGBA), 16-bit unsigned normalized each. Requires enums.FeatureName.texture_formats_tier1.
        rgba16snorm: Four channels (RGBA), 16-bit signed normalized each. Requires enums.FeatureName.texture_formats_tier1.
        rgba16uint: Four channels (RGBA), 16-bit unsigned integer each.
        rgba16sint: Four channels (RGBA), 16-bit signed integer each.
        rgba16float: Four channels (RGBA), 16-bit floating point each.
        rgba32uint: Four channels (RGBA), 32-bit unsigned integer each.
        rgba32sint: Four channels (RGBA), 32-bit signed integer each.
        rgba32float: Four channels (RGBA), 32-bit floating point each.
        stencil8: A stencil-only format with 8 bits per pixel.
        depth16unorm: A depth-only format with 16-bit unsigned normalized depth.
        depth24plus: A depth-only format with at least 24 bits of depth. The exact representation is implementation-defined and cannot be copied to a buffer.
        depth24plus_stencil8: A depth-stencil format with at least 24 bits of depth and 8 bits of stencil. The depth aspect cannot be copied to a buffer.
        depth32float: A depth-only format with 32-bit floating point depth.
        depth32float_stencil8: A depth-stencil format with 32-bit floating point depth and 8 bits of stencil. Requires enums.FeatureName.depth32float_stencil8.
        bc1_rgba_unorm: BC1 (DXT1) compressed RGBA, unsigned normalized. 4x4 blocks of 8 bytes. Requires enums.FeatureName.texture_compression_bc.
        bc1_rgba_unorm_srgb: BC1 (DXT1) compressed RGBA with sRGB encoding. Requires enums.FeatureName.texture_compression_bc.
        bc2_rgba_unorm: BC2 (DXT3) compressed RGBA, unsigned normalized. 4x4 blocks of 16 bytes. Requires enums.FeatureName.texture_compression_bc.
        bc2_rgba_unorm_srgb: BC2 (DXT3) compressed RGBA with sRGB encoding. Requires enums.FeatureName.texture_compression_bc.
        bc3_rgba_unorm: BC3 (DXT5) compressed RGBA, unsigned normalized. 4x4 blocks of 16 bytes. Requires enums.FeatureName.texture_compression_bc.
        bc3_rgba_unorm_srgb: BC3 (DXT5) compressed RGBA with sRGB encoding. Requires enums.FeatureName.texture_compression_bc.
        bc4_r_unorm: BC4 compressed single channel, unsigned normalized. Requires enums.FeatureName.texture_compression_bc.
        bc4_r_snorm: BC4 compressed single channel, signed normalized. Requires enums.FeatureName.texture_compression_bc.
        bc5_rg_unorm: BC5 compressed two channels, unsigned normalized. Requires enums.FeatureName.texture_compression_bc.
        bc5_rg_snorm: BC5 compressed two channels, signed normalized. Requires enums.FeatureName.texture_compression_bc.
        bc6h_rgb_ufloat: BC6H compressed HDR RGB, unsigned float. Requires enums.FeatureName.texture_compression_bc.
        bc6h_rgb_float: BC6H compressed HDR RGB, signed float. Requires enums.FeatureName.texture_compression_bc.
        bc7_rgba_unorm: BC7 compressed RGBA, unsigned normalized. Requires enums.FeatureName.texture_compression_bc.
        bc7_rgba_unorm_srgb: BC7 compressed RGBA with sRGB encoding. Requires enums.FeatureName.texture_compression_bc.
        etc2_rgb8unorm: ETC2 compressed RGB, 8 bits per channel, unsigned normalized. Requires enums.FeatureName.texture_compression_etc2.
        etc2_rgb8unorm_srgb: ETC2 compressed RGB with sRGB encoding. Requires enums.FeatureName.texture_compression_etc2.
        etc2_rgb8a1unorm: ETC2 compressed RGB with 1-bit punch-through alpha, unsigned normalized. Requires enums.FeatureName.texture_compression_etc2.
        etc2_rgb8a1unorm_srgb: ETC2 compressed RGB with 1-bit alpha and sRGB encoding. Requires enums.FeatureName.texture_compression_etc2.
        etc2_rgba8unorm: ETC2 compressed RGBA, 8 bits per channel, unsigned normalized. Requires enums.FeatureName.texture_compression_etc2.
        etc2_rgba8unorm_srgb: ETC2 compressed RGBA with sRGB encoding. Requires enums.FeatureName.texture_compression_etc2.
        eac_r11unorm: EAC compressed single channel, 11-bit unsigned normalized. Requires enums.FeatureName.texture_compression_etc2.
        eac_r11snorm: EAC compressed single channel, 11-bit signed normalized. Requires enums.FeatureName.texture_compression_etc2.
        eac_rg11unorm: EAC compressed two channels, 11-bit unsigned normalized each. Requires enums.FeatureName.texture_compression_etc2.
        eac_rg11snorm: EAC compressed two channels, 11-bit signed normalized each. Requires enums.FeatureName.texture_compression_etc2.
        astc_4x4_unorm: ASTC compressed RGBA with 4x4 blocks, unsigned normalized. Requires enums.FeatureName.texture_compression_astc.
        astc_4x4_unorm_srgb: ASTC compressed RGBA with 4x4 blocks and sRGB encoding. Requires enums.FeatureName.texture_compression_astc.
        astc_5x4_unorm: ASTC compressed RGBA with 5x4 blocks, unsigned normalized. Requires enums.FeatureName.texture_compression_astc.
        astc_5x4_unorm_srgb: ASTC compressed RGBA with 5x4 blocks and sRGB encoding. Requires enums.FeatureName.texture_compression_astc.
        astc_5x5_unorm: ASTC compressed RGBA with 5x5 blocks, unsigned normalized. Requires enums.FeatureName.texture_compression_astc.
        astc_5x5_unorm_srgb: ASTC compressed RGBA with 5x5 blocks and sRGB encoding. Requires enums.FeatureName.texture_compression_astc.
        astc_6x5_unorm: ASTC compressed RGBA with 6x5 blocks, unsigned normalized. Requires enums.FeatureName.texture_compression_astc.
        astc_6x5_unorm_srgb: ASTC compressed RGBA with 6x5 blocks and sRGB encoding. Requires enums.FeatureName.texture_compression_astc.
        astc_6x6_unorm: ASTC compressed RGBA with 6x6 blocks, unsigned normalized. Requires enums.FeatureName.texture_compression_astc.
        astc_6x6_unorm_srgb: ASTC compressed RGBA with 6x6 blocks and sRGB encoding. Requires enums.FeatureName.texture_compression_astc.
        astc_8x5_unorm: ASTC compressed RGBA with 8x5 blocks, unsigned normalized. Requires enums.FeatureName.texture_compression_astc.
        astc_8x5_unorm_srgb: ASTC compressed RGBA with 8x5 blocks and sRGB encoding. Requires enums.FeatureName.texture_compression_astc.
        astc_8x6_unorm: ASTC compressed RGBA with 8x6 blocks, unsigned normalized. Requires enums.FeatureName.texture_compression_astc.
        astc_8x6_unorm_srgb: ASTC compressed RGBA with 8x6 blocks and sRGB encoding. Requires enums.FeatureName.texture_compression_astc.
        astc_8x8_unorm: ASTC compressed RGBA with 8x8 blocks, unsigned normalized. Requires enums.FeatureName.texture_compression_astc.
        astc_8x8_unorm_srgb: ASTC compressed RGBA with 8x8 blocks and sRGB encoding. Requires enums.FeatureName.texture_compression_astc.
        astc_10x5_unorm: ASTC compressed RGBA with 10x5 blocks, unsigned normalized. Requires enums.FeatureName.texture_compression_astc.
        astc_10x5_unorm_srgb: ASTC compressed RGBA with 10x5 blocks and sRGB encoding. Requires enums.FeatureName.texture_compression_astc.
        astc_10x6_unorm: ASTC compressed RGBA with 10x6 blocks, unsigned normalized. Requires enums.FeatureName.texture_compression_astc.
        astc_10x6_unorm_srgb: ASTC compressed RGBA with 10x6 blocks and sRGB encoding. Requires enums.FeatureName.texture_compression_astc.
        astc_10x8_unorm: ASTC compressed RGBA with 10x8 blocks, unsigned normalized. Requires enums.FeatureName.texture_compression_astc.
        astc_10x8_unorm_srgb: ASTC compressed RGBA with 10x8 blocks and sRGB encoding. Requires enums.FeatureName.texture_compression_astc.
        astc_10x10_unorm: ASTC compressed RGBA with 10x10 blocks, unsigned normalized. Requires enums.FeatureName.texture_compression_astc.
        astc_10x10_unorm_srgb: ASTC compressed RGBA with 10x10 blocks and sRGB encoding. Requires enums.FeatureName.texture_compression_astc.
        astc_12x10_unorm: ASTC compressed RGBA with 12x10 blocks, unsigned normalized. Requires enums.FeatureName.texture_compression_astc.
        astc_12x10_unorm_srgb: ASTC compressed RGBA with 12x10 blocks and sRGB encoding. Requires enums.FeatureName.texture_compression_astc.
        astc_12x12_unorm: ASTC compressed RGBA with 12x12 blocks, unsigned normalized. Requires enums.FeatureName.texture_compression_astc.
        astc_12x12_unorm_srgb: ASTC compressed RGBA with 12x12 blocks and sRGB encoding. Requires enums.FeatureName.texture_compression_astc.
    """

class AddressMode(Enum):
    """How a sampler handles texture coordinates outside the 0..1 range, per axis.

    Used in the address_mode_u, address_mode_v and address_mode_w fields of structs.SamplerDescriptor.

    Attributes:
        clamp_to_edge: Coordinates are clamped to the range 0..1, so the edge texels are repeated.
        repeat: The texture tiles: only the fractional part of the coordinate is used.
        mirror_repeat: The texture tiles, but is mirrored every other repetition.
    """

class FilterMode(Enum):
    """How a sampler filters texels when a texture is magnified or minified.

    Used in the mag_filter and min_filter fields of structs.SamplerDescriptor.

    Attributes:
        nearest: Use the value of the nearest texel.
        linear: Linearly interpolate between the nearest texels.
    """

class MipmapFilterMode(Enum):
    """How a sampler filters between mip levels.

    Used in the mipmap_filter field of structs.SamplerDescriptor.

    Attributes:
        nearest: Use the nearest mip level.
        linear: Linearly interpolate between the two nearest mip levels.
    """

class CompareFunction(Enum):
    """A comparison function, used for depth testing, stencil testing and comparison samplers.

    The comparison is made as: new_value (the incoming fragment, or the sampled reference) compared to
    the existing value. If the comparison is true, the test passes.

    Attributes:
        never: The comparison never passes.
        less: Passes if the new value is less than the existing value.
        equal: Passes if the new value is equal to the existing value.
        less_equal: Passes if the new value is less than or equal to the existing value.
        greater: Passes if the new value is greater than the existing value.
        not_equal: Passes if the new value is not equal to the existing value.
        greater_equal: Passes if the new value is greater than or equal to the existing value.
        always: The comparison always passes.
    """

class BufferBindingType(Enum):
    """The type of a buffer binding in a bind group layout.

    Used in the type field of structs.BufferBindingLayout.

    Attributes:
        uniform: A uniform buffer: read-only, limited in size, and fast. Requires flags.BufferUsage.UNIFORM.
        storage: A read-write storage buffer. Requires flags.BufferUsage.STORAGE.
        read_only_storage: A read-only storage buffer. Requires flags.BufferUsage.STORAGE.
    """

class SamplerBindingType(Enum):
    """The type of a sampler binding in a bind group layout.

    Used in the type field of structs.SamplerBindingLayout.

    Attributes:
        filtering: A sampler that may filter (linear) texels. Can be used with textures of sample type float, but not unfilterable_float.
        non_filtering: A sampler that only uses nearest filtering. Can be used with any float texture.
        comparison: A comparison sampler, used for depth textures (see the compare field of structs.SamplerDescriptor).
    """

class TextureSampleType(Enum):
    """The type of values that is returned when sampling a texture in a shader.

    Used in the sample_type field of structs.TextureBindingLayout.

    Attributes:
        float: Floating point values; the texture can be sampled with a filtering sampler.
        unfilterable_float: Floating point values, but the texture cannot be filtered (e.g. 32-bit float without enums.FeatureName.float32_filterable).
        depth: Depth values, as returned from depth textures. Can be sampled as float, or with a comparison sampler.
        sint: Signed integer values.
        uint: Unsigned integer values.
    """

class StorageTextureAccess(Enum):
    """How a storage texture can be accessed by a shader.

    Used in the access field of structs.StorageTextureBindingLayout.

    Attributes:
        write_only: The shader can only write to the texture.
        read_only: The shader can only read from the texture.
        read_write: The shader can both read from and write to the texture.
    """

class CompilationMessageType(Enum):
    """The severity of a GPUCompilationMessage.

    Attributes:
        error: An error; the shader module is invalid.
        warning: A warning; the shader module is valid but something may be wrong.
        info: An informational message.
    """

class PipelineErrorReason(Enum):
    """The reason for a GPUPipelineError.

    Available via the reason property of GPUPipelineError.

    Attributes:
        validation: The pipeline failed validation, e.g. because of an invalid descriptor or shader.
        internal: An internal error occurred when creating the pipeline, e.g. the shader could not be compiled by the backend.
    """

class AutoLayoutMode(Enum):
    """Indicates that a pipeline layout should be derived automatically from the shader code.

    Used as the layout field of structs.ComputePipelineDescriptor and structs.RenderPipelineDescriptor.
    The resulting bind group layouts can be retrieved with GPUPipelineBase.get_bind_group_layout().

    Attributes:
        auto: Derive the pipeline layout from the shader.
    """

class PrimitiveTopology(Enum):
    """How vertices are assembled into primitives.

    Used in the topology field of structs.PrimitiveState.

    Attributes:
        point_list: Each vertex defines a point.
        line_list: Each pair of vertices defines a separate line.
        line_strip: Each vertex after the first defines a line to the previous vertex.
        triangle_list: Each triple of vertices defines a separate triangle.
        triangle_strip: Each vertex after the first two defines a triangle with the previous two vertices.
    """

class FrontFace(Enum):
    """Defines which winding order of a triangle is considered front-facing.

    Used in the front_face field of structs.PrimitiveState.

    Attributes:
        ccw: Triangles with counter-clockwise vertices (in framebuffer space) are front-facing.
        cw: Triangles with clockwise vertices (in framebuffer space) are front-facing.
    """

class CullMode(Enum):
    """Defines which faces of triangles are culled (not drawn).

    Used in the cull_mode field of structs.PrimitiveState.

    Attributes:
        none: No faces are culled.
        front: Front-facing triangles are culled.
        back: Back-facing triangles are culled.
    """

class BlendFactor(Enum):
    """A factor that is multiplied with the source or destination color or alpha in blending.

    Used in the src_factor and dst_factor fields of structs.BlendComponent. In the descriptions,
    src is the output of the fragment shader and dst is the existing value in the render target.

    Attributes:
        zero: Factor 0.
        one: Factor 1.
        src: The source color, per component.
        one_minus_src: One minus the source color, per component.
        src_alpha: The source alpha.
        one_minus_src_alpha: One minus the source alpha.
        dst: The destination color, per component.
        one_minus_dst: One minus the destination color, per component.
        dst_alpha: The destination alpha.
        one_minus_dst_alpha: One minus the destination alpha.
        src_alpha_saturated: The minimum of the source alpha and one minus the destination alpha (for color), and 1 for alpha.
        constant: The blend constant color, see GPURenderPassEncoder.set_blend_constant().
        one_minus_constant: One minus the blend constant color.
        src1: The second source color output of the fragment shader. Requires enums.FeatureName.dual_source_blending.
        one_minus_src1: One minus the second source color. Requires enums.FeatureName.dual_source_blending.
        src1_alpha: The second source alpha. Requires enums.FeatureName.dual_source_blending.
        one_minus_src1_alpha: One minus the second source alpha. Requires enums.FeatureName.dual_source_blending.
    """

class BlendOperation(Enum):
    """The operation used to combine the scaled source and destination values in blending.

    Used in the operation field of structs.BlendComponent.

    Attributes:
        add: Result is source plus destination.
        subtract: Result is source minus destination.
        reverse_subtract: Result is destination minus source.
        min: Result is the minimum of source and destination (blend factors are ignored).
        max: Result is the maximum of source and destination (blend factors are ignored).
    """

class StencilOperation(Enum):
    """The operation performed on the stencil buffer value after a stencil or depth test.

    Used in the fail_op, depth_fail_op and pass_op fields of structs.StencilFaceState.

    Attributes:
        keep: Keep the current stencil value.
        zero: Set the stencil value to zero.
        replace: Replace the stencil value with the stencil reference value, see GPURenderPassEncoder.set_stencil_reference().
        invert: Bitwise invert the current stencil value.
        increment_clamp: Increment the stencil value, clamping to the maximum.
        decrement_clamp: Decrement the stencil value, clamping to zero.
        increment_wrap: Increment the stencil value, wrapping to zero on overflow.
        decrement_wrap: Decrement the stencil value, wrapping to the maximum on underflow.
    """

class IndexFormat(Enum):
    """The data type of the indices in an index buffer.

    Used in the index_format argument of the GPURenderCommandsMixin.set_index_buffer() method
    and the strip_index_format field of structs.PrimitiveState.

    Attributes:
        uint16: Indices are 16-bit unsigned integers.
        uint32: Indices are 32-bit unsigned integers.
    """

class VertexFormat(Enum):
    """The format of a vertex attribute in a vertex buffer.

    Used in the format field of structs.VertexAttribute. The name consists of the component type and
    bit size, optionally followed by xN for the number of components. The shader sees the data as
    float (for unorm, snorm and float formats), i32 (for sint) or u32 (for uint), with the same number of components.

    Attributes:
        uint8: One 8-bit unsigned integer.
        uint8x2: Two 8-bit unsigned integers.
        uint8x4: Four 8-bit unsigned integers.
        sint8: One 8-bit signed integer.
        sint8x2: Two 8-bit signed integers.
        sint8x4: Four 8-bit signed integers.
        unorm8: One 8-bit unsigned normalized value (0..1).
        unorm8x2: Two 8-bit unsigned normalized values (0..1).
        unorm8x4: Four 8-bit unsigned normalized values (0..1).
        snorm8: One 8-bit signed normalized value (-1..1).
        snorm8x2: Two 8-bit signed normalized values (-1..1).
        snorm8x4: Four 8-bit signed normalized values (-1..1).
        uint16: One 16-bit unsigned integer.
        uint16x2: Two 16-bit unsigned integers.
        uint16x4: Four 16-bit unsigned integers.
        sint16: One 16-bit signed integer.
        sint16x2: Two 16-bit signed integers.
        sint16x4: Four 16-bit signed integers.
        unorm16: One 16-bit unsigned normalized value (0..1).
        unorm16x2: Two 16-bit unsigned normalized values (0..1).
        unorm16x4: Four 16-bit unsigned normalized values (0..1).
        snorm16: One 16-bit signed normalized value (-1..1).
        snorm16x2: Two 16-bit signed normalized values (-1..1).
        snorm16x4: Four 16-bit signed normalized values (-1..1).
        float16: One 16-bit float.
        float16x2: Two 16-bit floats.
        float16x4: Four 16-bit floats.
        float32: One 32-bit float.
        float32x2: Two 32-bit floats.
        float32x3: Three 32-bit floats.
        float32x4: Four 32-bit floats.
        uint32: One 32-bit unsigned integer.
        uint32x2: Two 32-bit unsigned integers.
        uint32x3: Three 32-bit unsigned integers.
        uint32x4: Four 32-bit unsigned integers.
        sint32: One 32-bit signed integer.
        sint32x2: Two 32-bit signed integers.
        sint32x3: Three 32-bit signed integers.
        sint32x4: Four 32-bit signed integers.
        unorm10_10_10_2: A packed 32-bit value with three 10-bit and one 2-bit unsigned normalized components, presented as a vec4 of float.
        unorm8x4_bgra: Four 8-bit unsigned normalized values stored in BGRA order, presented to the shader in RGBA order.
    """

class VertexStepMode(Enum):
    """How often a vertex buffer is advanced.

    Used in the step_mode field of structs.VertexBufferLayout.

    Attributes:
        vertex: The buffer is advanced for each vertex.
        instance: The buffer is advanced for each instance.
    """

class LoadOp(Enum):
    """What happens to the contents of an attachment at the start of a render pass.

    Used in the load_op fields of structs.RenderPassColorAttachment and structs.RenderPassDepthStencilAttachment.

    Attributes:
        load: Keep the existing contents of the attachment.
        clear: Clear the attachment to the clear value (e.g. the clear_value field of structs.RenderPassColorAttachment). Clearing is preferred over load when the old contents are not needed; it can be faster, especially on tiled GPUs.
    """

class StoreOp(Enum):
    """What happens to the contents of an attachment at the end of a render pass.

    Used in the store_op fields of structs.RenderPassColorAttachment and structs.RenderPassDepthStencilAttachment.

    Attributes:
        store: Store the results of the render pass in the attachment.
        discard: Discard the results; the contents of the attachment become undefined (zero-initialized when next used).
    """

class QueryType(Enum):
    """The type of queries in a GPUQuerySet.

    Used in the type field of structs.QuerySetDescriptor.

    Attributes:
        occlusion: Occlusion queries count the number of samples that pass the depth and stencil tests, see GPURenderPassEncoder.begin_occlusion_query().
        timestamp: Timestamp queries record GPU timestamps. Requires enums.FeatureName.timestamp_query.
    """

class CanvasAlphaMode(Enum):
    """How the alpha channel of a canvas texture is interpreted when compositing with the page or window.

    Used in the alpha_mode field of structs.CanvasConfiguration.

    Attributes:
        opaque: The alpha channel is ignored and the canvas is treated as fully opaque.
        premultiplied: The color channels are expected to be premultiplied by the alpha channel.
    """

class CanvasToneMappingMode(Enum):
    """How the content of a canvas is tone mapped when displayed.

    Used in the mode field of structs.CanvasToneMapping.

    Attributes:
        standard: Color values are clamped to the standard dynamic range (SDR) of the display.
        extended: Color values may exceed the SDR range, up to the dynamic range of the display (HDR).
    """

class DeviceLostReason(Enum):
    """The reason a GPUDevice was lost.

    Available via the reason property of GPUDeviceLostInfo.

    Attributes:
        unknown: The device was lost for a reason other than being destroyed, e.g. a driver crash or hardware removal.
        destroyed: The device was lost because GPUDevice.destroy() was called.
    """

class ErrorFilter(Enum):
    """The type of error that is captured by an error scope.

    Used in the filter argument of the GPUDevice.push_error_scope() method.

    Attributes:
        validation: Captures GPUValidationError errors, which signal incorrect API usage.
        out_of_memory: Captures GPUOutOfMemoryError errors, which signal that there was not enough memory for an operation.
        internal: Captures GPUInternalError errors, which signal failures not caused by incorrect usage (e.g. implementation limits).
    """

class RequestAdapterOptions(Struct):
    """Options for requesting an adapter.

    Used as the options argument of the GPU.request_adapter() method.

    Attributes:
        feature_level: The feature level to request: 'core' (default) or 'compatibility'. Core implies the default limits and enums.FeatureName.core_features_and_limits; compatibility has stricter, more widely supported defaults and no features. If the implementation cannot enforce the compatibility rules it treats the request as core. If the level is not supported, no adapter is returned.
        power_preference: Hint for the kind of adapter to select, see enums.PowerPreference. It may influence which adapter is chosen (mainly in multi-GPU systems), but never whether an adapter is returned.
        force_fallback_adapter: If true, only a fallback adapter may be returned (no adapter if unsupported). If false, a fallback adapter may still be returned; check the is_fallback_adapter property of GPUAdapterInfo to avoid it.
        xr_compatible: If true, the adapter must be compatible with XR (virtual/augmented reality) sessions. Mostly relevant in browsers.
    """

class DeviceDescriptor(Struct):
    """Descriptor for requesting a device.

    Used as the descriptor argument of the GPUAdapter.request_device() method.

    Attributes:
        label: A human-readable label for the device, used in debugging and error messages.
        required_features: A list of enums.FeatureName that the device must support. The request fails if the adapter cannot provide them. Exactly this set of features, no more and no less, is allowed on the resulting device.
        required_limits: A mapping of limit names to the values the device requires; the request fails if the adapter cannot provide them. Unspecified limits get their default value. Validation on the device uses these exact limits, not the (possibly higher) limits of the adapter.
        default_queue: A structs.QueueDescriptor with options for the default queue of the device.
    """

class BufferDescriptor(Struct):
    """Descriptor for creating a GPUBuffer.

    Used as the descriptor argument of the GPUDevice.create_buffer() method.

    Attributes:
        label: A human-readable label for the buffer, used in debugging and error messages.
        size: The size of the buffer in bytes.
        usage: The allowed usages of the buffer, a combination of flags.BufferUsage.
        mapped_at_creation: If true, the buffer is created in a mapped state so GPUBuffer.get_mapped_range() can be called immediately, which is useful to set initial data. This is allowed even without flags.BufferUsage.MAP_READ or flags.BufferUsage.MAP_WRITE. The size must then be a multiple of 4.
    """

class TextureDescriptor(Struct):
    """Descriptor for creating a GPUTexture.

    Used as the descriptor argument of the GPUDevice.create_texture() method.

    Attributes:
        label: A human-readable label for the texture, used in debugging and error messages.
        size: The size of the texture as a structs.Extent3D, or a tuple of (width, height, depth_or_array_layers). Height and depth default to 1.
        mip_level_count: The number of mip levels. Defaults to 1.
        sample_count: The number of samples per pixel, for multisampled textures. Must be 1 or 4. Defaults to 1.
        dimension: The dimensionality of the texture, see enums.TextureDimension. Defaults to d2.
        format: The pixel format of the texture, see enums.TextureFormat.
        usage: The allowed usages of the texture, a combination of flags.TextureUsage.
        view_formats: Additional enums.TextureFormat values that views of this texture may use in GPUTexture.create_view(). They must be view-compatible with the texture format: equal, or (on devices with enums.FeatureName.core_features_and_limits) differing only in sRGB-ness. Adding formats can hurt performance on some systems, so only add what is needed.
        texture_binding_view_dimension: Compatibility mode only: on devices without enums.FeatureName.core_features_and_limits, views of this texture must have this enums.TextureViewDimension. A default is chosen if omitted. Ignored on core devices.
    """

class TextureViewDescriptor(Struct):
    """Descriptor for creating a GPUTextureView.

    Used as the descriptor argument of the GPUTexture.create_view() method. Unspecified fields
    get a default derived from the texture, so by default the view covers the whole texture.

    Attributes:
        label: A human-readable label for the texture view, used in debugging and error messages.
        format: The format of the view, see enums.TextureFormat. Must be the texture format or one of its view_formats. Defaults to the texture format.
        dimension: The dimensionality of the view, see enums.TextureViewDimension. Defaults to a dimension matching the texture.
        usage: The usages the view will be used for, a subset of the usage of the texture (see flags.TextureUsage). If 0 or omitted, defaults to all usages of the texture; this fails if the view format does not support all of them, in which case set it explicitly.
        aspect: Which aspect of the texture the view refers to, see enums.TextureAspect. Defaults to all.
        base_mip_level: The first mip level accessible via the view. Defaults to 0.
        mip_level_count: The number of mip levels accessible via the view. Defaults to all levels from base_mip_level.
        base_array_layer: The first array layer accessible via the view. Defaults to 0.
        array_layer_count: The number of array layers accessible via the view. Defaults to all layers from base_array_layer.
        swizzle: A string of four characters (default 'rgba') that defines how the components of the view are mapped, e.g. 'bgra'. Allowed characters are r, g, b, a, 0 and 1. Requires enums.FeatureName.texture_component_swizzle.
    """

class ExternalTextureDescriptor(Struct):
    """Descriptor for importing an external texture, such as a video frame.

    Used as the descriptor argument of the GPUDevice.import_external_texture() method.

    Attributes:
        label: A human-readable label for the external texture, used in debugging and error messages.
        source: The source of the image data, e.g. a video element or video frame. Only meaningful in browser environments.
        color_space: The color space of the source image, e.g. 'srgb'. Defaults to 'srgb'.
    """

class SamplerDescriptor(Struct):
    """Descriptor for creating a GPUSampler.

    Used as the descriptor argument of the GPUDevice.create_sampler() method.

    Attributes:
        label: A human-readable label for the sampler, used in debugging and error messages.
        address_mode_u: How to handle texture coordinates outside 0..1 along the u (x) axis, see enums.AddressMode. Defaults to clamp_to_edge.
        address_mode_v: How to handle texture coordinates outside 0..1 along the v (y) axis, see enums.AddressMode. Defaults to clamp_to_edge.
        address_mode_w: How to handle texture coordinates outside 0..1 along the w (z) axis, see enums.AddressMode. Defaults to clamp_to_edge.
        mag_filter: The filter used when the sampled area is smaller than or equal to one texel (magnification), see enums.FilterMode. Defaults to nearest.
        min_filter: The filter used when the sampled area is larger than one texel (minification), see enums.FilterMode. Defaults to nearest.
        mipmap_filter: How to filter between mip levels, see enums.MipmapFilterMode. Defaults to nearest.
        lod_min_clamp: The minimum level of detail used when sampling. Defaults to 0.
        lod_max_clamp: The maximum level of detail used when sampling. Defaults to 32.
        compare: If set, makes this a comparison sampler using this enums.CompareFunction. Used for sampling depth textures. Filtering results of comparison samplers are implementation-dependent.
        max_anisotropy: The maximum anisotropy for anisotropic filtering: 1 (default) disables it. Values above 1 require all filters to be linear. The value is clamped to the platform maximum (typically 16).
    """

class BindGroupLayoutDescriptor(Struct):
    """Descriptor for creating a GPUBindGroupLayout.

    Used as the descriptor argument of the GPUDevice.create_bind_group_layout() method.

    Attributes:
        label: A human-readable label for the bind group layout, used in debugging and error messages.
        entries: A list of structs.BindGroupLayoutEntry describing the resources in the bind group.
    """

class BindGroupLayoutEntry(Struct):
    """Describes a single binding in a bind group layout.

    Exactly one of buffer, sampler, texture, storage_texture and external_texture must be set,
    which determines the type of resource that is bound.

    Attributes:
        binding: The binding number, matching the @binding attribute in the shader.
        visibility: The shader stages in which the resource is visible, a combination of flags.ShaderStage.
        buffer: If set, a structs.BufferBindingLayout: the entry is a buffer binding.
        sampler: If set, a structs.SamplerBindingLayout: the entry is a sampler binding.
        texture: If set, a structs.TextureBindingLayout: the entry is a sampled texture binding.
        storage_texture: If set, a structs.StorageTextureBindingLayout: the entry is a storage texture binding.
        external_texture: If set, a structs.ExternalTextureBindingLayout: the entry is an external texture binding.
    """

class BufferBindingLayout(Struct):
    """Describes the layout of a buffer binding.

    Used in the buffer field of structs.BindGroupLayoutEntry.

    Attributes:
        type: The type of buffer binding, see enums.BufferBindingType. Defaults to uniform.
        has_dynamic_offset: If true, an offset can be given in GPUBindingCommandsMixin.set_bind_group() when binding. Defaults to false.
        min_binding_size: The minimum size in bytes of a buffer bound to this entry; bindings are always validated against it in GPUDevice.create_bind_group(). If non-zero, pipeline creation also checks it against the minimum binding size of the shader variable. If 0 (default), that check is skipped at pipeline creation and done at draw/dispatch time instead.
    """

class SamplerBindingLayout(Struct):
    """Describes the layout of a sampler binding.

    Used in the sampler field of structs.BindGroupLayoutEntry.

    Attributes:
        type: The type of sampler binding, see enums.SamplerBindingType. Defaults to filtering.
    """

class TextureBindingLayout(Struct):
    """Describes the layout of a sampled texture binding.

    Used in the texture field of structs.BindGroupLayoutEntry.

    Attributes:
        sample_type: The type of values returned when sampling, see enums.TextureSampleType. Defaults to float.
        view_dimension: The dimension of texture views that can be bound, see enums.TextureViewDimension. Defaults to d2.
        multisampled: If true, the bound texture must be multisampled. Defaults to false.
    """

class StorageTextureBindingLayout(Struct):
    """Describes the layout of a storage texture binding.

    Used in the storage_texture field of structs.BindGroupLayoutEntry.

    Attributes:
        access: How the shader can access the texture, see enums.StorageTextureAccess. Defaults to write_only.
        format: The enums.TextureFormat that the bound texture view must have.
        view_dimension: The dimension of texture views that can be bound, see enums.TextureViewDimension. Defaults to d2.
    """

class ExternalTextureBindingLayout(Struct):
    """Describes the layout of an external texture binding.

    Used in the external_texture field of structs.BindGroupLayoutEntry. It has no fields.
    """

class BindGroupDescriptor(Struct):
    """Descriptor for creating a GPUBindGroup.

    Used as the descriptor argument of the GPUDevice.create_bind_group() method.

    Attributes:
        label: A human-readable label for the bind group, used in debugging and error messages.
        layout: The GPUBindGroupLayout that this bind group conforms to.
        entries: A list of structs.BindGroupEntry with the resources to bind. Must match the layout.
    """

class BindGroupEntry(Struct):
    """A single resource binding in a bind group.

    Used in the entries field of structs.BindGroupDescriptor.

    Attributes:
        binding: The binding number, matching the binding field of the corresponding structs.BindGroupLayoutEntry.
        resource: The resource to bind: a GPUSampler, GPUTexture (as its default view), GPUTextureView, GPUBuffer (the whole buffer), structs.BufferBinding, or GPUExternalTexture. Must match the type in the corresponding layout entry.
    """

class BufferBinding(Struct):
    """Describes a range of a GPUBuffer to bind.

    Can be used as the resource field of structs.BindGroupEntry.

    Attributes:
        buffer: The GPUBuffer to bind.
        offset: The offset in bytes into the buffer where the binding starts. Defaults to 0.
        size: The size in bytes of the binding. Defaults to the remainder of the buffer after offset.
    """

class PipelineLayoutDescriptor(Struct):
    """Descriptor for creating a GPUPipelineLayout.

    Used as the descriptor argument of the GPUDevice.create_pipeline_layout() method.

    Attributes:
        label: A human-readable label for the pipeline layout, used in debugging and error messages.
        bind_group_layouts: A list of GPUBindGroupLayout (or None for unused groups) used by the pipeline. The Nth element corresponds to @group(N) in the shader.
        immediate_size: The size in bytes of the immediate data (small data set with GPUBindingCommandsMixin.set_immediates()). Defaults to 0.
    """

class ShaderModuleDescriptor(Struct):
    """Descriptor for creating a GPUShaderModule.

    Used as the descriptor argument of the GPUDevice.create_shader_module() method.

    Attributes:
        label: A human-readable label for the shader module, used in debugging and error messages.
        code: The shader source code, in WGSL.
        compilation_hints: An optional list of structs.ShaderModuleCompilationHint that may help the implementation compile early. Hints only affect performance, are not validated, and only apply to the entry points they name (there is no default entry point).
    """

class ShaderModuleCompilationHint(Struct):
    """A hint for the compilation of a shader module.

    Used in the compilation_hints field of structs.ShaderModuleDescriptor. These are optional and only
    affect performance, not behavior.

    Attributes:
        entry_point: The name of the shader entry point that the hint applies to.
        layout: The GPUPipelineLayout that the entry point will be used with, or enums.AutoLayoutMode.auto (the default pipeline layout for that entry point).
    """

class PipelineErrorInit(Struct):
    """Initialization options for a GPUPipelineError.

    Used as the options argument of the GPUPipelineError constructor.

    Attributes:
        reason: The reason for the error, see enums.PipelineErrorReason.
    """

class ProgrammableStage(Struct):
    """Describes a programmable (shader) stage of a pipeline.

    This is the base for structs.VertexState, structs.FragmentState and the compute field of
    structs.ComputePipelineDescriptor.

    Attributes:
        module: The GPUShaderModule containing the shader code.
        entry_point: The name of the entry point function in the shader. Optional if the module has only one entry point for this stage.
        constants: A mapping of the identifiers of pipeline-overridable constants in the shader to the values to use. A key is the numeric id (if the shader declares one) or the name of the constant. Values are converted to the WGSL type of the constant; a failed conversion is a validation error.
    """

class ComputePipelineDescriptor(Struct):
    """Descriptor for creating a GPUComputePipeline.

    Used as the descriptor argument of the GPUDevice.create_compute_pipeline() method.

    Attributes:
        label: A human-readable label for the pipeline, used in debugging and error messages.
        layout: The GPUPipelineLayout for the pipeline, or enums.AutoLayoutMode.auto to derive it from the shader(s). With auto, the pipeline cannot share bind groups with other pipelines.
        compute: A structs.ProgrammableStage describing the compute shader.
    """

class RenderPipelineDescriptor(Struct):
    """Descriptor for creating a GPURenderPipeline.

    Used as the descriptor argument of the GPUDevice.create_render_pipeline() method.

    Attributes:
        label: A human-readable label for the pipeline, used in debugging and error messages.
        layout: The GPUPipelineLayout for the pipeline, or enums.AutoLayoutMode.auto to derive it from the shader(s). With auto, the pipeline cannot share bind groups with other pipelines.
        vertex: A structs.VertexState describing the vertex shader and vertex buffers.
        primitive: A structs.PrimitiveState describing how primitives are assembled and rasterized.
        depth_stencil: An optional structs.DepthStencilState. If omitted, the pipeline does not use a depth-stencil attachment.
        multisample: A structs.MultisampleState describing multisampling.
        fragment: An optional structs.FragmentState describing the fragment shader and render targets. If omitted, the pipeline has no color output (e.g. for depth-only passes).
    """

class PrimitiveState(Struct):
    """Describes how a render pipeline assembles and rasterizes primitives.

    Used in the primitive field of structs.RenderPipelineDescriptor.

    Attributes:
        topology: How vertices are assembled into primitives, see enums.PrimitiveTopology. Defaults to triangle_list.
        strip_index_format: The enums.IndexFormat of the index buffer, which sets the primitive restart value (0xFFFF for uint16, 0xFFFFFFFF for uint32). Only allowed for strip topologies, where it is required for indexed draws and must match the format given to GPURenderCommandsMixin.set_index_buffer().
        front_face: Which winding order is front-facing, see enums.FrontFace. Defaults to ccw.
        cull_mode: Which faces to cull, see enums.CullMode. Defaults to none.
        unclipped_depth: If true, primitives are not clipped by the near and far planes. Requires enums.FeatureName.depth_clip_control.
    """

class MultisampleState(Struct):
    """Describes the multisampling of a render pipeline.

    Used in the multisample field of structs.RenderPipelineDescriptor.

    Attributes:
        count: The number of samples per pixel. Must be 1 or 4. The pipeline is only compatible with attachments that have a matching sample count. Defaults to 1.
        mask: A bitmask that determines which samples are written to. Defaults to 0xFFFFFFFF.
        alpha_to_coverage_enabled: If true, the alpha output of the fragment shader is used to generate a coverage mask. Defaults to false.
    """

class FragmentState(Struct):
    """Describes the fragment shader stage and render targets of a render pipeline.

    Used in the fragment field of structs.RenderPipelineDescriptor. Extends structs.ProgrammableStage.

    Attributes:
        module: The GPUShaderModule containing the fragment shader code.
        entry_point: The name of the fragment entry point in the shader. Optional if the module has only one fragment entry point.
        constants: A mapping of the identifiers of pipeline-overridable constants in the shader to the values to use. A key is the numeric id (if the shader declares one) or the name of the constant. Values are converted to the WGSL type of the constant; a failed conversion is a validation error.
        targets: A list of structs.ColorTargetState (or None for unused slots), one for each color attachment.
    """

class ColorTargetState(Struct):
    """Describes a color render target of a render pipeline.

    Used in the targets field of structs.FragmentState.

    Attributes:
        format: The enums.TextureFormat of this color target. The pipeline is only compatible with render passes that use a view of this format in the corresponding color attachment.
        blend: An optional structs.BlendState. If omitted, blending is disabled and the fragment output replaces the target.
        write_mask: Which channels are written, a combination of flags.ColorWrite. Defaults to ALL.
    """

class BlendState(Struct):
    """Describes how blending is performed for a color target.

    Used in the blend field of structs.ColorTargetState.

    Attributes:
        color: A structs.BlendComponent for the color (RGB) channels.
        alpha: A structs.BlendComponent for the alpha channel.
    """

class BlendComponent(Struct):
    """Describes how the blending of a single component (color or alpha) is performed.

    The result is: operation(src * src_factor, dst * dst_factor).

    Attributes:
        operation: The enums.BlendOperation used to combine the scaled values. Defaults to add.
        src_factor: The enums.BlendFactor applied to the source (fragment shader output). Defaults to one.
        dst_factor: The enums.BlendFactor applied to the destination (existing target value). Defaults to zero.
    """

class DepthStencilState(Struct):
    """Describes the depth and stencil state of a render pipeline.

    Used in the depth_stencil field of structs.RenderPipelineDescriptor.

    Attributes:
        format: The enums.TextureFormat of the depth-stencil attachment that this pipeline is compatible with.
        depth_write_enabled: If true, depth values of fragments that pass the depth test are written to the attachment.
        depth_compare: The enums.CompareFunction used for the depth test.
        stencil_front: A structs.StencilFaceState for front-facing primitives.
        stencil_back: A structs.StencilFaceState for back-facing primitives.
        stencil_read_mask: Bitmask applied to the stencil values before comparison. Defaults to 0xFFFFFFFF.
        stencil_write_mask: Bitmask that determines which bits of the stencil buffer are written. Defaults to 0xFFFFFFFF.
        depth_bias: A constant depth value added to each fragment. Defaults to 0.
        depth_bias_slope_scale: A depth bias that scales with the slope of the primitive. Defaults to 0.
        depth_bias_clamp: The maximum (or minimum, if negative) depth bias of a fragment. Defaults to 0.
    """

class StencilFaceState(Struct):
    """Describes the stencil operations for one face (front or back) of primitives.

    Used in the stencil_front and stencil_back fields of structs.DepthStencilState.

    Attributes:
        compare: The enums.CompareFunction used to compare the stencil reference with the stencil value. Defaults to always.
        fail_op: The enums.StencilOperation performed if the stencil test fails. Defaults to keep.
        depth_fail_op: The enums.StencilOperation performed if the stencil test passes but the depth test fails. Defaults to keep.
        pass_op: The enums.StencilOperation performed if both the stencil and depth tests pass. Defaults to keep.
    """

class VertexState(Struct):
    """Describes the vertex shader stage and vertex buffers of a render pipeline.

    Used in the vertex field of structs.RenderPipelineDescriptor. Extends structs.ProgrammableStage.

    Attributes:
        module: The GPUShaderModule containing the vertex shader code.
        entry_point: The name of the vertex entry point in the shader. Optional if the module has only one vertex entry point.
        constants: A mapping of the identifiers of pipeline-overridable constants in the shader to the values to use. A key is the numeric id (if the shader declares one) or the name of the constant. Values are converted to the WGSL type of the constant; a failed conversion is a validation error.
        buffers: A list of structs.VertexBufferLayout (or None for unused slots) describing the vertex buffers.
    """

class VertexBufferLayout(Struct):
    """Describes the layout of a vertex buffer.

    Used in the buffers field of structs.VertexState.

    Attributes:
        array_stride: The stride in bytes between consecutive elements in the buffer.
        step_mode: How often the buffer is advanced, see enums.VertexStepMode. Defaults to vertex.
        attributes: A list of structs.VertexAttribute describing the attributes in each element.
    """

class VertexAttribute(Struct):
    """Describes a single vertex attribute within a vertex buffer.

    Used in the attributes field of structs.VertexBufferLayout.

    Attributes:
        format: The enums.VertexFormat of the attribute.
        offset: The offset in bytes of the attribute from the start of an element in the buffer.
        shader_location: The location number of the attribute in the vertex shader (the @location attribute).
    """

class TexelCopyBufferLayout(Struct):
    """Describes the layout of texel data in a buffer or in a block of memory.

    Used as the data_layout argument of the GPUQueue.write_texture() method. Also see structs.TexelCopyBufferInfo.

    Attributes:
        offset: The offset in bytes into the data where the texel data starts. Defaults to 0.
        bytes_per_row: The stride in bytes between the start of consecutive rows of texel blocks. Required if the copy has more than one row of texel blocks. Must be a multiple of 256 for buffer copies (not for GPUQueue.write_texture()).
        rows_per_image: The number of rows of texel blocks per image (layer or slice); times bytes_per_row it is the stride between images. Required if the copy has more than one image.
    """

class TexelCopyBufferInfo(Struct):
    """Describes a buffer and the layout of texel data in it.

    Used as source or destination in GPUCommandEncoder.copy_buffer_to_texture() and GPUCommandEncoder.copy_texture_to_buffer().
    Extends structs.TexelCopyBufferLayout.

    Attributes:
        offset: The offset in bytes into the buffer where the texel data starts. Defaults to 0.
        bytes_per_row: The stride in bytes between the start of consecutive rows of texel blocks. Required if the copy has more than one row. Must be a multiple of 256.
        rows_per_image: The number of rows of texel blocks per image (layer or slice). Required if the copy has more than one image.
        buffer: The GPUBuffer that contains (or will contain) the texel data.
    """

class TexelCopyTextureInfo(Struct):
    """Describes a texture and the part of it that is the source or destination of a copy.

    Used in GPUCommandEncoder.copy_buffer_to_texture(), GPUCommandEncoder.copy_texture_to_buffer(),
    GPUCommandEncoder.copy_texture_to_texture() and GPUQueue.write_texture().

    Attributes:
        texture: The GPUTexture to copy to or from.
        mip_level: The mip level to copy to or from. Defaults to 0.
        origin: The origin of the copy in the texture, as a structs.Origin3D or a tuple (x, y, z). Defaults to (0, 0, 0).
        aspect: Which aspect of the texture to copy, see enums.TextureAspect. Defaults to all.
    """

class CopyExternalImageDestInfo(Struct):
    """Describes the destination texture of GPUQueue.copy_external_image_to_texture().

    Extends structs.TexelCopyTextureInfo with color space information.

    Attributes:
        texture: The GPUTexture to copy to.
        mip_level: The mip level to copy to. Defaults to 0.
        origin: The origin of the copy in the texture, as a structs.Origin3D or a tuple (x, y, z). Defaults to (0, 0, 0).
        aspect: Which aspect of the texture to copy to, see enums.TextureAspect. Defaults to all.
        color_space: The color space to encode the copied image data in, e.g. 'srgb'. Defaults to 'srgb'.
        premultiplied_alpha: If true, the color channels are premultiplied by the alpha channel when written. Defaults to false.
    """

class CopyExternalImageSourceInfo(Struct):
    """Describes the source of GPUQueue.copy_external_image_to_texture().

    Used as the source argument of that method.

    Attributes:
        source: The image source, e.g. an image, canvas or video frame. The data is captured when GPUQueue.copy_external_image_to_texture() is called. Only meaningful in browser environments (in Python, e.g. an array or PIL image may be supported).
        origin: The origin in the source image to start copying from, as a structs.Origin2D or a tuple (x, y). Defaults to (0, 0).
        flip_y: If true, the image is flipped vertically: the bottom row of the source region is copied to the first row of the destination region. The origin field is still relative to the top-left corner. Defaults to false.
    """

class CommandBufferDescriptor(Struct):
    """Descriptor for a GPUCommandBuffer.

    Used as the descriptor argument of the GPUCommandEncoder.finish() method.

    Attributes:
        label: A human-readable label for the command buffer, used in debugging and error messages.
    """

class CommandEncoderDescriptor(Struct):
    """Descriptor for creating a GPUCommandEncoder.

    Used as the descriptor argument of the GPUDevice.create_command_encoder() method.

    Attributes:
        label: A human-readable label for the command encoder, used in debugging and error messages.
    """

class ComputePassTimestampWrites(Struct):
    """Describes where to write timestamps for a compute pass.

    Used in the timestamp_writes field of structs.ComputePassDescriptor. Requires enums.FeatureName.timestamp_query.

    Attributes:
        query_set: The GPUQuerySet (of type enums.QueryType.timestamp) to write the timestamps to.
        beginning_of_pass_write_index: The index in the query set where the timestamp at the start of the pass is written. If omitted, no timestamp is written.
        end_of_pass_write_index: The index in the query set where the timestamp at the end of the pass is written. If omitted, no timestamp is written.
    """

class ComputePassDescriptor(Struct):
    """Descriptor for beginning a compute pass.

    Used as the descriptor argument of the GPUCommandEncoder.begin_compute_pass() method.

    Attributes:
        label: A human-readable label for the compute pass, used in debugging and error messages.
        timestamp_writes: An optional structs.ComputePassTimestampWrites for recording timestamps of the pass.
    """

class RenderPassTimestampWrites(Struct):
    """Describes where to write timestamps for a render pass.

    Used in the timestamp_writes field of structs.RenderPassDescriptor. Requires enums.FeatureName.timestamp_query.

    Attributes:
        query_set: The GPUQuerySet (of type enums.QueryType.timestamp) to write the timestamps to.
        beginning_of_pass_write_index: The index in the query set where the timestamp at the start of the pass is written. If omitted, no timestamp is written.
        end_of_pass_write_index: The index in the query set where the timestamp at the end of the pass is written. If omitted, no timestamp is written.
    """

class RenderPassDescriptor(Struct):
    """Descriptor for beginning a render pass.

    Used as the descriptor argument of the GPUCommandEncoder.begin_render_pass() method.

    Attributes:
        label: A human-readable label for the render pass, used in debugging and error messages.
        color_attachments: A list of structs.RenderPassColorAttachment (or None for unused slots) that the pass renders to. Attachments may not alias each other or any resource used inside the pass.
        depth_stencil_attachment: An optional structs.RenderPassDepthStencilAttachment for depth and stencil.
        occlusion_query_set: An optional GPUQuerySet of type enums.QueryType.occlusion, to store occlusion query results in.
        timestamp_writes: An optional structs.RenderPassTimestampWrites for recording timestamps of the pass.
        max_draw_count: A hint for the maximum number of draw calls in the pass, used by some implementations to size internal work. The default is fine unless more draws are expected. Defaults to 50000000.
    """

class RenderPassColorAttachment(Struct):
    """Describes a color attachment of a render pass.

    Used in the color_attachments field of structs.RenderPassDescriptor.

    Attributes:
        view: The GPUTextureView to render to. Its texture must have flags.TextureUsage.RENDER_ATTACHMENT.
        depth_slice: For 3D textures, the index of the depth slice to render to.
        resolve_target: An optional GPUTextureView to resolve the (multisampled) view into at the end of the pass.
        clear_value: The color to clear the attachment to if load_op is clear, as a structs.Color or a tuple (r, g, b, a). Defaults to transparent black.
        load_op: What to do with the existing contents at the start of the pass, see enums.LoadOp.
        store_op: What to do with the results at the end of the pass, see enums.StoreOp.
    """

class RenderPassDepthStencilAttachment(Struct):
    """Describes the depth-stencil attachment of a render pass.

    Used in the depth_stencil_attachment field of structs.RenderPassDescriptor.

    Attributes:
        view: The GPUTextureView to use as depth-stencil attachment. Its texture must have flags.TextureUsage.RENDER_ATTACHMENT.
        depth_clear_value: The value to clear the depth aspect to if depth_load_op is clear. Must be between 0 and 1.
        depth_load_op: What to do with the existing depth values at the start of the pass, see enums.LoadOp. Required unless depth_read_only is true.
        depth_store_op: What to do with the depth values at the end of the pass, see enums.StoreOp. Required unless depth_read_only is true.
        depth_read_only: If true, the depth aspect is read-only in the pass (it is not written to). Defaults to false.
        stencil_clear_value: The value to clear the stencil aspect to if stencil_load_op is clear. Truncated to the bit size of the stencil aspect (the least significant bits are kept). Defaults to 0.
        stencil_load_op: What to do with the existing stencil values at the start of the pass, see enums.LoadOp. Required unless stencil_read_only is true.
        stencil_store_op: What to do with the stencil values at the end of the pass, see enums.StoreOp. Required unless stencil_read_only is true.
        stencil_read_only: If true, the stencil aspect is read-only in the pass (it is not written to). Defaults to false.
    """

class RenderPassLayout(Struct):
    """Describes the attachment formats of a render pass or render bundle.

    This is the base of structs.RenderBundleEncoderDescriptor. A render pipeline can only be used with
    passes (or bundles) whose layout is compatible with the pipeline.

    Attributes:
        label: A human-readable label, used in debugging and error messages.
        color_formats: A list of enums.TextureFormat (or None for unused slots) of the color attachments.
        depth_stencil_format: The enums.TextureFormat of the depth-stencil attachment, if any.
        sample_count: The number of samples per pixel of the attachments. Defaults to 1.
    """

class RenderBundleDescriptor(Struct):
    """Descriptor for a GPURenderBundle.

    Used as the descriptor argument of the GPURenderBundleEncoder.finish() method.

    Attributes:
        label: A human-readable label for the render bundle, used in debugging and error messages.
    """

class RenderBundleEncoderDescriptor(Struct):
    """Descriptor for creating a GPURenderBundleEncoder.

    Used as the descriptor argument of the GPUDevice.create_render_bundle_encoder() method.
    Extends structs.RenderPassLayout.

    Attributes:
        label: A human-readable label for the render bundle encoder, used in debugging and error messages.
        color_formats: A list of enums.TextureFormat (or None for unused slots) of the color attachments the bundle will be used with.
        depth_stencil_format: The enums.TextureFormat of the depth-stencil attachment the bundle will be used with, if any.
        sample_count: The number of samples per pixel of the attachments the bundle will be used with. Defaults to 1.
        depth_read_only: If true, the bundle does not write to the depth aspect. Defaults to false.
        stencil_read_only: If true, the bundle does not write to the stencil aspect. Defaults to false.
    """

class QueueDescriptor(Struct):
    """Descriptor for a GPUQueue.

    Used in the default_queue field of structs.DeviceDescriptor.

    Attributes:
        label: A human-readable label for the queue, used in debugging and error messages.
    """

class QuerySetDescriptor(Struct):
    """Descriptor for creating a GPUQuerySet.

    Used as the descriptor argument of the GPUDevice.create_query_set() method.

    Attributes:
        label: A human-readable label for the query set, used in debugging and error messages.
        type: The type of queries in the set, see enums.QueryType.
        count: The number of queries in the set.
    """

class CanvasToneMapping(Struct):
    """Describes the tone mapping of a canvas.

    Used in the tone_mapping field of structs.CanvasConfiguration.

    Attributes:
        mode: The tone mapping mode, see enums.CanvasToneMappingMode. Defaults to standard.
    """

class CanvasConfiguration(Struct):
    """Configuration for a GPUCanvasContext.

    Used as the configuration argument of the GPUCanvasContext.configure() method.

    Attributes:
        device: The GPUDevice that the canvas textures will be used with.
        format: The enums.TextureFormat of the canvas textures; must be one of the supported canvas formats. Use GPU.get_preferred_canvas_format() for the best choice.
        usage: The usages of the canvas textures, a combination of flags.TextureUsage. Defaults to RENDER_ATTACHMENT, but that is not added automatically when usage is set explicitly, so include it to render to the canvas texture.
        view_formats: Additional enums.TextureFormat values that views of the canvas texture may use.
        color_space: The color space of the canvas, e.g. 'srgb' or 'display-p3'. Defaults to 'srgb'.
        tone_mapping: A structs.CanvasToneMapping that describes how the canvas content is tone mapped. May not be supported everywhere; detect support with GPUCanvasContext.get_configuration().
        alpha_mode: How the alpha channel of the canvas is interpreted, see enums.CanvasAlphaMode. Defaults to opaque.
    """

class UncapturedErrorEventInit(Struct):
    """Initialization data for an uncaptured error event.

    The event is passed to the callback set via the onuncapturederror property of GPUDevice.

    Attributes:
        error: The GPUError (GPUValidationError, GPUOutOfMemoryError or GPUInternalError) that was not captured by an error scope.
    """

class Color(Struct):
    """An RGBA color with floating point components.

    Can also be given as a tuple (r, g, b, a). Used e.g. in the clear_value field of structs.RenderPassColorAttachment.

    Attributes:
        r: The red component.
        g: The green component.
        b: The blue component.
        a: The alpha component.
    """

class Origin2D(Struct):
    """A 2D origin (offset) in a texture or image, in texels.

    Can also be given as a tuple (x, y).

    Attributes:
        x: The x coordinate (horizontal). Defaults to 0.
        y: The y coordinate (vertical). Defaults to 0.
    """

class Origin3D(Struct):
    """A 3D origin (offset) in a texture, in texels.

    Can also be given as a tuple (x, y, z).

    Attributes:
        x: The x coordinate (horizontal). Defaults to 0.
        y: The y coordinate (vertical). Defaults to 0.
        z: The z coordinate (depth, or array layer). Defaults to 0.
    """

class Extent3D(Struct):
    """A 3D size (extent) of a texture, in texels.

    Can also be given as a tuple (width, height, depth_or_array_layers).

    Attributes:
        width: The width of the extent.
        height: The height of the extent. Defaults to 1.
        depth_or_array_layers: The depth (for 3D textures) or the number of array layers (for other textures). Defaults to 1.
    """

class GPUObjectBase:
    """The base class of all GPU objects.

    It provides the label property that is shared by all objects in the API.
    """

    @property
    def label(self):
        """A human-readable label for the object, used in debugging and error messages. Initially taken from the label field of the descriptor used to create it."""

class GPUAdapterInfo:
    """Information about a physical adapter (GPU).

    An instance is available via the info property of GPUAdapter and the adapter_info property of GPUDevice.
    The values are strings that are possibly empty if the information is not available.
    """

    @property
    def vendor(self):
        """The name of the vendor of the adapter, e.g. 'nvidia' or 'amd'."""

    @property
    def architecture(self):
        """The name of the family or class of GPUs the adapter belongs to."""

    @property
    def device(self):
        """A vendor-specific identifier for the type of adapter (e.g. a PCI device id), if available. It does not uniquely identify a piece of hardware like a serial number."""

    @property
    def description(self):
        """A human-readable description of the adapter as reported by the driver, e.g. the name of the GPU. Not formatted in any standard way, so parsing it is not recommended; prefer the other fields."""

    @property
    def subgroup_min_size(self):
        """The minimum supported subgroup size of the adapter. Only available if enums.FeatureName.subgroups is supported."""

    @property
    def subgroup_max_size(self):
        """The maximum supported subgroup size of the adapter. Only available if enums.FeatureName.subgroups is supported."""

    @property
    def is_fallback_adapter(self):
        """Whether this is a fallback adapter, e.g. a software renderer."""

class GPU:
    """The entry point of the API.

    It is used to request a GPUAdapter. In wgpu-py an instance is available as wgpu.gpu.
    """

    @property
    def wgsl_language_features(self):
        """The set of WGSL language features that are supported by the implementation."""

    def request_adapter(self, options):
        """Request a GPUAdapter, which represents a physical GPU (or a software equivalent).

        The adapter can be used to inspect the capabilities (features and limits) of the GPU,
        and to request a GPUDevice. If no suitable adapter is available, None is returned.

        Args:
            options: A structs.RequestAdapterOptions with options for selecting the adapter.

        Returns:
            A GPUAdapter, or None if no suitable adapter was found.
        """

    def get_preferred_canvas_format(self):
        """Get the preferred texture format for presenting to a canvas.

        Using this format for the format field of structs.CanvasConfiguration avoids a conversion when presenting.

        Returns:
            An enums.TextureFormat, either rgba8unorm or bgra8unorm.
        """

class GPUAdapter:
    """Represents a physical GPU (or a software implementation of one).

    An adapter can be used to inspect the capabilities of the GPU, and to request a GPUDevice,
    which is used to do actual work. Adapters are obtained via GPU.request_adapter().
    """

    @property
    def features(self):
        """The set of enums.FeatureName that the adapter supports."""

    @property
    def limits(self):
        """A mapping of limit names to the maximum values supported by the adapter."""

    @property
    def info(self):
        """A GPUAdapterInfo with information about the adapter. The values are constant over time."""

    def request_device(self, descriptor):
        """Request a GPUDevice from the adapter.

        The device is the main object used to create resources and to submit work. An adapter can
        only provide a single device; if it was already used, or if the requested features or limits
        are not supported, the request fails.

        Args:
            descriptor: A structs.DeviceDescriptor with the required features and limits.

        Returns:
            A GPUDevice.
        """

class GPUDevice:
    """The main object that is used to create GPU resources and to submit work.

    A device is requested from a GPUAdapter. It is a GPUObjectBase, and has a GPUQueue
    (the queue property) which is used to submit work to the GPU. Most resources
    (buffers, textures, pipelines, etc.) are created using the create_* methods of the device.
    """

    @property
    def features(self):
        """The set of enums.FeatureName that are enabled on the device (exactly those it was created with)."""

    @property
    def limits(self):
        """A mapping of limit names to the values that are in effect for the device (exactly those it was created with)."""

    @property
    def adapter_info(self):
        """A GPUAdapterInfo with information about the adapter that this device was created from. The values are constant over time."""

    @property
    def queue(self):
        """The default GPUQueue of the device."""

    @property
    def lost(self):
        """A promise or future that stays pending for the lifetime of the device and resolves to a GPUDeviceLostInfo when the device is lost."""

    @property
    def onuncapturederror(self):
        """A callback that is called with an event (see structs.UncapturedErrorEventInit) when an error occurs that is not captured by an error scope."""

    def destroy(self):
        """Destroy the device, preventing further operations on it.

        Outstanding asynchronous operations fail. The device is lost with the reason enums.DeviceLostReason.destroyed, and all resources
        created by the device become unusable. Destroying a device multiple times is allowed.

        Returns:
            None.
        """

    def create_buffer(self, descriptor):
        """Create a GPUBuffer, a block of memory that can be used by the GPU.

        Data can be written to the buffer using GPUQueue.write_buffer(), copy commands, or by mapping it (see GPUBuffer.map_async()).

        Args:
            descriptor: A structs.BufferDescriptor describing the buffer.

        Returns:
            A GPUBuffer.
        """

    def create_texture(self, descriptor):
        """Create a GPUTexture, an image resource (1D, 2D or 3D) that can be sampled or rendered to.

        Textures are not accessed directly by shaders; use GPUTexture.create_view() to obtain a GPUTextureView.

        Args:
            descriptor: A structs.TextureDescriptor describing the texture.

        Returns:
            A GPUTexture.
        """

    def create_sampler(self, descriptor):
        """Create a GPUSampler, which defines how a texture is sampled (filtering and addressing) in a shader.

        Args:
            descriptor: A structs.SamplerDescriptor describing the sampler. If omitted, the defaults are used.

        Returns:
            A GPUSampler.
        """

    def import_external_texture(self, descriptor):
        """Import an external image source, such as a video frame, as a texture that can be sampled in a shader.

        The resulting object is only valid for a short time (until the end of the current frame/task), after which it must be re-imported.
        This is mostly relevant in browser environments.

        Args:
            descriptor: A structs.ExternalTextureDescriptor describing the source.

        Returns:
            A GPUExternalTexture.
        """

    def create_bind_group_layout(self, descriptor):
        """Create a GPUBindGroupLayout, which describes the types and visibility of the resources in a bind group.

        A bind group layout is used in create_bind_group() and create_pipeline_layout().

        Args:
            descriptor: A structs.BindGroupLayoutDescriptor describing the entries of the layout.

        Returns:
            A GPUBindGroupLayout.
        """

    def create_pipeline_layout(self, descriptor):
        """Create a GPUPipelineLayout, which describes all bind groups (and immediate data) used by a pipeline.

        Args:
            descriptor: A structs.PipelineLayoutDescriptor describing the bind group layouts.

        Returns:
            A GPUPipelineLayout.
        """

    def create_bind_group(self, descriptor):
        """Create a GPUBindGroup, which binds actual resources (buffers, textures, samplers) to the slots described by a layout.

        Bind groups are set on a pass encoder with GPUBindingCommandsMixin.set_bind_group().

        Args:
            descriptor: A structs.BindGroupDescriptor with the layout and the resources to bind.

        Returns:
            A GPUBindGroup.
        """

    def create_shader_module(self, descriptor):
        """Create a GPUShaderModule from shader source code (WGSL).

        Compilation errors do not raise immediately; use GPUShaderModule.get_compilation_info() to inspect messages,
        or use error scopes (see push_error_scope()).

        Args:
            descriptor: A structs.ShaderModuleDescriptor containing the shader code.

        Returns:
            A GPUShaderModule.
        """

    def create_compute_pipeline(self, descriptor):
        """Create a GPUComputePipeline, which describes a compute shader and its resources.

        The pipeline is created immediately, which may block while the shader is compiled. Prefer create_compute_pipeline_async() when possible.

        Args:
            descriptor: A structs.ComputePipelineDescriptor describing the pipeline.

        Returns:
            A GPUComputePipeline.
        """

    def create_render_pipeline(self, descriptor):
        """Create a GPURenderPipeline, which describes the full state of the graphics pipeline: shaders, vertex layout, rasterization, depth/stencil, blending and render targets.

        The pipeline is created immediately, which may block while the shaders are compiled. Prefer create_render_pipeline_async() when possible.

        Args:
            descriptor: A structs.RenderPipelineDescriptor describing the pipeline.

        Returns:
            A GPURenderPipeline.
        """

    def create_compute_pipeline_async(self, descriptor):
        """Asynchronous version of create_compute_pipeline().

        The result is ready to be used without additional delay once the promise (or future) resolves. If creation fails, a GPUPipelineError is raised instead of an error being generated on the device.
        Using this method is preferred whenever possible, as it avoids blocking queue work on pipeline compilation.

        Args:
            descriptor: A structs.ComputePipelineDescriptor describing the pipeline.

        Returns:
            A GPUComputePipeline (awaitable).
        """

    def create_render_pipeline_async(self, descriptor):
        """Asynchronous version of create_render_pipeline().

        The result is ready to be used without additional delay once the promise (or future) resolves. If creation fails, a GPUPipelineError is raised instead of an error being generated on the device.
        Using this method is preferred whenever possible, as it avoids blocking queue work on pipeline compilation.

        Args:
            descriptor: A structs.RenderPipelineDescriptor describing the pipeline.

        Returns:
            A GPURenderPipeline (awaitable).
        """

    def create_command_encoder(self, descriptor):
        """Create a GPUCommandEncoder, used to record GPU commands (passes and copies).

        Finish the encoder with GPUCommandEncoder.finish() and submit the result with GPUQueue.submit().

        Args:
            descriptor: A structs.CommandEncoderDescriptor. Optional.

        Returns:
            A GPUCommandEncoder.
        """

    def create_render_bundle_encoder(self, descriptor):
        """Create a GPURenderBundleEncoder, used to pre-record a sequence of render commands that can be replayed in many render passes.

        The attachment formats given in the descriptor determine in which render passes the resulting bundle can be used.

        Args:
            descriptor: A structs.RenderBundleEncoderDescriptor describing the attachment formats.

        Returns:
            A GPURenderBundleEncoder.
        """

    def create_query_set(self, descriptor):
        """Create a GPUQuerySet, a set of queries that hold e.g. occlusion or timestamp results.

        Results are written during passes and can be retrieved with GPUCommandEncoder.resolve_query_set().

        Args:
            descriptor: A structs.QuerySetDescriptor describing the type and count of queries.

        Returns:
            A GPUQuerySet.
        """

    def push_error_scope(self, filter):
        """Push a new error scope onto the device's error scope stack.

        While the scope is active, errors of the given type that are generated by operations on this device are
        captured by the scope (instead of triggering the onuncapturederror callback). Retrieve them with pop_error_scope().

        Args:
            filter: The type of error to capture, see enums.ErrorFilter.

        Returns:
            None.
        """

    def pop_error_scope(self):
        """Pop the most recent error scope from the stack and return an error observed by it.

        Fails if there is no error scope to pop. Errors are only reported once all operations in the scope have been processed.

        Returns:
            A GPUError (GPUValidationError, GPUOutOfMemoryError or GPUInternalError), or None if no error was captured.
        """

class GPUBuffer:
    """A block of memory that can be used by the GPU for e.g. vertex data, uniform data or general storage.

    Buffers are created with GPUDevice.create_buffer(). Data can be uploaded with GPUQueue.write_buffer() or
    copy commands, or by mapping the buffer. Mapping makes the memory accessible to the CPU, but the
    buffer cannot be used by the GPU while it is mapped.
    """

    @property
    def size(self):
        """The size of the buffer in bytes."""

    @property
    def usage(self):
        """The usage of the buffer, a combination of flags.BufferUsage."""

    @property
    def map_state(self):
        """The current mapping state of the buffer, see enums.BufferMapState."""

    def map_async(self, mode, offset, size):
        """Map (a part of) the buffer so its memory can be accessed by the CPU.

        The returned promise or future resolves when the buffer is mapped. Once mapped, use get_mapped_range()
        to access the data, and call unmap() when done to give the buffer back to the GPU.
        Resolving only indicates that this buffer is mapped, not that other work has completed. However, when GPUQueue.on_submitted_work_done()
        resolves, earlier map_async() calls on buffers last used exclusively on that queue have completed.

        Args:
            mode: Whether to map for reading or writing, see flags.MapMode.
            offset: The offset in bytes of the range to map. Must be a multiple of 8. Defaults to 0.
            size: The size in bytes of the range to map. Must be a multiple of 4. Defaults to the remainder of the buffer after offset.

        Returns:
            None (awaitable); resolves when the buffer is mapped.
        """

    def get_mapped_range(self, offset, size):
        """Get a view on the memory of a mapped part of the buffer.

        The buffer must be mapped (see map_async() or the mapped_at_creation field of structs.BufferDescriptor).
        The returned memory becomes invalid when the buffer is unmapped.

        Args:
            offset: The offset in bytes of the range, relative to the start of the buffer. Must be a multiple of 8. Defaults to 0.
            size: The size in bytes of the range. Must be a multiple of 4. Defaults to the remainder of the mapped range after offset.

        Returns:
            A writable memory view (e.g. a memoryview) on the mapped range.
        """

    def unmap(self):
        """Unmap the buffer, making any mapped memory invalid, and handing the buffer back to the GPU.

        If the buffer was mapped for writing, the written data becomes visible to the GPU.

        Returns:
            None.
        """

    def destroy(self):
        """Destroy the buffer and free its memory.

        The buffer can no longer be used. Calling this multiple times is allowed.

        Returns:
            None.
        """

class GPUTexture:
    """An image resource of one, two or three dimensions, optionally with mip levels and array layers.

    Textures are created with GPUDevice.create_texture(). To use a texture in a shader or as a render
    attachment, create a GPUTextureView with create_view().
    """

    @property
    def width(self):
        """The width of the texture in texels."""

    @property
    def height(self):
        """The height of the texture in texels."""

    @property
    def depth_or_array_layers(self):
        """The depth (for 3D textures) or the number of array layers of the texture."""

    @property
    def mip_level_count(self):
        """The number of mip levels of the texture."""

    @property
    def sample_count(self):
        """The number of samples per pixel of the texture (1 unless multisampled)."""

    @property
    def dimension(self):
        """The dimensionality of the texture, see enums.TextureDimension."""

    @property
    def format(self):
        """The pixel format of the texture, see enums.TextureFormat."""

    @property
    def usage(self):
        """The allowed usages of the texture, a combination of flags.TextureUsage."""

    @property
    def texture_binding_view_dimension(self):
        """Compatibility mode only: on devices without enums.FeatureName.core_features_and_limits, views of this texture must have this enums.TextureViewDimension. None on core devices."""

    def create_view(self, descriptor):
        """Create a GPUTextureView, a specific view of (part of) the texture.

        The view is what gets bound to shaders or used as a render attachment.

        Args:
            descriptor: A structs.TextureViewDescriptor. If omitted, a view of the whole texture is created.

        Returns:
            A GPUTextureView.
        """

    def destroy(self):
        """Destroy the texture and free its memory.

        The texture can no longer be used. Calling this multiple times is allowed.

        Returns:
            None.
        """

class GPUTextureView:
    """A view on (a part of) a GPUTexture.

    Texture views are created with GPUTexture.create_view(), and are used in bind groups (see structs.BindGroupEntry)
    and as render pass attachments (see structs.RenderPassColorAttachment).
    """

class GPUSampler:
    """Defines how a texture is sampled in a shader: the filtering and the handling of coordinates outside of the texture.

    Samplers are created with GPUDevice.create_sampler().
    """

class GPUBindGroupLayout:
    """Describes the types of resources and their shader visibility for the bindings in a GPUBindGroup.

    Bind group layouts are created with GPUDevice.create_bind_group_layout() or obtained from a pipeline
    via GPUPipelineBase.get_bind_group_layout().
    """

class GPUBindGroup:
    """A set of resources (buffers, samplers, texture views) bound together, following a GPUBindGroupLayout.

    Bind groups are created with GPUDevice.create_bind_group() and activated with GPUBindingCommandsMixin.set_bind_group().
    """

class GPUPipelineLayout:
    """Describes the bind group layouts (and immediate data size) that a pipeline uses.

    Pipeline layouts are created with GPUDevice.create_pipeline_layout(), or derived automatically using enums.AutoLayoutMode.auto.
    """

class GPUShaderModule:
    """A compiled piece of shader code (WGSL), containing one or more entry points.

    Shader modules are created with GPUDevice.create_shader_module() and used in pipeline descriptors (see structs.ProgrammableStage).
    """

    def get_compilation_info(self):
        """Get diagnostic messages (errors, warnings, info) produced when compiling the shader.

        The locations, order and contents of the messages are implementation-defined; in particular, they are not necessarily ordered by line number.

        Returns:
            A GPUCompilationInfo (awaitable) with the list of messages.
        """

class GPUCompilationMessage:
    """A single diagnostic message produced when compiling a shader module.

    The messages are available via the messages property of GPUCompilationInfo.
    """

    @property
    def message(self):
        """The human-readable text of the message."""

    @property
    def type(self):
        """The severity of the message, see enums.CompilationMessageType."""

    @property
    def line_num(self):
        """The 1-based line number in the shader code that the message refers to, or 0 if it does not apply to a line."""

    @property
    def line_pos(self):
        """The 1-based position in the line (in UTF-16 code units) that the message refers to, or 0 if it does not apply to a position."""

    @property
    def offset(self):
        """The offset in the shader code (in UTF-16 code units) that the message refers to."""

    @property
    def length(self):
        """The length (in UTF-16 code units) of the span in the shader code that the message refers to."""

class GPUCompilationInfo:
    """The diagnostic messages produced when compiling a shader module.

    Obtained from GPUShaderModule.get_compilation_info().
    """

    @property
    def messages(self):
        """A list of GPUCompilationMessage objects."""

class GPUPipelineError:
    """The error that is raised when asynchronous pipeline creation fails.

    Raised by GPUDevice.create_compute_pipeline_async() and GPUDevice.create_render_pipeline_async().
    """

    @property
    def reason(self):
        """The reason for the failure, see enums.PipelineErrorReason."""

    def __init__(self, message, options):
        """Create a GPUPipelineError.

        Normally these are created by the implementation rather than by user code.

        Args:
            message: The human-readable error message.
            options: A structs.PipelineErrorInit with the reason of the error.

        Returns:
            A GPUPipelineError.
        """

class GPUPipelineBase:
    """The base class for GPUComputePipeline and GPURenderPipeline.

    It provides access to the bind group layouts of the pipeline.
    """

    def get_bind_group_layout(self, index):
        """Get the GPUBindGroupLayout of the pipeline for the given bind group index.

        This is especially useful for pipelines created with enums.AutoLayoutMode.auto, where the layouts are derived from the shader.

        Args:
            index: The index of the bind group (the @group number in the shader).

        Returns:
            A GPUBindGroupLayout.
        """

class GPUComputePipeline:
    """A pipeline that describes a compute shader and its resources.

    Created with GPUDevice.create_compute_pipeline(). It is used in a compute pass with GPUComputePassEncoder.set_pipeline().
    """

class GPURenderPipeline:
    """A pipeline that describes the complete graphics pipeline state: shaders, vertex layout, rasterization, depth/stencil and blending.

    Created with GPUDevice.create_render_pipeline(). It is used in a render pass with GPURenderCommandsMixin.set_pipeline().
    """

class GPUCommandBuffer:
    """A recorded list of GPU commands, ready to be submitted.

    Obtained from GPUCommandEncoder.finish() and submitted with GPUQueue.submit(). A command buffer can only be submitted once.
    """

class GPUCommandsMixin:
    """A mixin class for objects that record commands: GPUCommandEncoder, GPUComputePassEncoder, GPURenderPassEncoder and GPURenderBundleEncoder.

    It has no methods of its own in the current version of the API.
    """

class GPUCommandEncoder:
    """Records GPU commands (render passes, compute passes and copy operations) into a GPUCommandBuffer.

    Create one with GPUDevice.create_command_encoder(). Call finish() to obtain the command buffer, and submit it with GPUQueue.submit().
    Only one pass can be active at a time; end the pass (using the end() method of the pass encoder) before recording other commands.
    """

    def begin_render_pass(self, descriptor):
        """Begin a render pass, returning a GPURenderPassEncoder to record draw commands with.

        The pass must be ended with GPURenderPassEncoder.end() before the encoder can be used again.

        Args:
            descriptor: A structs.RenderPassDescriptor describing the attachments of the pass.

        Returns:
            A GPURenderPassEncoder.
        """

    def begin_compute_pass(self, descriptor):
        """Begin a compute pass, returning a GPUComputePassEncoder to record dispatch commands with.

        The pass must be ended with GPUComputePassEncoder.end() before the encoder can be used again.

        Args:
            descriptor: A structs.ComputePassDescriptor. Optional.

        Returns:
            A GPUComputePassEncoder.
        """

    def copy_buffer_to_buffer(
        self, source, source_offset, destination, destination_offset, size
    ):
        """Copy data from one GPUBuffer to another.

        The source needs flags.BufferUsage.COPY_SRC and the destination flags.BufferUsage.COPY_DST.
        Offsets and size must be multiples of 4, and the ranges must not overlap if the buffers are the same.

        Args:
            source: The GPUBuffer to copy from.
            source_offset: The offset in bytes in the source buffer where the copy starts.
            destination: The GPUBuffer to copy to.
            destination_offset: The offset in bytes in the destination buffer where the data is written.
            size: The number of bytes to copy. Defaults to the size of the source buffer minus the source_offset argument of this method.

        Returns:
            None.
        """

    def copy_buffer_to_texture(self, source, destination, copy_size):
        """Copy data from a GPUBuffer to a GPUTexture.

        The source buffer needs flags.BufferUsage.COPY_SRC and the texture flags.TextureUsage.COPY_DST.

        Args:
            source: A structs.TexelCopyBufferInfo describing the buffer and the layout of the data in it.
            destination: A structs.TexelCopyTextureInfo describing the part of the texture to copy to.
            copy_size: A structs.Extent3D (or tuple) with the size of the region to copy, in texels.

        Returns:
            None.
        """

    def copy_texture_to_buffer(self, source, destination, copy_size):
        """Copy data from a GPUTexture to a GPUBuffer.

        The texture needs flags.TextureUsage.COPY_SRC and the destination buffer flags.BufferUsage.COPY_DST.

        Args:
            source: A structs.TexelCopyTextureInfo describing the part of the texture to copy from.
            destination: A structs.TexelCopyBufferInfo describing the buffer and the layout of the data in it.
            copy_size: A structs.Extent3D (or tuple) with the size of the region to copy, in texels.

        Returns:
            None.
        """

    def copy_texture_to_texture(self, source, destination, copy_size):
        """Copy data from one GPUTexture to another.

        The source needs flags.TextureUsage.COPY_SRC and the destination flags.TextureUsage.COPY_DST.
        The formats must be compatible, and the sample counts equal.

        Args:
            source: A structs.TexelCopyTextureInfo describing the part of the texture to copy from.
            destination: A structs.TexelCopyTextureInfo describing the part of the texture to copy to.
            copy_size: A structs.Extent3D (or tuple) with the size of the region to copy, in texels.

        Returns:
            None.
        """

    def clear_buffer(self, buffer, offset, size):
        """Fill (a part of) a GPUBuffer with zeros.

        The buffer needs flags.BufferUsage.COPY_DST.

        Args:
            buffer: The GPUBuffer to clear.
            offset: The offset in bytes where the clearing starts. Must be a multiple of 4. Defaults to 0.
            size: The number of bytes to clear. Must be a multiple of 4. Defaults to the remainder of the buffer after offset.

        Returns:
            None.
        """

    def resolve_query_set(
        self, query_set, first_query, query_count, destination, destination_offset
    ):
        """Resolve the results of queries in a GPUQuerySet into a GPUBuffer.

        The destination buffer needs flags.BufferUsage.QUERY_RESOLVE. Each result is written as a 64-bit unsigned integer.

        Args:
            query_set: The GPUQuerySet to read results from.
            first_query: The index of the first query to resolve.
            query_count: The number of queries to resolve.
            destination: The GPUBuffer to write the results to.
            destination_offset: The offset in bytes in the destination buffer where the results are written. Must be a multiple of 256.

        Returns:
            None.
        """

    def finish(self, descriptor):
        """Finish recording and return a GPUCommandBuffer.

        The command buffer can be submitted with GPUQueue.submit(). The encoder cannot be used after this call.

        Args:
            descriptor: A structs.CommandBufferDescriptor. Optional.

        Returns:
            A GPUCommandBuffer.
        """

class GPUBindingCommandsMixin:
    """A mixin class for pass encoders that can bind resources: GPUComputePassEncoder, GPURenderPassEncoder and GPURenderBundleEncoder.

    It provides methods to set bind groups and immediate data.
    """

    def set_bind_group(
        self,
        index,
        bind_group,
        dynamic_offsets_data,
        dynamic_offsets_data_start,
        dynamic_offsets_data_length,
    ):
        """Set a GPUBindGroup for the given bind group index, to be used by subsequent draw or dispatch commands.

        The bind group must be compatible with the layout of the pipeline. If the layout has entries with
        dynamic offsets (see the has_dynamic_offset field of structs.BufferBindingLayout), offsets must be provided.
        The dynamic offsets can be given as a list, or as a range of an array (using the start and length arguments).

        Args:
            index: The index of the bind group (the @group number in the shader).
            bind_group: The GPUBindGroup to set, or None to unset it.
            dynamic_offsets_data: A list or array of offsets in bytes, one for each dynamic buffer binding, in order of binding number.
            dynamic_offsets_data_start: If dynamic_offsets_data is an array, the index of the first offset to use.
            dynamic_offsets_data_length: If dynamic_offsets_data is an array, the number of offsets to use.

        Returns:
            None.
        """

    def set_immediates(self, range_offset, data, data_offset, data_size):
        """Set immediate data: a small amount of data (typically a few hundred bytes at most) that is passed to shaders directly without a buffer.

        The size of the immediate data is determined by the immediate_size field of structs.PipelineLayoutDescriptor.

        Args:
            range_offset: The offset in bytes in the immediate data range where the data is written. Must be a multiple of 4.
            data: The data to write, as an object that supports the buffer protocol (e.g. bytes or a numpy array).
            data_offset: The offset in the data (in elements of the data type, or bytes) where reading starts. Defaults to 0.
            data_size: The amount of data to write (in elements of the data type, or bytes). Defaults to the remainder of the data after data_offset.

        Returns:
            None.
        """

class GPUDebugCommandsMixin:
    """A mixin class for objects that record commands and support debug labeling: GPUCommandEncoder, GPUComputePassEncoder, GPURenderPassEncoder and GPURenderBundleEncoder.

    Debug groups and markers show up in debugging tools and in error messages.
    """

    def push_debug_group(self, group_label):
        """Begin a labeled debug group. Every call must be matched with a call to pop_debug_group().

        Args:
            group_label: The label of the debug group.

        Returns:
            None.
        """

    def pop_debug_group(self):
        """End the most recent debug group that was started with push_debug_group().

        Returns:
            None.
        """

    def insert_debug_marker(self, marker_label):
        """Insert a single labeled marker into the command stream.

        Args:
            marker_label: The label of the marker.

        Returns:
            None.
        """

class GPUComputePassEncoder:
    """Records the commands of a compute pass.

    Created with GPUCommandEncoder.begin_compute_pass(). Set a pipeline and bind groups, dispatch work,
    and finally call end(). Also has the methods of GPUBindingCommandsMixin and GPUDebugCommandsMixin.
    """

    def set_pipeline(self, pipeline):
        """Set the GPUComputePipeline to use for subsequent dispatch commands.

        Args:
            pipeline: The GPUComputePipeline to use.

        Returns:
            None.
        """

    def dispatch_workgroups(
        self, workgroup_count_x, workgroup_count_y, workgroup_count_z
    ):
        """Run the compute shader of the current pipeline for a grid of workgroups.

        The total number of invocations is the number of workgroups times the workgroup size defined in the shader.

        Args:
            workgroup_count_x: The number of workgroups in the x dimension.
            workgroup_count_y: The number of workgroups in the y dimension. Defaults to 1.
            workgroup_count_z: The number of workgroups in the z dimension. Defaults to 1.

        Returns:
            None.
        """

    def dispatch_workgroups_indirect(self, indirect_buffer, indirect_offset):
        """Like dispatch_workgroups(), but the workgroup counts are read from a GPUBuffer.

        The buffer must have flags.BufferUsage.INDIRECT, and contain three consecutive 32-bit unsigned integers (x, y, z) at the given offset.

        Args:
            indirect_buffer: The GPUBuffer that contains the workgroup counts.
            indirect_offset: The offset in bytes in the buffer where the counts start. Must be a multiple of 4.

        Returns:
            None.
        """

    def end(self):
        """End the compute pass. The encoder can no longer be used afterwards.

        Returns:
            None.
        """

class GPURenderPassEncoder:
    """Records the commands of a render pass.

    Created with GPUCommandEncoder.begin_render_pass(). Set a pipeline, bind groups and vertex/index buffers,
    draw, and finally call end(). Also has the methods of GPUBindingCommandsMixin, GPUDebugCommandsMixin and GPURenderCommandsMixin.
    """

    def set_viewport(self, x, y, width, height, min_depth, max_depth):
        """Set the viewport: the region of the attachments that the clip-space output is mapped to.

        Defaults to the full size of the attachments.

        Args:
            x: The x coordinate of the top-left corner of the viewport, in pixels.
            y: The y coordinate of the top-left corner of the viewport, in pixels.
            width: The width of the viewport, in pixels.
            height: The height of the viewport, in pixels.
            min_depth: The minimum depth value of the viewport (between 0 and 1).
            max_depth: The maximum depth value of the viewport (between 0 and 1).

        Returns:
            None.
        """

    def set_scissor_rect(self, x, y, width, height):
        """Set the scissor rectangle: fragments outside of this rectangle are discarded.

        Defaults to the full size of the attachments.

        Args:
            x: The x coordinate of the top-left corner of the rectangle, in pixels.
            y: The y coordinate of the top-left corner of the rectangle, in pixels.
            width: The width of the rectangle, in pixels.
            height: The height of the rectangle, in pixels.

        Returns:
            None.
        """

    def set_blend_constant(self, color):
        """Set the blend constant color, used by blend factors enums.BlendFactor.constant and enums.BlendFactor.one_minus_constant.

        Defaults to transparent black (0, 0, 0, 0).

        Args:
            color: The color, as a structs.Color or a tuple (r, g, b, a).

        Returns:
            None.
        """

    def set_stencil_reference(self, reference):
        """Set the stencil reference value, used in stencil comparisons and by enums.StencilOperation.replace.

        Defaults to 0.

        Args:
            reference: The stencil reference value (an unsigned integer).

        Returns:
            None.
        """

    def begin_occlusion_query(self, query_index):
        """Begin an occlusion query, which counts the samples that pass the depth and stencil tests.

        The result is stored in the occlusion_query_set of the pass (see structs.RenderPassDescriptor).
        End the query with end_occlusion_query().

        Args:
            query_index: The index in the query set where the result is stored.

        Returns:
            None.
        """

    def end_occlusion_query(self):
        """End the occlusion query that was started with begin_occlusion_query().

        Returns:
            None.
        """

    def execute_bundles(self, bundles):
        """Execute pre-recorded GPURenderBundle objects as part of this pass.

        Bundles do not inherit the pipeline, bind groups or vertex/index buffers of the pass. After executing bundles (even zero of them),
        that state is cleared, not restored, so it needs to be set again.

        Args:
            bundles: A list of GPURenderBundle objects to execute, in order.

        Returns:
            None.
        """

    def end(self):
        """End the render pass. The encoder can no longer be used afterwards.

        Returns:
            None.
        """

class GPURenderCommandsMixin:
    """A mixin class for objects that record render commands: GPURenderPassEncoder and GPURenderBundleEncoder.

    It provides methods to set the pipeline, vertex and index buffers, and to draw.
    """

    def set_pipeline(self, pipeline):
        """Set the GPURenderPipeline to use for subsequent draw commands.

        Args:
            pipeline: The GPURenderPipeline to use.

        Returns:
            None.
        """

    def set_index_buffer(self, buffer, index_format, offset, size):
        """Set the index buffer to use for subsequent indexed draw commands.

        The buffer needs flags.BufferUsage.INDEX.

        Args:
            buffer: The GPUBuffer that contains the indices.
            index_format: The data type of the indices, see enums.IndexFormat.
            offset: The offset in bytes in the buffer where the indices start. Defaults to 0.
            size: The size in bytes of the range to use. Defaults to the remainder of the buffer after offset.

        Returns:
            None.
        """

    def set_vertex_buffer(self, slot, buffer, offset, size):
        """Set a vertex buffer for the given slot, to be used by subsequent draw commands.

        The buffer needs flags.BufferUsage.VERTEX. The layout is defined by the buffers field of structs.VertexState.

        Args:
            slot: The index of the vertex buffer slot, matching the index in the buffers field of structs.VertexState.
            buffer: The GPUBuffer that contains the vertex data, or None to unset the slot.
            offset: The offset in bytes in the buffer where the vertex data starts. Defaults to 0.
            size: The size in bytes of the range to use. Defaults to the remainder of the buffer after offset.

        Returns:
            None.
        """

    def draw(self, vertex_count, instance_count, first_vertex, first_instance):
        """Draw primitives using the current pipeline and vertex buffers.

        Args:
            vertex_count: The number of vertices to draw.
            instance_count: The number of instances to draw. Defaults to 1.
            first_vertex: The index of the first vertex to draw (the offset into the vertex buffers, in vertices). Defaults to 0.
            first_instance: The instance index of the first instance to draw. Defaults to 0.

        Returns:
            None.
        """

    def draw_indexed(
        self, index_count, instance_count, first_index, base_vertex, first_instance
    ):
        """Draw primitives using the current pipeline, vertex buffers and index buffer (see set_index_buffer()).

        Args:
            index_count: The number of indices to draw.
            instance_count: The number of instances to draw. Defaults to 1.
            first_index: The position in the index buffer (in indices, not bytes) where drawing starts. Defaults to 0.
            base_vertex: A value added to each index before looking up the vertex. Defaults to 0.
            first_instance: The instance index of the first instance to draw. Defaults to 0.

        Returns:
            None.
        """

    def draw_indirect(self, indirect_buffer, indirect_offset):
        """Like draw(), but the parameters are read from a GPUBuffer.

        The buffer must have flags.BufferUsage.INDIRECT, and contain a tightly packed block of four 32-bit unsigned integers (16 bytes)
        at the given offset: vertex_count, instance_count, first_vertex and first_instance.
        A non-zero first_instance requires enums.FeatureName.indirect_first_instance.

        Args:
            indirect_buffer: The GPUBuffer that contains the draw parameters.
            indirect_offset: The offset in bytes in the buffer where the parameters start. Must be a multiple of 4.

        Returns:
            None.
        """

    def draw_indexed_indirect(self, indirect_buffer, indirect_offset):
        """Like draw_indexed(), but the parameters are read from a GPUBuffer.

        The buffer must have flags.BufferUsage.INDIRECT, and contain a tightly packed block of five 32-bit values (20 bytes) at the given offset:
        index_count, instance_count, first_index, base_vertex and first_instance.
        A non-zero first_instance requires enums.FeatureName.indirect_first_instance.

        Args:
            indirect_buffer: The GPUBuffer that contains the draw parameters.
            indirect_offset: The offset in bytes in the buffer where the parameters start. Must be a multiple of 4.

        Returns:
            None.
        """

class GPURenderBundle:
    """A pre-recorded sequence of render commands that can be executed in render passes.

    Obtained from GPURenderBundleEncoder.finish() and executed with GPURenderPassEncoder.execute_bundles().
    """

class GPURenderBundleEncoder:
    """Records render commands into a GPURenderBundle, which can be replayed in multiple render passes.

    Created with GPUDevice.create_render_bundle_encoder(). Also has the methods of GPUBindingCommandsMixin,
    GPUDebugCommandsMixin and GPURenderCommandsMixin.
    """

    def finish(self, descriptor):
        """Finish recording and return a GPURenderBundle.

        The encoder cannot be used after this call.

        Args:
            descriptor: A structs.RenderBundleDescriptor. Optional.

        Returns:
            A GPURenderBundle.
        """

class GPUQueue:
    """The queue on which work is submitted to the GPU.

    Each GPUDevice has a default queue, available via the queue property of GPUDevice.
    It is used to submit command buffers and to upload data to buffers and textures.
    """

    def submit(self, command_buffers):
        """Submit a list of command buffers for execution on the GPU.

        Each command buffer can only be submitted once.

        Args:
            command_buffers: A list of GPUCommandBuffer objects, executed in order.

        Returns:
            None.
        """

    def on_submitted_work_done(self):
        """Wait until all work that was submitted so far has been completed by the GPU.

        Resolving also implies completion of earlier GPUBuffer.map_async() calls on buffers last used exclusively on this queue.

        Returns:
            None (awaitable); resolves when the submitted work is done.
        """

    def write_buffer(self, buffer, buffer_offset, data, data_offset, size):
        """Write data to a GPUBuffer.

        This is a convenient way to upload data. The buffer needs flags.BufferUsage.COPY_DST.
        The size of the data to write and the offset must be multiples of 4.

        Args:
            buffer: The GPUBuffer to write to.
            buffer_offset: The offset in bytes in the buffer where the data is written.
            data: The data to write, as an object that supports the buffer protocol (e.g. bytes or a numpy array).
            data_offset: The offset in the data (in elements of the data type, or bytes) where reading starts. Defaults to 0.
            size: The amount of data to write (in elements of the data type, or bytes). Defaults to the remainder of the data after data_offset.

        Returns:
            None.
        """

    def write_texture(self, destination, data, data_layout, size):
        """Write data to a GPUTexture.

        This is a convenient way to upload texture data. The texture needs flags.TextureUsage.COPY_DST.

        Args:
            destination: A structs.TexelCopyTextureInfo describing the part of the texture to write to.
            data: The data to write, as an object that supports the buffer protocol (e.g. bytes or a numpy array).
            data_layout: A structs.TexelCopyBufferLayout describing the layout of the texel data in data.
            size: A structs.Extent3D (or tuple) with the size of the region to write, in texels.

        Returns:
            None.
        """

    def copy_external_image_to_texture(self, source, destination, copy_size):
        """Copy an external image (e.g. an image, canvas or video frame) to a GPUTexture.

        The texture needs flags.TextureUsage.COPY_DST and flags.TextureUsage.RENDER_ATTACHMENT. The data is color-encoded into the destination
        according to the destination info (see structs.CopyExternalImageDestInfo). Copying into an sRGB texture results in the same bytes
        (not the same decoded values) as copying into the corresponding non-sRGB format, so sampling the result differs between the two.

        Args:
            source: A structs.CopyExternalImageSourceInfo describing the image to copy from.
            destination: A structs.CopyExternalImageDestInfo describing the part of the texture to copy to.
            copy_size: A structs.Extent3D (or tuple) with the size of the region to copy, in texels.

        Returns:
            None.
        """

class GPUQuerySet:
    """A set of queries that hold results such as occlusion counts or timestamps.

    Created with GPUDevice.create_query_set(). Results are written during passes and can be read by resolving
    them into a buffer with GPUCommandEncoder.resolve_query_set().
    """

    @property
    def type(self):
        """The type of queries in the set, see enums.QueryType."""

    @property
    def count(self):
        """The number of queries in the set."""

    def destroy(self):
        """Destroy the query set and free its resources.

        The query set can no longer be used. Calling this multiple times is allowed.

        Returns:
            None.
        """

class GPUCanvasContext:
    """The connection between a canvas (or window) and the GPU, used to present rendered images.

    Configure it with configure(), then each frame obtain a texture with get_current_texture(),
    render to it, and submit the work. The result is presented when the frame ends.
    """

    @property
    def canvas(self):
        """The canvas (or window/surface object) that this context belongs to."""

    def configure(self, configuration):
        """Configure the context for use with a device, so that textures can be obtained from it.

        Calling this again replaces the previous configuration. It also clears the drawing buffer to transparent black.
        Use get_configuration() to detect support for optional configuration members.

        Args:
            configuration: A structs.CanvasConfiguration with the device, format and other settings.

        Returns:
            None.
        """

    def unconfigure(self):
        """Remove the configuration and destroy any textures produced while configured.

        After this, get_current_texture() cannot be used until the context is configured again.

        Returns:
            None.
        """

    def get_configuration(self):
        """Get the current configuration of the context, or None if it is not configured.

        This is mainly useful for feature detection of optional members of structs.CanvasConfiguration; for supported members it returns the originally supplied values.

        Returns:
            The structs.CanvasConfiguration that was last passed to configure(), or None if the context is not configured.
        """

    def get_current_texture(self):
        """Get the GPUTexture to render to for the current frame.

        The texture has the size of the canvas, and is the texture that will be composited to the canvas next. The same GPUTexture object is returned
        until the frame is presented (even if it was destroyed or failed validation); a new one is returned for the next frame.

        Returns:
            A GPUTexture.
        """

class GPUDeviceLostInfo:
    """Information about why a GPUDevice was lost.

    Available via the lost property of GPUDevice.
    """

    @property
    def reason(self):
        """The reason the device was lost, see enums.DeviceLostReason."""

    @property
    def message(self):
        """A human-readable message with details about why the device was lost."""

class GPUError:
    """The base class of errors that are generated by the GPU API.

    Subclasses are GPUValidationError, GPUOutOfMemoryError and GPUInternalError.
    Errors are obtained via error scopes (see GPUDevice.push_error_scope()) or the onuncapturederror property of GPUDevice.
    """

    @property
    def message(self):
        """A human-readable description of the error, meant for developers (debugging, bug reports) and not for end users. Do not try to parse it."""

class GPUValidationError:
    """An error that signals that an operation did not satisfy the validation rules of the API, i.e. incorrect usage.

    Captured by error scopes with enums.ErrorFilter.validation.
    """

    def __init__(self, message):
        """Create a GPUValidationError.

        Normally these are created by the implementation rather than by user code.

        Args:
            message: The human-readable error message.

        Returns:
            A GPUValidationError.
        """

class GPUOutOfMemoryError:
    """An error that signals that there was not enough memory to complete an operation.

    Captured by error scopes with enums.ErrorFilter.out_of_memory.
    """

    def __init__(self, message):
        """Create a GPUOutOfMemoryError.

        Normally these are created by the implementation rather than by user code.

        Args:
            message: The human-readable error message.

        Returns:
            A GPUOutOfMemoryError.
        """

class GPUInternalError:
    """An error that signals that an operation failed for a reason that is not caused by incorrect usage, e.g. an implementation-specific limit.

    Captured by error scopes with enums.ErrorFilter.internal.
    """

    def __init__(self, message):
        """Create a GPUInternalError.

        Normally these are created by the implementation rather than by user code.

        Args:
            message: The human-readable error message.

        Returns:
            A GPUInternalError.
        """

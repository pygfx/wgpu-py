wgpu API
========

.. currentmodule:: wgpu


This document describes the wgpu API, which essentially is a Pythonic version of the
`WebGPU API <https://gpuweb.github.io/gpuweb/>`_. It exposes an API
for performing operations, such as rendering and computation, on a
Graphics Processing Unit.

.. note::
    The WebGPU API is still being developed and occasionally there are backwards
    incompatible changes. Since we mostly follow the WebGPU API, there may be
    backwards incompatible changes to wgpu-py too. This will be so until
    the WebGPU API settles as a standard. In the mean time, keep an eye on the
    `CHANGELOG.md <https://github.com/pygfx/wgpu-py/blob/main/CHANGELOG.md>`_.


How to read this API
--------------------

The classes in this API all have a name staring with "GPU", this helps
discern them from flags and enums. These classes are never instantiated
directly; new objects are returned by special methods (mostly from the device).

Most methods in this API have no positional arguments; each argument
must be referenced by name. Some argument values must be a :doc:`dict <wgpu_structs>`, these
can be thought of as "nested" arguments. Many arguments (and dict fields) must be a
:doc:`flag <wgpu_flags>` or :doc:`enum <wgpu_enums>`.
Some arguments have a default value. Most do not.


Differences from WebGPU
-----------------------

This API is derived from the WebGPU spec, but differs in a few ways:

* Methods names are snake_case (instead of camelCase).
* Enums and flags are represented as objects with snake_case field names.
* Methods that in WebGPU accept a single descriptor, will accept the fields of that descriptor as keyword arguments.
* Async methods have a different name, read more below.

Further changes:

.. Changes get inserted below by codegen/write_docs.py
.. api-difference-start

* Removed: the ``ExternalTextureBindingLayout`` struct.
* Removed: the ``CopyExternalImageDestInfo`` struct.
* Removed: the ``CopyExternalImageSourceInfo`` struct.
* Removed: the ``external_texture`` field of the ``BindGroupLayoutEntry`` struct.
* Removed: the ``xr_compatible`` field of the ``RequestAdapterOptions`` struct.
* Added: the ``canvas`` field of the ``RequestAdapterOptions`` struct.
* Removed: the ``NavigatorGPU`` class.
* Removed: the ``GPUExternalTexture`` class.
* Removed: the ``GPUUncapturedErrorEvent`` class.
* Removed: the ``GPUSupportedLimits`` class.
* Removed: the ``GPUSupportedFeatures`` class.
* Removed: the ``WGSLLanguageFeatures`` class.
* Removed: the ``GPUCanvasContext.canvas`` property.
* Added: the ``GPUCanvasContext.physical_size`` property.
* Added: the ``GPUCanvasContext.set_physical_size`` method.
* Added: the ``GPUCanvasContext.get_preferred_format`` method.
* Added: the ``GPUCanvasContext.present`` method.
* Added: the ``GPU.enumerate_adapters_async`` method.
* Added: the ``GPU.enumerate_adapters_sync`` method.
* Added: the ``GPU.get_canvas_context`` method.
* Changed: the ``GPUAdapterInfo`` class now inherits from ``dict``.
* Added: the ``GPUObjectBase.uid`` property.
* Added: the ``GPUAdapter.summary`` property.
* Removed: the ``GPUQueue.copy_external_image_to_texture`` method.
* Added: the ``GPUQueue.read_buffer`` method.
* Added: the ``GPUQueue.read_texture`` method.
* Removed: the ``GPUDevice.lost`` property.
* Removed: the ``GPUDevice.onuncapturederror`` property.
* Added: the ``GPUDevice.adapter`` property.
* Removed: the ``GPUDevice.push_error_scope`` method.
* Removed: the ``GPUDevice.pop_error_scope`` method.
* Removed: the ``GPUDevice.import_external_texture`` method.
* Added: the ``GPUDevice.create_buffer_with_data`` method.
* Removed: the ``GPUBuffer.get_mapped_range`` method.
* Added: the ``GPUBuffer.read_mapped`` method.
* Added: the ``GPUBuffer.write_mapped`` method.
* Added: the ``GPUTexture.size`` property.
* Added: the ``GPUTextureView.size`` property.
* Added: the ``GPUTextureView.texture`` property.
* Changed: the ``dynamic_offsets_data`` argument of the ``GPUBindingCommandsMixin.set_bind_group`` method is now ``Sequence[int]``, defaults to ``()``.
* Changed: the ``dynamic_offsets_data_start`` argument of the ``GPUBindingCommandsMixin.set_bind_group`` method is now ``int | None``, defaults to ``None``.
* Changed: the ``dynamic_offsets_data_length`` argument of the ``GPUBindingCommandsMixin.set_bind_group`` method is now ``int | None``, defaults to ``None``.
* Added: the ``DrawCancelled`` class.

.. api-difference-end


Each backend may implement extra functionality on top of the base API.
This is listed in :doc:`backends <backends>`.


Async code
----------

Some methods and properties in the WebGPU API are asynchronous. In wgpu-py, these methods
are always suffixed with ``_async``. These method also have a synchronous variant, which
come in two flavours:

* If the method has the plain method name (no suffix), the synchronous method is
  available in WebGPU as well. There's no problem to use this variant.
* If the method ends with ``_sync``, this is a convenience method, added in
  wgpu-py to fully support synchronous code. However, the synchronous variant is
  not part of the WebGPU spec, and as a consequence, code that uses this method
  is less portable (to e.g. pyodide/pyscript).

The async methods return a :class:`GPUPromise`, which resolves to the actual result. You can wait for it to resolve in three ways:

* In async code, use ``await promise``.
* In sync code, use ``promise.then(callback)`` to register a callback that is executed when the promise resolves.
* In sync code, you can use ``promise.sync_wait()``. This is similar to the ``_sync()`` flavour mentioned above (it makes your code less portable).


Rendering to a canvas
---------------------

In order for wgpu to render to a canvas (which can be on screen, inside a GUI,
offscreen, etc.), we highly recommend using the `rendercanvas <https://github.com/pygfx/rendercanvas>`_ library.
One can then use ``canvas.get_wgpu_context()`` to get a `WgpuContext <https://rendercanvas.readthedocs.io/stable/contexts.html#rendercanvas.contexts.WgpuContext>`_.

For more low-level control, use ```wgpu.gpu.get_canvas_context()`` to get a :class:`GPUCanvasContext` object for drawing directly to a window on screen.


Overview
--------

This overview attempts to describe how all classes fit together. Scroll down for a list of all flags, enums, structs, and GPU classes.


Adapter, device and canvas
++++++++++++++++++++++++++

The :class:`GPU` class represents the API root/entrypoint. An instance is available at ``wgpu.gpu``. This instance is loaded from one the :doc:`backends <backends>`.

The :class:`GPUAdapter` represents a hardware or software device, with specific
features, limits and properties. To actually start using that hardware for computations or rendering, a :class:`GPUDevice` object must be requisted from the adapter. This is a logical unit
to control your hardware (or software).
The device is the central object; most other GPU objects are created from it.
Also see the convenience function :func:`wgpu.utils.get_default_device`.
Information on the adapter can be obtained using :attr:`wgpu.GPUAdapter.info` (a dict similar to :class:`GPUAdapterInfo`) or  :attr:`wgpu.GPUAdapter.summary`.

A device is controlled with a specific backend API. By default one is selected automatically.
This can be overridden by setting the
`WGPU_BACKEND_TYPE` environment variable to "Vulkan", "Metal", "D3D12", or "OpenGL".

The device and all objects created from it inherit from :class:`GPUObjectBase` - they represent something on the GPU.

In most render use-cases you want the result to be presented to a canvas on the screen.
The :class:`GPUCanvasContext` is the bridge between wgpu and the underlying GUI backend.

Buffers and textures
++++++++++++++++++++

A :class:`GPUBuffer` can be created from a device. It is used to hold data, that can
be uploaded using it's API. From the shader's point of view, the buffer can be accessed
as a typed array.

A :class:`GPUTexture` is similar to a buffer, but has some image-specific features.
A texture can be 1D, 2D or 3D, can have multiple levels of detail (i.e. lod or mipmaps).
The texture itself represents the raw data, you can create one or more :class:`GPUTextureView` objects
for it, that can be attached to a shader.

To let a shader sample from a texture, you also need a :class:`GPUSampler` that
defines the filtering and sampling behavior beyond the edges.

Bind groups
+++++++++++

Shaders need access to resources like buffers, texture views, and samplers.
The access to these resources occurs via so called bindings. There are
integer slots, which must be specifie both via the API, and in the shader.

Bindings are organized into :class:`GPUBindGroup` s, which are essentially a list
of :class:`GPUBinding` s.

Further, in wgpu you need to specify a :class:`GPUBindGroupLayout`, providing
meta-information about the binding (type, texture dimension etc.).

Multiple bind groups layouts are collected in a :class:`GPUPipelineLayout`,
which represents a complete layout description for a pipeline.

Example layout with buffer binding:

.. code-block:: py

    wgpu.BindGroupLayoutEntry(
        binding=0,
        visibility=wgpu.ShaderStage.COMPUTE,
        buffer=wgpu.BufferBindingLayout(
            type="storage",
            has_dynamic_offset=False,  # optional
            min_binding_size=0,  # optional
        ),
    )

Example bind group entry dicts:

.. code-block:: py

    # For a sampler
    wgpu.BindGroupEntry(
        binding=0,
        resource=a_sampler,
    )
    # For a texture view
    wgpu.BindGroupEntry(
        binding=1,
        resource=a_texture_view,
    )
    # For a buffer
    wgpu.BindGroupEntry(
        binding=2,
        resource=wgpu.BufferBinding(
            buffer=a_buffer,
            offset=0.,
            size=812,
        )
    )


Shaders and pipelines
+++++++++++++++++++++

The wgpu API knows three kinds of shaders: compute, vertex and fragment.
Pipelines define how the shader is run, and with what resources.

Shaders are represented by a :class:`GPUShaderModule`.

Compute shaders are combined with a pipelinelayout into a :class:`GPUComputePipeline`.
Similarly, a vertex and (optional) fragment shader are combined with a pipelinelayout
into a :class:`GPURenderPipeline`. Both of these inherit from :class:`GPUPipelineBase`.

In the examples below, the values that are marked as optional, the shown value is the default.

Example vertex (`.structs.VertexState`):

.. code-block:: py

    wgpu.VertexState(
        module=a_shader_module,
        entry_point="main",
        buffers=[
            wgpu.VertexBufferLayout(
                array_stride=8,
                step_mode="vertex",  # optional
                attributes=[
                    wgpu.VertexAttribute(
                        format="floar32",
                        offset=0,
                        shader_location=0,
                    ),
                    # ...
                ],
            ),
        ],
    )

Example primitive (`.structs.PrimitiveState`):

.. code-block:: py

    wgpu.PrimitiveState(
        topology="triangle-list", # optional
        strip_index_format="uint32",  # optional
        front_face="ccw",  # optional
        cull_mode="none",  # optional
    )

Example depth_stencil (`.structs.DepthStencilState`):

.. code-block:: py

    wgpu.DepthStencilState(
        format="depth24plus-stencil8",
        depth_write_enabled=False,  # optional
        depth_compare="less",  # optional
        stencil_front=wgpu.StencilFaceState(  # optional
            compare="equal",
            fail_op="keep",
            depth_fail_op="keep",
            pass_op="keep",
        ),
        stencil_back=wgpu.StencilFaceState(  # optional
            compare="equal",
            fail_op="keep",
            depth_fail_op="keep",
            pass_op="keep",
        ),
        stencil_read_mask=0xFFFFFFFF,  # optional
        stencil_write_mask=0xFFFFFFFF,  # optional
        depth_bias=0,  # optional
        depth_bias_clamp=0.0,  # optional
        depth_bias_slope_scale=0.0,  # optional
    )

Example multisample (`.structs.MultisampleState`):

.. code-block:: py

            wgpu.MultisampleState(
                count=1,  # optional
                mask=0xFFFFFFFF,  # optional
                alpha_to_coverage_enabled=False,  # optional
            )

Example fragment (`.structs.FragmentState`). The `blend` parameter can be None to disable blending (not all texture formats support blending).

.. code-block:: py

    wgpu.FragmentState(
        module=a_shader_module,
        entry_point="main",
        targets=[
            wgpu.ColorTargetState(
                format="bgra8unorm-srgb",
                blend=wgpu.BlendState(
                    color=wgpu.BlendComponent(
                        operation="add",
                        src_factor="one",
                        dst_factor="zero",
                    ),
                    alpha=wgpu.BlendComponent(
                        operation="add",
                        src_factor="one",
                        dst_factor="zero",
                    ),
                ),
            ),
            # ...
                            ],
                        )

Command buffers and encoders
++++++++++++++++++++++++++++

The actual rendering occurs by recording a series of commands and then submitting these commands.

The root object to generate commands with is the :class:`GPUCommandEncoder`.
This class inherits from :class:`GPUCommandsMixin` (because it generates commands),
and :class:`GPUDebugCommandsMixin` (because it supports debugging).

Commands specific to compute and rendering are generated with a :class:`GPUComputePassEncoder` and :class:`GPURenderPassEncoder` respectively. You get these from the command encoder by the
corresponding ``begin_x_pass()`` method. These pass encoders inherit from
:class:`GPUBindingCommandsMixin` (because you associate a pipeline)
and the latter also from :class:`GPURenderCommandsMixin`.

When you're done generating commands, you call ``finish()`` and get the list of
commands as an opaque object: the :class:`GPUCommandBuffer`. You don't really use this object
except for submitting it to the :class:`GPUQueue`.

The command buffers are one-time use. The :class:`GPURenderBundle` and :class:`GPURenderBundleEncoder` can
be used to record commands to be used multiple times, but this is not yet
implemented in wgpu-py.

Error handling
++++++++++++++

Errors in wgpu-native are raised as Python errors where possible. Uncaught errors
and warnings are logged using the ``wgpu`` logger.

A special :class:`DrawCancelled` exception is raised by ``context.get_current_texture()`` when no
texture could be obtained (e.g. when the window is occluded) and the frame must be skipped.

There are specific exceptions that can be raised:
* :class:`GPUError` is the generic (base) error class.
* :class:`GPUValidationError` is for wgpu validation errors. Shader errors also fall into this category.
* :class:`GPUOutOfMemoryError` is a wgpu `MemoryError`.
* :class:`GPUInternalError` when wgpu reaches a internal error state.
* :class:`GPUPipelineError` for errors related to the pipeline.
* :class:`GPUDeviceLostInfo` when the device is lost.

TODO
++++

These classes are not supported and/or documented yet.
:class:`GPUCompilationMessage`
:class:`GPUCompilationInfo`
:class:`GPUQuerySet`


List of flags, enums, and structs
---------------------------------

.. toctree::
    :maxdepth: 2

    wgpu_flags
    wgpu_enums
    wgpu_structs


List of GPU classes
-------------------

.. automodule:: wgpu.classes

.. currentmodule:: wgpu

.. autosummary::
    :nosignatures:
    :toctree: generated
    :template: wgpu_class_layout.rst

    ~GPU
    ~DrawCancelled
    ~GPUAdapterInfo
    ~GPUAdapter
    ~GPUBindGroup
    ~GPUBindGroupLayout
    ~GPUBindingCommandsMixin
    ~GPUBuffer
    ~GPUCanvasContext
    ~GPUCommandBuffer
    ~GPUCommandEncoder
    ~GPUCommandsMixin
    ~GPUCompilationInfo
    ~GPUCompilationMessage
    ~GPUComputePassEncoder
    ~GPUComputePipeline
    ~GPUDebugCommandsMixin
    ~GPUDevice
    ~GPUDeviceLostInfo
    ~GPUError
    ~GPUInternalError
    ~GPUObjectBase
    ~GPUOutOfMemoryError
    ~GPUPipelineBase
    ~GPUPipelineError
    ~GPUPipelineLayout
    ~GPUPromise
    ~GPUQuerySet
    ~GPUQueue
    ~GPURenderBundle
    ~GPURenderBundleEncoder
    ~GPURenderCommandsMixin
    ~GPURenderPassEncoder
    ~GPURenderPipeline
    ~GPUSampler
    ~GPUShaderModule
    ~GPUTexture
    ~GPUTextureView
    ~GPUValidationError

"""
The classes representing the wgpu API. This module defines the classes,
properties, methods and documentation. The majority of methods are
implemented in backend modules.

This module is maintained using a combination of manual code and
automatically inserted code. Read the codegen/readme.md for more
information.
"""

# Allow using class names in type annotations, without Ruff triggering F821
from __future__ import annotations

import logging
import itertools
from typing import Sequence

from ._async import GPUPromise as BaseGPUPromise, AwaitedType
from ._coreutils import str_flag_to_int, NotSupportedError
from .types import ArrayLike, CanvasLike
from ._diagnostics import diagnostics, texture_format_to_bpp
from . import flags, enums, types


__all__ = [
    "GPU",
    "DrawCancelled",
    "GPUAdapter",
    "GPUAdapterInfo",
    "GPUBindGroup",
    "GPUBindGroupLayout",
    "GPUBindingCommandsMixin",
    "GPUBuffer",
    "GPUCanvasContext",
    "GPUCommandBuffer",
    "GPUCommandEncoder",
    "GPUCommandsMixin",
    "GPUCompilationInfo",
    "GPUCompilationMessage",
    "GPUComputePassEncoder",
    "GPUComputePipeline",
    "GPUDebugCommandsMixin",
    "GPUDevice",
    "GPUDeviceLostInfo",
    "GPUError",
    "GPUInternalError",
    "GPUObjectBase",
    "GPUOutOfMemoryError",
    "GPUPipelineBase",
    "GPUPipelineError",
    "GPUPipelineLayout",
    "GPUPromise",
    "GPUQuerySet",
    "GPUQueue",
    "GPURenderBundle",
    "GPURenderBundleEncoder",
    "GPURenderCommandsMixin",
    "GPURenderPassEncoder",
    "GPURenderPipeline",
    "GPUSampler",
    "GPUShaderModule",
    "GPUTexture",
    "GPUTextureView",
    "GPUValidationError",
]

logger = logging.getLogger("wgpu")


# Obtain the object tracker. Note that we store a ref of
# the latter on all classes that refer to it. Otherwise, on a sys exit,
# the module attributes are None-ified, and the destructors would
# therefore fail and produce warnings.
object_tracker = diagnostics.object_counts.tracker

# To assign unique id's to the objects.
object_id_counter = itertools.count()
next(object_id_counter)  # start at 1

# The 'optional' value is used as the default value for optional arguments in the following two cases:
# * The method accepts a descriptor that is optional, so we make all arguments (i.e. descriptor fields) optional, and this one does not have a default value.
# * In wgpu-py we decided that this argument should be optional, even though it's currently not according to the WebGPU spec.
optional = None


class GPU:
    """The entry point of the wgpu API.

    This is the equivalent to browser's ``navigator.gpu``, and is used to request a `GPUAdapter`.
    In wgpu-py an instance is available as ``wgpu.gpu``. When a backend is loaded, the
    ``wgpu.gpu`` object is replaced with backend-specific implementation.
    """

    def request_adapter_sync(
        self,
        *,
        feature_level: str = "core",
        power_preference: types.PowerPreference | None = None,
        force_fallback_adapter: bool = False,
        canvas: CanvasLike | None = None,
    ) -> GPUAdapter:
        """The synchronous variant of request_adapter_async().

        Arguments:
            feature_level (str): The feature level to request: 'core' or 'compatibility'. Core implies the default limits and `enums.FeatureName.core_features_and_limits`; compatibility has stricter, more widely supported defaults and no features. If the implementation cannot enforce the compatibility rules it treats the request as core. If the level is not supported, no adapter is returned. Defaults to "core".
            power_preference (enums.PowerPreference | None): Hint for the kind of adapter to select, see `enums.PowerPreference`. It may influence which adapter is chosen (mainly in multi-GPU systems), but never whether an adapter is returned. Defaults to None.
            force_fallback_adapter (bool): If true, only a fallback adapter may be returned (no adapter if unsupported). If false, a fallback adapter may still be returned; check the is_fallback_adapter property of `GPUAdapterInfo` to avoid it. Defaults to False.
            canvas (CanvasLike | None): The canvas or context that the adapter should be able to render to. This can typically be left to None. If given, it must be a `GPUCanvasContext` or `RenderCanvas`. Defaults to None.
        """
        promise = gpu.request_adapter_async(
            feature_level=feature_level,
            power_preference=power_preference,
            force_fallback_adapter=force_fallback_adapter,
            canvas=canvas,
        )
        return promise.sync_wait()

    def request_adapter_async(
        self,
        *,
        feature_level: str = "core",
        power_preference: types.PowerPreference | None = None,
        force_fallback_adapter: bool = False,
        canvas: CanvasLike | None = None,
    ) -> GPUPromise[GPUAdapter]:
        """Request a `GPUAdapter`, which represents a physical GPU (or a software equivalent).

        The adapter can be used to inspect the capabilities (features and limits) of the GPU,
        and to request a `GPUDevice`. If no suitable adapter is available, None is returned.

        Arguments:
            feature_level (str): The feature level to request: 'core' or 'compatibility'. Core implies the default limits and `enums.FeatureName.core_features_and_limits`; compatibility has stricter, more widely supported defaults and no features. If the implementation cannot enforce the compatibility rules it treats the request as core. If the level is not supported, no adapter is returned. Defaults to "core".
            power_preference (enums.PowerPreference | None): Hint for the kind of adapter to select, see `enums.PowerPreference`. It may influence which adapter is chosen (mainly in multi-GPU systems), but never whether an adapter is returned. Defaults to None.
            force_fallback_adapter (bool): If true, only a fallback adapter may be returned (no adapter if unsupported). If false, a fallback adapter may still be returned; check the is_fallback_adapter property of `GPUAdapterInfo` to avoid it. Defaults to False.
            canvas (CanvasLike | None): The canvas or context that the adapter should be able to render to. This can typically be left to None. If given, it must be a `GPUCanvasContext` or `RenderCanvas`. Defaults to None.
        """
        # If this method gets called, no backend has been loaded yet, let's do that now!
        from .backends.auto import gpu

        return gpu.request_adapter_async(
            feature_level=feature_level,
            power_preference=power_preference,
            force_fallback_adapter=force_fallback_adapter,
            canvas=canvas,
        )

    def enumerate_adapters_sync(self) -> list[GPUAdapter]:
        """Get a list of adapter objects available on the current system."""
        promise = gpu.enumerate_adapters_async()
        return promise.sync_wait()

    def enumerate_adapters_async(self) -> GPUPromise[list[GPUAdapter]]:
        """Get a list of adapter objects available on the current system.

        An adapter can then be selected (e.g. using its summary), and a device
        then created from it.

        On some backends (e.g. Pyodide/WebGPU) it may return only one adapter,
        or only the low-power and high-performance adapters.

        Otherwise, the order of the devices is such that Vulkan adapters go first, then
        Metal, then D3D12, then OpenGL. Within each category, the order as
        provided by the particular backend is maintained. Note that the same
        device may be present via multiple backends (e.g. vulkan/opengl).

        We cannot make guarantees about whether the order of the adapters
        matches the order as reported by e.g. ``nvidia-smi``. We have found that
        on a Linux multi-gpu cluster, the order does match, but we cannot
        promise that this is always the case. If you want to make sure, do some
        testing by allocating big buffers and checking memory usage using
        ``nvidia-smi``.

        See https://github.com/pygfx/wgpu-py/issues/482 for more details.
        """
        # Note that backends that cannot enumerate adapters, like WebGL,
        # can at least request two adapters with different power preference,
        # and then return both or one (if they represent the same adapter).

        # If this method gets called, no backend has been loaded yet, let's do that now!
        from .backends.auto import gpu

        return gpu.enumerate_adapters_async()

    def get_preferred_canvas_format(self) -> types.TextureFormat:
        """Not implemented in wgpu-py; use `GPUCanvasContext.get_preferred_format()` instead.

        The WebGPU spec defines this function, but in wgpu there are different
        kinds of canvases which may each prefer/support a different format.
        """
        raise RuntimeError("Use canvas.get_preferred_format() instead.")

    @property
    def wgsl_language_features(self) -> set[str]:
        """The set of WGSL language features that are supported by the implementation."""
        # Looks like at the time of writing there are no definitions for extensions yet
        return set()

    def get_canvas_context(self, present_info: dict) -> GPUCanvasContext:
        """Get the `GPUCanvasContext` object for the appropriate backend.

        Note that the recommended way to get a context is to instead use the ``rendercanvas`` library.

        The ``present_info`` dict should have a ``window`` field containing the
        window id. On Linux there should also be ``platform`` field to
        distinguish between "wayland" and "x11", and a ``display`` field for the
        display id. On Windows, ``platform`` can be "swapchainpanel" to render
        into a WinUI ``SwapChainPanel``, with ``window`` a pointer to its
        ``ISwapChainPanelNative`` COM interface. Only D3D12 adapters can present
        to a panel; pass the context as ``canvas`` to ``request_adapter_sync()``
        to get one. For the Pyodide backend, the ``window`` is the ``<canvas>``
        object.

        Arguments:
            present_info (dict): The low-level presentation info.
        """
        from .backends.auto import gpu

        return gpu.get_canvas_context(present_info)


# Instantiate API entrypoint
gpu = GPU()


class GPUPromise(BaseGPUPromise[AwaitedType]):
    pass


class GPUCanvasContext:
    """The connection between a canvas and the GPU, used to present rendered images.

    Can be obtained with ``wgpu.gpu.get_canvas_context()``.
    Configure it with ``configure()``, then each frame obtain a texture with ``get_current_texture()``,
    render to it, and submit the work. The result is presented when the frame ends.

    When ``rendercanvas`` is used, it will automatically wrap a
    `GPUCanvasContex`` if necessary. From the perspective of ``rendercanvas``, this
    implements the 'screen' present method.

    The purpose of the canvas-context is to connecting the wgpu API to the
    GUI/window/canvas layer, in a way that allows the GUI to be agnostic about
    wgpu, and wgpu to remain agnostic about a canvas. It combines (and checks)
    the user's preferences with the capabilities and preferences of the canvas.
    """

    _ot = object_tracker

    def __init__(self, present_info: dict):
        self._ot.increase(self.__class__.__name__)
        self._present_info = present_info

        # Buffer to hold new physical size, will be applied when the context reconfigures
        self._physical_size = 0, 0
        self._has_new_size = False

        # Surface capabilities. Stored the first time it is obtained
        self._capabilities = None

        # Configuration dict from the user, set via self.configure()
        self._config = None

        # The last used texture
        self._texture = None

    def set_physical_size(self, width: int, height: int) -> None:
        """Set the current framebuffer physical size.

        The application must call this to keep the context informed about
        the window/framebuffer size.

        Arguments:
            width (int): The new width of the framebuffer.
            height (int): The new height of the framebuffer.
        """
        if width < 0 or height < 0:
            raise ValueError("Physical size values must be non-negative.")
        self._physical_size = int(width), int(height)
        self._has_new_size = True

    @property
    def physical_size(self) -> tuple[int, int]:
        """The physical size of the current framebuffer in integer pixels."""
        return self._physical_size

    def _get_capabilities(self, adapter):
        """Get dict of capabilities and cache the result."""
        if self._capabilities is None:
            self._capabilities = {}
            # Query capabilities from the surface
            self._capabilities.update(self._get_capabilities_screen(adapter))
            # Derived defaults
            if "view_formats" not in self._capabilities:
                self._capabilities["view_formats"] = self._capabilities["formats"]

        return self._capabilities

    def _get_capabilities_screen(self, adapter):
        """Get capabilities for a native surface."""
        raise NotImplementedError()

    def get_preferred_format(self, adapter: GPUAdapter) -> types.TextureFormat:
        """Get the preferred surface texture format.

        Arguments:
            adapter (GPUAdapter): The adapter to get the preferred format for.
        """
        capabilities = self._get_capabilities(adapter)
        formats = capabilities["formats"]
        return formats[0] if formats else "bgra8-unorm"

    def get_configuration(self) -> types.CanvasConfiguration:
        """Get the current configuration of the context, or None if it is not configured.

        This is mainly useful for feature detection of optional members of `structs.CanvasConfiguration`; for supported members it returns the originally supplied values.

        Returns the `structs.CanvasConfiguration` that was last passed to configure(), or None if the context is not configured.
        """
        return self._config

    def configure(
        self,
        *,
        device: GPUDevice,
        format: types.TextureFormat,
        usage: types.TextureUsage = 0x10,
        view_formats: Sequence[types.TextureFormat] = (),
        color_space: str = "srgb",
        tone_mapping: types.CanvasToneMapping | None = None,
        alpha_mode: types.CanvasAlphaMode = "opaque",
    ) -> None:
        """Configure the context for use with a device, so that textures can be obtained from it.

        Calling this again replaces the previous configuration. It also clears the drawing buffer to transparent black.
        Use get_configuration() to detect support for optional configuration members.

        Arguments:
            device (GPUDevice): The `GPUDevice` that the canvas textures will be used with.
            format (enums.TextureFormat): The `enums.TextureFormat` of the canvas textures; must be one of the supported canvas formats. Use GPU.get_preferred_canvas_format() for the best choice.
            usage (flags.TextureUsage): The usages of the canvas textures, a combination of `flags.TextureUsage`. Defaults to RENDER_ATTACHMENT, but that is not added automatically when usage is set explicitly, so include it to render to the canvas texture.
            view_formats (Sequence[enums.TextureFormat]): Additional `enums.TextureFormat` values that views of the canvas texture may use. Defaults to ().
            color_space (str): Not yet supported. Defaults to "srgb".
            tone_mapping (structs.CanvasToneMapping | None): Not yet supported. Defaults to None.
            alpha_mode (enums.CanvasAlphaMode): How the alpha channel of the canvas is interpreted, see `enums.CanvasAlphaMode`. Defaults to "opaque".
        """
        # Check types
        tone_mapping = {} if tone_mapping is None else tone_mapping

        if not isinstance(device, GPUDevice):
            raise TypeError("Given device is not a device.")

        if format is None:
            format = self.get_preferred_format(device.adapter)
        if format not in enums.TextureFormat:
            raise ValueError(f"Configure: format {format} not in {enums.TextureFormat}")

        if not isinstance(usage, int):
            usage = str_flag_to_int(flags.TextureUsage, usage)

        color_space  # noqa - not really supported, just assume srgb for now
        tone_mapping  # noqa - not supported yet

        # Allow more than the IDL modes, see https://github.com/pygfx/wgpu-py/pull/719
        extra_alpha_modes = ["auto", "unpremultiplied", "inherit"]  # from webgpu.h
        all_alpha_modes = [*enums.CanvasAlphaMode, *extra_alpha_modes]
        if alpha_mode not in all_alpha_modes:
            raise ValueError(
                f"Configure: alpha_mode {alpha_mode} not in {enums.CanvasAlphaMode}"
            )

        # Check against capabilities

        capabilities = self._get_capabilities(device.adapter)

        if format not in capabilities["formats"]:
            raise ValueError(
                f"Configure: unsupported texture format: {format} not in {capabilities['formats']}"
            )

        if not usage & capabilities["usages"]:
            raise ValueError(
                f"Configure: unsupported texture usage: {usage} not in {capabilities['usages']}"
            )

        for view_format in view_formats:
            if view_format not in capabilities["view_formats"]:
                raise ValueError(
                    f"Configure: unsupported view format: {view_format} not in {capabilities['view_formats']}"
                )

        if alpha_mode not in capabilities["alpha_modes"]:
            raise ValueError(
                f"Configure: unsupported alpha-mode: {alpha_mode} not in {capabilities['alpha_modes']}"
            )

        # Store

        self._config = {
            "device": device,
            "format": format,
            "usage": usage,
            "view_formats": view_formats,
            "color_space": color_space,
            "tone_mapping": tone_mapping,
            "alpha_mode": alpha_mode,
        }

        self._configure_screen(**self._config)

    def _configure_screen(
        self,
        *,
        device,
        format,
        usage,
        view_formats,
        color_space,
        tone_mapping,
        alpha_mode,
    ):
        raise NotImplementedError()

    def unconfigure(self) -> None:
        """Remove the configuration and destroy any textures produced while configured.

        After this, get_current_texture() cannot be used until the context is configured again.
        """
        self._config = None
        self._drop_texture()
        self._unconfigure_screen()

    def _unconfigure_screen(self):
        raise NotImplementedError()

    def get_current_texture(self) -> GPUTexture:
        """Get the `GPUTexture` to render to for the current frame.

        The texture has the size of the canvas, and is the texture that will be composited to the canvas next. The same `GPUTexture` object is returned
        until the frame is presented (even if it was destroyed or failed validation); a new one is returned for the next frame.
        """
        if not self._config:
            raise RuntimeError(
                "Canvas context must be configured before calling get_current_texture()."
            )
        if self._texture is None:
            self._texture = self._create_texture_screen()

        return self._texture

    def _create_texture_screen(self):
        raise NotImplementedError()

    def _drop_texture(self):
        if self._texture:
            self._texture._release()  # not destroy, because it may be in use.
            self._texture = None

    def present(self) -> None:
        """Present what has been drawn to the current texture, by compositing it to the canvas."""
        if self._texture:
            self._present_screen()
            self._drop_texture()

    def _present_screen(self):
        raise NotImplementedError()

    def __del__(self):
        self._ot.decrease(self.__class__.__name__)
        self._release()

    def _release(self):
        self._drop_texture()


class GPUAdapterInfo(dict):
    """Information about a physical adapter (GPU).

    An instance is available via the info property of `GPUAdapter` and the adapter_info property of `GPUDevice`.
    The values are strings that are possibly empty if the information is not available.
    """

    def __repr__(self):
        parts = [f"{k}={v!r}" for k, v in self.items()]
        return f"<GPUAdapterInfo dict with {', '.join(parts)}>"

    @property
    def vendor(self) -> str:
        """The name of the vendor of the adapter, e.g. 'nvidia' or 'amd'."""
        return self["vendor"]

    @property
    def architecture(self) -> str:
        """The name of the family or class of GPUs the adapter belongs to."""
        return self["architecture"]

    @property
    def device(self) -> str:
        """A vendor-specific identifier for the type of adapter (e.g. a PCI device id), if available. It does not uniquely identify a piece of hardware like a serial number."""
        return self["device"]

    @property
    def description(self) -> str:
        """A human-readable description of the adapter as reported by the driver, e.g. the name of the GPU. Not formatted in any standard way, so parsing it is not recommended; prefer the other fields."""
        return self["description"]

    @property
    def subgroup_min_size(self) -> int:
        """The minimum supported subgroup size of the adapter. Only available if `enums.FeatureName.subgroups` is supported."""
        return self.get("subgroup_min_size")

    @property
    def subgroup_max_size(self) -> int:
        """The maximum supported subgroup size of the adapter. Only available if `enums.FeatureName.subgroups` is supported."""
        return self.get("subgroup_max_size")

    @property
    def is_fallback_adapter(self) -> bool:
        """Whether this is a fallback adapter, e.g. a software renderer."""
        return self.get("adapter_type", "").lower() in ("software", "cpu")


class GPUAdapter:
    """Represents a physical GPU (or a software implementation of one).

    An adapter represents both an instance of a hardware accelerator
    (e.g. GPU or CPU) and an implementation of WGPU on top of that accelerator.

    An adapter can be used to inspect the capabilities of the GPU, and to request a `GPUDevice`,
    which is used to do actual work. Adapters are obtained via GPU.request_adapter().
    """

    _ot = object_tracker

    def __init__(self, internal, features, limits, adapter_info):
        self._ot.increase(self.__class__.__name__)
        self._internal = internal

        assert isinstance(features, set)
        assert isinstance(limits, dict)
        assert isinstance(adapter_info, GPUAdapterInfo)

        self._features = features
        self._limits = limits
        self._adapter_info = adapter_info

    @property
    def features(self) -> set[types.FeatureName]:
        """The set of `enums.FeatureName` that the adapter supports."""
        return self._features

    @property
    def limits(self) -> dict[str, int]:
        """A dict that maps limit names to the maximum values supported by the adapter."""
        return self._limits

    @property
    def info(self) -> GPUAdapterInfo:
        """A `GPUAdapterInfo` with information about the adapter. The values are constant over time."""
        return self._adapter_info

    def request_device_sync(
        self,
        *,
        label: str = "",
        required_features: Sequence[types.FeatureName] = (),
        required_limits: dict[str, int | None] | None = None,
        default_queue: types.QueueDescriptor | None = None,
    ) -> GPUDevice:
        """The synchronous variant of request_device_async().

        Arguments:
            label (str): A human-readable label for the device, used in debugging and error messages. Defaults to "".
            required_features (Sequence[enums.FeatureName]): A set of `enums.FeatureName` that the device must support. The request fails if the adapter cannot provide them. Exactly this set of features, no more and no less, is allowed on the resulting device. Defaults to ().
            required_limits (dict[str, int | None] | None): A dict that maps limit names to the values the device requires; the request fails if the adapter cannot provide them. Unspecified limits get their default value. Validation on the device uses these exact limits, not the (possibly higher) limits of the adapter. Defaults to None.
            default_queue (structs.QueueDescriptor | None): A `structs.QueueDescriptor` with options for the default queue of the device. Defaults to a `structs.QueueDescriptor` with default values.
        """
        promise = self.request_device_async(
            label=label,
            required_features=required_features,
            required_limits=required_limits,
            default_queue=default_queue,
        )
        return promise.sync_wait()

    def request_device_async(
        self,
        *,
        label: str = "",
        required_features: Sequence[types.FeatureName] = (),
        required_limits: dict[str, int | None] | None = None,
        default_queue: types.QueueDescriptor | None = None,
    ) -> GPUPromise[GPUDevice]:
        """Request a `GPUDevice` from the adapter.

        The device is the main object used to create resources and to submit work. An adapter can
        only provide a single device; if it was already used, or if the requested features or limits
        are not supported, the request fails.

        Arguments:
            label (str): A human-readable label for the device, used in debugging and error messages. Defaults to "".
            required_features (Sequence[enums.FeatureName]): A set of `enums.FeatureName` that the device must support. The request fails if the adapter cannot provide them. Exactly this set of features, no more and no less, is allowed on the resulting device. Defaults to ().
            required_limits (dict[str, int | None] | None): A dict that maps limit names to the values the device requires; the request fails if the adapter cannot provide them. Unspecified limits get their default value. Validation on the device uses these exact limits, not the (possibly higher) limits of the adapter. Defaults to None.
            default_queue (structs.QueueDescriptor | None): A `structs.QueueDescriptor` with options for the default queue of the device. Defaults to a `structs.QueueDescriptor` with default values.
        """
        raise NotImplementedError()

    def _release(self):
        pass

    def __del__(self):
        self._ot.decrease(self.__class__.__name__)
        self._release()

    @property
    def summary(self) -> str:
        """A one-line summary of the info of this adapter (device, adapter_type, backend_type)."""
        d = self._adapter_info
        return f"{d.device} ({d['adapter_type']}) via {d['backend_type']}"


class GPUObjectBase:
    """The base class of all GPU objects.

    A GPU object is an object that can be thought of having a representation on
    the GPU; the device and all objects belonging to a device.
    """

    _ot = object_tracker
    _nbytes = 0

    def __init__(self, label, internal, device):
        # next() is a single bytecode, so thread-safe in not-free-threading env
        self._uid = next(object_id_counter)
        self._ot.increase(self.__class__.__name__, self._nbytes)
        self._label = label
        self._internal = internal  # The native/raw/real GPU object
        self._device = device
        logger.info(f"Creating {self.__class__.__name__} {label}")

    @property
    def uid(self) -> int:
        """A unique id (integer) for this object.

        The value is unique to the process; in contrast to ``id(ob)``, the numbers are never reused.
        """
        return self._uid

    @property
    def label(self) -> str:
        """A human-readable label for the object, used in debugging and error messages."""
        return self._label

    def __str__(self):
        if self._label:
            return f'<{self.__class__.__name__} "{self._label}" ({self._uid})>'
        else:
            return f"<{self.__class__.__name__} ({id(self._uid)})>"

    def _release(self):
        """Subclasses can implement this to clean up."""
        pass

    def __del__(self):
        self._ot.decrease(self.__class__.__name__, self._nbytes)
        self._release()

    # Public destroy() methods are implemented on classes as the WebGPU spec specifies.


class GPUDevice(GPUObjectBase):
    """The main object that is used to create GPU resources and to submit work.

    A device is the logical instantiation of an adapter, through which
    internal objects are created. It can be shared across threads.
    A device is the exclusive owner of all internal objects created
    from it: when the device is lost, all objects created from it become invalid.

    A device is obtained via `.get_default_device()` or `GPUAdapter.request_device_sync()` /
    `GPUAdapter.request_device_async()`.
    """

    def __init__(self, label, internal, adapter, features, limits, queue):
        super().__init__(label, internal, self)

        assert isinstance(adapter, GPUAdapter)
        assert isinstance(features, set)
        assert isinstance(limits, dict)

        self._adapter = adapter
        self._features = features
        self._limits = limits
        self._queue = queue
        queue._device = self  # because it could not be set earlier

    @property
    def features(self) -> set[types.FeatureName]:
        """The set of `enums.FeatureName` that are enabled on the device (exactly those it was created with)."""
        return self._features

    @property
    def limits(self) -> dict[str, int]:
        """A dict that maps limit names to the values that are in effect for the device (exactly those it was created with)."""
        return self._limits

    @property
    def queue(self) -> GPUQueue:
        """The default `GPUQueue` of the device."""
        return self._queue

    @property
    def adapter_info(self) -> GPUAdapterInfo:
        """A `GPUAdapterInfo` with information about the adapter that this device was created from. The values are constant over time."""
        return self._adapter.info

    @property
    def adapter(self) -> GPUAdapter:
        """The adapter object corresponding to this device."""
        return self._adapter

    def destroy(self) -> None:
        """Destroy the device, preventing further operations on it.

        Outstanding asynchronous operations fail. The device is lost with the reason `enums.DeviceLostReason.destroyed`, and all resources
        created by the device become unusable.

        Destroying a device multiple times is allowed.
        Explicitly destroying is optional; the garbage collector will automatically destroy when
        the object has no more references to it.
        """
        raise NotImplementedError()

    def create_buffer(
        self,
        *,
        label: str = "",
        size: int,
        usage: types.BufferUsage,
        mapped_at_creation: bool = False,
    ) -> GPUBuffer:
        """Create a `GPUBuffer`, a block of memory that can be used by the GPU.

        Data can be written to the buffer using `GPUQueue.write_buffer()`, copy commands, or by mapping it (see `GPUBuffer.map_async()`).

        Arguments:
            label (str): A human-readable label for the buffer, used in debugging and error messages. Defaults to "".
            size (int): The size of the buffer in bytes.
            usage (flags.BufferUsage): The allowed usages of the buffer, a combination of `flags.BufferUsage`.
            mapped_at_creation (bool): If true, the buffer is created in a mapped state, which is useful to set initial data. This is allowed even without `flags.BufferUsage.MAP_READ` or `flags.BufferUsage.MAP_WRITE`. The size must then be a multiple of 4. Defaults to False.
        """
        raise NotImplementedError()

    def create_buffer_with_data(
        self, *, label: str = "", data: ArrayLike, usage: types.BufferUsage
    ) -> GPUBuffer:
        """ "Create a `GPUBuffer` object initialized with the given data.

        This is a convenience function that creates a mapped buffer,
        writes the given data to it, and then unmaps the buffer.

        Arguments:
            label (str): The buffer's string label Defaults to "".
            data (ArrayLike): The buffer's (initial) data. Any object supporting the Python buffer protocol.
            usage (flags.BufferUsage): The usage flags for the buffer, which define how the buffer may be used.
        """
        # This function was originally created to support the workflow
        # of initializing a buffer with data when we did not support
        # buffer mapping. Now that we do have buffer mapping it is not
        # strictly necessary, but it's still quite useful and feels
        # more Pythonic than having to write the boilerplate code below.

        # Create a view of known type
        data = memoryview(data).cast("B")
        size = (data.nbytes + 3) & ~3  # round up to a multiple of 4

        # Create the buffer and write data
        buf = self.create_buffer(
            label=label, size=size, usage=usage, mapped_at_creation=True
        )
        buf.write_mapped(data)
        buf.unmap()
        return buf

    def create_texture(
        self,
        *,
        label: str = "",
        size: tuple[int, int, int],
        mip_level_count: int = 1,
        sample_count: int = 1,
        dimension: types.TextureDimension = "2d",
        format: types.TextureFormat,
        usage: types.TextureUsage,
        view_formats: Sequence[types.TextureFormat] = (),
        texture_binding_view_dimension: types.TextureViewDimension | None = None,
    ) -> GPUTexture:
        """Create a `GPUTexture`, an image resource (1D, 2D or 3D) that can be sampled or rendered to.

        Textures are not accessed directly by shaders; use `GPUTexture.create_view()` to obtain a `GPUTextureView`.
        See https://gpuweb.github.io/gpuweb/#texture-format-caps for a list of available texture formats.
        Note that fewer formats are available for storage usage.

        Arguments:
            label (str): A human-readable label for the texture, used in debugging and error messages. Defaults to "".
            size (tuple[int, int, int]): The size of the texture as a tuple of (width, height, depth_or_array_layers). Height and depth default to 1.
            mip_level_count (int): The number of mip levels. Defaults to 1.
            sample_count (int): The number of samples per pixel, for multisampled textures. Must be 1 or 4. Defaults to 1.
            dimension (enums.TextureDimension): The dimensionality of the texture, see `enums.TextureDimension`. Defaults to "2d".
            format (enums.TextureFormat): The pixel format of the texture, see `enums.TextureFormat`.
            usage (flags.TextureUsage): The allowed usages of the texture, a combination of `flags.TextureUsage`.
            view_formats (Sequence[enums.TextureFormat]): Additional `enums.TextureFormat` values that views of this texture may use in `GPUTexture.create_view()`. They must be view-compatible with the texture format: equal, or (on devices with `enums.FeatureName.core_features_and_limits`) differing only in sRGB-ness. Adding formats can hurt performance on some systems, so only add what is needed. Defaults to ().
            texture_binding_view_dimension (enums.TextureViewDimension | None): Compatibility mode only: on devices without `enums.FeatureName.core_features_and_limits`, views of this texture must have this `enums.TextureViewDimension`. Defaults to a value chosen by the implementation. Ignored on core devices.
        """
        raise NotImplementedError()

    def create_sampler(
        self,
        *,
        label: str = "",
        address_mode_u: types.AddressMode = "clamp-to-edge",
        address_mode_v: types.AddressMode = "clamp-to-edge",
        address_mode_w: types.AddressMode = "clamp-to-edge",
        mag_filter: types.FilterMode = "nearest",
        min_filter: types.FilterMode = "nearest",
        mipmap_filter: types.MipmapFilterMode = "nearest",
        lod_min_clamp: float = 0,
        lod_max_clamp: float = 32,
        compare: types.CompareFunction | None = None,
        max_anisotropy: int = 1,
    ) -> GPUSampler:
        """Create a `GPUSampler`, which defines how a texture is sampled (filtering and addressing) in a shader.

        Arguments:
            label (str): A human-readable label for the sampler, used in debugging and error messages. Defaults to "".
            address_mode_u (enums.AddressMode): How to handle texture coordinates outside 0..1 along the u (x) axis, see `enums.AddressMode`. Defaults to "clamp-to-edge".
            address_mode_v (enums.AddressMode): How to handle texture coordinates outside 0..1 along the v (y) axis, see `enums.AddressMode`. Defaults to "clamp-to-edge".
            address_mode_w (enums.AddressMode): How to handle texture coordinates outside 0..1 along the w (z) axis, see `enums.AddressMode`. Defaults to "clamp-to-edge".
            mag_filter (enums.FilterMode): The filter used when the sampled area is smaller than or equal to one texel (magnification), see `enums.FilterMode`. Defaults to "nearest".
            min_filter (enums.FilterMode): The filter used when the sampled area is larger than one texel (minification), see `enums.FilterMode`. Defaults to "nearest".
            mipmap_filter (enums.MipmapFilterMode): How to filter between mip levels, see `enums.MipmapFilterMode`. Defaults to "nearest".
            lod_min_clamp (float): The minimum level of detail used when sampling. Defaults to 0.
            lod_max_clamp (float): The maximum level of detail used when sampling. Defaults to 32.
            compare (enums.CompareFunction | None): If set, makes this a comparison sampler using this `enums.CompareFunction`. Used for sampling depth textures. Filtering results of comparison samplers are implementation-dependent. Defaults to None.
            max_anisotropy (int): The maximum anisotropy for anisotropic filtering: 1 disables it. Values above 1 require all filters to be linear. The value is clamped to the platform maximum (typically 16). Defaults to 1.
        """
        raise NotImplementedError()

    def create_bind_group_layout(
        self, *, label: str = "", entries: Sequence[types.BindGroupLayoutEntry]
    ) -> GPUBindGroupLayout:
        """Create a `GPUBindGroupLayout`, which describes the types and visibility of the resources in a bind group.

        A bind group layout is used in create_bind_group() and create_pipeline_layout().
        One or more such objects are passed to `GPUDevice.create_pipeline_layout()` to
        specify the (abstract) pipeline layout for resources. See the docs on
        bind groups for details.

        Note on ``has_dynamic_offset``: For uniform-buffer, storage-buffer, and
        readonly-storage-buffer bindings, it indicates whether the binding has a
        dynamic offset. One offset must be passed to `pass.set_bind_group()`
        for each dynamic binding in increasing order of binding number.

        Arguments:
            label (str): A human-readable label for the bind group layout, used in debugging and error messages. Defaults to "".
            entries (Sequence[structs.BindGroupLayoutEntry]): A list of `structs.BindGroupLayoutEntry` describing the resources in the bind group.
        """
        raise NotImplementedError()

    def create_bind_group(
        self,
        *,
        label: str = "",
        layout: GPUBindGroupLayout,
        entries: Sequence[types.BindGroupEntry],
    ) -> GPUBindGroup:
        """Create a `GPUBindGroup`, which binds actual resources (buffers, textures, samplers) to the slots described by a layout.

        Bind groups are set on a pass encoder with `GPUBindingCommandsMixin.set_bind_group()`.

        Arguments:
            label (str): A human-readable label for the bind group, used in debugging and error messages. Defaults to "".
            layout (GPUBindGroupLayout): The `GPUBindGroupLayout` that this bind group conforms to.
            entries (Sequence[structs.BindGroupEntry]): A list of `structs.BindGroupEntry` with the resources to bind. Must match the layout.
        """
        raise NotImplementedError()

    def create_pipeline_layout(
        self,
        *,
        label: str = "",
        bind_group_layouts: Sequence[GPUBindGroupLayout],
        immediate_size: int = 0,
    ) -> GPUPipelineLayout:
        """Create a `GPUPipelineLayout`, which describes all bind groups (and immediate data) used by a pipeline.

        Arguments:
            label (str): A human-readable label for the pipeline layout, used in debugging and error messages. Defaults to "".
            bind_group_layouts (Sequence[GPUBindGroupLayout]): A list of `GPUBindGroupLayout` (or None for unused groups) used by the pipeline. The Nth element corresponds to @group(N) in the shader.
            immediate_size (int): The size in bytes of the immediate data (small data set with `GPUBindingCommandsMixin.set_immediates()`). Defaults to 0.
        """
        raise NotImplementedError()

    def create_shader_module(
        self,
        *,
        label: str = "",
        code: str,
        compilation_hints: Sequence[types.ShaderModuleCompilationHint] = (),
    ) -> GPUShaderModule:
        """Create a `GPUShaderModule` from shader source code.

        The shader source is typically in WGSL, but on native backends, GLSL and SPIR-V are also supported.

        Arguments:
            label (str): A human-readable label for the shader module, used in debugging and error messages. Defaults to "".
            code (str): The shader source code, in WGSL.
            compilation_hints (Sequence[structs.ShaderModuleCompilationHint]): An optional list of `structs.ShaderModuleCompilationHint` that may help the implementation compile early. Hints only affect performance, are not validated, and only apply to the entry points they name (there is no default entry point). Defaults to ().
        """
        # Noe: compilation_hints has been removed: https://github.com/webgpu-native/webgpu-headers/pull/337
        raise NotImplementedError()

    def create_compute_pipeline(
        self,
        *,
        label: str = "",
        layout: GPUPipelineLayout | types.AutoLayoutMode,
        compute: types.ProgrammableStage,
    ) -> GPUComputePipeline:
        """Create a `GPUComputePipeline`, which describes a compute shader and its resources.

        The pipeline is created immediately, which may block while the shader is compiled.

        Arguments:
            label (str): A human-readable label for the pipeline, used in debugging and error messages. Defaults to "".
            layout (GPUPipelineLayout | enums.AutoLayoutMode): The `GPUPipelineLayout` for the pipeline, or `enums.AutoLayoutMode.auto` to derive it from the shader(s). With auto, the pipeline cannot share bind groups with other pipelines.
            compute (structs.ProgrammableStage): A `structs.ProgrammableStage` describing the compute shader.
        """
        raise NotImplementedError()

    def create_compute_pipeline_async(
        self,
        *,
        label: str = "",
        layout: GPUPipelineLayout | types.AutoLayoutMode,
        compute: types.ProgrammableStage,
    ) -> GPUPromise[GPUComputePipeline]:
        """Asynchronous version of create_compute_pipeline(); returns an promise for a `GPUComputePipeline`.

        The result is ready to be used without additional delay once the promise resolves. If creation fails, a `GPUPipelineError` is raised instead of an error being generated on the device.
        Using this method is preferred whenever possible, as it avoids blocking queue work on pipeline compilation.

        Arguments:
            label (str): A human-readable label for the pipeline, used in debugging and error messages. Defaults to "".
            layout (GPUPipelineLayout | enums.AutoLayoutMode): The `GPUPipelineLayout` for the pipeline, or `enums.AutoLayoutMode.auto` to derive it from the shader(s). With auto, the pipeline cannot share bind groups with other pipelines.
            compute (structs.ProgrammableStage): A `structs.ProgrammableStage` describing the compute shader.
        """
        raise NotImplementedError()

    def create_render_pipeline(
        self,
        *,
        label: str = "",
        layout: GPUPipelineLayout | types.AutoLayoutMode,
        vertex: types.VertexState,
        primitive: types.PrimitiveState | None = None,
        depth_stencil: types.DepthStencilState | None = None,
        multisample: types.MultisampleState | None = None,
        fragment: types.FragmentState | None = None,
    ) -> GPURenderPipeline:
        """Create a `GPURenderPipeline`, which describes the full state of the graphics pipeline: shaders, vertex layout, rasterization, depth/stencil, blending and render targets.

        The pipeline is created immediately, which may block while the shaders are compiled.

        Arguments:
            label (str): A human-readable label for the pipeline, used in debugging and error messages. Defaults to "".
            layout (GPUPipelineLayout | enums.AutoLayoutMode): The `GPUPipelineLayout` for the pipeline, or `enums.AutoLayoutMode.auto` to derive it from the shader(s). With auto, the pipeline cannot share bind groups with other pipelines.
            vertex (structs.VertexState): A `structs.VertexState` describing the vertex shader and vertex buffers.
            primitive (structs.PrimitiveState | None): A `structs.PrimitiveState` describing how primitives are assembled and rasterized. If ``strip_index_format`` is present (which means the primitive topology is a strip), and the drawCall is indexed, the vertex index list is split into sub-lists using the maximum value of this index format as a separator. Example: a list with values `[1, 2, 65535, 4, 5, 6]`` of type "uint16" will be split in sub-lists ``[1, 2]`` and ``[4, 5, 6]``. The primitive state supports an additional field ``polygon_mode`` that can be set to "line" or "point". To do so, the primitive state must be given as a dict, and the the device must be requested with the native-only features "polygon-mode-line" or "polygon-mode-point". Defaults to a `structs.PrimitiveState` with default values.
            depth_stencil (structs.DepthStencilState | None): An optional `structs.DepthStencilState`. If omitted, the pipeline does not use a depth-stencil attachment. Defaults to None.
            multisample (structs.MultisampleState | None): A `structs.MultisampleState` describing multisampling. Defaults to a `structs.MultisampleState` with default values.
            fragment (structs.FragmentState | None): An optional `structs.FragmentState` describing the fragment shader and render targets. If omitted, the pipeline has no color output (e.g. for depth-only passes). It still performs rasterization and produces depth values based on the vertex position output. The depth testing and stencil operations can still be used. Defaults to None.
        """
        raise NotImplementedError()

    def create_render_pipeline_async(
        self,
        *,
        label: str = "",
        layout: GPUPipelineLayout | types.AutoLayoutMode,
        vertex: types.VertexState,
        primitive: types.PrimitiveState | None = None,
        depth_stencil: types.DepthStencilState | None = None,
        multisample: types.MultisampleState | None = None,
        fragment: types.FragmentState | None = None,
    ) -> GPUPromise[GPURenderPipeline]:
        """Asynchronous version of create_render_pipeline(); returns an promise for a `GPURenderPipeline`.

        The result is ready to be used without additional delay once the promise resolves. If creation fails, a `GPUPipelineError` is raised instead of an error being generated on the device.
        Using this method is preferred whenever possible, as it avoids blocking queue work on pipeline compilation.

        Arguments:
            label (str): A human-readable label for the pipeline, used in debugging and error messages. Defaults to "".
            layout (GPUPipelineLayout | enums.AutoLayoutMode): The `GPUPipelineLayout` for the pipeline, or `enums.AutoLayoutMode.auto` to derive it from the shader(s). With auto, the pipeline cannot share bind groups with other pipelines.
            vertex (structs.VertexState): A `structs.VertexState` describing the vertex shader and vertex buffers.
            primitive (structs.PrimitiveState | None): A `structs.PrimitiveState` describing how primitives are assembled and rasterized. If ``strip_index_format`` is present (which means the primitive topology is a strip), and the drawCall is indexed, the vertex index list is split into sub-lists using the maximum value of this index format as a separator. Example: a list with values `[1, 2, 65535, 4, 5, 6]`` of type "uint16" will be split in sub-lists ``[1, 2]`` and ``[4, 5, 6]``. The primitive state supports an additional field ``polygon_mode`` that can be set to "line" or "point". To do so, the primitive state must be given as a dict, and the the device must be requested with the native-only features "polygon-mode-line" or "polygon-mode-point". Defaults to a `structs.PrimitiveState` with default values.
            depth_stencil (structs.DepthStencilState | None): An optional `structs.DepthStencilState`. If omitted, the pipeline does not use a depth-stencil attachment. Defaults to None.
            multisample (structs.MultisampleState | None): A `structs.MultisampleState` describing multisampling. Defaults to a `structs.MultisampleState` with default values.
            fragment (structs.FragmentState | None): An optional `structs.FragmentState` describing the fragment shader and render targets. If omitted, the pipeline has no color output (e.g. for depth-only passes). It still performs rasterization and produces depth values based on the vertex position output. The depth testing and stencil operations can still be used. Defaults to None.
        """
        raise NotImplementedError()

    def create_command_encoder(self, *, label: str = "") -> GPUCommandEncoder:
        """Create a `GPUCommandEncoder`, used to record GPU commands (passes and copies).

        Finish the encoder with `GPUCommandEncoder.finish()` and submit the result with `GPUQueue.submit()`.

        Arguments:
            label (str): A human-readable label for the command encoder, used in debugging and error messages. Defaults to "".
        """
        raise NotImplementedError()

    def create_render_bundle_encoder(
        self,
        *,
        label: str = "",
        color_formats: Sequence[types.TextureFormat],
        depth_stencil_format: types.TextureFormat | None = None,
        sample_count: int = 1,
        depth_read_only: bool = False,
        stencil_read_only: bool = False,
    ) -> GPURenderBundleEncoder:
        """Create a `GPURenderBundleEncoder`, used to pre-record a sequence of render commands that can be replayed in many render passes.

        In cases where the same commands are issued across multiple views or frames, using a render bundle can improve
        performance by removing the overhead of repeating the commands.
        The attachment formats given in the descriptor determine in which render passes the resulting bundle can be used.

        Arguments:
            label (str): A human-readable label for the render bundle encoder, used in debugging and error messages. Defaults to "".
            color_formats (Sequence[enums.TextureFormat]): A list of `enums.TextureFormat` (or None for unused slots) of the color attachments the bundle will be used with.
            depth_stencil_format (enums.TextureFormat | None): The `enums.TextureFormat` of the depth-stencil attachment the bundle will be used with, if any. Defaults to None.
            sample_count (int): The number of samples per pixel of the attachments the bundle will be used with. Defaults to 1.
            depth_read_only (bool): If true, the bundle does not write to the depth aspect. Defaults to False.
            stencil_read_only (bool): If true, the bundle does not write to the stencil aspect. Defaults to False.
        """
        raise NotImplementedError()

    def create_query_set(
        self, *, label: str = "", type: types.QueryType, count: int
    ) -> GPUQuerySet:
        """Create a `GPUQuerySet`, a set of queries that hold e.g. occlusion or timestamp results.

        Results are written during passes and can be retrieved with `GPUCommandEncoder.resolve_query_set()`.

        Arguments:
            label (str): A human-readable label for the query set, used in debugging and error messages. Defaults to "".
            type (enums.QueryType): The type of queries in the set, see `enums.QueryType`.
            count (int): The number of queries in the set.
        """
        raise NotImplementedError()


class GPUBuffer(GPUObjectBase):
    """A block of GPU memory that can be used by for e.g. vertex data, uniform data or general storage.

    Buffers are created with `GPUDevice.create_buffer()`. Data can be uploaded with `GPUQueue.write_buffer()` or
    copy commands, or by mapping the buffer. Mapping makes the memory accessible to the CPU, but the
    buffer cannot be used by the GPU while it is mapped.

    Where the memory physically lives depends on the device, the buffer's usage and the buffer's map state.
    """

    def __init__(self, label, internal, device, size, usage, map_state):
        self._nbytes = size
        super().__init__(label, internal, device)
        self._size = size
        self._usage = usage
        self._map_state = map_state

    @property
    def size(self) -> int:
        """The size of the buffer in bytes."""
        return self._size

    @property
    def usage(self) -> int:
        """The allowed usages (int bitmap of `flags.BufferUsage`) for the buffer, specifying e.g. whether the buffer may be used as a vertex buffer, uniform buffer, target or source for copying data, etc."""
        return self._usage

    @property
    def map_state(self) -> types.BufferMapState:
        """The current mapping state of the buffer, see `enums.BufferMapState`."""
        return self._map_state

    # WebGPU specifies an API to sync data with the buffer via mapping.
    # The idea is to (async) request mapped data, read from / write to
    # this memory (using getMappedRange), and then unmap.  A buffer
    # must be unmapped before it can be used in a pipeline.
    #
    # This means that the mapped memory is reclaimed (i.e. invalid)
    # when unmap is called, and that whatever object we expose the
    # memory with to the user, must be set to a state where it can no
    # longer be used. There does not seem to be a good way to do this.
    #
    # In our Python API we do make use of the same map/unmap mechanism,
    # but reading and writing data goes via method calls instead of via
    # an array-like object that exposes the shared memory.

    def map_sync(
        self, mode: types.MapMode, offset: int = 0, size: int | None = None
    ) -> None:
        """The synchronous variant of map_async().

        Arguments:
            mode (flags.MapMode): Whether to map for reading or writing, see `flags.MapMode`.
            offset (int): The offset in bytes of the range to map. Must be a multiple of 8. Defaults to 0.
            size (int | None): The size in bytes of the range to map. Must be a multiple of 4. Defaults to the remainder of the buffer after offset.
        """
        promise = self.map_async(mode=mode, offset=offset, size=size)
        return promise.sync_wait()

    def map_async(
        self, mode: types.MapMode, offset: int = 0, size: int | None = None
    ) -> GPUPromise[None]:
        """Map (a part of) the buffer so its memory can be accessed by the CPU.

        The returned promise or future resolves when the buffer is mapped. Once mapped, use read_mapped() and write_mapped()
        to access the data, and call unmap() when done to give the buffer back to the GPU.
        Resolving only indicates that this buffer is mapped, not that other work has completed. However, when GPUQueue.on_submitted_work_done()
        resolves, earlier map_async() calls on buffers last used exclusively on that queue have completed.

        Returns an awaitable; resolves when the buffer is mapped.

        Arguments:
            mode (flags.MapMode): Whether to map for reading or writing, see `flags.MapMode`.
            offset (int): The offset in bytes of the range to map. Must be a multiple of 8. Defaults to 0.
            size (int | None): The size in bytes of the range to map. Must be a multiple of 4. Defaults to the remainder of the buffer after offset.
        """
        raise NotImplementedError()

    def unmap(self) -> None:
        """Unmap the buffer, making any mapped memory invalid, and handing the buffer back to the GPU.

        If the buffer was mapped for writing, the written data becomes visible to the GPU.
        """
        raise NotImplementedError()

    def read_mapped(
        self,
        buffer_offset: int | None = None,
        size: int | None = None,
        *,
        copy: bool = True,
    ) -> ArrayLike:
        """Read mapped buffer data.

        This method must only be called when the buffer is in a mapped state.
        This is the Python alternative to WebGPU's ``getMappedRange``.
        Returns a memoryview that is a copy of the mapped data (it won't
        become invalid when the buffer is ummapped).

        Also see `GPUBuffer.write_mapped()`, `GPUQueue.read_buffer()` and `GPUQueue.write_buffer()`.

        Arguments:
            buffer_offset (int | None): the buffer offset in bytes. Must be at least as large as the offset specified in ``map()``. Defaults to the offset of the mapped range.
            size (int | None): The resulting range must fit into the range specified in ``map()``. Defaults to as large as the mapped range allows.
            copy (bool): whether a copy of the data is given. If False, the returned memoryview represents the mapped data directly, and is released when the buffer is unmapped. WARNING: views of the returned data (e.g. memoryview objects or numpy arrays) can still be used after the base memory is released, which can result in corrupted data and segfaults. Therefore, when setting copy to False, make *very* sure the memory is not accessed after the buffer is unmapped. Defaults to True.
        """
        raise NotImplementedError()

    def write_mapped(self, data: ArrayLike, buffer_offset: int | None = None) -> None:
        """Write mapped buffer data.

        This method must only be called when the buffer is in a mapped state.
        This is the Python alternative to WebGPU's ``getMappedRange``.
        Since the data can also be a view into a larger array, this method
        allows updating the buffer with minimal data copying.

        Arguments:
            data (ArrayLike): The data to write to the buffer. Must be an object that supports the buffer protocol, e.g. bytes, memoryview, numpy array, etc. Does not have to be contiguous, since the data is copied anyway. "
            buffer_offset (int | None): The buffer offset in bytes. Must be at least as large as the offset specified in ``map()``. Defaults to the offset of the mapped range.
        """
        raise NotImplementedError()

    def destroy(self) -> None:
        """Destroy the buffer and free its memory.

        The buffer can no longer be used. Calling this multiple times is allowed.
        Explicitly destroying is optional; the garbage collector will automatically destroy when
        the object has no more references to it.
        """
        raise NotImplementedError()


class GPUTexture(GPUObjectBase):
    """An image resource of one, two or three dimensions, optionally with mip levels and array layers.

    Textures are created with `GPUDevice.create_texture()`. To use a texture in a shader or as a render
    attachment, create a `GPUTextureView` with create_view().
    """

    def __init__(self, label, internal, device, tex_info):
        self._nbytes = self._estimate_nbytes(tex_info)
        super().__init__(label, internal, device)
        self._tex_info = tex_info

    def _estimate_nbytes(self, tex_info):
        format = tex_info["format"]
        size = tex_info["size"]
        sample_count = tex_info["sample_count"] or 1
        mip_level_count = tex_info["mip_level_count"] or 1

        bpp = texture_format_to_bpp.get(format, 0)
        npixels = size[0] * size[1] * size[2]
        nbytes_at_mip_level = sample_count * npixels * bpp / 8

        nbytes = 0
        for i in range(mip_level_count):
            nbytes += nbytes_at_mip_level
            nbytes_at_mip_level /= 2

        # Return rounded to nearest integer
        return int(nbytes + 0.5)

    @property
    def size(self) -> tuple[int, int, int]:
        """The size of the texture in mipmap level 0, as a 3-tuple of ints"""
        return self._tex_info["size"]

    @property
    def width(self) -> int:
        """The width of the texture in texels."""
        return self._tex_info["size"][0]

    @property
    def height(self) -> int:
        """The height of the texture in texels."""
        return self._tex_info["size"][1]

    @property
    def depth_or_array_layers(self) -> int:
        """The depth (for 3D textures) or the number of array layers of the texture."""
        return self._tex_info["size"][2]

    @property
    def mip_level_count(self) -> int:
        """The number of mip levels of the texture."""
        return self._tex_info["mip_level_count"]

    @property
    def sample_count(self) -> int:
        """The number of samples per pixel of the texture (1 unless multisampled)."""
        return self._tex_info["sample_count"]

    @property
    def dimension(self) -> types.TextureDimension:
        """The dimensionality of the texture, see `enums.TextureDimension`."""
        return self._tex_info["dimension"]

    @property
    def format(self) -> types.TextureFormat:
        """The pixel format of the texture, see `enums.TextureFormat`."""
        return self._tex_info["format"]

    @property
    def usage(self) -> int:
        """The allowed usages of the texture, a combination of `flags.TextureUsage`."""
        return self._tex_info["usage"]

    @property
    def texture_binding_view_dimension(self) -> types.TextureViewDimension | None:
        """Compatibility mode only: on devices without `enums.FeatureName.core_features_and_limits`, views of this texture must have this `enums.TextureViewDimension`. None on core devices."""
        return self._tex_info["texture_binding_view_dimension"]

    def create_view(
        self,
        *,
        label: str = "",
        format: types.TextureFormat | None = None,
        dimension: types.TextureViewDimension | None = None,
        usage: types.TextureUsage = 0,
        aspect: types.TextureAspect = "all",
        base_mip_level: int = 0,
        mip_level_count: int | None = None,
        base_array_layer: int = 0,
        array_layer_count: int | None = None,
        swizzle: str = "rgba",
    ) -> GPUTextureView:
        """Create a `GPUTextureView`, a specific view of (part of) the texture.

        The view is what gets bound to shaders or used as a render attachment.
        If no arguments are given, a default view is given, with the
        same format and dimension as the texture.

        Arguments:
            label (str): A human-readable label for the texture view, used in debugging and error messages. Defaults to "".
            format (enums.TextureFormat | None): The format of the view, see `enums.TextureFormat`. Must be the texture format or one of its view_formats. Defaults to the texture format.
            dimension (enums.TextureViewDimension | None): The dimensionality of the view, see `enums.TextureViewDimension`. Defaults to a dimension matching the texture.
            usage (flags.TextureUsage): The usages the view will be used for, a subset of the usage of the texture (see `flags.TextureUsage`). If 0 or omitted, defaults to all usages of the texture; this fails if the view format does not support all of them, in which case set it explicitly.
            aspect (enums.TextureAspect): Which aspect of the texture the view refers to, see `enums.TextureAspect`. Defaults to "all".
            base_mip_level (int): The first mip level accessible via the view. Defaults to 0.
            mip_level_count (int | None): The number of mip levels accessible via the view. Defaults to all levels from base_mip_level.
            base_array_layer (int): The first array layer accessible via the view. Defaults to 0.
            array_layer_count (int | None): The number of array layers accessible via the view. Defaults to all layers from base_array_layer.
            swizzle (str): A string of four characters that defines how the components of the view are mapped, e.g. 'bgra'. Allowed characters are r, g, b, a, 0 and 1. Requires `enums.FeatureName.texture_component_swizzle`. Defaults to "rgba".
        """
        raise NotImplementedError()

    def destroy(self) -> None:
        """Destroy the texture and free its memory.

        The texture can no longer be used. Calling this multiple times is allowed.
        Explicitly destroying is optional; the garbage collector will automatically destroy when
        the object has no more references to it.
        """
        raise NotImplementedError()


class GPUTextureView(GPUObjectBase):
    """A view on (a part of) a `GPUTexture`.

    Texture views are created with `GPUTexture.create_view()`, and are used in bind groups (see `structs.BindGroupEntry`)
    and as render pass attachments (see `structs.RenderPassColorAttachment`).
    """

    def __init__(self, label, internal, device, texture, size):
        super().__init__(label, internal, device)
        self._texture = texture
        self._size = size

    @property
    def size(self) -> tuple[int, int, int]:
        """The texture size (as a 3-tuple)."""
        return self._size

    @property
    def texture(self) -> GPUTexture:
        """The texture object to which this is a view."""
        return self._texture


class GPUSampler(GPUObjectBase):
    """Defines how a texture is sampled in a shader: the filtering and the handling of coordinates outside of the texture.

    Samplers are created with `GPUDevice.create_sampler()`.
    """


class GPUBindGroupLayout(GPUObjectBase):
    """Describes the types of resources and their shader visibility for the bindings in a `GPUBindGroup`.

    Bind group layouts are created with `GPUDevice.create_bind_group_layout()` or obtained from a pipeline
    via `GPUPipelineBase.get_bind_group_layout()`.
    """

    pass


class GPUBindGroup(GPUObjectBase):
    """A set of resources (buffers, samplers, texture views) bound together, following a `GPUBindGroupLayout`.

    Bind groups are created with `GPUDevice.create_bind_group()` and activated with `GPUBindingCommandsMixin.set_bind_group()`.
    """

    pass


class GPUPipelineLayout(GPUObjectBase):
    """Describes the bind group layouts (and immediate data size) that a pipeline uses.

    Pipeline layouts are created with `GPUDevice.create_pipeline_layout()`, or derived automatically using `enums.AutoLayoutMode.auto`.
    """

    pass


class GPUShaderModule(GPUObjectBase):
    """A compiled piece of shader code (WGSL), containing one or more entry points.

    Shader modules are created with `GPUDevice.create_shader_module()` and used in pipeline descriptors (see `structs.ProgrammableStage`).
    """

    def get_compilation_info_sync(self) -> GPUCompilationInfo:
        """The synchronous variant of get_compilation_info_async()."""
        promise = self.get_compilation_info_async()
        return promise.sync_wait()

    def get_compilation_info_async(self) -> GPUPromise[GPUCompilationInfo]:
        """Get diagnostic messages (errors, warnings, info) produced when compiling the shader.

        The locations, order and contents of the messages are implementation-defined; in particular, they are not necessarily ordered by line number.

        Returns a `GPUCompilationInfo` (awaitable) with the list of messages.
        """
        # How can this return shader errors if one cannot create a
        # shader module when the shader source has errors?
        raise NotImplementedError()


class GPUPipelineBase:
    """The mixin class for `GPUComputePipeline` and `GPURenderPipeline`.

    It provides access to the bind group layouts of the pipeline.
    """

    def get_bind_group_layout(self, index: int) -> GPUBindGroupLayout:
        """Get the `GPUBindGroupLayout` of the pipeline for the given bind group index.

        This is especially useful for pipelines created with `enums.AutoLayoutMode.auto`, where the layouts are derived from the shader.

        Arguments:
            index (int): The index of the bind group (the @group number in the shader).
        """
        raise NotImplementedError()


class GPUComputePipeline(GPUPipelineBase, GPUObjectBase):
    """A pipeline that describes a compute shader and its resources.

    Created with `GPUDevice.create_compute_pipeline()`. It is used in a compute pass with `GPUComputePassEncoder.set_pipeline()`.
    """


class GPURenderPipeline(GPUPipelineBase, GPUObjectBase):
    """A pipeline that describes the complete graphics pipeline state: shaders, vertex layout, rasterization, depth/stencil and blending.

    Created with `GPUDevice.create_render_pipeline()`. It is used in a render pass with `GPURenderCommandsMixin.set_pipeline()`.
    """


class GPUCommandBuffer(GPUObjectBase):
    """A recorded list of GPU commands, ready to be submitted.

    Obtained from `GPUCommandEncoder.finish()` and submitted with `GPUQueue.submit()`. A command buffer can only be submitted once.
    """


class GPUCommandsMixin:
    """A mixin class for objects that record commands: `GPUCommandEncoder`, `GPUComputePassEncoder`, `GPURenderPassEncoder` and `GPURenderBundleEncoder`.

    It has no methods of its own in the current version of the API.
    """

    pass


class GPUBindingCommandsMixin:
    """A mixin class for pass encoders that can bind resources: `GPUComputePassEncoder`, `GPURenderPassEncoder` and `GPURenderBundleEncoder`.

    It provides methods to set bind groups and immediate data.
    """

    def set_bind_group(
        self,
        index: int,
        bind_group: GPUBindGroup,
        dynamic_offsets_data: Sequence[int] = (),
        dynamic_offsets_data_start: int | None = None,
        dynamic_offsets_data_length: int | None = None,
    ) -> None:
        """Set a `GPUBindGroup` for the given bind group index, to be used by subsequent draw or dispatch commands.

        The bind group must be compatible with the layout of the pipeline. If the layout has entries with
        dynamic offsets (see the has_dynamic_offset field of `structs.BufferBindingLayout`), offsets must be provided.
        The dynamic offsets can be given as a list, or as a range of an array (using the start and length arguments).

        Arguments:
            index (int): The index of the bind group (the @group number in the shader).
            bind_group (GPUBindGroup): The `GPUBindGroup` to set, or None to unset it.
            dynamic_offsets_data (Sequence[int]): A list or array of offsets in bytes, one for each dynamic buffer binding, in order of binding number. Defaults to ().
            dynamic_offsets_data_start (int | None): If dynamic_offsets_data is an array, the index of the first offset to use. Defaults to 0.
            dynamic_offsets_data_length (int | None): If dynamic_offsets_data is an array, the number of offsets to use. Defaults to all offsets.
        """
        raise NotImplementedError()

    def set_immediates(
        self,
        range_offset: int,
        data: ArrayLike,
        data_offset: int = 0,
        data_size: int | None = None,
    ) -> None:
        """Set immediate data: a small amount of data (typically a few hundred bytes at most) that is passed to shaders directly without a buffer.

        Requires the "immediates" feature to be enabled.
        The size of the immediate data is determined by the immediate_size field of `structs.PipelineLayoutDescriptor`.

        Arguments:
            range_offset (int): The offset in bytes in the immediate data range where the data is written. Must be a multiple of 4.
            data (ArrayLike): The data to write, as an object that supports the buffer protocol (e.g. bytes or a numpy array).
            data_offset (int): The offset in the data (in elements of the data type, or bytes) where reading starts. Defaults to 0.
            data_size (int | None): The amount of data to write (in elements of the data type, or bytes). Defaults to the remainder of the data after data_offset.
        """
        raise NotImplementedError()


class GPUDebugCommandsMixin:
    """A mixin class for objects that record commands and support debug labeling: `GPUCommandEncoder`, `GPUComputePassEncoder`, `GPURenderPassEncoder` and `GPURenderBundleEncoder`.

    Debug groups and markers show up in debugging tools and in error messages.
    """

    def push_debug_group(self, group_label: str) -> None:
        """Begin a labeled debug group. Every call must be matched with a call to pop_debug_group().

        Arguments:
            group_label (str): The label of the debug group.
        """
        raise NotImplementedError()

    def pop_debug_group(self) -> None:
        """End the most recent debug group that was started with push_debug_group()."""
        raise NotImplementedError()

    def insert_debug_marker(self, marker_label: str) -> None:
        """Insert a single labeled marker into the command stream.

        Arguments:
            marker_label (str): The label of the marker.
        """
        raise NotImplementedError()


class GPURenderCommandsMixin:
    """A mixin class for objects that record render commands: `GPURenderPassEncoder` and `GPURenderBundleEncoder`.

    It provides methods to set the pipeline, vertex and index buffers, and to draw.
    """

    def set_pipeline(self, pipeline: GPURenderPipeline) -> None:
        """Set the `GPURenderPipeline` to use for subsequent draw commands.

        Arguments:
            pipeline (GPURenderPipeline): The `GPURenderPipeline` to use.
        """
        raise NotImplementedError()

    def set_index_buffer(
        self,
        buffer: GPUBuffer,
        index_format: types.IndexFormat,
        offset: int = 0,
        size: int | None = None,
    ) -> None:
        """Set the index buffer to use for subsequent indexed draw commands.

        The buffer needs `flags.BufferUsage.INDEX`.

        Arguments:
            buffer (GPUBuffer): The `GPUBuffer` that contains the indices.
            index_format (enums.IndexFormat): The data type of the indices, see `enums.IndexFormat`.
            offset (int): The offset in bytes in the buffer where the indices start. Defaults to 0.
            size (int | None): The size in bytes of the range to use. Defaults to the remainder of the buffer after offset.
        """
        raise NotImplementedError()

    def set_vertex_buffer(
        self, slot: int, buffer: GPUBuffer, offset: int = 0, size: int | None = None
    ) -> None:
        """Set a vertex buffer for the given slot, to be used by subsequent draw commands.

        The buffer needs `flags.BufferUsage.VERTEX`. The layout is defined by the buffers field of `structs.VertexState`.

        Arguments:
            slot (int): The index of the vertex buffer slot, matching the index in the buffers field of `structs.VertexState`.
            buffer (GPUBuffer): The `GPUBuffer` that contains the vertex data, or None to unset the slot.
            offset (int): The offset in bytes in the buffer where the vertex data starts. Must be a multiple of 4. Defaults to 0.
            size (int | None): The size in bytes of the range to use. Defaults to the remainder of the buffer after offset.
        """
        raise NotImplementedError()

    def draw(
        self,
        vertex_count: int,
        instance_count: int = 1,
        first_vertex: int = 0,
        first_instance: int = 0,
    ) -> None:
        """Draw primitives using the current pipeline and vertex buffers.

        Arguments:
            vertex_count (int): The number of vertices to draw.
            instance_count (int): The number of instances to draw. Defaults to 1.
            first_vertex (int): The index of the first vertex to draw (the offset into the vertex buffers, in vertices). Defaults to 0.
            first_instance (int): The instance index of the first instance to draw. Defaults to 0.
        """
        raise NotImplementedError()

    def draw_indirect(self, indirect_buffer: GPUBuffer, indirect_offset: int) -> None:
        """Like draw(), but the parameters are read from a `GPUBuffer`.

        The buffer must have `flags.BufferUsage.INDIRECT`, and contain a tightly packed block of four 32-bit unsigned integers (16 bytes)
        at the given offset: vertex_count, instance_count, first_vertex and first_instance.
        A non-zero first_instance requires `enums.FeatureName.indirect_first_instance`.

        Arguments:
            indirect_buffer (GPUBuffer): The `GPUBuffer` that contains the draw parameters.
            indirect_offset (int): The offset in bytes in the buffer where the parameters start. Must be a multiple of 4.
        """
        raise NotImplementedError()

    def draw_indexed(
        self,
        index_count: int,
        instance_count: int = 1,
        first_index: int = 0,
        base_vertex: int = 0,
        first_instance: int = 0,
    ) -> None:
        """Draw primitives using the current pipeline, vertex buffers and index buffer (see set_index_buffer()).

        Arguments:
            index_count (int): The number of indices to draw.
            instance_count (int): The number of instances to draw. Defaults to 1.
            first_index (int): The position in the index buffer (in indices, not bytes) where drawing starts. Defaults to 0.
            base_vertex (int): A value added to each index before looking up the vertex. Defaults to 0.
            first_instance (int): The instance index of the first instance to draw. Defaults to 0.
        """
        raise NotImplementedError()

    def draw_indexed_indirect(
        self, indirect_buffer: GPUBuffer, indirect_offset: int
    ) -> None:
        """Like draw_indexed(), but the parameters are read from a `GPUBuffer`.

        The buffer must have `flags.BufferUsage.INDIRECT`, and contain a tightly packed block of five 32-bit values (20 bytes) at the given offset:
        index_count, instance_count, first_index, base_vertex and first_instance.
        A non-zero first_instance requires `enums.FeatureName.indirect_first_instance`.

        Arguments:
            indirect_buffer (GPUBuffer): The `GPUBuffer` that contains the draw parameters.
            indirect_offset (int): The offset in bytes in the buffer where the parameters start. Must be a multiple of 4.
        """
        raise NotImplementedError()


class GPUCommandEncoder(GPUCommandsMixin, GPUDebugCommandsMixin, GPUObjectBase):
    """Records GPU commands (render passes, compute passes and copy operations) into a `GPUCommandBuffer`.

    Create one with `GPUDevice.create_command_encoder()`. Call finish() to obtain the command buffer, and submit it with `GPUQueue.submit()`.
    Only one pass can be active at a time; end the pass (using the end() method of the pass encoder) before recording other commands.
    """

    def begin_compute_pass(
        self,
        *,
        label: str = "",
        timestamp_writes: types.ComputePassTimestampWrites | None = None,
    ) -> GPUComputePassEncoder:
        """Begin a compute pass, returning a `GPUComputePassEncoder` to record dispatch commands with.

        The pass must be ended with `GPUComputePassEncoder.end()` before the encoder can be used again.

        Arguments:
            label (str): A human-readable label for the compute pass, used in debugging and error messages. Defaults to "".
            timestamp_writes (structs.ComputePassTimestampWrites | None): An optional `structs.ComputePassTimestampWrites` for recording timestamps of the pass. Defaults to None.
        """
        raise NotImplementedError()

    def begin_render_pass(
        self,
        *,
        label: str = "",
        color_attachments: Sequence[types.RenderPassColorAttachment],
        depth_stencil_attachment: types.RenderPassDepthStencilAttachment | None = None,
        occlusion_query_set: GPUQuerySet | None = None,
        timestamp_writes: types.RenderPassTimestampWrites | None = None,
        max_draw_count: int = 50000000,
    ) -> GPURenderPassEncoder:
        """Begin a render pass, returning a `GPURenderPassEncoder` to record draw commands with.

        The pass must be ended with `GPURenderPassEncoder.end()` before the encoder can be used again.

        Arguments:
            label (str): A human-readable label for the render pass, used in debugging and error messages. Defaults to "".
            color_attachments (Sequence[structs.RenderPassColorAttachment]): A list of `structs.RenderPassColorAttachment` (or None for unused slots) that the pass renders to. Attachments may not alias each other or any resource used inside the pass.
            depth_stencil_attachment (structs.RenderPassDepthStencilAttachment | None): An optional `structs.RenderPassDepthStencilAttachment` for depth and stencil. Defaults to None.
            occlusion_query_set (GPUQuerySet | None): An optional `GPUQuerySet` of type `enums.QueryType.occlusion`, to store occlusion query results in. Defaults to None.
            timestamp_writes (structs.RenderPassTimestampWrites | None): An optional `structs.RenderPassTimestampWrites` for recording timestamps of the pass. Defaults to None.
            max_draw_count (int): A hint for the maximum number of draw calls in the pass, used by some implementations to size internal work. The default is fine unless more draws are expected. Defaults to 50000000.
        """
        raise NotImplementedError()

    def clear_buffer(
        self, buffer: GPUBuffer, offset: int = 0, size: int | None = None
    ) -> None:
        """Fill (a part of) a `GPUBuffer` with zeros.

        The buffer needs `flags.BufferUsage.COPY_DST`.

        Arguments:
            buffer (GPUBuffer): The `GPUBuffer` to clear.
            offset (int): The offset in bytes where the clearing starts. Must be a multiple of 4. Defaults to 0.
            size (int | None): The number of bytes to clear. Must be a multiple of 4. Defaults to the remainder of the buffer after offset.
        """
        raise NotImplementedError()

    def copy_buffer_to_buffer(
        self,
        source: GPUBuffer,
        source_offset: int,
        destination: GPUBuffer,
        destination_offset: int,
        size: int | None = None,
    ) -> None:
        """Copy data from one `GPUBuffer` to another.

        The source needs `flags.BufferUsage.COPY_SRC` and the destination `flags.BufferUsage.COPY_DST`.
        Offsets and size must be multiples of 4, and the ranges must not overlap if the buffers are the same.

        Arguments:
            source (GPUBuffer): The `GPUBuffer` to copy from.
            source_offset (int): The offset in bytes in the source buffer where the copy starts.
            destination (GPUBuffer): The `GPUBuffer` to copy to.
            destination_offset (int): The offset in bytes in the destination buffer where the data is written.
            size (int | None): The number of bytes to copy. Defaults to the size of the source buffer minus the source_offset argument of this method.
        """
        raise NotImplementedError()

    def copy_buffer_to_texture(
        self,
        source: types.TexelCopyBufferInfo,
        destination: types.TexelCopyTextureInfo,
        copy_size: tuple[int, int, int],
    ) -> None:
        """Copy data from a `GPUBuffer` to a `GPUTexture`.

        The source buffer needs `flags.BufferUsage.COPY_SRC` and the texture `flags.TextureUsage.COPY_DST`.
        The ``bytes_per_row`` must be a multiple of 256.

        Arguments:
            source (structs.TexelCopyBufferInfo): A `structs.TexelCopyBufferInfo` describing the buffer and the layout of the data in it.
            destination (structs.TexelCopyTextureInfo): A `structs.TexelCopyTextureInfo` describing the part of the texture to copy to.
            copy_size (tuple[int, int, int]): A tuple with the size of the region to copy, in texels.
        """
        raise NotImplementedError()

    def copy_texture_to_buffer(
        self,
        source: types.TexelCopyTextureInfo,
        destination: types.TexelCopyBufferInfo,
        copy_size: tuple[int, int, int],
    ) -> None:
        """Copy data from a `GPUTexture` to a `GPUBuffer`.

        The texture needs `flags.TextureUsage.COPY_SRC` and the destination buffer `flags.BufferUsage.COPY_DST`.
        The ``bytes_per_row`` must be a multiple of 256.

        Arguments:
            source (structs.TexelCopyTextureInfo): A `structs.TexelCopyTextureInfo` describing the part of the texture to copy from.
            destination (structs.TexelCopyBufferInfo): A `structs.TexelCopyBufferInfo` describing the buffer and the layout of the data in it.
            copy_size (tuple[int, int, int]): A tuple with the size of the region to copy, in texels.
        """
        raise NotImplementedError()

    def copy_texture_to_texture(
        self,
        source: types.TexelCopyTextureInfo,
        destination: types.TexelCopyTextureInfo,
        copy_size: tuple[int, int, int],
    ) -> None:
        """Copy data from one `GPUTexture` to another.

        The source needs `flags.TextureUsage.COPY_SRC` and the destination `flags.TextureUsage.COPY_DST`.
        The formats must be compatible, and the sample counts equal.

        Arguments:
            source (structs.TexelCopyTextureInfo): A `structs.TexelCopyTextureInfo` describing the part of the texture to copy from.
            destination (structs.TexelCopyTextureInfo): A `structs.TexelCopyTextureInfo` describing the part of the texture to copy to.
            copy_size (tuple[int, int, int]): A tuple with the size of the region to copy, in texels.
        """
        raise NotImplementedError()

    def finish(self, *, label: str = "") -> GPUCommandBuffer:
        """Finish recording and return a `GPUCommandBuffer`.

        The command buffer can be submitted with `GPUQueue.submit()`. The encoder cannot be used after this call.

        Arguments:
            label (str): A human-readable label for the command buffer, used in debugging and error messages. Defaults to "".
        """
        raise NotImplementedError()

    def resolve_query_set(
        self,
        query_set: GPUQuerySet,
        first_query: int,
        query_count: int,
        destination: GPUBuffer,
        destination_offset: int,
    ) -> None:
        """Resolve the results of queries in a `GPUQuerySet` into a `GPUBuffer`.

        The destination buffer needs `flags.BufferUsage.QUERY_RESOLVE`. Each result is written as a 64-bit unsigned integer.

        Arguments:
            query_set (GPUQuerySet): The `GPUQuerySet` to read results from.
            first_query (int): The index of the first query to resolve.
            query_count (int): The number of queries to resolve.
            destination (GPUBuffer): The `GPUBuffer` to write the results to.
            destination_offset (int): The offset in bytes in the destination buffer where the results are written. Must be a multiple of 256.
        """
        raise NotImplementedError()


class GPUComputePassEncoder(
    GPUCommandsMixin, GPUDebugCommandsMixin, GPUBindingCommandsMixin, GPUObjectBase
):
    """Records the commands of a compute pass.

    Created with `GPUCommandEncoder.begin_compute_pass()`. Set a pipeline and bind groups, dispatch work,
    and finally call end(). Also has the methods of `GPUBindingCommandsMixin` and `GPUDebugCommandsMixin`.
    """

    def set_pipeline(self, pipeline: GPUComputePipeline) -> None:
        """Set the `GPUComputePipeline` to use for subsequent dispatch commands.

        Arguments:
            pipeline (GPUComputePipeline): The `GPUComputePipeline` to use.
        """
        raise NotImplementedError()

    def dispatch_workgroups(
        self,
        workgroup_count_x: int,
        workgroup_count_y: int = 1,
        workgroup_count_z: int = 1,
    ) -> None:
        """Run the compute shader of the current pipeline for a grid of workgroups.

        The total number of invocations is the number of workgroups times the workgroup size defined in the shader.

        Arguments:
            workgroup_count_x (int): The number of workgroups in the x dimension.
            workgroup_count_y (int): The number of workgroups in the y dimension. Defaults to 1.
            workgroup_count_z (int): The number of workgroups in the z dimension. Defaults to 1.
        """
        raise NotImplementedError()

    def dispatch_workgroups_indirect(
        self, indirect_buffer: GPUBuffer, indirect_offset: int
    ) -> None:
        """Like dispatch_workgroups(), but the workgroup counts are read from a `GPUBuffer`.

        The buffer must have `flags.BufferUsage.INDIRECT`, and contain three consecutive 32-bit unsigned integers (x, y, z) at the given offset.

        Arguments:
            indirect_buffer (GPUBuffer): The `GPUBuffer` that contains the workgroup counts.
            indirect_offset (int): The offset in bytes in the buffer where the counts start. Must be a multiple of 4.
        """
        raise NotImplementedError()

    def end(self) -> None:
        """End the compute pass. The encoder can no longer be used afterwards."""
        raise NotImplementedError()


class GPURenderPassEncoder(
    GPUCommandsMixin,
    GPUDebugCommandsMixin,
    GPUBindingCommandsMixin,
    GPURenderCommandsMixin,
    GPUObjectBase,
):
    """Records the commands of a render pass.

    Created with `GPUCommandEncoder.begin_render_pass()`. Set a pipeline, bind groups and vertex/index buffers,
    draw, and finally call end(). Also has the methods of `GPUBindingCommandsMixin`, `GPUDebugCommandsMixin` and `GPURenderCommandsMixin`.
    """

    def set_viewport(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        min_depth: float,
        max_depth: float,
    ) -> None:
        """Set the viewport: the region of the attachments that the clip-space output is mapped to.

        Defaults to the full size of the attachments.

        Arguments:
            x (float): The x coordinate of the top-left corner of the viewport, in pixels.
            y (float): The y coordinate of the top-left corner of the viewport, in pixels.
            width (float): The width of the viewport, in pixels.
            height (float): The height of the viewport, in pixels.
            min_depth (float): The minimum depth value of the viewport (between 0 and 1).
            max_depth (float): The maximum depth value of the viewport (between 0 and 1).
        """
        raise NotImplementedError()

    def set_scissor_rect(self, x: int, y: int, width: int, height: int) -> None:
        """Set the scissor rectangle: fragments outside of this rectangle are discarded.

        Defaults to the full size of the attachments.

        Arguments:
            x (int): The x coordinate of the top-left corner of the rectangle, in pixels.
            y (int): The y coordinate of the top-left corner of the rectangle, in pixels.
            width (int): The width of the rectangle, in pixels.
            height (int): The height of the rectangle, in pixels.
        """
        raise NotImplementedError()

    def set_blend_constant(self, color: tuple[float, float, float, float]) -> None:
        """Set the blend constant color, used by blend factors `enums.BlendFactor.constant` and `enums.BlendFactor.one_minus_constant`.

        Defaults to transparent black (0, 0, 0, 0).

        Arguments:
            color (tuple[float, float, float, float]): The color, as a tuple (r, g, b, a).
        """
        raise NotImplementedError()

    def set_stencil_reference(self, reference: int) -> None:
        """Set the stencil reference value, used in stencil comparisons and by `enums.StencilOperation.replace`.

        If not set, the stencil reference is zero.

        Arguments:
            reference (int): The stencil reference value (an unsigned integer).
        """
        raise NotImplementedError()

    def execute_bundles(self, bundles: Sequence[GPURenderBundle]) -> None:
        """Execute pre-recorded `GPURenderBundle` objects as part of this pass.

        Bundles do not inherit the pipeline, bind groups or vertex/index buffers of the pass. After executing bundles (even zero of them),
        that state is cleared, not restored, so it needs to be set again.

        Arguments:
            bundles (Sequence[GPURenderBundle]): A list of `GPURenderBundle` objects to execute, in order.
        """
        raise NotImplementedError()

    def end(self) -> None:
        """End the render pass. The encoder can no longer be used afterwards."""
        raise NotImplementedError()

    def begin_occlusion_query(self, query_index: int) -> None:
        """Begin an occlusion query, which counts the samples that pass the depth and stencil tests.

        The result is stored in the occlusion_query_set of the pass (see `structs.RenderPassDescriptor`).
        End the query with end_occlusion_query().

        Arguments:
            query_index (int): The index in the query set where the result is stored.
        """

        raise NotImplementedError()

    def end_occlusion_query(self) -> None:
        """End the occlusion query that was started with begin_occlusion_query()."""
        raise NotImplementedError()


class GPURenderBundle(GPUObjectBase):
    """A pre-recorded sequence of render commands that can be executed in render passes.

    Obtained from `GPURenderBundleEncoder.finish()` and executed with `GPURenderPassEncoder.execute_bundles()`.
    """

    pass


class GPURenderBundleEncoder(
    GPUCommandsMixin,
    GPUDebugCommandsMixin,
    GPUBindingCommandsMixin,
    GPURenderCommandsMixin,
    GPUObjectBase,
):
    """Records render commands into a `GPURenderBundle`, which can be replayed in multiple render passes.

    Created with `GPUDevice.create_render_bundle_encoder()`. Also has the methods of `GPUBindingCommandsMixin`,
    `GPUDebugCommandsMixin` and `GPURenderCommandsMixin`.
    """

    def finish(self, *, label: str = "") -> GPURenderBundle:
        """Finish recording and return a `GPURenderBundle`.

        The encoder cannot be used after this call.

        Arguments:
            label (str): A human-readable label for the render bundle, used in debugging and error messages. Defaults to "".
        """
        raise NotImplementedError()


class GPUQueue(GPUObjectBase):
    """The queue on which work is submitted to the GPU.

    Each `GPUDevice` has a default queue, available via the `GPUDevice.queue` property.
    It is used to submit command buffers and to upload data to buffers and textures.
    """

    def submit(self, command_buffers: Sequence[GPUCommandBuffer]) -> None:
        """Submit a list of command buffers for execution on the GPU.

        Each command buffer can only be submitted once.

        Arguments:
            command_buffers (Sequence[GPUCommandBuffer]): A list of `GPUCommandBuffer` objects, executed in order.
        """
        raise NotImplementedError()

    def write_buffer(
        self,
        buffer: GPUBuffer,
        buffer_offset: int,
        data: ArrayLike,
        data_offset: int = 0,
        size: int | None = None,
    ) -> None:
        """Write data to a `GPUBuffer`.

        This is a convenient way to upload data. The buffer needs `flags.BufferUsage.COPY_DST`.
        The size of the data to write and the offset must be multiples of 4.

        This maps the data to a temporary buffer and then copies that buffer to the given buffer.
        Changes to the data after this function is called don't affect the buffer contents.

        Also see `GPUBuffer.map_sync()` and `GPUBuffer.map_async()`.

        Arguments:
            buffer (GPUBuffer): The `GPUBuffer` to write to.
            buffer_offset (int): The offset in bytes in the buffer where the data is written.
            data (ArrayLike): The data to write, as an object that supports the buffer protocol (e.g. bytes or a numpy array). Must be contiguous.
            data_offset (int): The offset in the data (in elements of the data type, or bytes) where reading starts. Defaults to 0.
            size (int | None): The amount of data to write (in elements of the data type, or bytes). Defaults to the remainder of the data after data_offset.
        """
        raise NotImplementedError()

    def read_buffer(
        self, buffer: GPUBuffer, buffer_offset: int = 0, size: int | None = None
    ) -> ArrayLike:
        """Read the contents of the buffer and return them as a memoryview.

        This copies the data in the given buffer to a temporary buffer
        and then maps that buffer to read the data. The given buffer's
        usage must include COPY_SRC.

        Also see `GPUBuffer._sync()` and `GPUBuffer._async()`.

        Arguments:
            buffer (GPUBuffer): The `GPUBuffer` object to read from.
            buffer_offset (int): The offset in the buffer to start reading from. Defaults to 0.
            size (int | None): The number of bytes to read. Defaults to all minus offset.
        """
        raise NotImplementedError()

    def write_texture(
        self,
        destination: types.TexelCopyTextureInfo,
        data: ArrayLike,
        data_layout: types.TexelCopyBufferLayout,
        size: tuple[int, int, int],
    ) -> None:
        """Write data to a `GPUTexture`.

        This is a convenient way to upload texture data. The texture needs `flags.TextureUsage.COPY_DST`.
        Unlike `GPUCommandEncoder.copyBufferToTexture()`, there is no alignment requirement on `bytes_per_row`.

        Arguments:
            destination (structs.TexelCopyTextureInfo): A `structs.TexelCopyTextureInfo` describing the part of the texture to write to.
            data (ArrayLike): The data to write, as an object that supports the buffer protocol (e.g. bytes or a numpy array). Must be contiguous.
            data_layout (structs.TexelCopyBufferLayout): A `structs.TexelCopyBufferLayout` describing the layout of the texel data in data.
            size (tuple[int, int, int]): A tuple with the size of the region to write, in texels.
        """
        raise NotImplementedError()

    def read_texture(
        self,
        source: types.TexelCopyTextureInfo,
        data_layout: types.TexelCopyBufferLayout,
        size: tuple[int, int, int],
    ) -> GPUTexture:
        """Reads the contents of the texture and return them as a memoryview.

        Unlike `GPUCommandEncoder.copyBufferToTexture()`, there is
        no alignment requirement on `bytes_per_row`, although in the
        current implementation there will be a performance penalty if
        ``bytes_per_row`` is not a multiple of 256 (because we'll be
        copying data row-by-row in Python).

        Arguments:
            source (structs.TexelCopyTextureInfo): A dict with fields: 'texture' (a texture object), 'origin' (a 3-tuple), 'mip_level' (an int).
            data_layout (structs.TexelCopyBufferLayout): A dict with fields: 'offset' (an int), 'bytes_per_row' (an int), 'rows_per_image' (an int).
            size (tuple[int, int, int]): A 3-tuple of ints specifying the size to write.
        """
        raise NotImplementedError()

    def on_submitted_work_done_sync(self) -> None:
        """The synchronous variant of on_submitted_work_done_async()."""
        promise = self.on_submitted_work_done_async()
        return promise.sync_wait()

    def on_submitted_work_done_async(self) -> GPUPromise[None]:
        """Wait until all work that was submitted so far has been completed by the GPU.

        Resolving also implies completion of earlier `GPUBuffer.map_async()` calls on buffers last used exclusively on this queue.

        Returns an awaitable; resolves when the submitted work is done.
        """
        raise NotImplementedError()


# %% Further non-GPUObject classes


class GPUDeviceLostInfo:
    """Information about why a `GPUDevice` was lost.

    Available via the lost property of `GPUDevice`.
    """

    # Not used at the moment, see device.lost prop

    def __init__(self, reason, message):
        self._reason = reason
        self._message = message

    @property
    def message(self) -> str:
        """A human-readable message with details about why the device was lost."""
        return self._message

    @property
    def reason(self) -> types.DeviceLostReason:
        """The reason the device was lost, see `enums.DeviceLostReason`."""
        return self._reason


class DrawCancelled(Exception):
    """An exception raised to cancel a draw when the surface texture could not be obtained,
    e.g. because the window is hidden or occluded.
    """


class GPUError(Exception):
    """The base class of errors that are generated by the GPU API.

    Subclasses are `GPUValidationError`, `GPUOutOfMemoryError` and `GPUInternalError`.
    Errors are obtained via error scopes (see GPUDevice.push_error_scope()) or the onuncapturederror property of `GPUDevice`.
    """

    def __init__(self, message):
        super().__init__(message)

    @property
    def message(self) -> str:
        """A human-readable description of the error, meant for developers (debugging, bug reports) and not for end users. Do not try to parse it."""
        return self.args[0]


class GPUOutOfMemoryError(GPUError, MemoryError):
    """An error that signals that there was not enough memory to complete an operation.

    Captured by error scopes with `enums.ErrorFilter.out_of_memory`.
    """

    def __init__(self, message: str):
        """Create a `GPUOutOfMemoryError`.

        Normally these are created by the implementation rather than by user code.

        Arguments:
            message (str): The human-readable error message.
        """
        super().__init__(message or "GPU is out of memory.")


class GPUValidationError(GPUError):
    """An error that signals that an operation did not satisfy the validation rules of the API, i.e. incorrect usage.

    Captured by error scopes with `enums.ErrorFilter.validation`.
    """

    def __init__(self, message: str):
        """Create a `GPUValidationError`.

        Normally these are created by the implementation rather than by user code.

        Arguments:
            message (str): The human-readable error message.
        """
        super().__init__(message)


class GPUPipelineError(Exception):
    """The error that is raised when asynchronous pipeline creation fails.

    Raised by `GPUDevice.create_compute_pipeline_async()` and `GPUDevice.create_render_pipeline_async()`.
    """

    def __init__(self, message: str, options: types.PipelineErrorInit):
        """Create a `GPUPipelineError`.

        Normally these are created by the implementation rather than by user code.

        Arguments:
            message (str): The human-readable error message.
            options (structs.PipelineErrorInit): A `structs.PipelineErrorInit` with the reason of the error.
        """
        super().__init__(message or "")
        self._options = options

    @property
    def reason(self) -> types.PipelineErrorReason:
        """The reason for the failure, see `enums.PipelineErrorReason`."""
        return self.args[0]


class GPUInternalError(GPUError):
    """An error that signals that an operation failed for a reason that is not caused by incorrect usage, e.g. an implementation-specific limit.

    Captured by error scopes with `enums.ErrorFilter.internal`.
    """

    def __init__(self, message: str):
        """Create a `GPUInternalError`.

        Normally these are created by the implementation rather than by user code.

        Arguments:
            message (str): The human-readable error message.
        """
        super().__init__(message)


# %% Not implemented


class GPUCompilationMessage:
    """A single diagnostic message produced when compiling a shader module.

    The messages are available via the messages property of `GPUCompilationInfo`.
    """

    @property
    def message(self) -> str:
        """The human-readable text of the message."""
        raise NotSupportedError()

    @property
    def type(self) -> types.CompilationMessageType:
        """The severity of the message, see `enums.CompilationMessageType`."""
        raise NotSupportedError()

    @property
    def line_num(self) -> int:
        """The 1-based line number in the shader code that the message refers to, or 0 if it does not apply to a line."""
        raise NotSupportedError()

    @property
    def line_pos(self) -> int:
        """The 1-based position in the line (in UTF-16 code units) that the message refers to, or 0 if it does not apply to a position."""
        raise NotSupportedError()

    @property
    def offset(self) -> int:
        """The offset in the shader code (in UTF-16 code units) that the message refers to."""
        raise NotSupportedError()

    @property
    def length(self) -> int:
        """The length (in UTF-16 code units) of the span in the shader code that the message refers to."""
        raise NotSupportedError()


class GPUCompilationInfo:
    """The diagnostic messages produced when compiling a shader module.

    Obtained from GPUShaderModule.get_compilation_info().
    """

    @property
    def messages(self) -> Sequence[GPUCompilationMessage]:
        """A list of `GPUCompilationMessage` objects."""
        raise self._messages


class GPUQuerySet(GPUObjectBase):
    """A set of queries that hold results such as occlusion counts or timestamps.

    Created with `GPUDevice.create_query_set()`. Results are written during passes and can be read by resolving
    them into a buffer with `GPUCommandEncoder.resolve_query_set()`.
    """

    def __init__(self, label, internal, device, type, count):
        super().__init__(label, internal, device)
        self._type = type
        self._count = count

    @property
    def type(self) -> types.QueryType:
        """The type of queries in the set, see `enums.QueryType`."""
        return self._type

    @property
    def count(self) -> int:
        """The number of queries in the set."""
        return self._count

    def destroy(self) -> None:
        """Destroy the query set and free its resources.

        The query set can no longer be used. Calling this multiple times is allowed.
        Explicitly destroying is optional; the garbage collector will automatically destroy when
        the object has no more references to it.
        """
        raise NotImplementedError()


# %%%%% Post processing


def _seed_object_counts():
    m = globals()
    for class_name in __all__:
        cls = m[class_name]
        if not class_name.endswith(("Base", "Mixin")):
            if hasattr(cls, "_ot"):
                object_tracker.counts[class_name] = 0


def generic_repr(self):
    try:
        module_name = self.__module__
        if module_name.startswith("wgpu"):
            if module_name == "wgpu._classes":
                module_name = "wgpu"
            elif "backends." in module_name:
                backend_name = self.__module__.split("backends")[-1].split(".")[1]
                module_name = f"wgpu.backends.{backend_name}"
        object_str = "object"
        if isinstance(self, GPUObjectBase):
            object_str = f"object '{self.label}'"
        return (
            f"<{module_name}.{self.__class__.__name__} {object_str} at {hex(id(self))}>"
        )
    except Exception:  # easy fallback
        return object.__repr__(self)


def _set_repr_methods():
    exceptions = ["GPUAdapterInfo", "GPUPromise"]
    m = globals()
    for class_name in __all__:
        if class_name in exceptions:
            continue
        cls = m[class_name]
        if len(cls.mro()) == 2:  # class itself and object
            cls.__repr__ = generic_repr


_async_warnings = {}


def _set_compat_methods_for_async_methods():
    def create_new_method(name):
        def proxy_method(self, *args, **kwargs):
            warning = _async_warnings.pop(name, None)
            if warning:
                logger.warning(warning)
            return getattr(self, name)(*args, **kwargs)

        proxy_method.__name__ = name + "_backwards_compat_proxy"
        proxy_method.__doc__ = f"Backwards compatible method for {name}()"
        return proxy_method

    m = globals()
    for class_name in __all__:
        cls = m[class_name]
        for name, func in list(cls.__dict__.items()):
            if name.endswith("_sync") and callable(func):
                old_name = name[:-5]
                setattr(cls, old_name, create_new_method(name))
                _async_warnings[name] = (
                    f"WGPU: {old_name}() is deprecated, use {name}() instead."
                )


def _copy_docstrings():
    for ob in [GPUPromise]:
        base_cls = ob.mro()[1]
        ob.__doc__ = base_cls.__doc__


_seed_object_counts()
_set_repr_methods()
_set_compat_methods_for_async_methods()
_copy_docstrings()

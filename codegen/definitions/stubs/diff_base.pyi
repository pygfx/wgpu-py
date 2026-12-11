# Codegen input: codegen/codegen_stubs.py reads this file with ast. Nothing imports it.
"""Defines how our wgpu-py base API differs from the web-api (the one derived from webgpu.idl).

We mostly *remove* things that we cannot replicate on desktop. So that we get an API surface that is the intersection of what we can use on desktop and web.
"""

from collections.abc import Sequence
from markers import Removed, Struct
from wgpu import enums, flags, structs
from wgpu._classes import GPUPromise
from wgpu._coreutils import ArrayLike, CanvasLike

class ExternalTextureBindingLayout(Struct, Removed): ...
class CopyExternalImageDestInfo(Struct, Removed): ...
class CopyExternalImageSourceInfo(Struct, Removed): ...

class BindGroupLayoutEntry(Struct):
    external_texture: Removed

class RequestAdapterOptions(Struct):
    power_preference: enums.PowerPreference | None = None
    canvas: CanvasLike | None = None
    xr_compatible: Removed

class GPU:
    def enumerate_adapters_async(self) -> GPUPromise[list[GPUAdapter]]:
        """Get a list of adapter objects available on the current system."""

    def enumerate_adapters_sync(self) -> list[GPUAdapter]:
        """Get a list of adapter objects available on the current system."""

    def get_canvas_context(self, present_info: dict) -> GPUCanvasContext:
        """Get the GPUCanvasContext object for the appropriate backend.

        Note that the recommended way to get a context is to instead use the ``rendercanvas`` library.

        The ``present_info`` dict should have a ``window`` field containing the window id. On Linux there should also be ``platform`` field to distinguish between 'wayland' and 'x11', and a ``display`` field for the display id. For the Pyodide backend, the ``window`` is the ``<canvas>`` object. This dict is an interface between `rendercanvas`` and ``wgpu-py``.

        Args:
            present_info: The low-level presentation info.
        """

class GPUCanvasContext:
    @property
    def physical_size(self) -> tuple[int, int]:
        """Get the physical size of the current framebuffer."""

    @property
    def canvas(self) -> Removed: ...
    def set_physical_size(self, width: int, height: int) -> None:
        """Set the current framebuffer physical size.

        Args:
            width: The new width of the framebuffer.
            height: The new height of the framebuffer.
        """

    def get_preferred_format(self, adapter: GPUAdapter) -> enums.TextureFormat:
        """Get the preferred surface texture format."""

    def present(self) -> None:
        """Present what has been drawn to the current texture, by compositing it to the canvas."""

class GPUAdapterInfo(dict): ...

class GPUObjectBase:
    @property
    def uid(self) -> int:
        """A unique id (integer) for this object.

        The value is unique to the process; in contrast to ``id(ob)``, the numbers are never reused.
        """

class GPUAdapter:
    @property
    def summary(self) -> str:
        """A one-line summary of the info of this adapter (device, adapter_type, backend_type)."""

class GPUQueue:
    def copy_external_image_to_texture(self) -> Removed: ...
    def read_buffer(
        self, buffer: GPUBuffer, buffer_offset: int = 0, size: int | None = None
    ) -> ArrayLike:
        """Takes the data contents of the buffer and return them as a memoryview.

        This copies the data in the given buffer to a temporary buffer
        and then maps that buffer to read the data. The given buffer's
        usage must include COPY_SRC.

        Also see `GPUBuffer._sync()` and `GPUBuffer._async()`.

        Args:
            buffer: The `GPUBuffer` object to read from.
            buffer_offset: The offset in the buffer to start reading from.
            size: The number of bytes to read. Default all minus offset.
        """

    def read_texture(
        self,
        source: structs.TexelCopyTextureInfoStruct,
        data_layout: structs.TexelCopyBufferLayoutStruct,
        size: tuple[int, int, int],
    ) -> GPUTexture:
        """Takes the data contents and schedules a write operation of
        these contents to the destination texture in the queue. A
        snapshot of the data is taken; any changes to the data after
        this function is called do not affect the texture contents.

        Unlike `GPUCommandEncoder.copyBufferToTexture()`, there is
        no alignment requirement on `bytes_per_row`.

        Args:
            source: A dict with fields: 'texture' (a texture object), 'origin' (a 3-tuple), 'mip_level' (an int, default 0).
            data_layout: A dict with fields: 'offset' (an int, default 0), 'bytes_per_row' (an int), 'rows_per_image' (an int, default 0).
            size: A 3-tuple of ints specifying the size to write.
        """

class GPUDevice:
    @property
    def adapter(self) -> GPUAdapter:
        """The adapter object corresponding to this device."""

    @property
    def lost(self) -> Removed: ...
    @property
    def onuncapturederror(self) -> Removed: ...
    def push_error_scope(self) -> Removed: ...
    def pop_error_scope(self) -> Removed: ...
    def import_external_texture(self) -> Removed: ...
    def create_buffer_with_data(
        self, *, label: str = "", data: ArrayLike, usage: flags.BufferUsageFlags
    ) -> GPUBuffer: ...

class GPUBuffer:
    def get_mapped_range(self) -> Removed: ...
    def read_mapped(
        self,
        buffer_offset: int | None = None,
        size: int | None = None,
        copy: bool = True,
    ) -> ArrayLike:
        """Read mapped buffer data.

        This method must only be called when the buffer is in a mapped state.
        This is the Python alternative to WebGPU's ``getMappedRange``.
        Returns a memoryview that is a copy of the mapped data (it won't
        become invalid when the buffer is ummapped).

        Args:
            buffer_offset: the buffer offset in bytes.
                Must be at least as large as the offset specified in ``map()``. The default
                is the offset of the mapped range.
                "
            size: The resulting range must fit into the range specified in ``map()``. The default is as large as the mapped range allows.
            copy: whether a copy of the data is given. Default True.
                If False, the returned memoryview represents the mapped data
                directly, and is released when the buffer is unmapped.
                WARNING: views of the returned data (e.g. memoryview objects or
                numpy arrays) can still be used after the base memory is released,
                which can result in corrupted data and segfaults. Therefore, when
                setting copy to False, make *very* sure the memory is not accessed
                after the buffer is unmapped.
        """

    def write_mapped(self, data: ArrayLike, buffer_offset: int | None = None) -> None:
        """Write mapped buffer data.

        This method must only be called when the buffer is in a mapped state.
        This is the Python alternative to WebGPU's ``getMappedRange``.
        Since the data can also be a view into a larger array, this method
        allows updating the buffer with minimal data copying.

        Args:
            data: The data to write to the buffer.
                Must be an object that supports the buffer protocol,
                e.g. bytes, memoryview, numpy array, etc. Does not have to
                be contiguous, since the data is copied anyway.
                "
            buffer_offset: The buffer offset in bytes.
                Must be at least as large as the offset specified in ``map()``. The default
                is the offset of the mapped range.
        """

class GPUTexture:
    @property
    def size(self) -> tuple[int, int, int]:
        """The size of the texture in mipmap level 0, as a 3-tuple of ints"""

class GPUTextureView:
    @property
    def size(self) -> tuple[int, int, int]:
        """The texture size (as a 3-tuple)."""

    @property
    def texture(self) -> GPUTexture:
        """The texture object to which this is a view."""

class GPUBindingCommandsMixin:
    def set_bind_group(
        self,
        dynamic_offsets_data: Sequence[int] = (),
        dynamic_offsets_data_start: int | None = None,
        dynamic_offsets_data_length: int | None = None,
    ): ...

class NavigatorGPU(Removed): ...
class GPUExternalTexture(Removed): ...
class GPUUncapturedErrorEvent(Removed): ...
class GPUSupportedLimits(Removed): ...
class GPUSupportedFeatures(Removed): ...
class WGSLLanguageFeatures(Removed): ...

class DrawCancelled(Exception):
    """An excepion raised to cancel a draw when the surface texture could not be obtained,
    e.g. because the window is hidden or occluded.
    """

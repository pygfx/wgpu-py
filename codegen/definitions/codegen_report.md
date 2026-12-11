# Code generation report

## extract_idl
* Reading codegen/definitions/webgpu.idl
* The webgpu.idl defines 43 classes with 78 methods
* The webgpu.idl defines 5 flags, 34 enums, 60 structs
* Writing codegen/definitions/webgpu.wapi

## format_defs
* Reading codegen/definitions/diff_backend_pyodide.wapi
* Writing codegen/definitions/diff_backend_pyodide.wapi
* Reading codegen/definitions/diff_backend_wgpu_native.wapi
* Writing codegen/definitions/diff_backend_wgpu_native.wapi
* Reading codegen/definitions/diff_base.wapi
* Writing codegen/definitions/diff_base.wapi
* Reading codegen/definitions/diff_docs.wapi
* Writing codegen/definitions/diff_docs.wapi

## merge_defs
* Reading codegen/definitions/webgpu.wapi
* Reading codegen/definitions/diff_base.wapi
* Reading codegen/definitions/diff_docs.wapi
* Merging
* Warning: dropped in the merge, not in base: diff_docs.structs.RequestAdapterOptions.fields.xr_compatible
* Warning: dropped in the merge, not in base: diff_docs.structs.BindGroupLayoutEntry.fields.external_texture
* Warning: dropped in the merge, not in base: diff_docs.structs.ExternalTextureBindingLayout
* Warning: dropped in the merge, not in base: diff_docs.structs.CopyExternalImageDestInfo
* Warning: dropped in the merge, not in base: diff_docs.structs.CopyExternalImageSourceInfo
* Warning: dropped in the merge, not in base: diff_docs.classes.GPUDevice.properties.lost
* Warning: dropped in the merge, not in base: diff_docs.classes.GPUDevice.properties.onuncapturederror
* Warning: dropped in the merge, not in base: diff_docs.classes.GPUDevice.methods.import_external_texture
* Warning: dropped in the merge, not in base: diff_docs.classes.GPUDevice.methods.push_error_scope
* Warning: dropped in the merge, not in base: diff_docs.classes.GPUDevice.methods.pop_error_scope
* Warning: dropped in the merge, not in base: diff_docs.classes.GPUBuffer.methods.get_mapped_range
* Warning: dropped in the merge, not in base: diff_docs.classes.GPUQueue.methods.copy_external_image_to_texture
* Warning: dropped in the merge, not in base: diff_docs.classes.GPUCanvasContext.properties.canvas
* Adding async props and methods
* Writing codegen/definitions/wgpu_api.wapi
* Writing codegen/definitions/wgpu_api.json

## patch_api
* Reading codegen/definitions/wgpu_api.wapi
* Found 38 classes in the base API
* Reading wgpu/_classes.py
* Patched 39 classes, 114 methods, 48 properties
* Writing wgpu/_classes.py

## patch_backend_wgpu_native
* Reading codegen/definitions/wgpu_api.wapi
* Reading codegen/definitions/diff_backend_wgpu_native.wapi
* Found 38 classes in the wgpu_native backend API
* webgpu.h/wgpu.h defines 228 functions
* webgpu.h/wgpu.h defines 8 flags, 70 enums, 115 structs
* Enum PipelineErrorReason missing in webgpu.h
* Enum AutoLayoutMode missing in webgpu.h
* Enum field VertexFormat.unorm10-10-10-2 missing in webgpu.h
* Enum CanvasAlphaMode missing in webgpu.h
* Enum CanvasToneMappingMode missing in webgpu.h
* Mapping 267 enum mappings and 49 struct-field mappings
* Writing wgpu/backends/wgpu_native/_mappings.py
* Reading wgpu/_classes.py
* Reading wgpu/backends/wgpu_native/_api.py
* Overloading GPU.request_adapter_async even though the base class implements it.
* Overloading GPU.enumerate_adapters_async even though the base class implements it.
* Overloading GPU.get_canvas_context even though the base class implements it.
* Overloading GPUCanvasContext.__init__ even though the base class implements it.
* Overloading GPUCanvasContext._release even though the base class implements it.
* Overloading GPUObjectBase._release even though the base class implements it.
* Overloading GPUAdapter._release even though the base class implements it.
* Overloading GPUDevice.__init__ even though the base class implements it.
* Overloading GPUBuffer.__init__ even though the base class implements it.
* Patched 39 classes, 113 methods, 0 properties
* Validated 96 C structs
* Validated 153 C function calls
* Not using 86 C functions
* Writing wgpu/backends/wgpu_native/_api.py

## write_api
* Reading codegen/definitions/wgpu_api.wapi
* Reading codegen/definitions/diff_backend_pyodide.wapi
* Reading codegen/definitions/diff_backend_wgpu_native.wapi
* Writing 5 flags
* Reading wgpu/flags.py
* Writing wgpu/flags.py
* Writing 34 enums
* Reading wgpu/enums.py
* Writing wgpu/enums.py
* Writing 57 structs
* Reading wgpu/structs.py
* Writing wgpu/structs.py

## write_docs
* Reading codegen/definitions/diff_base.wapi
* Reading codegen/definitions/webgpu.wapi
* Writing 44 API differences to docs/wgpu.rst
* Reading docs/wgpu.rst
* Writing docs/wgpu.rst

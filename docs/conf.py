# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.

import os
import re
import shutil
import sys
import inspect

ROOT_DIR = os.path.abspath(os.path.join(__file__, "..", ".."))
sys.path.insert(0, ROOT_DIR)

os.environ["RENDERCANVAS_FORCE_OFFSCREEN"] = "true"


# Load wgpu so autodoc can query docstrings
import wgpu  # noqa: E402
import wgpu._classes  # noqa: E402
import wgpu.utils.compute  # noqa: E402
import wgpu.utils.glfw_present_info  # noqa: E402


# -- Project information -----------------------------------------------------

project = "wgpu-py"
copyright = "2020-2023, Almar Klein, Korijn van Golen"
author = "Almar Klein, Korijn van Golen"
release = wgpu.__version__


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.autosummary",
]

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# Just let autosummary produce a new version each time
shutil.rmtree(os.path.join(os.path.dirname(__file__), "generated"), True)

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

master_doc = "index"

# do not sort alphabetically but match our order which matches the webgpu docs etc.
autodoc_default_options = {
    "member-order": "bysource",
}


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.

html_theme = "sphinx_rtd_theme"

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]


# -- Hacks to tweak docstrings -----------------------------------------------

# We make use of a few approaches to tweak the docstrings:
#
# - Put a replacement signature on the first line of the docstring -> to hide class constructor signatures.
# - Remove annotations -> to reduce 'noise' for method args, types are nicely listed in the arguments sections.
# - Fix annotations -> to get the return types of methods and properties.

NAME_MAP = {}
NAME_MAP |= {name: "flags" for name in wgpu.flags.__all__}
NAME_MAP |= {name: "enums" for name in wgpu.enums.__all__}
NAME_MAP |= {name: "structs" for name in wgpu.structs.__all__}

# To convert e.g. types.TextureFormat -> enums.TextureFormat
_RX = re.compile(r"(?<![\w.])types\.(\w+)")
replace_types_in_sig = lambda sig: _RX.sub(
    lambda m: f"{NAME_MAP.get(m.group(1), 'types')}.{m.group(1)}", sig
)

# Tweak docstrings of classes and their methods
for module, hide_class_signature in [(wgpu.classes, True)]:
    for cls_name in module.__all__:
        cls = getattr(module, cls_name)
        docs = inspect.cleandoc(cls.__doc__ or "")
        if hide_class_signature:
            docs = cls.__name__ + "()\n\n" + docs
        cls.__doc__ = docs or None
        for attr in cls.__dict__.values():
            annotations = None
            if isinstance(attr, property):  # property
                annotations = attr.fget.__annotations__
            elif callable(attr) and hasattr(attr, "__code__"):  # method
                annotations = attr.__annotations__
            if annotations:
                for key, val in list(annotations.items()):
                    if key == "return":
                        annotations[key] = replace_types_in_sig(val)
                    else:
                        annotations.pop(key)

# In the code we use aliases (e.g. types.TextureFormat) for what are often huge Literal types.
# Sphinx expands such annotations into the actual (huge) literal, or into its own
# TypeAliasForwardRef pseudo-type. Both are silly. We need a couple of fixes to mitigate this.

# By removing the "types" module from the module globals, Sphinx cannot evaluate
# the annotations, and falls back to showing them as written in the source.
for module in (wgpu._classes, wgpu.structs):
    vars(module).pop("types", None)

# Enum fields are annotated with a Literal type too. These annotations are already
# evaluated at import so we clear them, so they don't show up in the docs.
for cls in list(vars(wgpu.enums).values()):
    if isinstance(cls, type) and issubclass(cls, wgpu.enums.Enum):
        cls.__annotations__ = {}

# Further, autodoc_use_type_comments must be off: sphinx would otherwise re-obtain
# annotations from the source, restoring what we cleared here. The project does
# not use type comments, so it does not affect anything else.
autodoc_use_type_comments = False


# -- Crossref handling --------------------------------------------------------------------

# Set the default role, so that things in between backticks that start with a dot are resolved by Sphinx
default_role = "py:obj"

# We turn refs into crossrefs for anything in between backticks that starts with "GPU", "classes.", "flags.", "enums.", or "structs".
# See these as an example; they are also used for a quick in-line unit tests.
test_text = """
* `GPUDevice` and `GPUDevice.create_buffer()`
* `classes.GPUDevice` and `classes.GPUDevice.create_buffer`
* `enums.PowerPreference` and `enums.PowerPreference.low_power`
* `flags.BufferUsage` `flags.BufferUsage.MAP_READ`
* `structs.DeviceDescriptor` `structs.DeviceDescriptor.required_features`
"""

ref_text = """
* `.GPUDevice` and `.GPUDevice.create_buffer()`
* `classes.GPUDevice <.GPUDevice>` and `classes.GPUDevice.create_buffer <.GPUDevice.create_buffer>`
* `.enums.PowerPreference` and `enums.PowerPreference.low_power <.enums.PowerPreference>`
* `.flags.BufferUsage` `flags.BufferUsage.MAP_READ <.flags.BufferUsage>`
* `.structs.DeviceDescriptor` `structs.DeviceDescriptor.required_features <.structs.DeviceDescriptor>`
"""


def setup(app):
    app.connect("autodoc-process-docstring", process_docstring)


PREFIXES_TO_BOUNDS = {
    "GPU": (0, 2),  # The xref is to class, prop or method.
    "classes.GPU": (1, 3),  # For "classes.GPU" we remove the "classes." prefix.
    "flags.": (0, 2),  # The xref is to the flag itself (not the field).
    "enums.": (0, 2),  # The xref is to the enum itself (not the field).
    "structs.": (0, 2),  # The xref is to the structs; structs are a subclass of dict.
}
PREFIXES = tuple(PREFIXES_TO_BOUNDS)


def process_docstring(app, what, name, obj, options, lines):
    for i, line in enumerate(lines):
        start = 0
        while True:
            # Detect a piece in between two backticks
            i1 = line.find("`", start)
            if i1 < 0:
                break
            i2 = line.find("`", i1 + 1)
            if i2 < 0:
                break
            start = i2 + 1
            if i2 == i1 + 1:  # double-backtick
                continue
            # If the enclosed text matches a prefix, turn it into a crossref
            full_name = line[i1 + 1 : i2]
            if full_name.startswith(PREFIXES):
                prefix = next(p for p in PREFIXES if full_name.startswith(p))
                b1, b2 = PREFIXES_TO_BOUNDS[prefix]
                name_parts = full_name.split(".")
                xref = ".".join(name_parts[b1:b2])
                if xref == full_name:
                    new = line[:i1] + f"`.{full_name}`"
                else:
                    new = line[:i1] + f"`{full_name} <.{xref}>`"
                start = len(new)
                line = new + line[i2 + 1 :]
        lines[i] = line


# -- Tests -------------------------------------------------------------------


def test_process_docstring():
    # A quick inline unit test for our cross-ref converter
    lines = test_text.split("\n")
    process_docstring(None, None, None, None, None, lines)
    converted_text = "\n".join(lines)
    assert converted_text == ref_text


def test_all_classes_referenced():
    # Ensure that all classes are referenced in the alphabetic list,
    # and referenced at least one other time as part of the explanatory text.
    with open(os.path.join(ROOT_DIR, "docs", "wgpu.rst"), "rb") as f:
        wgpu_text = f.read().decode()
        wgpu_lines = [line.strip() for line in wgpu_text.splitlines()]
    for cls_name in wgpu.classes.__all__:
        assert f"~{cls_name}" in wgpu_lines, (
            f"Class '{cls_name}' not listed in class list in wgpu.rst"
        )
        assert f":class:`{cls_name}`" in wgpu_text, (
            f"Class '{cls_name}' not referenced in the text in wgpu.rst"
        )


test_process_docstring()
test_all_classes_referenced()

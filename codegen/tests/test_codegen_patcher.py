"""Test the patchers in codegen_patcher.py."""

import pytest

from codegen_patcher import (
    ApiPatcher,
    CommentRemover,
    Patcher,
    StructValidationChecker,
    detect_implemented_properties_and_methods,
    get_signature_and_docstring_from_arg_dict,
)
from codegen_utils import format_code


def test_get_signature_and_docstring_from_arg_dict_method():
    args = {
        "label": {"type": "str", "default": '""', "doc": "A label."},
        "format": {"type": "enums.TextureFormat", "default": ""},
        "size": {"type": "int | None", "default": "None", "kwonly": True},
    }
    sig, doc = get_signature_and_docstring_from_arg_dict(
        "method", "create_texture", "GPUTexture", "Create a texture.", args, False
    )

    # self comes first, kwonly args after a star, no default means no "=",
    # and None-defaults make the type Optional
    assert sig == (
        '    def create_texture(self, label: str = "", '
        "format: types.TextureFormat, *, size: int | None = None) -> GPUTexture:"
    )

    # The docstring has an Arguments section, missing docs become empty
    # (and produce a print), and the default value is auto-mentioned
    # (" Defaults to ...") unless the doc already does. Blank lines carry
    # the indent (format_code strips it later).
    assert doc == (
        '        """Create a texture.\n'
        "        \n"
        "        Arguments:\n"
        '            label (str): A label. Defaults to "".\n'
        "            format (enums.TextureFormat): \n"
        "            size (int | None):  Defaults to None.\n"
        '        """'
    )


def test_get_signature_and_docstring_from_arg_dict_method_all_kwonly():
    # With all_kwonly, the star comes right after self
    args = {"a": {"type": "int", "default": "1"}}
    sig, doc = get_signature_and_docstring_from_arg_dict(
        "method", "foo", "None", "", args, True
    )
    assert sig == "    def foo(self, *, a: int = 1) -> None:"

    # __init__ gets no return annotation
    sig, doc = get_signature_and_docstring_from_arg_dict(
        "method", "__init__", "None", "", args, True
    )
    assert sig == "    def __init__(self, *, a: int = 1):"

    # A doc with multiple lines is indented line-by-line
    sig, doc = get_signature_and_docstring_from_arg_dict(
        "method", "foo", "None", "Line 1.\n\nLine 2.", {}, True
    )
    assert doc == '        """Line 1.\n        \n        Line 2.\n        """'


def test_get_signature_and_docstring_from_arg_dict_struct():
    args = {
        "view": {
            "type": "GPUTextureView",
            "default": "None",
            "doc": "The view to copy.",
        },
        "size": {"type": "tuple[int, int, int]", "default": "()"},
        "aspects": {"type": "flags.TextureAspect", "default": "{}"},
    }
    sig, doc = get_signature_and_docstring_from_arg_dict(
        "struct",
        "ImageCopyTexture",
        "types.ImageCopyTexture",
        "Make a dict.",
        args,
        True,
    )

    # Structs become classes with a __new__: cls comes first, then a star
    # (structs are all-kwonly), class types get the classes. prefix, and
    # mutable defaults are rewritten ({} -> None).
    assert sig == (
        "    def __new__(cls, *, view: classes.GPUTextureView | None = None, "
        "size: tuple[int, int, int] = (), aspects: types.TextureAspect | None = None)"
        " -> types.ImageCopyTexture:"
    )

    # Docstring at method-level indent. Missing docs become empty (with a
    # print), the auto-mentioned default is the raw value from the arg dict,
    # and a note about the TypedDict is appended.
    assert doc == (
        '    """Make a dict.\n'
        "    \n"
        "    Arguments:\n"
        "        view (GPUTextureView): The view to copy. Defaults to None.\n"
        "        size (tuple[int, int, int]):  Defaults to ().\n"
        "        aspects (flags.TextureAspect):  Defaults to {}.\n"
        "    \n"
        "    Returns a (subclass of) dict that implements the TypedDict ``types.ImageCopyTexture``.\n"
        '    """'
    )


def test_get_signature_and_docstring_from_arg_dict_defaults():
    args = {
        "a": {"type": "list[int]", "default": "[]"},
        "b": {"type": "dict[str, int]", "default": "{}"},
    }
    sig, _doc = get_signature_and_docstring_from_arg_dict(
        "struct", "foo", "types.Foo", "", args, True
    )
    # list/dict defaults become immutable, and the method is a __new__
    assert sig == (
        "    def __new__(cls, *, a: list[int] = (), b: dict[str, int] | None = None)"
        " -> types.Foo:"
    )


def test_get_signature_and_docstring_from_arg_dict_default_mention():
    # The default value is auto-mentioned (" Defaults to ..."), unless the
    # doc already says "Defaults to ...". Any other mention of the word
    # default (e.g. "the default queue") does not suppress it.
    args = {
        "queue": {"type": "str", "default": "None", "doc": "The default queue."},
        "label": {
            "type": "str",
            "default": '""',
            "doc": "A label. Defaults to something else.",
        },
        "size": {"type": "int", "default": "100", "doc": "The size."},
    }
    _sig, doc = get_signature_and_docstring_from_arg_dict(
        "method", "foo", "None", "", args, False
    )
    assert "queue (str): The default queue. Defaults to None." in doc
    assert "label (str): A label. Defaults to something else." in doc
    assert "label (str): A label. Defaults to something else. Defaults" not in doc
    assert "size (int): The size. Defaults to 100." in doc


def test_get_signature_and_docstring_from_arg_dict_rejects_list_args():
    # Methods must use Sequence[..] for args that accept sequences
    args = {"x": {"type": "list[int]", "default": ""}}
    with pytest.raises(AssertionError):
        get_signature_and_docstring_from_arg_dict(
            "method", "foo", "None", "", args, False
        )


def dedent(code):
    return code.replace("\n    ", "\n")


def test_iter_methods_includes_multiline_docstring():
    code = dedent(
        """
    class Foo:
        def bar(self):
            \"\"\"A docstring.

            With multiple lines.
            \"\"\"
            x = 1

        def qux(self):
            \"\"\"Only a docstring,
            nothing else.
            \"\"\"

        def evil(self):
            \"\"\"This docstring contains a fake method:

        def fake_method(self):
            pass
            \"\"\"
            return 1
    """
    )

    p = Patcher(code)
    ranges = {name: (j1, j2, j3) for name, j1, j2, j3 in p.iter_methods(1)}

    # Normal case: the docstring is included in the range, and the code
    # starts right after it
    assert ranges["bar"][0] == 1
    assert ranges["bar"][1] == 6  # first line of code (after the docstring)
    assert ranges["bar"][2] == 6  # last line of code
    assert '"""' in p.lines[ranges["bar"][0] + 1]
    assert p.lines[ranges["bar"][1]].strip() == "x = 1"

    # A method that only has a docstring: the code range is empty and
    # points at the line after the closing quotes
    assert p.lines[ranges["qux"][0] + 3].strip() == '"""'
    assert ranges["qux"][1] == ranges["qux"][2] == ranges["qux"][0] + 4
    assert p.lines[ranges["qux"][1]].strip() == ""

    # A docstring with content that looks like code does not break the
    # iteration, and the fake method is not detected as a method
    assert "fake_method" not in ranges
    j1, j2, j3 = ranges["evil"]
    assert p.lines[j2].strip() == "return 1"
    assert p.lines[j3].strip() == "return 1"
    assert "def fake_method" in "\n".join(p.lines[j1:j2])


def test_comment_remover():
    code = """
    #
    # a comment
    # IDL: some idl spec
    # FIXME: unknown api method
    # FIXME: unknown api property
    # FIXME: unknown api class
    # FIXME: missing check_struct
    # FIXME: new method - only user should remove
    # FIXME: was changed - only user should remove
    """

    p = CommentRemover()
    p.apply(dedent(code))
    code = p.dumps()

    assert code.count("#") == 5

    # These are auto-added by the codegen, so are also auto-removed
    assert "unknown" not in code
    assert "missing check_struct" not in code

    # These are not auto-added, so only the user should remove these
    assert "a comment" in code
    assert "IDL" in code
    assert "new" in code
    assert "was changed" in code


def test_detect_implemented_properties_and_methods():
    code = """
    class Foo:
        @property
        def prop1(self):
            return 1

        @property
        def prop2(self):
            raise NotImplementedError()

        def meth1(self):
            return 1

        def meth2(self):
            raise NotImplementedError()
    """

    code = format_code(dedent(code))
    implemented = detect_implemented_properties_and_methods(code)
    assert implemented == {"Foo.prop1", "Foo.meth1"}


def make_api_dict():
    return {
        "classes": {
            "Foo": {
                "bases": ["object"],
                "doc": "Doc for Foo.",
                "properties": {
                    "label": {"type": "str", "doc": "The label."},
                    "extra": {"type": "int", "doc": "An extra prop."},
                },
                "methods": {
                    "bar": {
                        "doc": "Do bar.",
                        "args": {
                            "x": {"type": "int", "default": ""},
                            "y": {"type": "str", "default": '"hi"', "kwonly": True},
                        },
                        "return_type": "None",
                    },
                    "from_struct": {
                        "doc": "",
                        "args": {
                            "desc": {
                                "type": "structs.BufferDescriptor | None",
                                "default": "None",
                            }
                        },
                        "return_type": "None",
                    },
                    "cook": {
                        "doc": "",
                        "args": {"temp": {"type": "int", "default": "100"}},
                        "return_type": "int",
                    },
                },
            },
            "NewClass": {
                "bases": [],
                "doc": "",
                "properties": {},
                "methods": {
                    "spam": {"doc": "", "args": {}, "return_type": "str"},
                },
            },
        },
        "structs": {
            "BufferDescriptor": {
                "fields": {
                    "size": {"type": "int", "default": ""},
                    "usage": {"type": "int", "default": "5"},
                    "more": {"type": "str", "default": ""},
                }
            },
        },
    }


def test_api_patcher():
    code = """
    class Foo:
        def spam(self):
            pass
        def _private(self):
            pass
        @property
        def label(self):
            return self._label

    class GPUPromise:
        def whatever(self):
            pass

    class UnknownClass:
        pass
    """

    api = make_api_dict()
    p = ApiPatcher(api, True)
    p.apply(format_code(dedent(code)))
    code2 = p.dumps()

    # The class def is updated with the bases
    assert "# FIXME: was Foo:" in code2
    assert "class Foo(object):" in code2

    # The known prop has its signature updated
    assert "def label(self) -> str:" in code2

    # The unknown method gets a fixme, the private method does not
    assert "# FIXME: unknown api: method Foo.spam" in code2
    assert "_private" in code2
    assert "unknown api: method Foo._private" not in code2

    # Methods missing in the code are added, with correct signatures
    assert "# FIXME: new method to implement" in code2
    assert 'def bar(self, x: int, *, y: str = "hi") -> None:' in code2
    assert "def cook(self, temp: int = 100) -> int:" in code2
    # A single arg that is a struct is exploded into its fields
    assert (
        "def from_struct(self, *, size: int, usage: int = 5, more: str) -> None:"
        in code2
    )
    assert "raise NotImplementedError()" in code2

    # A prop missing in the code is added
    assert "# FIXME: new prop to implement" in code2

    # The external class is left alone
    assert "class GPUPromise:" in code2
    assert "def whatever(self):" in code2
    assert not [
        line for line in code2.splitlines() if "GPUPromise" in line and "FIXME" in line
    ]

    # An unknown class gets a fixme, and missing classes are added
    assert "# FIXME: unknown api: class UnknownClass" in code2
    assert "# FIXME: new class to implement" in code2
    assert "class NewClass:" in code2
    assert "def spam(self) -> str:" in code2

    # The result is valid Python
    compile(code2, "test", "exec")


def test_api_patcher_implemented_on_base_class():
    api = make_api_dict()
    p = ApiPatcher(api, False, implemented_on_base_class={"Foo.cook"})
    p.apply(format_code("class Foo:\n    pass\n"))
    code2 = p.dumps()

    # The class now inherits from the generated base class
    assert "class Foo(classes.Foo):" in code2
    # The method that is implemented on the base class is not added
    assert "def cook" not in code2


def test_struct_validation_checker(monkeypatch):
    struct_names = [f"S{i}" for i in range(12)]
    api = {
        "classes": {"Foo": {"doc": ""}},
        "structs": {name: {"fields": {}} for name in struct_names},
    }
    code = """
    class Foo:
        def bar(self, x: structs.S1, y: structs.S2, z: structs.S3):
            return x

        def solo(self, x: structs.S4, y: structs.S5, z: structs.S6, w: structs.S7, v: structs.S8):
            return x

        def defer_async(self, x: structs.S9, y: structs.S10, z: structs.S11):
            return self._defer_async(x)

    class OtherClass:
        def whatever(self, x: structs.S12):
            return x
    """

    # The check map for the (classes, methods) in the code above. Note that
    # (Foo, solo) is missing, and OtherClass is not in the api at all.
    checks = {
        ("Foo", "bar"): {"S1", "S2", "S3"},
        ("Foo", "defer_async"): {"S9", "S10", "S11"},
    }
    monkeypatch.setattr(
        StructValidationChecker,
        "_get_structure_checks",
        staticmethod(lambda _c: checks),
    )

    p = StructValidationChecker(api)
    p.apply(format_code(dedent(code)))
    code2 = p.dumps()

    # A method whose structs are all checked gets no fixme
    assert "missing check_struct in bar" not in code2
    # A method that is not in the check-map gets a fixme
    assert "# FIXME: missing check_struct in solo" in code2
    # Methods that defer to an async variant are excused
    assert "defer_async" in code2
    assert "missing check_struct in defer_async" not in code2
    # Classes that are not in the api are skipped
    assert "whatever" in code2
    assert "missing check_struct in whatever" not in code2

    # The result is valid Python
    compile(code2, "test", "exec")


if __name__ == "__main__":
    for func in list(globals().values()):
        if callable(func) and func.__name__.startswith("test_"):
            print(f"Running {func.__name__} ...")
            func()
    print("Done")

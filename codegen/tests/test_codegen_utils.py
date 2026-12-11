"""
Strive for full coverage of the codegen utils module.
"""

import io

import codegen_utils
from codegen_utils import (
    FormatError,
    PrintToFile,
    _get_line_endings,
    dict_deep_merge,
    format_code,
    indent_code,
    to_snake_case,
)
from codegen_patcher import Patcher
from patch_backend_wgpu_native import remove_c_comments

from pytest import raises


def dedent(code):
    return code.replace("\n    ", "\n")


def test_to_snake_case():
    assert to_snake_case("foo_bar_spam") == "foo_bar_spam"
    assert to_snake_case("_foo_bar_spam") == "_foo_bar_spam"
    assert to_snake_case("fooBarSpam") == "foo_bar_spam"
    assert to_snake_case("_fooBarSpam") == "_foo_bar_spam"
    assert to_snake_case("maxTextureDimension1D") == "max_texture_dimension_1d"
    assert to_snake_case("max_texture_dimension_1d") == "max_texture_dimension_1d"


def test_remove_c_comments():
    code1 = """
    x1 hello// comment
    // comment
    x2 hello/* comment */
    x3/* comment */ hello
    x4 /* comment
    comment
    */hello
    """

    code3 = """
    x1 hello

    x2 hello
    x3 hello
    x4 hello
    """

    code1, code3 = dedent(code1), dedent(code3)

    code2 = remove_c_comments(code1)

    assert code2 == code3


def test_line_endings():
    # All LF, but also ok if fraction is CR
    assert _get_line_endings("foo\nbar\nspam\neggs\n") == "\n"
    assert _get_line_endings("foo\nbar\nspam\reggs\n") == "\n"

    # All CR, but also ok if fraction is LF.
    # I know that CR line endings are an archaic Mac thing, but some dev
    # might just have his git setup in a weird way :)
    assert _get_line_endings("foo\rbar\rspam\reggs\r") == "\r"
    assert _get_line_endings("foo\rbar\rspam\neggs\r") == "\r"

    # If most are equal,
    assert _get_line_endings("foo\r\nbar\r\nspam\r\neggs\r\n") == "\r\n"
    assert _get_line_endings("foo\r\nbar\r\nspam\neggs\r\n") == "\r\n"
    assert _get_line_endings("foo\r\nbar\r\nspam\reggs\r\n") == "\r\n"


def test_format_code_singleline():
    code1 = """
    def foo():
        pass
    def foo(
    ):
        pass
    def foo(
        a1, a2, a3
    ):
        pass
    def foo(
        a1, a2, a3,
    ):
        pass
    def foo(
        a1,
        a2,
        a3,
    ):
        pass
    """

    code2 = """
    def foo():
        pass
    def foo():
        pass
    def foo(a1, a2, a3):
        pass
    def foo(a1, a2, a3):
        pass
    def foo(a1, a2, a3):
        pass
    """

    code1 = dedent(code1).strip()
    code2 = dedent(code2).strip()

    code3 = format_code(code1, True)
    code3 = code3.replace("\n\n", "\n").replace("\n\n", "\n").strip()

    assert code3 == code2

    # Also test simply long lines
    code = "foo = 1" + " + 1" * 75
    assert len(code) > 300  # Ruff's max line-length is 320
    assert code.count("\n") == 0
    assert format_code(code, False).strip().count("\n") > 3
    assert format_code(code, True).strip().count("\n") == 0


def test_format_code_comments():
    code1 = """
    def foo():  # hi
        pass
    def foo(
        a1, # hi
        a2, # ha
        a3,
    ):  # ho
        pass
    """

    code2 = """
    def foo():  # hi
        pass
    def foo(a1, a2, a3):  # hi ha ho
        pass
    """

    code1 = dedent(code1).strip()
    code2 = dedent(code2).strip()

    code3 = format_code(code1, True)
    code3 = code3.replace("\n\n", "\n").replace("\n\n", "\n").strip()

    assert code3 == code2


def test_format_code_return_type():
    code1 = """
    def foo() -> None:
        pass
    def foo(
        a1,
        a2,
        a3,
    ) -> None:
        pass
    """

    code2 = """
    def foo() -> None:
        pass
    def foo(a1, a2, a3) -> None:
        pass
    """

    code1 = dedent(code1).strip()
    code2 = dedent(code2).strip()

    code3 = format_code(code1, True)
    code3 = code3.replace("\n\n", "\n").replace("\n\n", "\n").strip()

    assert code3 == code2


def test_patcher():
    code = """
    class Foo1:
        def bar1(self):
            pass
        def bar2(self):
            pass
        @property
        def bar3(self):
            pass

    class Foo2:
        def bar1(self):
            pass
        @property
        def bar2(self):
            pass
        def bar3(self):
            pass
    """

    code = format_code(dedent(code))
    p = Patcher(code)

    # Dump before doing anything, should yield original
    assert p.dumps() == code

    # Check iter_lines
    lines = []
    for line, i in p.iter_lines():
        assert isinstance(line, str)
        assert isinstance(i, int)
        lines.append(line)
    assert "\n".join(lines).strip() == code.strip()

    # Check iter_properties
    names = []
    for classname, i1, i2 in p.iter_classes():
        for funcname, j1, j2 in p.iter_properties(i1 + 1):
            names.append(classname + "." + funcname)
    assert names == ["Foo1.bar3", "Foo2.bar2"]

    # Check iter_methods
    names = []
    for classname, i1, i2 in p.iter_classes():
        for funcname, j1, j2 in p.iter_methods(i1 + 1):
            names.append(classname + "." + funcname)
    assert names == ["Foo1.bar1", "Foo1.bar2", "Foo2.bar1", "Foo2.bar3"]

    # Check insert_line (can insert into same line multiple times
    p = Patcher(code)
    for classname, i1, i2 in p.iter_classes():
        p.insert_line(i1, "# a class")
        p.insert_line(i1, "# a class")
    code2 = p.dumps()
    assert code2.count("# a class") == 4

    # Check replace_line (can only replace one time per line)
    p = Patcher(code2)
    for line, i in p.iter_lines():
        if line.lstrip().startswith("#"):
            p.replace_line(i, "# comment")
            with raises(AssertionError):
                p.replace_line(i, "# comment")
    code2 = p.dumps()
    assert code2.count("#") == 4
    assert code2.count("# comment") == 4

    # Remove comments
    p = Patcher(code2)
    for line, i in p.iter_lines():
        if line.lstrip().startswith("#"):
            p.remove_line(i)
    code2 = p.dumps()
    assert code2.count("#") == 0

    # We should be back to where we started
    assert code2 == code


def test_patcher2():
    code = """
    class Foo1:
        def bar1(self):
            pass
        @property
        def bar2(self):
            pass
    """

    p = Patcher(dedent(code))

    # Check property line indices
    for classname, i1, i2 in p.iter_classes():
        for funcname, j1, j2 in p.iter_properties(i1 + 1):
            line = p.lines[j1].lstrip()
            assert line.startswith("def")
            assert funcname in line
            assert "pass" in p.lines[j2]

    # Check method line indices
    for classname, i1, i2 in p.iter_classes():
        for funcname, j1, j2 in p.iter_methods(i1 + 1):
            line = p.lines[j1].lstrip()
            assert line.startswith("def")
            assert funcname in line
            assert "pass" in p.lines[j2]


def test_dict_deep_merge():
    a = {"a": {"x": 1}, "b": 1, "c": {"deep": {"i": 3}}}
    b = {"a": {"y": 2}, "b": 2, "d": 3}

    # Merge, adding new keys
    merged = dict_deep_merge(a, b)
    assert merged == {
        "a": {"x": 1, "y": 2},
        "b": 2,
        "c": {"deep": {"i": 3}},
        "d": 3,
    }

    # The original dicts are not modified
    assert "y" not in a["a"]
    assert "d" not in a

    # New dict-valued keys are subject to allow_add
    b2 = {"a": {"y": 2}, "d": {"new": 1}}
    assert "d" in dict_deep_merge(a, b2)
    assert "d" not in dict_deep_merge(a, b2, allow_add=False)

    # Remove a key
    merged = dict_deep_merge(a, {"a": {"diff": "REMOVE"}})
    assert "a" not in merged
    assert merged["b"] == 1

    # Scalars overwrite
    merged = dict_deep_merge({"a": {"b": {"c": 1}}}, {"a": {"b": {"c": 2}}})
    assert merged == {"a": {"b": {"c": 2}}}

    # A remove for an entity that is not in the base is an error,
    # not a silently added ghost entity
    with raises(RuntimeError):
        dict_deep_merge(
            {"classes": {"A": {}}}, {"classes": {"Ghost": {"diff": "REMOVE"}}}
        )
    with raises(RuntimeError):
        dict_deep_merge(
            {"classes": {"A": {}}},
            {"classes": {"Ghost": {"diff": "REMOVE"}}},
            allow_add=False,
        )


def test_indent_code():
    code = dedent("""
    def foo():
        pass
    """)
    assert indent_code(code) == "    def foo():\n        pass\n"
    assert indent_code(code, 2) == "  def foo():\n      pass\n"


def test_format_code_error():
    bad_code = dedent("""
    def foo():
        x = 1
     y = 2
    """)
    with raises(FormatError):
        format_code(bad_code)


def test_print_and_print_to_file():
    log = io.StringIO()
    with PrintToFile(log):
        codegen_utils.print("hello", "world")
        codegen_utils.print("")
        codegen_utils.print("# this is a comment-like line")
        capture = log.getvalue()

    # Lines that are not comment-ish get a star prefix
    assert "* hello world\n" in capture
    assert "* \n" in capture
    assert "# this is a comment-like line\n" in capture


if __name__ == "__main__":
    for func in list(globals().values()):
        if callable(func) and func.__name__.startswith("test_"):
            print(f"Running {func.__name__} ...")
            func()
    print("Done")

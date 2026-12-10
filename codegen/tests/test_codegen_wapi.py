"""Test the wapi format for API definitions (codegen_defs.py):
the wapi_to_structure() parser and structure_to_wapi() writer.
"""

import codegen_utils
import tomllib
from codegen_defs import (
    check_definition_structure,
    prepare_structure_for_wapi,
    read_definition_file,
    structure_to_wapi,
    structure_to_toml,
    wapi_to_structure,
    write_definition_file,
)

from pytest import raises


def make_structure():
    """A structure that covers all features of the wapi format."""
    return {
        "meta": {
            "description": "A test structure.",
            "notes": "Covers all sections.",
        },
        "flags": {
            "Fruit": {
                "doc": "Fruit flags.",
                "fields": {
                    "APPLE": {"value": 1, "doc": "an apple"},
                    "PEAR": {"value": 2},
                },
            }
        },
        "enums": {
            "Color": {
                "fields": {
                    "red": {"doc": "the color red"},
                    "green": {},
                },
            }
        },
        "structs": {
            "FruitBasket": {
                "doc": "A basket of fruit.\n\nMulti-line doc!",
                "fields": {
                    "label": {"type": "str", "default": '""', "doc": "the label"},
                    "count": {"type": "int", "default": "3"},
                    "fruits": {"type": "list[enums.Fruit]", "default": "None"},
                },
            }
        },
        "classes": {
            "Eater": {
                "doc": "Eats fruit.",
                "bases": ["GPUObjectBase"],
                "properties": {
                    "belly": {"type": "int", "doc": "how full the belly is"},
                },
                "methods": {
                    "eat_async": {
                        "doc": "Eat some fruit.",
                        "returns": {"type": "GPUPromise[FruitBasket]"},
                        "args": {
                            "fruit": {"type": "Fruit", "doc": "the fruit to eat"},
                            "count": {
                                "type": "int",
                                "default": "1",
                                "doc": "how many to eat",
                            },
                            "label": {"type": "str", "default": '""'},
                        },
                    },
                    "digest": {"doc": "Digest."},
                },
            },
            "Ghost": {"diff": "REMOVE"},
        },
    }


def make_structure_text():
    return dedent(
        """
        # A test structure.
        #
        # Covers all sections.

        # ==== flags =======================================================================================
        # ==================================================================================================

        flag Fruit  # Fruit flags.
            field APPLE = 1  # an apple
            field PEAR = 2

        # ==== enums =======================================================================================
        # ==================================================================================================

        enum Color
            field red  # the color red
            field green

        # ==== structs =====================================================================================
        # ==================================================================================================

        struct FruitBasket
            # A basket of fruit.
            #
            # Multi-line doc!
            field label of str default ""  # the label
            field count of int default 3
            field fruits of list[enums.Fruit] default None

        # ==== classes =====================================================================================
        # ==================================================================================================

        class Eater(GPUObjectBase)
            # Eats fruit.

            property belly of int  # how full the belly is

            method eat_async of GPUPromise[FruitBasket]
                # Eat some fruit.
                arg fruit of Fruit  # the fruit to eat
                arg count of int default 1  # how many to eat
                arg label of str default ""

            method digest
                # Digest.

        delete class Ghost
        """
    )


def test_parse():
    structure = wapi_to_structure(make_structure_text())
    check_definition_structure(structure)
    assert structure == make_structure()


def test_write():
    text = structure_to_wapi(make_structure())
    assert text == make_structure_text()


def test_roundtrip_synthetic():
    structure = make_structure()
    text = structure_to_wapi(structure)
    structure2 = wapi_to_structure(text)
    assert structure2 == structure


def test_indentation_is_optional():
    # Indentation is only cosmetic: removing it does not change the parse result.
    text1 = make_structure_text()
    text2 = "\n".join(line.lstrip() for line in text1.splitlines()) + "\n"
    assert wapi_to_structure(text2) == wapi_to_structure(text1)


def test_delete_at_every_level():
    text = dedent(
        """
        delete flag Foo
        delete enum Bar
        delete struct Qux
        delete class Baz

        flag SomeFlag
            delete field AAA

        enum SomeEnum
            delete field bbb

        struct SomeStruct
            delete field ccc

        class SomeClass
            delete property ppp
            delete method mmm
            method mmm2 of int
                delete arg aaa
        """
    )
    structure = wapi_to_structure(text)
    assert structure["flags"]["Foo"] == {"diff": "REMOVE"}
    assert structure["enums"]["Bar"] == {"diff": "REMOVE"}
    assert structure["structs"]["Qux"] == {"diff": "REMOVE"}
    assert structure["classes"]["Baz"] == {"diff": "REMOVE"}
    assert structure["flags"]["SomeFlag"]["fields"]["AAA"] == {"diff": "REMOVE"}
    assert structure["enums"]["SomeEnum"]["fields"]["bbb"] == {"diff": "REMOVE"}
    assert structure["structs"]["SomeStruct"]["fields"]["ccc"] == {"diff": "REMOVE"}
    assert structure["classes"]["SomeClass"]["properties"]["ppp"] == {"diff": "REMOVE"}
    assert structure["classes"]["SomeClass"]["methods"]["mmm"] == {"diff": "REMOVE"}
    assert structure["classes"]["SomeClass"]["methods"]["mmm2"]["args"]["aaa"] == {
        "diff": "REMOVE"
    }


def test_docs_trailing_block_and_meta():
    # A doc can be a trailing comment, comment lines below the element,
    # or both - and is preserved verbatim (multi-line, blank lines and all).
    text = dedent(
        """
        # One-line description.

        flag SomeFlag
            field MAP_READ = 1  # first line of the doc
            # second line of the doc

            field MAP_WRITE = 2
        """
    )
    structure = wapi_to_structure(text)
    doc = structure["flags"]["SomeFlag"]["fields"]["MAP_READ"]["doc"]
    assert doc == "first line of the doc\nsecond line of the doc"
    assert "doc" not in structure["flags"]["SomeFlag"]["fields"]["MAP_WRITE"]
    assert structure["meta"] == {"description": "One-line description.", "notes": ""}


def test_defaults_and_nodefault():
    # No "default <x>" or "nodefault" tail means no default key -
    # "default 3" sets the default, "nodefault" means an explicitly empty
    # default ("no default", removing one that a base definition may have
    # defined). Whitespace around the value is stripped.
    text = dedent(
        """
        struct S
            field a of int
            field b of int default 3
            field c of str default ""
            field d of int nodefault
            field e of int nodefault  # also when followed by a doc

        class C
            method m of int
                arg x of int
                arg y of int default 3
                arg z of str default ""
                arg p of int nodefault
                arg q of int nodefault  # removes the default of the base definition
        """
    )
    structure = wapi_to_structure(text)
    fields = structure["structs"]["S"]["fields"]
    assert "default" not in fields["a"]
    assert fields["b"]["default"] == "3"
    assert fields["c"]["default"] == '""'
    assert fields["d"] == {"type": "int", "default": ""}
    assert fields["e"] == {
        "type": "int",
        "default": "",
        "doc": "also when followed by a doc",
    }
    args = structure["classes"]["C"]["methods"]["m"]["args"]
    assert "default" not in args["x"]
    assert args["y"]["default"] == "3"
    assert args["z"]["default"] == '""'
    assert args["p"] == {"type": "int", "default": ""}
    assert args["q"] == {
        "type": "int",
        "default": "",
        "doc": "removes the default of the base definition",
    }


def test_default_without_type():
    # In a diff, the type can be omitted so just a default (or nodefault)
    # can be specified.
    text = dedent(
        """
        struct S
            field a default 7
            field b nodefault

        class C
            method m
                arg x default 7
                arg y nodefault
        """
    )
    structure = wapi_to_structure(text)
    assert structure["structs"]["S"]["fields"]["a"] == {"default": "7"}
    assert structure["structs"]["S"]["fields"]["b"] == {"default": ""}
    assert structure["classes"]["C"]["methods"]["m"]["args"]["x"] == {"default": "7"}
    assert structure["classes"]["C"]["methods"]["m"]["args"]["y"] == {"default": ""}


def test_default_parse_errors():
    text = "class C\n    method m\n        arg x of int default"
    with raises(RuntimeError, match="Expected a value after 'default'"):
        wapi_to_structure(text)
    text = "class C\n    method m\n        arg x nodefault of int"
    with raises(RuntimeError, match="Invalid tail"):
        wapi_to_structure(text)


def test_empty_default_roundtrip():
    # An empty default survives a structure -> wapi -> structure roundtrip,
    # written as "nodefault".
    structure = make_structure()
    structure["classes"]["Eater"]["methods"]["eat_async"]["args"]["count"][
        "default"
    ] = ""
    text = structure_to_wapi(structure)
    assert "arg count of int nodefault" in text
    assert wapi_to_structure(text) == structure


def test_parse_errors():
    text = "method foo of int"
    with raises(RuntimeError, match="outside of a class"):
        wapi_to_structure(text)
    text = "class C\n    arg x of int"
    with raises(RuntimeError, match="outside of a method"):
        wapi_to_structure(text)
    text = "field a = 1"
    with raises(RuntimeError, match="outside of a flag/enum/struct"):
        wapi_to_structure(text)
    text = "module foo"
    with raises(RuntimeError, match="Unknown keyword"):
        wapi_to_structure(text)
    text = "flag Foo bar"
    with raises(RuntimeError, match="Nothing expected"):
        wapi_to_structure(text)
    text = "class Foo of Bar"
    with raises(RuntimeError, match="Invalid class name"):
        wapi_to_structure(text)
    text = "class Foo(base1, base2"
    with raises(RuntimeError, match="Expected '\\(<bases>\\)'"):
        wapi_to_structure(text)
    text = "delete class Foo(Bar)"
    with raises(RuntimeError, match="Nothing expected after delete"):
        wapi_to_structure(text)


def test_prepare_structure_for_wapi():
    structure = {
        "meta": {
            "filename": "test.toml",
            "description": "A test structure.",
            "notes": "",
        },
        "enums": {
            "Color": {
                "fields": {"red": {"value": "red", "doc": ""}},
            }
        },
        "classes": {
            "Eater": {
                "bases": [],
                "methods": {
                    "eat": {
                        "doc": "Eat some fruit.",
                        "returns": {"type": "None", "doc": "A fruit."},
                        "args": {"fruit": {"type": "Fruit", "default": ""}},
                    },
                    "sniff": {
                        "returns": {"doc": "Nothing."},
                        "args": {},
                    },
                    "burp": {"diff": "REMOVE", "doc": "gone"},
                },
            }
        },
    }
    prepared = prepare_structure_for_wapi(structure)
    assert prepared == {
        "meta": {"description": "A test structure.", "notes": ""},
        "enums": {"Color": {"fields": {"red": {}}}},
        "classes": {
            "Eater": {
                "methods": {
                    "eat": {
                        "doc": "Eat some fruit.\n\nReturns: A fruit.",
                        "returns": {"type": "None"},
                        "args": {"fruit": {"type": "Fruit", "default": ""}},
                    },
                    "sniff": {"doc": "Returns: Nothing."},
                    "burp": {"diff": "REMOVE"},
                }
            }
        },
    }
    # The original is not modified
    assert structure["classes"]["Eater"]["methods"]["burp"]["doc"] == "gone"


def test_roundtrip_real_files():
    # Every definition file survives a toml -> text -> structure roundtrip
    # (after preparing it for the wapi format).
    for fname in [
        "diff_backend_pyodide.toml",
        "diff_backend_wgpu_native.toml",
        "diff_base.toml",
        "diff_docs.toml",
        "webgpu.toml",
        "wgpu_api.toml",
    ]:
        structure = prepare_structure_for_wapi(read_definition_file(fname))
        text = structure_to_wapi(structure)
        structure2 = wapi_to_structure(text)
        assert structure2 == structure, f"roundtrip failed for {fname}"
        check_definition_structure(structure2)


def test_api_files_up_to_date():
    # The .wapi files in the definitions dir are the text-format equivalents
    # of their .toml counterparts, and are valid definition files.
    for fname in [
        "diff_backend_pyodide",
        "diff_backend_wgpu_native",
        "diff_base",
        "diff_docs",
    ]:
        structure = prepare_structure_for_wapi(read_definition_file(fname + ".toml"))
        structure2 = read_definition_file(fname + ".wapi")
        assert structure2 == structure, f"{fname}.wapi is not up to date"


def test_api_toml_equivalence():
    # Converting the .wapi files back to toml reproduces the exact same
    # structure: the wapi format neither loses nor adds information.
    for fname in [
        "diff_backend_pyodide",
        "diff_backend_wgpu_native",
        "diff_base",
        "diff_docs",
    ]:
        structure = read_definition_file(fname + ".wapi")
        toml_text = structure_to_toml(structure)
        assert tomllib.loads(toml_text) == structure, fname


def test_write_definition_file_api(monkeypatch):
    # The .wapi extension is dispatched to the wapi format.
    written = {}

    def mock_write_file(text, filename):
        written[filename] = text

    monkeypatch.setattr(codegen_utils, "_write_file", mock_write_file)
    structure = prepare_structure_for_wapi(read_definition_file("diff_base.toml"))
    write_definition_file(structure, "diff_base.wapi")
    ((filename, text),) = written.items()
    assert str(filename).endswith("diff_base.wapi")
    assert text == structure_to_wapi(structure)
    assert wapi_to_structure(text) == structure


def dedent(text):
    """Dedent a triple-quoted block whose lines are indented by 8 spaces."""
    return text.replace("\n        ", "\n").lstrip("\n")


if __name__ == "__main__":
    import pytest

    pytest.main([__file__])

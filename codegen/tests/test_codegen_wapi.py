"""Test the wapi format for API definitions (codegen_defs.py):
the wapi_to_structure() parser and structure_to_wapi() writer.
"""

import codegen_utils
import json
import re
from codegen_defs import (
    check_definition_structure,
    complete_structure,
    prepare_structure_for_wapi,
    read_definition_file,
    structure_to_json,
    structure_to_wapi,
    wapi_to_structure,
    write_definition_file,
)
from codegen_utils import read_file

from pytest import raises


def make_structure():
    """A structure that covers all features of the wapi format."""
    return {
        "meta": {
            "description": "A test structure.\n\nCovers all sections.",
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
                    "red": {"value": "red", "doc": "the color red"},
                    "green": {"value": "green"},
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
                        "return_type": "GPUPromise[FruitBasket]",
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
        # test.wapi
        #
        # A test structure.
        #
        # Covers all sections.
        #
        # See README.md for syntax details.

        # ==== flags =======================================================================================
        # ==================================================================================================

        flag Fruit  # Fruit flags.
            field APPLE = 1  # an apple
            field PEAR = 2

        # ==== enums =======================================================================================
        # ==================================================================================================

        enum Color
            field red = red  # the color red
            field green = green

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

        remove class Ghost
        """
    )


def test_parse():
    structure = wapi_to_structure(make_structure_text(), "test.wapi")
    check_definition_structure(structure)
    assert structure == make_structure()


def test_write():
    text = structure_to_wapi(make_structure(), "test.wapi")
    assert text == make_structure_text()


def test_roundtrip_synthetic():
    structure = make_structure()
    text = structure_to_wapi(structure, "test.wapi")
    structure2 = wapi_to_structure(text, "test.wapi")
    assert structure2 == structure


def test_indentation_is_optional():
    # Indentation is only cosmetic: removing it does not change the parse result.
    text1 = make_structure_text()
    text2 = "\n".join(line.lstrip() for line in text1.splitlines()) + "\n"
    assert wapi_to_structure(text2) == wapi_to_structure(text1)


def test_delete_at_every_level():
    text = dedent(
        """
        remove flag Foo
        remove enum Bar
        remove struct Qux
        remove class Baz

        flag SomeFlag
            remove field AAA

        enum SomeEnum
            remove field bbb

        struct SomeStruct
            remove field ccc

        class SomeClass
            remove property ppp
            remove method mmm
            method mmm2 of int
                remove arg aaa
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
    # The meta block starts with the filename, and is validated when the
    # expected fname is given.
    text = dedent(
        """
        # test.wapi
        #
        # One-line description.

        flag SomeFlag
            field MAP_READ = 1  # first line of the doc
            # second line of the doc

            field MAP_WRITE = 2
        """
    )
    structure = wapi_to_structure(text, "test.wapi")
    doc = structure["flags"]["SomeFlag"]["fields"]["MAP_READ"]["doc"]
    assert doc == "first line of the doc\nsecond line of the doc"
    assert "doc" not in structure["flags"]["SomeFlag"]["fields"]["MAP_WRITE"]
    assert structure["meta"] == {"description": "One-line description."}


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
    text = structure_to_wapi(structure, "test.wapi")
    assert "arg count of int nodefault" in text
    assert wapi_to_structure(text, "test.wapi") == structure


def test_filename_validation():
    # The first line must mention the expected filename.
    text = "# wrong.wapi\n#\n# Description.\n\nflag SomeFlag\n"
    with raises(RuntimeError, match="first line must be"):
        wapi_to_structure(text, "test.wapi")
    # Also when there are no comments at all
    text = "flag SomeFlag\n"
    with raises(RuntimeError, match="as the first line"):
        wapi_to_structure(text, "test.wapi")


def test_redeclare_merges():
    # An entity can be declared in multiple pieces, which are merged.
    text = dedent(
        """
        class C
            method m of int
                arg a of int

        class C
            method m
                arg b of int default 3

        flag F
            field A = 1

        flag F
            field B = 2

        class D
            method m of int  # old doc

        class D
            method m  # new doc
                arg a of int
        """
    )
    structure = wapi_to_structure(text)
    assert structure["classes"]["C"]["methods"]["m"] == {
        "return_type": "int",
        "args": {"a": {"type": "int"}, "b": {"type": "int", "default": "3"}},
    }
    assert structure["flags"]["F"]["fields"] == {"A": {"value": 1}, "B": {"value": 2}}
    # The doc of a re-declared entity is replaced, not appended
    m = structure["classes"]["D"]["methods"]["m"]
    assert m["doc"] == "new doc"
    assert m["return_type"] == "int"


def test_banner_comment_is_label():
    # A banner-style comment is ignored (usable as a label), while an
    # ordinary comment is a doc of the preceding element.
    text = dedent(
        """
        # ---- a label
        flag F
            field A = 1
            # a doc
        # ---- another label
        enum E
            field X = x
        """
    )
    structure = wapi_to_structure(text)
    assert structure["flags"]["F"] == {"fields": {"A": {"value": 1, "doc": "a doc"}}}
    assert "doc" not in structure["enums"]["E"]


def test_readme_example():
    # The wapi example in the README covers every kind of element, and is
    # validated here, so that the docs cannot drift from the implementation.
    src = open("codegen/README.md").read()
    block = re.search(r"```wapi\n(.*?)```", src, re.DOTALL).group(1)
    s = wapi_to_structure(block)
    check_definition_structure(s)

    # Removing an entity of each kind
    assert s["flags"]["SomeOldFlag"] == {"diff": "REMOVE"}
    assert s["enums"]["SomeOldEnum"] == {"diff": "REMOVE"}
    assert s["structs"]["SomeOldStruct"] == {"diff": "REMOVE"}
    assert s["classes"]["SomeOldClass"] == {"diff": "REMOVE"}
    # Removing part of an entity
    assert s["flags"]["SomeFlag"]["fields"]["OLD_FIELD"] == {"diff": "REMOVE"}
    assert s["enums"]["SomeEnum"]["fields"]["old_field"] == {"diff": "REMOVE"}
    assert s["structs"]["SomeStruct"]["fields"]["old_field"] == {"diff": "REMOVE"}
    cls = s["classes"]["GPUSomeClass"]
    assert cls["properties"]["some_old_prop"] == {"diff": "REMOVE"}
    assert cls["methods"]["some_other_method"] == {"diff": "REMOVE"}
    assert cls["methods"]["some_yet_other_method"]["args"]["old_arg"] == {
        "diff": "REMOVE"
    }
    # Adding a flag, an enum, and a struct
    assert s["flags"]["SomeFlag"]["fields"]["MAP_READ"] == {
        "value": 1,
        "doc": "docs can be a trailing comment",
    }
    assert s["enums"]["SomeEnum"]["fields"]["low_power"] == {"value": "low-power"}
    fields = s["structs"]["SomeStruct"]["fields"]
    assert fields["power_preference"] == {
        "type": "enums.PowerPreference | None",
        "default": "None",
    }
    assert fields["count"] == {"type": "int", "default": "5"}  # changed below
    assert fields["name"] == {"type": "str", "default": ""}  # nodefault
    # Adding a class (with bases), a property, and a method
    assert cls["bases"] == ["GPUObjectBase"]
    assert cls["doc"] == "The class doc, one comment line per line of doc."
    assert cls["properties"]["some_prop"] == {"type": "int", "doc": "the property doc"}
    method = cls["methods"]["some_method"]
    assert method["return_type"] == "str"
    assert method["doc"] == "The method doc, one comment line per line of doc."
    assert method["args"]["new_arg_ext"] == {"type": "bool", "default": "False"}
    assert method["args"]["arg1"] == {
        "type": "int",
        "default": "",  # nodefault, changed below
        "doc": "nodefault removes a previously defined default",
    }


def test_meta_readme_ref():
    # The metadata is limited to the description; the reference to the
    # README is omitted from it when reading, and added back (after a
    # blank comment line) when writing.
    text = dedent(
        """
        # test.wapi
        #
        # A description.
        #
        # See README.md for syntax details.

        flag F
            field A = 1
        """
    )
    structure = wapi_to_structure(text, "test.wapi")
    assert structure["meta"] == {"description": "A description."}

    text2 = structure_to_wapi(structure, "test.wapi")
    head = text2.split("\n\n")[0]
    assert (
        head
        == dedent(
            """
        # test.wapi
        #
        # A description.
        #
        # See README.md for syntax details.
        """
        ).strip()
    )
    assert wapi_to_structure(text2, "test.wapi")["meta"] == {
        "description": "A description."
    }


def test_review_fixes():
    # An empty description roundtrips
    s = {
        "meta": {"description": ""},
        "flags": {"F": {"fields": {"A": {"value": 1}}}},
    }
    assert wapi_to_structure(structure_to_wapi(s, "test.wapi"), "test.wapi") == s

    # Doc lines that look like a banner are escaped by the writer
    s = {
        "meta": {"description": ""},
        "flags": {"F": {"doc": "Line1\n--force flag info\nLine3"}},
    }
    assert wapi_to_structure(structure_to_wapi(s, "test.wapi"), "test.wapi") == s

    # The doc of a removed entity is written and parsed back
    s = {
        "meta": {"description": ""},
        "flags": {"F": {"diff": "REMOVE", "doc": "reason: deprecated"}},
    }
    assert wapi_to_structure(structure_to_wapi(s, "test.wapi"), "test.wapi") == s

    # prepare() works on a completed structure that has removed entities
    s = complete_structure({"classes": {"C": {"diff": "REMOVE"}}})
    assert prepare_structure_for_wapi(s)["classes"]["C"] == {"diff": "REMOVE"}

    # Garbage that used to be accepted silently is now an error
    for text in [
        "remove flag F\n\nflag F\n    field A = 1\n",  # re-declare after remove
        "class C\n    property belly int\n",  # missing "of"
        "class C\n    method m of int default nodefault\n",  # bad tail
        "class C\n    method m of of int\n",  # double "of"
        "flag F\n    field a-b = 1\n",  # invalid field name
        "class C\n    method m\n        arg x of int default 3 default 4\n",
    ]:
        with raises(RuntimeError):
            wapi_to_structure(text)


def test_parse_errors():
    text = "method foo of int"
    with raises(RuntimeError, match="outside of a class"):
        wapi_to_structure(text)
    text = "class C\n    arg x of int"
    with raises(RuntimeError, match="outside of a method"):
        wapi_to_structure(text)
    text = "enum E\n    field x of int"
    with raises(RuntimeError, match="Expected '= <value>' after enum field"):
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
    text = "remove class Foo(Bar)"
    with raises(RuntimeError, match="Nothing expected after remove"):
        wapi_to_structure(text)


def test_prepare_structure_for_wapi():
    structure = {
        "meta": {
            "filename": "test.wapi",
            "description": "A test structure.",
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
                        "return_type": "None",
                        "args": {"fruit": {"type": "Fruit", "default": ""}},
                    },
                    "sniff": {
                        "doc": "",
                        "return_type": "None",
                        "args": {},
                    },
                    "burp": {"diff": "REMOVE", "doc": "gone"},
                },
            }
        },
    }
    prepared = prepare_structure_for_wapi(structure)
    assert prepared == {
        "meta": {"description": "A test structure."},
        "enums": {"Color": {"fields": {"red": {"value": "red"}}}},
        "classes": {
            "Eater": {
                "methods": {
                    "eat": {
                        "doc": "Eat some fruit.",
                        "return_type": "None",
                        "args": {"fruit": {"type": "Fruit", "default": ""}},
                    },
                    "sniff": {"return_type": "None"},
                    "burp": {"diff": "REMOVE", "doc": "gone"},
                }
            }
        },
    }
    # The original is not modified
    assert structure["classes"]["Eater"]["methods"]["burp"]["doc"] == "gone"


_definition_files = [
    "diff_backend_pyodide.wapi",
    "diff_backend_wgpu_native.wapi",
    "diff_base.wapi",
    "diff_docs.wapi",
    "webgpu.wapi",
    "wgpu_api.wapi",
]


def test_roundtrip_real_files():
    # Every definition file survives a structure -> wapi -> structure
    # roundtrip (after preparing it for the wapi format).
    for fname in _definition_files:
        structure = prepare_structure_for_wapi(read_definition_file(fname))
        text = structure_to_wapi(structure, fname)
        structure2 = wapi_to_structure(text, fname)
        assert structure2 == structure, f"roundtrip failed for {fname}"
        check_definition_structure(structure2)


def test_wapi_files_are_formatted():
    # The definition files are written in the canonical wapi formatting:
    # reading and re-writing them is a no-op (this is what format_defs does).
    for fname in _definition_files:
        structure = read_definition_file(fname)
        text = read_file("codegen", "definitions", fname)
        assert structure_to_wapi(structure, fname) == text, f"{fname} is not formatted"


def test_api_json_equivalence():
    # Converting the .wapi files back to json reproduces the exact same
    # structure: the wapi format neither loses nor adds information.
    for fname in _definition_files:
        structure = read_definition_file(fname)
        json_text = structure_to_json(structure)
        assert json.loads(json_text) == structure, fname


def test_write_definition_file_api(monkeypatch):
    # The .wapi extension is dispatched to the wapi format.
    written = {}

    def mock_write_file(text, filename):
        written[filename] = text

    monkeypatch.setattr(codegen_utils, "_write_file", mock_write_file)
    structure = prepare_structure_for_wapi(read_definition_file("diff_base.wapi"))
    write_definition_file(structure, "diff_base.wapi")
    ((filename, text),) = written.items()
    assert str(filename).endswith("diff_base.wapi")
    assert text == structure_to_wapi(structure, "diff_base.wapi")
    assert wapi_to_structure(text, "diff_base.wapi") == structure


def dedent(text):
    """Dedent a triple-quoted block whose lines are indented by 8 spaces."""
    return text.replace("\n        ", "\n").lstrip("\n")


if __name__ == "__main__":
    import pytest

    pytest.main([__file__])

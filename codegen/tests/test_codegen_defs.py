"""Test the definition file reading/writing/checking,
and the json converter in codegen_defs.py.
"""

import json

import codegen_utils
from codegen_defs import (
    check_definition_structure,
    complete_structure,
    enum_name_to_value,
    prepare_structure_for_wapi,
    read_definition_file,
    structure_to_json,
    wapi_to_structure,
    write_definition_file,
)

from pytest import raises


def make_structure():
    return {
        "meta": {
            "filename": "test.wapi",
            "description": "A test structure.",
            "notes": "Covers all sections.",
        },
        "flags": {
            "Fruit": {
                "doc": "Fruit flags.\n\nMultiline doc!",
                "fields": {
                    "APPLE": {"value": 1, "doc": "an apple"},
                    "PEAR": {"value": 2, "doc": "a pear"},
                },
            }
        },
        "enums": {
            "Color": {
                "doc": "A color.",
                "fields": {
                    "red": {"value": "red", "doc": "the color red"},
                    "dark_green": {"value": "dark-green", "doc": "a dark green"},
                },
            }
        },
        "structs": {
            "Point": {
                "doc": "A point.",
                "fields": {
                    "x": {"type": "int", "default": "0", "doc": ""},
                    "label": {"type": "str", "default": "", "doc": ""},
                },
            }
        },
        "classes": {
            "Spam": {
                "doc": "Doc for class Spam.",
                "bases": ["Eggs"],
                "properties": {"size": {"type": "int", "doc": "size doc"}},
                "methods": {
                    "cook": {
                        "doc": "cook doc",
                        "returns": {"type": "int", "doc": ""},
                        "args": {
                            "temp": {"type": "int", "default": "100", "doc": ""},
                            "keep": {"type": "bool", "default": "", "diff": "REMOVE"},
                        },
                    },
                    "d1_foo": {"doc": "", "returns": {"type": "None"}, "args": {}},
                },
            }
        },
    }


def test_enum_name_to_value():
    assert enum_name_to_value("low_power") == "low-power"
    assert enum_name_to_value("bgra8unorm") == "bgra8unorm"
    assert enum_name_to_value("texture_dimension_d1") == "texture-dimension-1d"
    assert enum_name_to_value("point_d3") == "point-3d"
    assert enum_name_to_value("d2") == "2d"


def test_read_definition_file():
    # Reading a wapi file, also runs check_definition_structure()
    s = read_definition_file("diff_base.wapi")
    assert "meta" in s
    assert "classes" in s

    # Reading a json file, checks the filename in the meta
    s = read_definition_file("wgpu_api.json")
    assert s["meta"]["filename"] == "wgpu_api.json"

    # Invalid extension
    with raises(RuntimeError):
        read_definition_file("webgpu.idl")


def test_write_definition_file(monkeypatch):
    structure = make_structure()

    written = {}

    def mock_write_file(text, filename):
        written[str(filename)] = text

    monkeypatch.setattr(codegen_utils, "_write_file", mock_write_file)

    # The wapi version parses back to the same structure (after preparing
    # it for the wapi format, e.g. dropping the meta filename)
    write_definition_file(structure, "test.wapi")
    s2 = wapi_to_structure(written.popitem()[1])
    expected = prepare_structure_for_wapi(structure)
    check_definition_structure(s2)
    assert s2 == expected

    # The json version parses back to the same structure too. Note that
    # the meta has the json filename
    structure = make_structure()
    expected2 = make_structure()
    expected2["meta"]["filename"] = "test.json"
    write_definition_file(structure, "test.json")
    s3 = json.loads(written.popitem()[1])
    assert s3 == expected2

    # An unknown section is an error
    structure = make_structure()
    structure["bogus"] = {}
    with raises(RuntimeError):
        write_definition_file(structure, "test.wapi")

    # An invalid extension is an error
    with raises(RuntimeError):
        write_definition_file(make_structure(), "test.txt")


def test_check_definition_structure():
    # A valid structure passes
    check_definition_structure(make_structure())

    # An unknown section
    with raises(AssertionError):
        check_definition_structure({"bogus": {}})

    # Meta with an unknown key, or a non-str value
    with raises(AssertionError):
        check_definition_structure({"meta": {"bogus": "x"}})
    with raises(AssertionError):
        check_definition_structure({"meta": {"notes": 3}})

    # Flags: bad name, bad attr, bad field name, bad field key
    with raises(AssertionError):
        check_definition_structure({"flags": {"Bad_Name": {}}})
    with raises(RuntimeError):
        check_definition_structure({"flags": {"F": {"bogus": 1}}})
    with raises(AssertionError):
        check_definition_structure({"flags": {"F": {"fields": {"lower": {}}}}})
    with raises(RuntimeError):
        check_definition_structure({"flags": {"F": {"fields": {"A": {"bogus": 1}}}}})
    with raises(AssertionError):
        check_definition_structure({"flags": {"F": {"diff": "bogus"}}})

    # Enums: bad name, bad attr, bad field name, mismatching value, bad key
    with raises(AssertionError):
        check_definition_structure({"enums": {"Bad_Name": {}}})
    with raises(RuntimeError):
        check_definition_structure({"enums": {"E": {"bogus": 1}}})
    with raises(AssertionError):
        check_definition_structure({"enums": {"E": {"fields": {"UPPER": {}}}}})
    with raises(AssertionError):
        check_definition_structure(
            {"enums": {"E": {"fields": {"foo": {"value": "nope"}}}}}
        )
    with raises(RuntimeError):
        check_definition_structure({"enums": {"E": {"fields": {"foo": {"bogus": 1}}}}})

    # Structs: bad name, bad attr, bad field name, bad field key
    with raises(AssertionError):
        check_definition_structure({"structs": {"Bad_Name": {}}})
    with raises(RuntimeError):
        check_definition_structure({"structs": {"St": {"bogus": 1}}})
    with raises(AssertionError):
        check_definition_structure({"structs": {"St": {"fields": {"UPPER": {}}}}})
    with raises(RuntimeError):
        check_definition_structure(
            {"structs": {"St": {"fields": {"foo": {"bogus": 1}}}}}
        )

    # Classes: bad name, bad attr, bad prop, bad method, bad returns, bad arg
    with raises(AssertionError):
        check_definition_structure({"classes": {"Bad_Name": {}}})
    with raises(RuntimeError):
        check_definition_structure({"classes": {"C": {"bogus": 1}}})
    with raises(AssertionError):
        check_definition_structure({"classes": {"C": {"bases": "not-a-list"}}})
    with raises(AssertionError):
        check_definition_structure(
            {"classes": {"C": {"properties": {"UPPER": {"type": "int"}}}}}
        )
    with raises(RuntimeError):
        check_definition_structure(
            {"classes": {"C": {"properties": {"ok": {"bogus": "int"}}}}}
        )
    with raises(AssertionError):
        check_definition_structure(
            {"classes": {"C": {"methods": {"UPPER": {"doc": ""}}}}}
        )
    with raises(RuntimeError):
        check_definition_structure(
            {"classes": {"C": {"methods": {"ok": {"bogus": 1}}}}}
        )
    with raises(RuntimeError):
        check_definition_structure(
            {"classes": {"C": {"methods": {"ok": {"returns": {"bogus": "int"}}}}}}
        )
    with raises(RuntimeError):
        check_definition_structure(
            {"classes": {"C": {"methods": {"ok": {"args": {"x": {"bogus": 1}}}}}}}
        )
    with raises(AssertionError):
        check_definition_structure(
            {"classes": {"C": {"methods": {"ok": {"args": {"X": {"type": "int"}}}}}}}
        )


def test_complete_structure():
    structure = {
        "flags": {"F": {"doc": "A flag.", "fields": {"A": {"value": 1}}}},
        "enums": {"E": {}},
        "structs": {"S": {"fields": {"x": {"type": "int", "default": ""}}}},
        "classes": {
            "C": {
                "doc": "A class.",
                "methods": {"m": {"returns": {"type": "None"}}},
            }
        },
    }
    s = complete_structure(structure)
    assert s["flags"]["F"]["fields"]["A"] == {"value": 1}
    assert s["enums"]["E"]["fields"] == {}
    assert s["structs"]["S"]["fields"]["x"] == {"type": "int", "default": ""}
    assert list(s["classes"]["C"].keys()) == ["doc", "bases", "methods", "properties"]
    assert s["classes"]["C"]["bases"] == []
    assert s["classes"]["C"]["properties"] == {}
    assert list(s["classes"]["C"]["methods"]["m"].keys()) == ["returns", "args"]
    assert s["classes"]["C"]["methods"]["m"]["args"] == {}
    # The original is not modified
    assert "fields" not in structure["enums"]["E"]


def test_structure_to_json():
    # Scalars
    assert structure_to_json(42) == "42"
    assert structure_to_json("spam") == '"spam"'
    assert structure_to_json(None) == "null"
    assert structure_to_json(True) == "true"

    # Small leaf dicts and lists are single-lined
    assert structure_to_json({"a": 1, "b": 2}) == '{ "a": 1, "b": 2 }'
    assert structure_to_json({"a": 1}) == '{ "a": 1 }'
    assert structure_to_json([1, 2, 3]) == "[ 1, 2, 3 ]"
    assert structure_to_json(["a", "b"]) == '[ "a", "b" ]'

    # Empty dicts and lists
    assert structure_to_json({}) == "{  }"
    assert structure_to_json([]) == "[  ]"

    # A dict with a single large value is single-lined
    d = {"key": "x" * 150}
    assert structure_to_json(d) == '{ "key": ' + json.dumps("x" * 150) + " }"

    # A large dict becomes multiline, with indentation
    d = {"key": "x" * 150, "foo": {"bar": 3}}
    text = structure_to_json(d)
    assert text.startswith("{\n")
    assert text.endswith("\n}")
    assert '"foo": { "bar": 3 }' in text
    assert '"key"' in text

    # A list with dicts inside becomes multiline too
    text = structure_to_json([{"a": 1, "big": "y" * 150}])
    assert text.startswith("[\n")
    assert text.endswith("\n]")
    assert '"big"' in text


if __name__ == "__main__":
    for func in list(globals().values()):
        if callable(func) and func.__name__.startswith("test_"):
            print(f"Running {func.__name__} ...")
            func()
    print("Done")

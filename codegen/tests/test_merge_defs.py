"""Test the dropped-content diagnostics and arg checks in merge_defs.py."""

import io

from codegen_utils import PrintToFile
from merge_defs import _check_args, _report_dropped
from pytest import raises


def collect_warnings(diff, base, path="diff", allow_add=False):
    log = io.StringIO()
    with PrintToFile(log):
        _report_dropped(diff, base, path, allow_add)
        # Note: PrintToFile closes the file when the block exits
        lines = [line for line in log.getvalue().splitlines() if "Warning" in line]
    return lines


def test_report_dropped_not_in_base():
    base = {"classes": {"Foo": {"methods": {"bar": {}, "spam": {}}}}}
    diff = {
        "classes": {"Foo": {"methods": {"bar": {"doc": "hi"}, "bogus": {"doc": ""}}}}
    }
    lines = collect_warnings(diff, base)
    assert lines == [
        "* Warning: dropped in the merge, not in base: diff.classes.Foo.methods.bogus"
    ]


def test_report_dropped_when_base_is_not_a_dict():
    base = {"classes": {"Foo": "REMOVE"}}
    diff = {"classes": {"Foo": {"doc": "hi"}}}
    lines = collect_warnings(diff, base)
    assert lines == ["* Warning: dropped in the merge, not in base: diff.classes.Foo"]


def test_report_dropped_allows_add():
    base = {"classes": {"Foo": {"methods": {}}}}
    diff = {"classes": {"Foo": {"methods": {"bar": {"doc": "hi"}}}}}
    assert collect_warnings(diff, base, allow_add=True) == []
    assert collect_warnings(diff, {}, allow_add=True) == []


def test_report_dropped_remove():
    base = {"classes": {"Foo": {}, "Spam": {}}}
    diff = {"classes": {"Foo": "REMOVE", "Bogus": "REMOVE"}}
    lines = collect_warnings(diff, base, allow_add=True)
    assert lines == ["* Warning: REMOVE, but not in base: diff.classes.Bogus"]


def test_report_dropped_nothing_dropped():
    base = {"classes": {"Foo": {"methods": {"bar": {"doc": ""}}}}}
    diff = {"classes": {"Foo": {"methods": {"bar": {"doc": "hi"}}}}}
    assert collect_warnings(diff, base) == []


def make_base():
    return {
        "classes": {
            "Foo": {
                "methods": {
                    "bar": {
                        "args": {
                            "x": {"type": "int", "default": "", "kwonly": False},
                            "y": {"type": "int", "default": "1", "kwonly": True},
                        }
                    },
                }
            }
        }
    }


def test_check_args_positional_arg_added_to_existing_method():
    diff = {
        "classes": {
            "Foo": {"methods": {"bar": {"args": {"z": {"type": "int", "default": ""}}}}}
        }
    }
    with raises(RuntimeError, match="kwonly"):
        _check_args(diff, make_base(), "diff")


def test_check_args_kwonly_arg_added_to_existing_method():
    diff = {
        "classes": {
            "Foo": {
                "methods": {
                    "bar": {
                        "args": {"z": {"type": "int", "default": "", "kwonly": True}}
                    }
                }
            }
        }
    }
    _check_args(diff, make_base(), "diff")


def test_check_args_existing_arg_untouched():
    # Updating docs/type/default of an existing arg is fine
    diff = {
        "classes": {
            "Foo": {
                "methods": {
                    "bar": {"args": {"x": {"doc": "hi", "type": "int", "default": ""}}}
                }
            }
        }
    }
    _check_args(diff, make_base(), "diff")


def test_check_args_flipping_kwonly():
    # Flipping kwonly in either direction changes the signature
    diff = {"classes": {"Foo": {"methods": {"bar": {"args": {"x": {"kwonly": True}}}}}}}
    with raises(RuntimeError, match="kwonly"):
        _check_args(diff, make_base(), "diff")

    diff = {
        "classes": {"Foo": {"methods": {"bar": {"args": {"y": {"kwonly": False}}}}}}
    }
    with raises(RuntimeError, match="kwonly"):
        _check_args(diff, make_base(), "diff")


def test_check_args_new_method_and_new_class():
    # A wholly new method (or class) can define positional args
    diff = {
        "classes": {
            "Foo": {
                "methods": {
                    "new_method": {"args": {"z": {"type": "int", "default": ""}}}
                }
            },
            "NewClass": {
                "methods": {"another": {"args": {"z": {"type": "int", "default": ""}}}}
            },
        }
    }
    _check_args(diff, make_base(), "diff")


def test_check_args_removals_are_skipped():
    diff = {
        "classes": {
            "Foo": "REMOVE",
            "Spam": {
                "methods": {
                    "bar": "REMOVE",
                    "baz": {"args": {"y": "REMOVE"}},
                }
            },
        }
    }
    _check_args(diff, make_base(), "diff")

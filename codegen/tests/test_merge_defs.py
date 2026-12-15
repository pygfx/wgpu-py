"""Test the dropped-content diagnostics in merge_defs.py."""

import io

from codegen_utils import PrintToFile
from merge_defs import _report_dropped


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

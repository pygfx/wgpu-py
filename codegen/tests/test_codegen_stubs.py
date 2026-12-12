import re
import textwrap
from pathlib import Path

import pytest

from codegen_stubs import StubError, structure_to_stub, stub_to_structure


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            """\
            class Old(Struct, Removed): ...
            class Gone(Removed): ...
            """,
            {
                "structs": {"Old": {"diff": "REMOVE"}},
                "classes": {"Gone": {"diff": "REMOVE"}},
            },
        ),
        (
            '''\
            class Usage(Flag):
                """Flags.

                Attributes:
                    READ: Can read.
                    WRITE: Can write,
                        over two lines.
                """

                READ = 1
                OLD: Removed
            ''',
            {
                "flags": {
                    "Usage": {
                        "doc": "Flags.",
                        "fields": {
                            "READ": {"doc": "Can read.", "value": 1},
                            "WRITE": {"doc": "Can write,\nover two lines."},
                            "OLD": {"diff": "REMOVE"},
                        },
                    }
                }
            },
        ),
        (
            '''\
            class Options(Struct):
                """
                Attributes:
                    label: The label.
                """

                count: int = 3
                name: str
                hint: str | None = Keep
                empty = Keep
                old: Removed
            ''',
            {
                "structs": {
                    "Options": {
                        "fields": {
                            "count": {"type": "int", "default": "3"},
                            "name": {"type": "str", "default": ""},
                            "hint": {"type": "str | None"},
                            "empty": {},
                            "old": {"diff": "REMOVE"},
                            "label": {"doc": "The label."},
                        }
                    }
                }
            },
        ),
        (
            '''\
            class GPUThing(dict):
                @property
                def size(self) -> int:
                    """The size."""

                @property
                def lost(self) -> Removed: ...
                def destroy(self) -> Removed: ...
                def present(self) -> None: ...
                def count(self, unchanged) -> int: ...
                def patch(self, extra: int = 0, kept: str = Keep): ...
                def create(self, *, label: str = "", data: bytes) -> int:
                    """Create it.

                    Args:
                        label: The label.
                        data: The data,
                            over two lines.

                    Returns:
                        An int.
                    """
                def document(self, descriptor):
                    """Only docs.

                    Args:
                        descriptor: A descriptor.
                    """
            ''',
            {
                "classes": {
                    "GPUThing": {
                        "bases": ["dict"],
                        "properties": {
                            "size": {"doc": "The size.", "type": "int"},
                            "lost": {"diff": "REMOVE"},
                        },
                        "methods": {
                            "destroy": {"diff": "REMOVE"},
                            "present": {"args": {}, "returns": {"type": "None"}},
                            "count": {"args": {}, "returns": {"type": "int"}},
                            "patch": {
                                "args": {
                                    "extra": {"type": "int", "default": "0"},
                                    "kept": {"type": "str"},
                                }
                            },
                            "create": {
                                "doc": "Create it.",
                                "returns": {"type": "int", "doc": "An int."},
                                "args": {
                                    "label": {
                                        "doc": "The label.",
                                        "type": "str",
                                        "default": '""',
                                    },
                                    "data": {
                                        "doc": "The data,\nover two lines.",
                                        "type": "bytes",
                                        "default": "",
                                    },
                                },
                            },
                            "document": {
                                "doc": "Only docs.",
                                "args": {"descriptor": {"doc": "A descriptor."}},
                            },
                        },
                    }
                }
            },
        ),
        (
            '''\
            class GPUIndented:
                """
                    An indented first line.
                Second line.
                """
            ''',
            {
                "classes": {
                    "GPUIndented": {"doc": "    An indented first line.\nSecond line."}
                }
            },
        ),
        (
            '''\
            class GPUQueue:
                def submit(
                    self,
                    buffers: Sequence[GPUBuffer]
                    | None = None,
                ):
                    """Submit.

                    Args:
                        buffers: The buffers.

                    """
            ''',
            {
                "classes": {
                    "GPUQueue": {
                        "methods": {
                            "submit": {
                                "doc": "Submit.",
                                "args": {
                                    "buffers": {
                                        "doc": "The buffers.",
                                        "type": "Sequence[GPUBuffer] | None",
                                        "default": "None",
                                    }
                                },
                            }
                        }
                    }
                }
            },
        ),
    ],
)
def test_stub_to_structure(source, expected):
    module_doc = '"""Description.\n\nNotes."""\n\n'
    structure = stub_to_structure(module_doc + textwrap.dedent(source), "test.pyi")
    assert structure == {
        "meta": {
            "filename": "test.pyi",
            "description": "Description.",
            "notes": "Notes.",
        },
        **expected,
    }
    written = structure_to_stub(structure, "# test", [])
    assert stub_to_structure(written, "test.pyi") == structure


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("def label(self) -> str: ...\n", "test.pyi:1: only imports and classes"),
        ("class Options(Struct):\n    count = 3\n", "test.pyi:2: a struct field"),
        (
            "class Usage(Flag):\n    READ = '1'\n",
            "test.pyi:2: a flag value must be of type int",
        ),
        ("class GPUThing:\n    count: int\n", "test.pyi:2: a class body holds"),
        (
            "class Options(Struct):\n    hint: str | None = ...\n",
            "test.pyi:2: write Keep, not ..., to keep the default",
        ),
        (
            "class Usage(Flag):\n    READ = ...\n",
            "test.pyi:2: a field value is a literal or Keep",
        ),
        (
            '''\
            class GPUThing:
                def make(self, size):
                    """Make.

                    Args:
                        count: The count.
                    """
            ''',
            "test.pyi:2: Args documents count",
        ),
        (
            '''\
            class GPUThing:
                def make(self, size):
                    """Make.
                    Args:
                        size: The size.
                    """
            ''',
            "test.pyi:2: put a blank line before Args:",
        ),
        (
            "class Old(markers.Removed): ...\n",
            "test.pyi:1: use a marker by its bare name",
        ),
        (
            "from markers import Keep as K\n",
            "test.pyi:1: import markers without renaming them",
        ),
        (
            '''\
            class Options(Struct):
                """C:\\\\temp"""
            ''',
            "test.pyi:2: a docstring cannot",
        ),
        (
            'class Options(Struct):\n    a: "int"\n',
            "test.pyi:2: write a type without quotes",
        ),
        (
            '''\
            class GPUThing:
                def old(self) -> Removed:
                    """Gone."""
            ''',
            "test.pyi:2: a removed method has no docstring",
        ),
        (
            'class Options(Struct):\n    count: int = 3\n    """The count."""\n',
            "test.pyi:3: write a field doc in the class docstring",
        ),
        (
            '''\
            class Options(Struct):
                """
                Attributes:
                    old: Gone.
                """

                old: Removed
            ''',
            "test.pyi:1: Attributes documents old, which is removed",
        ),
        (
            "class Gone(dict, Removed): ...\n",
            "test.pyi:1: a removed class has no other bases",
        ),
        (
            "class Options(Struct):\n    count: int = Removed\n",
            "test.pyi:2: write name: Removed",
        ),
        (
            "class Options(Struct):\n    count: Keep\n",
            "test.pyi:2: Keep keeps a default",
        ),
        (
            '''\
            class GPUThing:
                def make(self, old: Removed):
                    """Make.

                    Args:
                        old: Gone.
                    """
            ''',
            "test.pyi:2: Args documents old, which is removed",
        ),
        (
            "class GPUThing:\n    @property\n    def size(self) -> int: ...\n    def size(self): ...\n",
            "test.pyi:4: size is defined twice",
        ),
        (
            "class GPUThing:\n    @staticmethod\n    def make(): ...\n",
            "test.pyi:3: the only supported decorator",
        ),
    ],
)
def test_stub_errors_name_the_line(source, message):
    with pytest.raises(StubError, match=message):
        stub_to_structure(textwrap.dedent(source), "test.pyi")


def test_readme_examples_round_trip():
    readme = (Path(__file__).parents[1] / "README.md").read_text()
    blocks = re.findall(r"```pyi\n(.*?)```", readme, re.DOTALL)
    sections = [
        section
        for block in blocks
        for section in re.split(r"^# ----.*$", block, flags=re.MULTILINE)
        if section.strip()
    ]
    assert len(sections) > 1
    for section in sections:
        structure = stub_to_structure(section, "README.md")
        written = structure_to_stub(structure, "# README", [])
        assert stub_to_structure(written, "README.md") == structure

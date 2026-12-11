import os

from codegen_utils import print, DEFINITIONS_DIR  # noqa: F401
from codegen_defs import read_definition_file, write_definition_file


def format_defs():
    """Format the static definition files for consistency."""

    files = [
        fname
        for fname in os.listdir(DEFINITIONS_DIR)
        if fname.startswith("diff_") and fname.endswith(".wapi")
    ]
    files.sort()  # deterministic codegen report!
    for fname in files:
        s = read_definition_file(fname)
        write_definition_file(s, fname)


if __name__ == "__main__":
    format_defs()

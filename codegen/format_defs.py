import ast
import itertools
import os
import subprocess
import sys

from codegen_utils import print, read_file, write_file, DEFINITIONS_DIR  # noqa: F401
from codegen_stubs import StubError, stub_to_structure, structure_to_stub


def format_defs():
    """Format the static definition files for consistency."""

    files = [
        fname
        for fname in os.listdir(DEFINITIONS_DIR / "stubs")
        if fname.startswith("diff_")
    ]
    files.sort()  # deterministic codegen report!
    for fname in files:
        source = read_file("codegen", "definitions", "stubs", fname)
        comment = "\n".join(
            itertools.takewhile(lambda line: line.startswith("#"), source.split("\n"))
        )
        imports = [
            ast.get_source_segment(source, node)
            for node in ast.parse(source).body
            if isinstance(node, (ast.Import, ast.ImportFrom))
        ]
        structure = stub_to_structure(source, fname)
        stub = structure_to_stub(structure, comment, imports)
        command = [sys.executable, "-m", "ruff", "format", "--no-cache"]
        command += ["--stdin-filename", fname]
        result = subprocess.run(command, input=stub.encode(), capture_output=True)
        if result.returncode:
            raise RuntimeError(f"ruff could not format {fname}: {result.stderr!r}")
        text = result.stdout.decode()
        try:
            written = stub_to_structure(text, fname)
        except StubError as error:
            raise RuntimeError(
                f"{fname} would not read back after ruff formats it, so it is left unchanged: {error}"
            ) from error
        if written != structure:
            raise RuntimeError(f"{fname} would not read back as the data it holds")
        write_file(text, "codegen", "definitions", "stubs", fname)


if __name__ == "__main__":
    format_defs()

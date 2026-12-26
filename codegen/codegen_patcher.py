import ast
import os
import tempfile
from collections import defaultdict
from functools import cache

from codegen_utils import FormatError, format_code, print, to_runtime_type


def get_signature_and_docstring_from_arg_dict(
    kind: str, name: str, return_type: str, doc: str, args_dict: dict, all_kwonly: bool
) -> tuple[str, str]:
    """Get a function signature plus matching docstrinhg from an arg_dict.
    Uses to generate class methods and structs factory functions.
    """
    assert kind in ("struct", "method")

    sig_indent = "    "
    doc_indent = "        "
    if kind == "struct":
        sig_indent = "    "
        doc_indent = "    "

    # Get list of args for signature
    arg_pieces = []
    if kind == "method":
        arg_pieces.append("self")
    elif kind == "struct":
        arg_pieces.append("cls")

    if all_kwonly:
        arg_pieces.append("*")
    for arg_name, arg_dict in args_dict.items():
        if "*" not in arg_pieces and arg_dict.get("kwonly"):
            arg_pieces.append("*")
        code_type = to_runtime_type(arg_dict["type"])
        if kind == "struct":  # in structs.py we import classes
            code_type = code_type.replace("GPU", "classes.GPU")
        if kind == "method":
            assert "list[" not in code_type, (
                "For method param types, we should use Sequence[..], not list[..]"
            )
        default = arg_dict["default"]
        if default == "[]":
            default = "()"
        elif default == "{}":
            default = "None"  # no mutable defaults
        if default == "None" and "None" not in code_type:
            code_type += " | None"
        arg = f"{arg_name}: {code_type}"
        if default:
            arg += f" = {default}"
        arg_pieces.append(arg)

    # Build signature
    func_name = "__new__" if kind == "struct" else name
    sig_line = f"{sig_indent}def {func_name}({', '.join(arg_pieces)})"
    if func_name != "__init__":
        sig_line += f" -> {return_type}"
    sig_line += ":"

    # Build the docstring
    doc_line = f'{doc_indent}"""'
    for line in doc.strip().splitlines():
        doc_line += line.rstrip() + f"\n{doc_indent}"
    if args_dict:
        doc_line += f"\n{doc_indent}Arguments:\n{doc_indent}"
    for arg_name, arg_dict in args_dict.items():
        arg_type = arg_dict["type"]
        arg_doc = arg_dict.get("doc", None)
        if arg_doc is None:
            arg_doc = ""
            print(f"Missing doc for {arg_name} in {name}.")
        if "\n" in arg_doc:
            # Put it on a single line. First reduce the split to only the newline, than replace that with a space.
            for ws in ("\n    ", "\n    ", "\n  ", "\n ", "    \n", "  \n", " \n"):
                arg_doc = arg_doc.replace(ws, "\n")
            arg_doc = arg_doc.replace("\n", " ").strip()
        arg_default = arg_dict.get("default", "")
        # Auto-mention the default value, so the field doc does not have to.
        # A doc can mention defaults in any other way (e.g. "the default
        # queue"); only an explicit "Defaults to ..." means it's already
        # mentioned.
        if arg_default and "defaults to" not in arg_doc.lower():
            arg_doc += f" Defaults to {arg_default}."
        doc_line += f"    {arg_name} ({arg_type}): {arg_doc}\n{doc_indent}"
    if kind == "struct":
        doc_line += f"\n{doc_indent}"
        doc_line += f"Returns a (subclass of) dict that implements the TypedDict ``types.{name}``.\n{doc_indent}"
    doc_line += '"""'

    return sig_line, doc_line


def detect_implemented_properties_and_methods(code) -> set[str]:
    """Get what properties and method are implemented, so that deriving API's (i.e. backends) don't need to."""
    p = ApiPatcher({}, False)
    p._init(code)
    implemented = set()
    for class_name, i1, i2, i3 in p.iter_classes():
        for prop_name, j1, j2, j3 in p.iter_properties(i1 + 1):
            body = "\n".join(p.lines[j2 : j3 + 1])
            if "NotImplemented" not in body:
                implemented.add(f"{class_name}.{prop_name}")
        for method_name, j1, j2, j3 in p.iter_methods(i1 + 1):
            body = "\n".join(p.lines[j2 : j3 + 1])
            if "NotImplemented" not in body:
                implemented.add(f"{class_name}.{method_name}")
    return implemented


class Patcher:
    """Class to help patch a Python module. Supports iterating (over
    lines, classes, properties, methods), and applying diffs (replace,
    remove, insert).
    """

    def __init__(self, code=None):
        self._init(code)

    def _init(self, code):
        """Subclasses can call this to reset the patcher."""
        self.lines = []
        self._diffs = {}
        self._classes = {}
        if code:
            self.lines = format_code(code, True).splitlines()  # inf line length

    def remove_line(self, i):
        """Remove the line at the given position. There must not have been
        an action on line i.
        """
        assert i not in self._diffs, f"Line {i} already has a diff"
        self._diffs[i] = i, "remove"

    def insert_line(self, i, line):
        """Insert a new line at the given position. It's ok if there
        has already been an insertion on line i, but there must not have been
        any other actions.
        """
        if i in self._diffs and self._diffs[i][1] == "insert":
            cur_line = self._diffs[i][2]
            self._diffs[i] = i, "insert", cur_line + "\n" + line
        else:
            assert i not in self._diffs, f"Line {i} already has a diff"
            self._diffs[i] = i, "insert", line

    def replace_line(self, i, line):
        """Replace the line at the given position with another line.
        There must not have been an action on line i.
        """
        assert i not in self._diffs, f"Line {i} already has a diff"
        self._diffs[i] = i, "replace", line

    def dumps(self, format=True):
        """Return the patched result as a string."""
        lines = self.lines.copy()
        # Apply diff
        diffs = sorted(self._diffs.values())
        for diff in reversed(diffs):
            if diff[1] == "remove":
                lines.pop(diff[0])
            elif diff[1] == "insert":
                lines.insert(diff[0], diff[2])
            elif diff[1] == "replace":
                lines[diff[0]] = diff[2]
            else:  # pragma: no cover
                raise ValueError(f"Unknown diff: {diff}")
        # Format
        text = "\n".join(lines)
        if format:
            try:
                text = format_code(text)
            except FormatError as err:  # pragma: no cover
                # If you get this error, it really helps to load the code
                # in an IDE to see where the error is. Let's help with that ...
                filename = os.path.join(tempfile.gettempdir(), "wgpu_patcher_fail.py")
                with open(filename, "wb") as f:
                    f.write(text.encode())
                err = str(err)
                err = err if len(err) < 78 else err[:77] + "…"
                raise RuntimeError(
                    f"It appears that the patcher has generated invalid Python:"
                    f"\n\n    {err}\n\n"
                    f'Wrote the generated (but unformatted) code to:\n\n  "{filename}"'
                ) from None

        return text

    def iter_lines(self, start_line=0):
        """Generator to iterate over the lines.
        Each iteration yields (line, linenr)
        """
        for i in range(start_line, len(self.lines)):
            line = self.lines[i]
            yield line, i

    def iter_classes(self, start_line=0):
        """Generator to iterate over the classes.
        Each iteration yields (class_name, linenr_start, linenr_end),
        where linenr_end is the last line of code.
        """
        current_class = None
        docstring_state = 0  # 0: wait, 1: ready, 2: inside
        for i in range(start_line, len(self.lines)):
            line = self.lines[i]
            sline = line.rstrip()
            if docstring_state == 1:
                if sline.lstrip().startswith('"""'):
                    docstring_state = 2
                    sline = sline.partition('"""')[2]
                elif sline:
                    docstring_state = 0  # no docstring
            if docstring_state == 2:
                if current_class:
                    current_class[2] = current_class[3] = i + 1
                if '"""' in sline:
                    docstring_state = 0
                continue
            if current_class and sline:
                if sline.startswith("    "):
                    current_class[3] = i
                else:  # code has less indentation -> something new
                    yield current_class
                    current_class = None
            if line.startswith("class "):
                name = line.split(":")[0].split("(")[0].split()[-1]
                current_class = [name, i, i + 1, i + 1]
                docstring_state = 1
        if current_class:
            yield current_class

    def iter_properties(self, start_line=0):
        """Generator to iterate over the properties.
        Each iteration yields (class_name, linenr_first, linenr_code, linenr_last),
        where linenr_first is the line that startswith `def`,
        linenr_code is the first line of code (after the signature and docstring),
        and linenr_last is the last line of code.
        """
        return self._iter_props_and_methods(start_line, True)

    def iter_methods(self, start_line=0):
        """Generator to iterate over the methods.
        Each iteration yields (class_name, linenr_first, linenr_code, linenr_last)
        where linenr_first is the line that startswith `def`,
        linenr_code is the first line of code (after the signature and docstring),
        and linenr_last is the last line of code.
        """
        return self._iter_props_and_methods(start_line, False)

    def _iter_props_and_methods(self, start_line, find_props):
        prop_mark = None
        current_def = None
        docstring_state = 0  # 0: wait, 1: ready, 2: inside
        for i in range(start_line, len(self.lines)):
            line = self.lines[i]
            sline = line.rstrip()
            if docstring_state == 1:
                if sline.lstrip().startswith('"""'):
                    docstring_state = 2
                    sline = sline.partition('"""')[2]
                elif sline:
                    docstring_state = 0  # no docstring
            if docstring_state == 2:
                if current_def:
                    current_def[2] = current_def[3] = i + 1
                if '"""' in sline:
                    docstring_state = 0
                continue
            if current_def and sline:
                if sline.startswith("        "):
                    current_def[3] = i
                else:
                    yield current_def
                    current_def = None
            if sline and not sline.startswith("    "):
                break  # exit class
            if line.startswith(("    def ", "    async def ")):
                name = line.split("(")[0].split()[-1]
                if prop_mark and find_props:
                    current_def = [name, i, i + 1, i + 1]
                elif not prop_mark and not find_props:
                    current_def = [name, i, i + 1, i + 1]
                docstring_state = 1
            if line.startswith("    @property"):
                prop_mark = i
            elif sline and not sline.lstrip().startswith("#"):
                prop_mark = None

        if current_def:
            yield current_def


class CommentRemover(Patcher):
    """A patcher that removes comments that we add in other parsers,
    to prevent accumulating comments.
    """

    def __init__(
        self,
        triggers=("# FIXME: unknown api", "# FIXME: missing check_struct"),
    ):
        super().__init__()
        self.triggers = triggers

    def apply(self, code):
        self._init(code)
        triggers = tuple(t.lower() for t in self.triggers)
        fixme_count = 0
        for line, i in self.iter_lines():
            norm_line = line.lstrip().lower()
            if norm_line.startswith("# fixme"):
                fixme_count += 1
            if norm_line.startswith(triggers):
                self.remove_line(i)
        # Report on the number of found fixme's
        if fixme_count:
            print(f"Found {fixme_count} FIXME's")


class ApiPatcher(Patcher):
    """The patcher to update an API (classes and their props and methods).

    The idea is to walk over all classes, patch it if necessary, then
    walk over each of its properties and methods to patch these too.
    """

    known_external_classes = {"GPUPromise"}

    def __init__(
        self,
        api_dict,
        explode_single_args_that_are_descriptors: bool,
        implemented_on_base_class=None,
        *,
        include_docs=True,
        base_dict=None,
    ):
        super().__init__()
        self.api_dict = api_dict
        self.explode_single_args_that_are_descriptors = (
            explode_single_args_that_are_descriptors
        )
        self.implemented_on_base_class = implemented_on_base_class or set()
        self.include_docs = include_docs
        self.base_dict = base_dict

    def apply(self, code):
        self._init(code)
        self._counts = {"classes": 0, "methods": 0, "properties": 0}
        self.patch_classes()
        stats = ", ".join(f"{self._counts[key]} {key}" for key in self._counts)
        print("Patched " + stats)

    def patch_classes(self):
        seen_classes = set()
        i2 = 0

        # Update existing classes in the Python code
        for class_name, i1, i2, i3 in self.iter_classes():
            seen_classes.add(class_name)
            if class_name in self.known_external_classes:
                pass
            elif self.class_is_known(class_name):
                old_line = self.lines[i1]
                sig_line, doc_line = self.get_class_def(class_name)
                if old_line != sig_line:
                    fixme_line = "# FIXME: was " + old_line.split("class ", 1)[-1]
                    self.replace_line(i1, f"{fixme_line}\n{sig_line}")
                for i in range(i1 + 1, i2):
                    self.remove_line(i)
                if doc_line:
                    self.insert_line(i2, doc_line)
                self.patch_properties(class_name, i2, i3)
                self.patch_methods(class_name, i2, i3)
            else:
                msg = f"unknown api: class {class_name}"
                self.insert_line(i1, "# FIXME: " + msg)
                print("Warning: " + msg)

        # Add missing classes
        lines = []
        for class_name in self.get_class_names():
            if class_name not in seen_classes:
                sig_line, doc_line = self.get_class_def(class_name)
                lines.append("# FIXME: new class to implement")
                lines.append(sig_line)
                if doc_line:
                    lines.append(doc_line)
                more_lines = []
                more_lines += self.get_missing_properties(class_name, set())
                more_lines += self.get_missing_methods(class_name, set())
                lines.extend(more_lines or ["    pass"])
        if lines:
            self.insert_line(i2 + 1, "\n".join(lines))

        self._counts["classes"] += len(seen_classes)

    def patch_properties(self, class_name, i1, i2):
        seen_props = set()
        i2 = 0

        # Update existing properties in Python code
        for prop_name, j1, j2, j3 in self.iter_properties(i1):
            seen_props.add(prop_name)
            if self.prop_is_known(class_name, prop_name):
                old_line = self.lines[j1]
                sig_line, doc_line = self.get_property_def(class_name, prop_name)
                if old_line != sig_line.split("@property\n")[1]:
                    fixme_line = "    # FIXME: was " + old_line.split("def ", 1)[-1]
                    lines = [fixme_line, sig_line]
                    self.replace_line(j1, "\n".join(lines))
                for j in range(j1 + 1, j2):
                    self.remove_line(j)
                if doc_line:
                    self.insert_line(j2, doc_line)
            else:
                msg = f"unknown api: prop {class_name}.{prop_name}"
                self.insert_line(j1, "    # FIXME: " + msg)
                print("Warning: " + msg)

        # Add missing properties for this class
        lines = self.get_missing_properties(class_name, seen_props)
        if lines:
            self.insert_line(i2 + 1, "\n".join(lines))

        self._counts["properties"] += len(seen_props)

    def patch_methods(self, class_name, i1, i2):
        seen_funcs = set()

        # Update existing methods in Python code
        for method_name, j1, j2, j3 in self.iter_methods(i1):
            seen_funcs.add(method_name)
            if self.method_is_known(class_name, method_name):
                old_line = self.lines[j1]
                sig_line, doc_line = self.get_method_def(class_name, method_name)
                if old_line != sig_line:
                    fixme_line = "    # FIXME: was " + old_line.split("def ", 1)[-1]
                    lines = [fixme_line, sig_line]
                    self.replace_line(j1, "\n".join(lines))
                for j in range(j1 + 1, j2):
                    self.remove_line(j)
                if doc_line:
                    self.insert_line(j2, doc_line)
            elif method_name.startswith("_"):
                pass
            else:
                msg = f"unknown api: method {class_name}.{method_name}"
                self.insert_line(j1, "    # FIXME: " + msg)
                print("Warning: " + msg)

        # Add missing methods for this class
        lines = self.get_missing_methods(class_name, seen_funcs)
        if lines:
            self.insert_line(i2 + 1, "\n".join(lines))

        self._counts["methods"] += len(seen_funcs)

    def get_missing_properties(self, class_name, seen_props):
        lines = []
        for prop_name in self.get_prop_names(class_name):
            if f"{class_name}.{prop_name}" in self.implemented_on_base_class:
                pass
            elif prop_name not in seen_props:
                sig_line, doc_line = self.get_property_def(class_name, prop_name)
                lines.append("    # FIXME: new prop to implement")
                lines.append(sig_line)
                if doc_line:
                    lines.append(doc_line)
                lines.append("        raise NotImplementedError()")
                lines.append("")
        return lines

    def get_missing_methods(self, class_name, seen_funcs):
        lines = []
        for method_name in self.get_method_names(class_name):
            if f"{class_name}.{method_name}" in self.implemented_on_base_class:
                pass
            elif method_name not in seen_funcs:
                sig_line, doc_line = self.get_method_def(class_name, method_name)
                lines.append("    # FIXME: new method to implement")
                lines.append(sig_line)
                if doc_line:
                    lines.append(doc_line)
                lines.append("        raise NotImplementedError()\n")
        return lines

    def get_class_def(self, class_name) -> tuple[str, str]:
        class_dict = self.api_dict["classes"][class_name]

        sig_line, doc_line = self._get_class_def(class_name, class_dict)

        if not self.include_docs:
            doc_line = ""
        elif self.base_dict:
            base_dict = self.base_dict["classes"][class_name]
            sig_line_base, doc_line_base = self._get_class_def(class_name, base_dict)
            if sig_line == sig_line_base and doc_line == doc_line_base:
                doc_line = ""

        return sig_line, doc_line

    def _get_class_def(self, class_name, class_dict) -> tuple[str, str]:
        bases = class_dict.get("bases", [])
        if self.implemented_on_base_class:
            bases = [b for b in bases if b.startswith("GPU")]
            bases.insert(0, f"classes.{class_name}")
        bases_str = ""
        if bases:
            bases_str = "(" + ", ".join(bases) + ")"
        sig_line = f"class {class_name}{bases_str}:"

        doc_line = '    """'
        for line in class_dict["doc"].strip().splitlines():
            doc_line += line + "\n    "
        doc_line += '"""'

        return sig_line, doc_line

    def get_property_def(self, class_name, prop_name) -> tuple[str, str]:
        prop_dict = self.api_dict["classes"][class_name]["properties"][prop_name]
        sig_line, doc_line = self._get_property_def(prop_name, prop_dict)

        if not self.include_docs:
            doc_line = ""
        elif self.base_dict:
            base_dict = self.base_dict["classes"][class_name]["properties"][prop_name]
            sig_line_base, doc_line_base = self._get_property_def(prop_name, base_dict)
            if sig_line == sig_line_base and doc_line == doc_line_base:
                doc_line = ""

        return sig_line, doc_line

    def _get_property_def(self, prop_name, prop_dict) -> tuple[str, str]:
        sig_line = f"    @property\n    def {prop_name}(self) -> {to_runtime_type(prop_dict['type'])}:"
        doc_line = '        """'
        for line in prop_dict["doc"].strip().splitlines():
            doc_line += line + "\n        "
        doc_line += '"""'
        return sig_line, doc_line

    def get_method_def(self, class_name, method_name) -> tuple[str, str]:
        method_dict = self.api_dict["classes"][class_name]["methods"][method_name]

        sig_line, doc_line = self._get_method_def(method_name, method_dict)

        if not self.include_docs:
            doc_line = ""
        elif self.base_dict:
            base_dict = self.base_dict["classes"][class_name]["methods"][method_name]
            sig_line_base, doc_line_base = self._get_method_def(method_name, base_dict)
            if sig_line == sig_line_base and doc_line == doc_line_base:
                doc_line = ""

        return sig_line, doc_line

    def _get_method_def(self, method_name, method_dict) -> tuple[str, str]:
        args = ["self"]
        args_dict = method_dict["args"]
        all_kwonly = False

        # Maybe use descriptor field as args
        if (
            self.explode_single_args_that_are_descriptors
            and len(method_dict["args"]) == 1
        ):
            arg_type_name = next(iter(method_dict["args"].values()))["type"]
            if arg_type_name.startswith("structs."):
                if arg_type_name.endswith(" | None"):
                    arg_type_name = arg_type_name[:-7]
                args.append("*")
                args_dict = self.api_dict["structs"][arg_type_name[8:]]["fields"]
                all_kwonly = True

        # Get return type
        return_type = to_runtime_type(method_dict["return_type"])
        assert "Sequence[" not in return_type, (
            "For method return types, we should use list[..], not Sequence[..]"
        )

        # Build the function start
        sig_line, doc_line = get_signature_and_docstring_from_arg_dict(
            "method",
            method_name,
            return_type,
            method_dict.get("doc", ""),
            args_dict,
            all_kwonly,
        )
        if not self.include_docs:
            doc_line = ""

        return sig_line, doc_line

    def class_is_known(self, class_name):
        return class_name in self.api_dict["classes"]

    def prop_is_known(self, class_name, prop_name):
        stub = f"{class_name}.{prop_name}"
        if stub in self.implemented_on_base_class:
            print(f"Overloading s{stub} even though the base class implements it.")
        return prop_name in self.api_dict["classes"][class_name]["properties"]

    def method_is_known(self, class_name, method_name):
        stub = f"{class_name}.{method_name}"
        if stub in self.implemented_on_base_class:
            print(f"Overloading {stub} even though the base class implements it.")
        return method_name in self.api_dict["classes"][class_name]["methods"]

    def get_class_names(self):
        return list(self.api_dict["classes"].keys())

    def get_prop_names(self, class_name):
        return list(self.api_dict["classes"][class_name].get("properties", {}).keys())

    def get_method_names(self, class_name):
        return list(self.api_dict["classes"][class_name].get("methods", {}).keys())


class StructValidationChecker(Patcher):
    """Checks that all structs are validated in the methods that have incoming structs."""

    def __init__(self, api_dict):
        super().__init__()
        self.api_dict = api_dict

    def apply(self, code):
        self._init(code)

        all_structs = set()
        ignore_structs = {
            "Extent3D",
            "Origin3D",
        }  # TODO: ignore here or convert earlier?

        structure_checks = self._get_structure_checks(code)

        for class_name, i1, i2, i3 in self.iter_classes():
            if class_name not in self.api_dict["classes"]:
                continue

            # For each method ...
            for method_name, j1, j2, j3 in self.iter_methods(i1 + 1):
                code = "\n".join(self.lines[j1 : j3 + 1])
                # Get signature and cut it up in words
                sig_words = code.partition("(")[2].split("):")[0]
                for c in "][(),\"'":
                    sig_words = sig_words.replace(c, " ")
                # Collect incoming structs from signature
                method_structs = set()
                for word in sig_words.split():
                    if word.startswith(("structs.", "types.")):
                        struct_name = word.partition(".")[2]
                        if struct_name in self.api_dict["structs"]:
                            method_structs.update(self._get_sub_structs(struct_name))
                all_structs.update(method_structs)
                # Collect structs being checked
                try:
                    checked = structure_checks[class_name, method_name]
                except KeyError:
                    checked = set()
                    print(
                        f"Could not validate check_struct for {class_name}.{method_name}; need another codegen run."
                    )

                # Test that a matching check is done
                unchecked = method_structs.difference(checked)
                unchecked = list(sorted(unchecked.difference(ignore_structs)))
                # Must we check, or does this method defer to another
                defer_func_name = "_" + method_name
                defer_line_starts = (
                    f"return self.{defer_func_name[:-7]}",
                    f"promise = self.{defer_func_name[:-7]}",
                )
                this_method_defers = any(
                    line.strip().startswith(defer_line_starts)
                    for line in code.splitlines()
                )
                if not this_method_defers and unchecked:
                    msg = f"missing check_struct in {method_name}: {unchecked}"
                    self.insert_line(j1, f"# FIXME: {msg}")
                    print(f"ERROR: {msg}")

        # Test that we did find structs. In case our detection fails for
        # some reason, this would probably catch that.
        assert len(all_structs) > 10

    def _get_sub_structs(self, struct_name):
        if struct_name.endswith("Struct"):
            struct_name = struct_name[:-6]
        struct_names = {struct_name}
        for field_name, field_dict in self.api_dict["structs"][struct_name][
            "fields"
        ].items():
            type_name = field_dict["type"]
            if type_name in self.api_dict["structs"]:
                struct_names.update(self._get_sub_structs(type_name))
        return struct_names

    @staticmethod
    def _get_structure_checks(code):
        """
        Returns a map
            (class_name, method_name) -> <list of structure names>
        mapping each top-level method in _api.py to the calls to check_struct made by
        that method or by any helper methods called by that method.

        For now, the helper function must be methods within the same class. This code
        does not yet deal with global functions or with methods in superclasses.
        """
        module = ast.parse(code)
        # We only care about top-level classes and their top-level methods.
        top_level_methods = {
            # (class_name, method_name) -> method_ast
            (class_ast.name, method_ast.name): method_ast
            for class_ast in module.body
            if isinstance(class_ast, ast.ClassDef)
            for method_ast in class_ast.body
            if isinstance(method_ast, (ast.FunctionDef, ast.AsyncFunctionDef))
        }

        # (class_name, method_name) -> list of helper methods
        method_helper_calls = defaultdict(list)
        # (class_name, method_name) -> list of structures checked
        structure_checks = defaultdict(list)

        for key, method_ast in top_level_methods.items():
            for node in ast.walk(method_ast):
                if isinstance(node, ast.Call):
                    name = ast.unparse(node.func)
                    if name.startswith("self._"):
                        method_helper_calls[key].append(name[5:])
                    if name == "check_struct":
                        assert isinstance(node.args[0], ast.Constant)
                        struct_name = node.args[0].value
                        assert isinstance(struct_name, str)
                        structure_checks[key].append(struct_name)

        @cache
        def get_function_checks(class_name, method_name):
            result = set(structure_checks[class_name, method_name])
            for helper_method_name in method_helper_calls[class_name, method_name]:
                result.update(get_function_checks(class_name, helper_method_name))
            return sorted(result)

        return {key: get_function_checks(*key) for key in top_level_methods.keys()}

import ast
import itertools
import inspect


marker_sections = {"Flag": "flags", "Enum": "enums", "Struct": "structs"}


class StubError(Exception):
    pass


def stub_to_structure(text: str, fname: str) -> dict:
    reader = StubReader(text, fname)
    return reader.read()


class StubReader:
    def __init__(self, text, fname):
        self.text = text
        self.fname = fname

    def fail(self, node, message):
        raise StubError(f"{self.fname}:{node.lineno}: {message}")

    def source(self, node):
        return ast.get_source_segment(self.text, node)

    def type_source(self, node):
        for child in ast.walk(node):
            if isinstance(child, ast.Constant) and isinstance(child.value, str):
                self.fail(node, "write a type without quotes")
            if isinstance(child, ast.Name) and child.id == "Keep":
                self.fail(node, "Keep keeps a default, it is not a type")
        return ast.unparse(node)

    def check_markers(self, module):
        for node in ast.walk(module):
            if isinstance(node, ast.Import) and any(
                alias.name == "markers" for alias in node.names
            ):
                self.fail(node, "import markers by name: from markers import ...")
            if isinstance(node, ast.ImportFrom) and node.module == "markers":
                if any(alias.asname for alias in node.names):
                    self.fail(node, "import markers without renaming them")
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "markers"
            ):
                self.fail(node, "use a marker by its bare name")

    def docstring(self, node):
        segment = self.source(node)
        if "\\" in segment:
            self.fail(node, "a docstring cannot hold a backslash")
        return clean_doc(node.value.value)

    def read(self):
        module = ast.parse(self.text, self.fname)
        self.check_markers(module)
        structure = {"meta": {"filename": self.fname}}
        body = list(module.body)
        description, notes = "", ""
        if body and is_string(body[0]):
            module_doc = self.docstring(body.pop(0))
            description, _, notes = module_doc.partition("\n\n")
        structure["meta"]["description"] = description
        structure["meta"]["notes"] = notes
        for node in body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            if not isinstance(node, ast.ClassDef):
                self.fail(node, "only imports and classes may sit at module level")
            section, name, entity = self.read_class(node)
            section_dict = structure.setdefault(section, {})
            if name in section_dict:
                self.fail(node, f"{name} is defined twice")
            section_dict[name] = entity
        return structure

    def read_class(self, node):
        if node.keywords or node.decorator_list:
            self.fail(node, "class keywords and decorators are not supported")
        bases = [self.type_source(base) for base in node.bases]
        kinds = [marker_sections[base] for base in bases if base in marker_sections]
        if len(kinds) > 1:
            self.fail(node, "a class can have only one of Flag, Enum and Struct")
        section = kinds[0] if kinds else "classes"
        if "Removed" in bases:
            if any(base not in marker_sections and base != "Removed" for base in bases):
                self.fail(node, "a removed class has no other bases")
            if len(node.body) != 1 or not is_ellipsis(node.body[0]):
                self.fail(node, "a removed class has only ... as its body")
            return section, node.name, {"diff": "REMOVE"}
        other_bases = [
            base for base in bases if base not in marker_sections and base != "Removed"
        ]
        entity = {}
        body = list(node.body)
        field_docs = {}
        if body and is_string(body[0]):
            doc_node = body.pop(0)
            doc = self.docstring(doc_node)
            if section != "classes":
                doc, sections = self.split_doc(doc_node, doc, ("Attributes:",))
                field_docs = self.named_docs(
                    doc_node, "Attributes", sections.get("Attributes:", [])
                )
            if doc:
                entity["doc"] = doc
        if other_bases:
            if section != "classes":
                self.fail(node, "only classes can have bases")
            entity["bases"] = other_bases
        for item in body:
            if is_string(item):
                if section == "classes":
                    self.fail(
                        item, "a docstring must follow a class, method or property"
                    )
                self.fail(
                    item, "write a field doc in the class docstring, under Attributes:"
                )
            if is_ellipsis(item):
                continue
            if section in ("flags", "enums"):
                name, field = self.read_value_field(item, section)
            elif section == "structs":
                name, field = self.read_struct_field(item)
            else:
                self.read_class_member(item, entity)
                continue
            fields = entity.setdefault("fields", {})
            if name in fields:
                self.fail(item, f"field {name} is defined twice")
            fields[name] = field
        for name, text in field_docs.items():
            field = entity.setdefault("fields", {}).setdefault(name, {})
            if field.get("diff") == "REMOVE":
                self.fail(node, f"Attributes documents {name}, which is removed")
            field["doc"] = text
        return section, node.name, entity

    def read_value_field(self, item, section):
        if (
            isinstance(item, ast.AnnAssign)
            and isinstance(item.target, ast.Name)
            and item.value is None
            and self.type_source(item.annotation) == "Removed"
        ):
            return item.target.id, {"diff": "REMOVE"}
        if not (
            isinstance(item, ast.Assign)
            and len(item.targets) == 1
            and isinstance(item.targets[0], ast.Name)
        ):
            self.fail(item, f"a field of a {section[:-1]} is written as NAME = value")
        field = {}
        if is_keep(item.value):
            pass
        elif isinstance(item.value, ast.Constant) and item.value.value is not Ellipsis:
            value = item.value.value
            expected_type = int if section == "flags" else str
            if type(value) is not expected_type:
                self.fail(
                    item,
                    f"a {section[:-1]} value must be of type {expected_type.__name__}",
                )
            field["value"] = value
        else:
            self.fail(item, "a field value is a literal or Keep")
        return item.targets[0].id, field

    def read_struct_field(self, item):
        if isinstance(item, ast.Assign) and is_keep(item.value):
            if len(item.targets) != 1 or not isinstance(item.targets[0], ast.Name):
                self.fail(item, "a struct field is written as name: type = default")
            return item.targets[0].id, {}
        if not isinstance(item, ast.AnnAssign) or not isinstance(item.target, ast.Name):
            self.fail(item, "a struct field is written as name: type = default")
        return item.target.id, self.read_typed(item, item.annotation, item.value)

    def read_typed(self, node, annotation, value):
        annotation_source = self.type_source(annotation)
        if annotation_source == "Removed":
            if value is not None:
                self.fail(node, "a removed field or argument has no default")
            return {"diff": "REMOVE"}
        entry = {"type": annotation_source}
        if isinstance(value, ast.Name) and value.id == "Removed":
            self.fail(node, "write name: Removed to remove a field or argument")
        if value is None:
            entry["default"] = ""
        elif is_ellipsis_value(value):
            self.fail(node, "write Keep, not ..., to keep the default")
        elif not is_keep(value):
            default = self.source(value)
            if "\n" in default:
                self.fail(node, "write a default on one line")
            entry["default"] = default
        return entry

    def read_class_member(self, item, entity):
        if not isinstance(item, ast.FunctionDef):
            self.fail(item, "a class body holds methods, properties and docstrings")
        decorators = [self.source(decorator) for decorator in item.decorator_list]
        if decorators not in ([], ["property"]):
            self.fail(item, "the only supported decorator is @property")
        kind = "properties" if decorators else "methods"
        if any(
            item.name in entity.get(other, {}) for other in ("properties", "methods")
        ):
            self.fail(item, f"{item.name} is defined twice")
        members = entity.setdefault(kind, {})
        if decorators:
            members[item.name] = self.read_property(item)
        else:
            members[item.name] = self.read_method(item)

    def check_function_body(self, item):
        body = list(item.body)
        if body and is_string(body[0]):
            self.docstring(body.pop(0))
        if any(not is_ellipsis(statement) for statement in body):
            self.fail(item, "a method body holds only a docstring and ...")

    def read_property(self, item):
        self.check_function_body(item)
        arguments = item.args
        if (
            [argument.arg for argument in arguments.args] != ["self"]
            or arguments.posonlyargs
            or arguments.kwonlyargs
            or arguments.vararg
            or arguments.kwarg
        ):
            self.fail(item, "a property takes only self")
        if item.returns is not None and self.type_source(item.returns) == "Removed":
            if ast.get_docstring(item) is not None:
                self.fail(item, "a removed property has no docstring")
            return {"diff": "REMOVE"}
        prop = {}
        doc = ast.get_docstring(item, clean=False)
        if doc is not None:
            prop["doc"] = clean_doc(doc)
        if item.returns is not None:
            prop["type"] = self.type_source(item.returns)
        return prop

    def read_method(self, item):
        self.check_function_body(item)
        arguments = item.args
        if arguments.posonlyargs or arguments.vararg or arguments.kwarg:
            self.fail(item, "a method takes plain and keyword-only arguments only")
        if not arguments.args or arguments.args[0].arg != "self":
            self.fail(item, "the first argument of a method is self")
        if item.returns is not None and self.type_source(item.returns) == "Removed":
            if len(arguments.args) > 1 or arguments.kwonlyargs:
                self.fail(item, "a removed method takes only self")
            if ast.get_docstring(item) is not None:
                self.fail(item, "a removed method has no docstring")
            return {"diff": "REMOVE"}
        method = {}
        doc, argument_docs, returns_doc = self.split_method_doc(item)
        if doc:
            method["doc"] = doc
        if item.returns is not None or returns_doc is not None:
            returns = method["returns"] = {}
            if item.returns is not None:
                returns["type"] = self.type_source(item.returns)
            if returns_doc is not None:
                returns["doc"] = returns_doc
        positional = arguments.args[1:]
        defaults = [None] * (len(positional) - len(arguments.defaults))
        defaults += arguments.defaults
        positional += arguments.kwonlyargs
        defaults += arguments.kw_defaults
        names = [argument.arg for argument in positional]
        for name in argument_docs:
            if name not in names:
                self.fail(item, f"Args documents {name}, which is not an argument")
        args = {}
        for argument, default in zip(positional, defaults, strict=True):
            if argument.annotation is None:
                if default is not None and not is_keep(default):
                    self.fail(argument, "an argument with a default needs a type")
                entry = {}
            else:
                entry = self.read_typed(argument, argument.annotation, default)
            if argument.arg in argument_docs:
                if entry.get("diff") == "REMOVE":
                    self.fail(item, f"Args documents {argument.arg}, which is removed")
                entry["doc"] = argument_docs[argument.arg]
            if entry:
                args[argument.arg] = entry
        if args or item.returns is not None:
            method["args"] = args
        return method

    def split_method_doc(self, item):
        raw = ast.get_docstring(item, clean=False)
        if raw is None:
            return "", {}, None
        doc, sections = self.split_doc(item, clean_doc(raw), ("Args:", "Returns:"))
        argument_docs = self.named_docs(item, "Args", sections.get("Args:", []))
        returns_doc = None
        if "Returns:" in sections:
            for line in sections["Returns:"]:
                if line and not line.startswith("    "):
                    self.fail(item, f"a Returns line starts with 4 spaces: {line!r}")
            returns_doc = "\n".join(line[4:] for line in sections["Returns:"])
        return doc, argument_docs, returns_doc

    def split_doc(self, node, text, section_names):
        lines = text.split("\n")
        section_starts = []
        for index, line in enumerate(lines):
            if line in section_names:
                if index > 0 and lines[index - 1] != "":
                    self.fail(node, f"put a blank line before {line}")
                section_starts.append(index)
        if not section_starts:
            return text, {}
        doc = "\n".join(lines[: section_starts[0]]).rstrip("\n")
        sections = {}
        for start, end in itertools.pairwise([*section_starts, len(lines)]):
            section_lines = lines[start + 1 : end]
            while section_lines and section_lines[-1] == "":
                section_lines.pop()
            if lines[start] in sections:
                self.fail(node, f"{lines[start][:-1]} appears twice in the docstring")
            sections[lines[start]] = section_lines
        return doc, sections

    def named_docs(self, node, section_name, section_lines):
        docs = {}
        current = None
        for line in section_lines:
            if line.startswith("        ") or (line == "" and current is not None):
                if current is None:
                    self.fail(node, f"a {section_name} entry starts with '    name: '")
                docs[current] += "\n" + line[8:]
            elif line.startswith("    ") and ": " in line[4:]:
                name, _, text = line[4:].partition(": ")
                if not name.isidentifier():
                    self.fail(node, f"invalid name {name!r} in {section_name}")
                if name in docs:
                    self.fail(node, f"{section_name} documents {name} twice")
                current = name
                docs[current] = text
            else:
                self.fail(node, f"cannot read {section_name} line {line!r}")
        return {name: text.rstrip("\n") for name, text in docs.items()}


def clean_doc(raw):
    text = inspect.cleandoc(raw)
    return "\n".join(line.rstrip() for line in text.split("\n"))


def is_string(node):
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


def is_ellipsis(node):
    return isinstance(node, ast.Expr) and is_ellipsis_value(node.value)


def is_ellipsis_value(node):
    return isinstance(node, ast.Constant) and node.value is Ellipsis


def is_keep(node):
    return isinstance(node, ast.Name) and node.id == "Keep"


def structure_to_stub(structure, comment, imports):
    meta = structure["meta"]
    module_doc = meta["description"]
    if "\n\n" in module_doc or (meta.get("notes") and not module_doc):
        raise StubError(f"cannot write this description: {module_doc!r}")
    if meta.get("notes"):
        module_doc += "\n\n" + meta["notes"]
    blocks = []
    for section in ("flags", "enums", "structs", "classes"):
        for name, entity in structure.get(section, {}).items():
            blocks.append("\n".join(class_lines(section, name, entity)))
    parts = [comment + "\n" + "\n".join(docstring_lines(module_doc, 0))]
    if imports:
        parts.append("\n".join(imports))
    if blocks:
        parts.append("\n\n\n".join(blocks))
    return "\n\n\n".join(parts) + "\n"


def docstring_lines(text, indent):
    if (
        '"""' in text
        or "\\" in text
        or text.endswith("\n")
        or text.startswith("\n")
        or "\t" in text
        or "\r" in text
    ):
        raise StubError(f"cannot write this doc as a docstring: {text!r}")
    padding = " " * indent
    lines = text.split("\n")
    if len(lines) == 1:
        closing = ' """' if text.endswith('"') else '"""'
        return [f'{padding}"""{text}{closing}']
    later_lines = [line for line in lines[1:] if line]
    if lines[0].startswith(" ") or all(line.startswith(" ") for line in later_lines):
        result = [f'{padding}"""', f"{padding}{lines[0]}"]
    else:
        result = [f'{padding}"""{lines[0]}']
    result += [f"{padding}{line}" if line else "" for line in lines[1:]]
    result.append(f'{padding}"""')
    return result


def method_doc_text(method):
    doc = method.get("doc", "")
    if any(line in ("Args:", "Returns:", "Attributes:") for line in doc.split("\n")):
        raise StubError(f"a doc cannot hold a section header line: {doc!r}")
    parts = [doc] if doc else []
    argument_lines = []
    for name, entry in method.get("args", {}).items():
        if "doc" not in entry:
            continue
        first, *rest = entry["doc"].split("\n")
        if not first:
            raise StubError(f"the doc of {name} starts with an empty line")
        argument_lines.append(f"    {name}: {first}")
        argument_lines += [f"        {line}" if line else "" for line in rest]
    if argument_lines:
        parts.append("Args:\n" + "\n".join(argument_lines))
    returns_doc = method.get("returns", {}).get("doc")
    if returns_doc is not None:
        lines = returns_doc.split("\n") if returns_doc else []
        parts.append(
            "\n".join(["Returns:", *(f"    {line}" if line else "" for line in lines)])
        )
    return "\n\n".join(parts)


def class_doc_text(doc, fields):
    if any(line in ("Args:", "Returns:", "Attributes:") for line in doc.split("\n")):
        raise StubError(f"a doc cannot hold a section header line: {doc!r}")
    parts = [doc] if doc else []
    field_lines = []
    for name, field in fields.items():
        if "doc" not in field:
            continue
        first, *rest = field["doc"].split("\n")
        if not first:
            raise StubError(f"the doc of {name} starts with an empty line")
        field_lines.append(f"    {name}: {first}")
        field_lines += [f"        {line}" if line else "" for line in rest]
    if field_lines:
        parts.append("Attributes:\n" + "\n".join(field_lines))
    return "\n\n".join(parts)


def typed_source(name, entry):
    if entry.get("diff") == "REMOVE":
        return f"{name}: Removed"
    if "type" not in entry:
        if "default" in entry:
            raise StubError(f"{name} has a default but no type")
        return name
    if "default" not in entry:
        return f"{name}: {entry['type']} = Keep"
    if entry["default"] == "":
        return f"{name}: {entry['type']}"
    return f"{name}: {entry['type']} = {entry['default']}"


def signature(name, method):
    if method.get("diff") == "REMOVE":
        return f"def {name}(self) -> Removed:"
    parameters = ["self"]
    seen_default = False
    keyword_only = False
    for argument_name, entry in method.get("args", {}).items():
        text = typed_source(argument_name, entry)
        has_default = " = " in text
        if seen_default and not has_default and not keyword_only:
            parameters.insert(1, "*")
            keyword_only = True
        seen_default = seen_default or has_default
        parameters.append(text)
    returns = method.get("returns", {})
    arrow = f" -> {returns['type']}" if "type" in returns else ""
    if "args" not in method and "type" in returns:
        raise StubError(f"{name} has a return type but no args")
    if method.get("args") == {} and "type" not in returns:
        raise StubError(f"{name} has empty args but no return type")
    return f"def {name}({', '.join(parameters)}){arrow}:"


def class_lines(section, name, entity):
    bases = list(entity.get("bases", []))
    kind_markers = {value: key for key, value in marker_sections.items()}
    if section in kind_markers:
        bases.insert(0, kind_markers[section])
    if entity.get("diff") == "REMOVE":
        bases.append("Removed")
        return [f"class {name}({', '.join(bases)}): ..."]
    header = f"class {name}({', '.join(bases)}):" if bases else f"class {name}:"
    body = []
    if section in ("flags", "enums", "structs"):
        fields = entity.get("fields", {})
        doc = class_doc_text(entity.get("doc", ""), fields)
        if doc:
            body += docstring_lines(doc, 4)
        written_fields = {
            field_name: field
            for field_name, field in fields.items()
            if set(field) != {"doc"}
        }
        if body and written_fields:
            body.append("")
        for field_name, field in written_fields.items():
            if section == "structs":
                text = typed_source(field_name, field)
                if text == field_name:
                    text = f"{field_name} = Keep"
            elif field.get("diff") == "REMOVE":
                text = f"{field_name}: Removed"
            elif "value" not in field:
                text = f"{field_name} = Keep"
            elif isinstance(field["value"], str):
                text = f'{field_name} = "{field["value"]}"'
            else:
                text = f"{field_name} = {field['value']!r}"
            body.append(f"    {text}")
    else:
        if "doc" in entity:
            body += docstring_lines(entity["doc"], 4)
        for kind in [key for key in entity if key in ("properties", "methods")]:
            for member_name, member in entity[kind].items():
                if body:
                    body.append("")
                if kind == "properties":
                    body.append("    @property")
                    if member.get("diff") == "REMOVE":
                        body.append(f"    def {member_name}(self) -> Removed: ...")
                        continue
                    arrow = f" -> {member['type']}" if "type" in member else ""
                    head = f"    def {member_name}(self){arrow}:"
                    doc = member.get("doc", "")
                else:
                    head = "    " + signature(member_name, member)
                    doc = (
                        ""
                        if member.get("diff") == "REMOVE"
                        else method_doc_text(member)
                    )
                if doc:
                    body.append(head)
                    body += docstring_lines(doc, 8)
                else:
                    body.append(head + " ...")
    if not body:
        return [header[:-1] + ": ..."]
    return [header, *body]


def imports_for_stub(text, import_sources):
    modules = {}
    for source in import_sources:
        for node in ast.parse(source).body:
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    modules[alias.name] = node.module
    tree = ast.parse(text)
    defined = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
    used = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    names_by_module = {}
    for name in sorted(used - defined):
        if name in modules:
            names_by_module.setdefault(modules[name], []).append(name)
    return [
        f"from {module} import {', '.join(names)}"
        for module, names in sorted(names_by_module.items())
    ]

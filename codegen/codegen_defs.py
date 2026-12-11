import json
import re

from codegen_utils import dict_deep_merge, read_file, write_file


def read_definition_file(fname: str) -> dict:
    """Read an API definition from disk and check that the structure is correct.
    Returns the structure as a dict.
    """
    source = read_file("codegen", "definitions", fname)

    if fname.endswith(".json"):
        structure = json.loads(source)
        assert (
            "meta" in structure
            and "filename" in structure["meta"]
            and fname == structure["meta"]["filename"]
        )
    elif fname.endswith(".wapi"):
        structure = wapi_to_structure(source, fname)
    else:
        raise RuntimeError(
            f"read_definition_file(): invalid definition file extension for {fname!r}."
        )

    check_definition_structure(structure)
    return structure


def write_definition_file(structure: dict, fname: str) -> None:
    """Write an API definition to disk. The structure is serialized to json, indented, but with singular and small leaf nodes single-lined."""

    unknown = [k for k in structure if k not in ("meta", *_section_names)]
    if unknown:
        raise RuntimeError(f"structure_to_wapi(): unknown section(s): {unknown!r}")

    # Put sections in predefined order, with an ordered meta at the top
    meta = {
        "filename": fname,
        "description": structure.get("meta", {}).get("description", ""),
    }
    s = {"meta": meta}
    for section in _section_names:
        s[section] = structure.get(section, {})

    check_definition_structure(s)

    if fname.endswith(".json"):
        text = structure_to_json(s)
    elif fname.endswith(".wapi"):
        text = structure_to_wapi(s, fname)
    else:
        raise RuntimeError(
            f"write_definition_file(): invalid definition file extension for {fname!r}."
        )
    write_file(text, "codegen", "definitions", fname)


def check_definition_structure(structure: dict):
    """Check the dict of a definition structure."""

    diff_actions = ("REMOVE",)

    for section, section_dict in structure.items():
        assert section in ("meta", "flags", "enums", "structs", "classes")
        assert isinstance(section_dict, dict)

        if section == "meta":
            for k, v in section_dict.items():
                assert k in ("filename", "description")
                assert isinstance(v, str)

        if section == "flags":
            for flag_name, flag_dict in structure[section].items():
                assert "_" not in flag_name
                for flag_attr_key, flag_attr_value in flag_dict.items():
                    if flag_attr_key == "doc":
                        assert isinstance(flag_attr_value, str)
                    elif flag_attr_key == "diff":
                        assert flag_attr_value in diff_actions
                    elif flag_attr_key == "fields":
                        assert isinstance(flag_attr_value, dict)
                        for field_name, field_dict in flag_attr_value.items():
                            assert field_name.upper() == field_name
                            assert isinstance(field_dict, dict)
                            for field_dict_key, field_dict_val in field_dict.items():
                                if field_dict_key == "doc":
                                    assert isinstance(field_dict_val, str)
                                elif field_dict_key == "diff":
                                    assert field_dict_val in diff_actions
                                elif field_dict_key == "value":
                                    assert isinstance(field_dict_val, int)
                                else:
                                    raise RuntimeError(
                                        f"Invalid flag field dict key {field_dict_key!r}"
                                    )
                    else:
                        raise RuntimeError(f"Invalid flag attr {flag_attr_key!r}")

        if section == "enums":
            for enum_name, enum_dict in structure[section].items():
                assert "_" not in enum_name
                for enum_attr_key, enum_attr_value in enum_dict.items():
                    if enum_attr_key == "doc":
                        assert isinstance(enum_attr_value, str)
                    elif enum_attr_key == "diff":
                        assert enum_attr_value in diff_actions
                    elif enum_attr_key == "fields":
                        assert isinstance(enum_attr_value, dict)
                        for field_name, field_dict in enum_attr_value.items():
                            assert field_name.lower() == field_name
                            assert isinstance(field_dict, dict)
                            for field_dict_key, field_dict_val in field_dict.items():
                                if field_dict_key == "doc":
                                    assert isinstance(field_dict_val, str)
                                elif field_dict_key == "diff":
                                    assert field_dict_val in diff_actions
                                elif field_dict_key == "value":
                                    assert isinstance(field_dict_val, str)
                                    assert field_dict_val == enum_name_to_value(
                                        field_name
                                    )
                                else:
                                    raise RuntimeError(
                                        f"Invalid enum field dict key {field_dict_key!r}"
                                    )
                    else:
                        raise RuntimeError(f"Invalid enum attr {enum_attr_key!r}")

        if section == "structs":
            for struct_name, struct_dict in structure[section].items():
                assert "_" not in struct_name
                for struct_attr_key, struct_attr_value in struct_dict.items():
                    if struct_attr_key == "doc":
                        assert isinstance(struct_attr_value, str)
                    elif struct_attr_key == "diff":
                        assert struct_attr_value in diff_actions
                    elif struct_attr_key == "fields":
                        assert isinstance(struct_attr_value, dict)
                        for field_name, field_dict in struct_attr_value.items():
                            assert field_name.lower() == field_name
                            assert isinstance(field_dict, dict)
                            for field_dict_key, field_dict_val in field_dict.items():
                                if field_dict_key == "doc":
                                    assert isinstance(field_dict_val, str)
                                elif field_dict_key == "diff":
                                    assert field_dict_val in diff_actions
                                elif field_dict_key == "type":
                                    assert isinstance(field_dict_val, str)
                                elif field_dict_key == "default":
                                    assert isinstance(field_dict_val, str)
                                else:
                                    raise RuntimeError(
                                        f"Invalid struct field dict key {field_dict_key!r}"
                                    )
                    else:
                        raise RuntimeError(f"Invalid struct attr {struct_attr_key!r}")

        if section == "classes":
            for class_name, class_dict in structure[section].items():
                assert "_" not in class_name
                for class_attr_key, class_attr_value in class_dict.items():
                    if class_attr_key == "doc":
                        assert isinstance(class_attr_value, str)
                    elif class_attr_key == "diff":
                        assert class_attr_value in diff_actions
                    elif class_attr_key == "bases":
                        assert isinstance(class_attr_value, list)
                        assert all(isinstance(x, str) for x in class_attr_value)
                    elif class_attr_key == "properties":
                        assert isinstance(class_attr_value, dict)
                        for prop_name, prop_dict in class_attr_value.items():
                            assert prop_name.lower() == prop_name
                            assert isinstance(prop_dict, dict)
                            for prop_dict_key, prop_dict_val in prop_dict.items():
                                if prop_dict_key == "doc":
                                    assert isinstance(prop_dict_val, str)
                                elif prop_dict_key == "diff":
                                    assert prop_dict_val in diff_actions
                                elif prop_dict_key == "type":
                                    assert isinstance(prop_dict_val, str)
                                else:
                                    raise RuntimeError(
                                        f"Invalid property dict key {prop_dict_key!r}"
                                    )
                    elif class_attr_key == "methods":
                        assert isinstance(class_attr_value, dict)
                        for method_name, method_dict in class_attr_value.items():
                            assert method_name.lower() == method_name
                            assert isinstance(method_dict, dict)
                            for method_dict_key, method_dict_val in method_dict.items():
                                if method_dict_key == "doc":
                                    assert isinstance(method_dict_val, str)
                                elif method_dict_key == "diff":
                                    assert method_dict_val in diff_actions
                                elif method_dict_key == "return_type":
                                    assert isinstance(method_dict_val, str)
                                elif method_dict_key == "args":
                                    assert isinstance(method_dict_val, dict)
                                    for arg_name, arg_dict in method_dict_val.items():
                                        assert arg_name.lower() == arg_name
                                        assert isinstance(arg_dict, dict)
                                        for (
                                            arg_dict_key,
                                            arg_dict_val,
                                        ) in arg_dict.items():
                                            if arg_dict_key == "doc":
                                                assert isinstance(arg_dict_val, str)
                                            elif arg_dict_key == "diff":
                                                assert arg_dict_val in diff_actions
                                            elif arg_dict_key == "type":
                                                assert isinstance(arg_dict_val, str)
                                            elif arg_dict_key == "default":
                                                assert isinstance(arg_dict_val, str)
                                            else:
                                                raise RuntimeError(
                                                    f"Invalid method arg dict key {arg_dict_key!r}"
                                                )
                                else:
                                    raise RuntimeError(
                                        f"Invalid method dict key {method_dict_key!r}"
                                    )
                    else:
                        raise RuntimeError(f"Invalid class attr {class_attr_key!r}")


def enum_name_to_value(name):
    parts = name.split("_")
    for i in range(len(parts)):
        if parts[i] in ("d1", "d2", "d3"):
            parts[i] = parts[i][::-1]
    return "-".join(parts)


# ----- JSON --------------------


def _is_json_leaf(obj):
    values = obj.values() if isinstance(obj, dict) else obj
    return not any(isinstance(v, (dict, list)) for v in values)


def structure_to_json(obj, indent=2, level=0, max_len=100, **kw):
    if not isinstance(obj, (dict, list)):
        return json.dumps(obj, **kw)

    if _is_json_leaf(obj):
        flat = json.dumps(obj, **kw).strip("{}")
        if len(obj) <= 1 or len(flat) < max_len:
            if isinstance(obj, list):
                return "[ " + flat.strip("[]") + " ]"
            else:
                return "{ " + flat.strip("{}") + " }"

    pad = " " * (indent * (level + 1))
    end = " " * (indent * level)
    sub = dict(indent=indent, level=level + 1, max_len=max_len, **kw)

    if isinstance(obj, dict):
        if not obj:
            return "{}"
        body = ",\n".join(
            f"{pad}{json.dumps(k, **kw)}: {structure_to_json(v, **sub)}"
            for k, v in obj.items()
        )
        return "{\n" + body + "\n" + end + "}"
    else:  # list
        if not obj:
            return "[]"
        body = ",\n".join(pad + structure_to_json(v, **sub) for v in obj)
        return "[\n" + body + "\n" + end + "]"


_section_names = ("flags", "enums", "structs", "classes")
_banner_width = 100


def _wapi_banner_lines(title: str, double: bool = False) -> list:
    """Create a comment banner, at least 100 chars wide. Sections get a
    double-row banner (with "="), classes a single-line one (with "-").
    """
    char = "=" if double else "-"
    line = f"# {char * 4} {title} "
    line = line + char * max(_banner_width - len(line), 4)
    result = [line]
    if double:
        result.append("# " + char * max(_banner_width - 2, 4))
    return result


# ----- WAPI (custom definitions format) --------------------

_wapi_section_keywords = {
    "flags": "flag",
    "enums": "enum",
    "structs": "struct",
    "classes": "class",
}
_wapi_keyword_sections = {v: k for k, v in _wapi_section_keywords.items()}
_wapi_indent = " " * 4

# The reference to the README, written at the bottom of the meta block of
# every wapi file, and omitted from the metadata when reading it.
_wapi_readme_ref = "See README.md for syntax details."


def _wapi_is_readme_ref(line: str) -> bool:
    return bool(
        re.search(r"readme", line, re.IGNORECASE)
        and re.search(r"syntax", line, re.IGNORECASE)
    )


def _wapi_check_redeclare(old_entity: dict, new_entity: dict, kind: str, name: str):
    """Refuse to re-declare an entity that was removed earlier in the same
    file - the re-declared content would be silently swallowed.
    """
    if old_entity.get("diff") == "REMOVE" and new_entity.get("diff") != "REMOVE":
        raise RuntimeError(
            f"Cannot re-declare {kind} {name!r} after it was removed earlier "
            "in the same file"
        )


def _wapi_check_type(the_type: str, name: str):
    """Reject types that contain (no-)default/of keywords - these are the
    result of a malformed line, and would end up in the generated code.
    """
    if the_type and re.search(r"\bof\b|\bdefault\b|\bnodefault\b", the_type):
        raise RuntimeError(f"Invalid type {the_type!r} on {name!r}")


def _wapi_parse_type_and_default(name, tail):
    """Parse the tail of an arg or struct-field line, e.g. "of int default 3",
    "of enums.PowerPreference | None", "of int nodefault", "default 3", or
    "nodefault" (the type is optional so a diff can specify just a default).

    Returns (type, default): either is None when the tail does not specify it.
    A "nodefault" results in an empty-string default, which means "no default"
    - removing a default that a base definition may have defined.
    """
    the_type = None
    rest = tail
    if rest.startswith("of "):
        rest = rest[3:]
        if rest.endswith(" nodefault"):
            the_type = rest[:-10].strip() or None
            rest = "nodefault"
        else:
            the_type, sep, rest = rest.rpartition(" default ")
            if sep:
                the_type = the_type.strip() or None
                rest = f"default {rest}"
            else:
                if rest.endswith(" default"):
                    raise RuntimeError(
                        f"Expected a value after 'default' on {name!r}, got {tail!r}"
                    )
                the_type = rest.strip() or None
                rest = None
        _wapi_check_type(the_type, name)
    if rest is not None:
        if rest == "nodefault":
            return the_type, ""
        elif rest.startswith("default ") and rest[8:].strip():
            return the_type, rest[8:].strip()
        else:
            raise RuntimeError(f"Invalid tail on {name!r}: {tail!r}")
    return the_type, None


def wapi_to_structure(text: str, fname=None) -> dict:
    """Parse the wapi format for API definitions into a structure
    dict (the shape checked by check_definition_structure()).

    The file starts with a comment block for the meta: the first line
    mentions the filename (validated when the expected fname is given),
    then an empty comment line, then the description (in which empty
    comment lines are paragraph breaks). A line referring to the README
    for the syntax is omitted from the metadata - the writer adds it back.
    The rest is keyword-driven; indentation is only cosmetic:

        # diff_base.wapi
        #
        # Description of the file.
        #
        # Notes for the file.

        class GPUDevice(GPUObjectBase)
            # Docs on the class, one line per line of doc.

            method request_adapter_async of GPUPromise[GPUAdapter]
                # Docs on the method.
                arg options of structs.RequestAdapterOptions default None  # docs
                arg power of int nodefault

        flag TextureUsageFlags
            field MAP_READ = 1  # docs can also be a trailing comment

        enum PowerPreference
            field low_power = low-power

        remove class GPUFoo

    Keywords: class, flag, enum, struct, method, property, field, arg,
    with an "of <type>" tail for types, a "default <value>" tail for
    defaults (or "nodefault" for an explicitly empty default), an
    "= <value>" tail for flag and enum field values, and the
    "remove" keyword to mark an element as removed. Docs are comments:
    a trailing comment on the element line, and/or comment lines below it
    (classes and methods always get the latter). Banner comments (e.g.
    "# ---- like this ----") are ignored - usable as labels. A doc on the
    return value is not supported; it belongs in the method doc. Types,
    defaults and bases are all optional - an element can e.g. be a
    doc-only override. An entity may be declared in multiple pieces, which
    are merged (for scalars, the last declaration wins).
    """

    structure = {"meta": {}}
    meta = structure["meta"]
    filename_seen = fname is None  # without a fname, there is no filename line
    sep_seen = False  # whether the empty comment after the filename was seen
    desc_lines = []

    cls = None  # the dict of the current class
    method = None  # the dict of the current method
    field_parent = None  # the dict of the current flag / enum / struct
    field_kind = None
    last = None  # the dict that following comment lines are attached to
    doc_reset = set()  # ids of re-declared entities, whose old doc is replaced

    def add_doc(d, line):
        if id(d) in doc_reset:  # the first doc of a re-declaration replaces
            doc_reset.discard(id(d))
            d["doc"] = line
        else:
            d["doc"] = f"{d.get('doc', '')}\n{line}" if d.get("doc") else line

    for raw_line in text.replace("\r\n", "\n").split("\n"):
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith("#"):
            content = line[1:]
            if content.startswith(" "):
                content = content[1:]
            if re.match(r"^[-=]{2}", content):  # a banner (usable as a label)
                continue
            # The writer escapes a doc line that looks like a banner with an
            # extra space; lstrip so that it parses back without the space.
            content = content.lstrip()
            if last is not None:  # a doc line of the preceding element
                add_doc(last, content)
            elif not filename_seen:
                if fname is not None and content != fname:
                    raise RuntimeError(
                        f"The first line must be '# {fname}', got {line!r}"
                    )
                filename_seen = True
            elif not content and not desc_lines and not sep_seen:
                sep_seen = True  # the empty comment right after the filename
            elif _wapi_is_readme_ref(content):
                pass  # omitted from the metadata; the writer adds it back
            else:
                desc_lines.append(content)
            continue

        # Split off a trailing doc, e.g. "field MAP_READ = 1  # Can be read"
        m = re.match(r"^(.*?\S)\s+#\s?(.*)$", line)
        trailing_doc = m.group(2) if m else None
        body = m.group(1) if m else line

        keyword, _, rest = body.partition(" ")
        rest = rest.strip()
        delete = keyword == "remove"
        if delete:
            keyword, _, rest = rest.partition(" ")
            rest = rest.strip()

        if keyword in _wapi_keyword_sections:
            section = _wapi_keyword_sections[keyword]
            if keyword == "class":
                # Bases are written Python-style: class Foo(base1, base2)
                name, sep, tail = rest.partition("(")
                name = name.strip()
                if not name.isidentifier():
                    raise RuntimeError(f"Invalid {keyword} name {name!r} in: {body!r}")
                if sep:
                    if not tail.endswith(")"):
                        raise RuntimeError(
                            f"Expected '(<bases>)' after class {name}, got {tail!r}"
                        )
                    tail = tail[:-1].strip()  # the bases, comma-separated
            else:
                name, _, tail = rest.partition(" ")
                tail = tail.strip()
            entity = {"diff": "REMOVE"} if delete else {}
            if delete:
                if tail or not name.isidentifier():
                    raise RuntimeError(
                        f"Nothing expected after remove {keyword} {name}, got {tail!r}"
                    )
            elif keyword == "class":
                if tail:
                    entity["bases"] = [b.strip() for b in tail.split(",")]
            elif tail:
                raise RuntimeError(
                    f"Nothing expected after {keyword} {name}, got {tail!r}"
                )
            section_dict = structure.setdefault(section, {})
            if name in section_dict:  # allow declaring an entity in multiple pieces
                _wapi_check_redeclare(section_dict[name], entity, keyword, name)
                entity = dict_deep_merge(section_dict[name], entity)
                doc_reset.add(id(entity))
            section_dict[name] = entity
            cls = entity if (keyword == "class" and not delete) else None
            field_parent = entity if (keyword != "class" and not delete) else None
            field_kind = None if keyword == "class" else keyword
            method = None
            last = entity

        elif keyword in ("method", "property"):
            if cls is None:
                raise RuntimeError(
                    f"Encountered a {keyword} outside of a class: {body!r}"
                )
            name, _, tail = rest.partition(" of ")
            entity = {"diff": "REMOVE"} if delete else {}
            if delete:
                if tail or not name.isidentifier():
                    raise RuntimeError(
                        f"Nothing expected after remove {keyword} {name}, got {rest!r}"
                    )
            elif not name.isidentifier():
                raise RuntimeError(f"Invalid {keyword} name {name!r} in: {body!r}")
            elif tail:
                _wapi_check_type(tail.strip(), name)
                if keyword == "method":
                    entity["return_type"] = tail.strip()
                else:
                    entity["type"] = tail.strip()
            sub_key = "methods" if keyword == "method" else "properties"
            sub_dict = cls.setdefault(sub_key, {})
            if name in sub_dict:  # allow declaring an entity in multiple pieces
                _wapi_check_redeclare(sub_dict[name], entity, keyword, name)
                entity = dict_deep_merge(sub_dict[name], entity)
                doc_reset.add(id(entity))
            sub_dict[name] = entity
            method = entity if (keyword == "method" and not delete) else None
            last = entity

        elif keyword == "field":
            if field_parent is None:
                raise RuntimeError(
                    f"Encountered a field outside of a flag/enum/struct: {body!r}"
                )
            name, _, tail = rest.partition(" ")
            entity = {"diff": "REMOVE"} if delete else {}
            if delete:
                if tail:
                    raise RuntimeError(
                        f"Nothing expected after remove field {name}, got {tail!r}"
                    )
            elif not name.isidentifier():
                raise RuntimeError(f"Invalid field name {name!r} in: {body!r}")
            elif field_kind == "flag":
                if tail:
                    if not tail.startswith("= "):
                        raise RuntimeError(
                            f"Expected '= <value>' after flag field {name}, got {tail!r}"
                        )
                    entity["value"] = int(tail[2:])
            elif field_kind == "enum":
                if tail:
                    if not tail.startswith("= "):
                        raise RuntimeError(
                            f"Expected '= <value>' after enum field {name}, got {tail!r}"
                        )
                    entity["value"] = tail[2:].strip()
            else:  # struct
                if tail:
                    the_type, default = _wapi_parse_type_and_default(name, tail)
                    if the_type is not None:
                        entity["type"] = the_type
                    if default is not None:
                        entity["default"] = default
            fields_dict = field_parent.setdefault("fields", {})
            if name in fields_dict:  # allow declaring an entity in multiple pieces
                _wapi_check_redeclare(fields_dict[name], entity, "field", name)
                entity = dict_deep_merge(fields_dict[name], entity)
                doc_reset.add(id(entity))
            fields_dict[name] = entity
            last = entity

        elif keyword == "arg":
            if method is None:
                raise RuntimeError(f"Encountered an arg outside of a method: {body!r}")
            name, _, tail = rest.partition(" ")
            entity = {"diff": "REMOVE"} if delete else {}
            if delete:
                if tail:
                    raise RuntimeError(
                        f"Nothing expected after remove arg {name}, got {tail!r}"
                    )
            elif not name.isidentifier():
                raise RuntimeError(f"Invalid arg name {name!r} in: {body!r}")
            elif tail:
                the_type, default = _wapi_parse_type_and_default(name, tail)
                if the_type is not None:
                    entity["type"] = the_type
                if default is not None:
                    entity["default"] = default
            args_dict = method.setdefault("args", {})
            if name in args_dict:  # allow declaring an entity in multiple pieces
                _wapi_check_redeclare(args_dict[name], entity, "arg", name)
                entity = dict_deep_merge(args_dict[name], entity)
                doc_reset.add(id(entity))
            args_dict[name] = entity
            last = entity

        else:
            raise RuntimeError(f"Unknown keyword {keyword!r} in: {body!r}")

        if trailing_doc is not None:
            add_doc(entity, trailing_doc)

    # Trim blank lines at the start and end of the description
    while desc_lines and not desc_lines[0]:
        desc_lines.pop(0)
    while desc_lines and not desc_lines[-1]:
        desc_lines.pop()
    meta["description"] = "\n".join(desc_lines)

    if fname is not None and not filename_seen:
        raise RuntimeError(f"Expected '# {fname}' as the first line, got no comments")

    return structure


def prepare_structure_for_wapi(structure: dict) -> dict:
    """Prepare a structure for the wapi format, returning a new structure:

    * Entities marked with diff REMOVE are reduced to just that marker.
    * Empty doc strings, empty sub-dicts, and the meta filename are dropped
      - the wapi format does not store them. An empty default is kept: it
      is written as "nodefault", and means "no default" (removing a
      default that a base definition may have defined).
    """
    s = json.loads(json.dumps(structure))
    s.get("meta", {}).pop("filename", None)
    s.get("meta", {}).pop("notes", None)  # legacy: notes folded into description

    # Sub-dicts that hold named entities (args, fields, methods, ...) are
    # not representable when empty, unlike an entity dict that is empty
    # (e.g. "field red" for a field that has no attributes).
    container_keys = [
        *_section_names,
        "args",
        "fields",
        "properties",
        "methods",
    ]

    def fix(d):
        if d.get("diff") == "REMOVE":
            # A removed entity is just the marker (plus its doc - a remove
            # line can carry a doc, e.g. the reason of the removal)
            doc = d.get("doc", "")
            d.clear()
            d["diff"] = "REMOVE"
            if doc:
                d["doc"] = doc
            return
        for key, val in list(d.items()):
            if isinstance(val, dict):
                fix(val)
                if not val and key in container_keys:
                    del d[key]
            elif key == "doc" and val == "":
                del d[key]
            elif key == "bases" and val == []:
                del d[key]

    fix(s)
    return s


def complete_structure(structure: dict) -> dict:
    """Return a new structure in which the canonical keys are present even
    when empty, and in which the keys are in a canonical order: classes
    have bases/properties/methods, methods have args, flags/enums/structs
    have fields. Used for the json output, which is a complete artifact -
    the wapi format does not store empty containers.
    """

    def order(d, keys):
        new_dict = {key: d[key] for key in keys if key in d}
        for key, val in d.items():
            if key not in new_dict:
                new_dict[key] = val
        d.clear()
        d.update(new_dict)

    s = json.loads(json.dumps(structure))

    for class_dict in s.get("classes", {}).values():
        class_dict.setdefault("bases", [])
        class_dict.setdefault("properties", {})
        class_dict.setdefault("methods", {})
        order(class_dict, ("doc", "diff", "bases", "methods", "properties"))
        for method_dict in class_dict["methods"].values():
            method_dict.setdefault("args", {})
            order(method_dict, ("doc", "diff", "return_type", "args"))
        for prop_dict in class_dict["properties"].values():
            order(prop_dict, ("type", "doc", "diff"))
    for section in ("flags", "enums", "structs"):
        for entity_dict in s.get(section, {}).values():
            entity_dict.setdefault("fields", {})
            order(entity_dict, ("doc", "diff", "fields"))
            for field_name, field_dict in entity_dict["fields"].items():
                if section == "enums":
                    # The value of an enum field is derived from its name
                    # (also enforced by check_definition_structure)
                    field_dict.setdefault("value", enum_name_to_value(field_name))
                if section == "structs":
                    order(field_dict, ("type", "default", "doc", "diff"))
                else:
                    order(field_dict, ("value", "doc", "diff"))
    return s


def structure_to_wapi(structure: dict, fname: str) -> str:
    """Generate the wapi format for the given structure (the shape
    checked by check_definition_structure()). This is the inverse of
    wapi_to_structure(): parsing the result reproduces the structure.

    The first line mentions the given filename, then the meta section is
    written as a comment block: an empty comment line, the description
    (empty comment lines are paragraph breaks), and after another empty
    comment line the reference to the README. Docs are written as a
    trailing comment (single line) or as comment lines below the element
    (multi-line doc, and always for classes and methods). Elements are
    written in a fixed indentation (4 spaces per level), and sections are
    separated by banner comments.
    """

    lines = []

    def add_blank():
        if lines and lines[-1] != "":
            lines.append("")

    # Write the meta section as a comment block at the top
    lines.append(f"# {fname}")
    meta = structure.get("meta", {})
    description_lines = [
        line
        for line in meta.get("description", "").split("\n")
        if not _wapi_is_readme_ref(line)
    ]
    while description_lines and not description_lines[-1]:
        description_lines.pop()
    if description_lines:
        lines.append("#")
        for line in description_lines:
            lines.append(_wapi_comment_line(line))
    lines.append("#")
    lines.append("# " + _wapi_readme_ref)

    for section, section_dict in structure.items():
        if section == "meta" or not section_dict:
            continue
        keyword = _wapi_section_keywords[section]
        add_blank()
        lines.extend(_wapi_banner_lines(section, double=True))
        for name, entity_dict in section_dict.items():
            add_blank()
            if entity_dict.get("diff") == "REMOVE":
                _wapi_write_element(
                    lines,
                    f"remove {keyword} {name}",
                    entity_dict.get("doc", ""),
                    _wapi_indent,
                )
                continue
            if section == "classes":
                bases = entity_dict.get("bases", [])
                bases_str = f"({', '.join(bases)})" if bases else ""
                _wapi_write_element(
                    lines,
                    f"class {name}{bases_str}",
                    entity_dict.get("doc", ""),
                    _wapi_indent,
                    doc_on_new_line=True,
                )
                for sub_keyword, sub_key in (
                    ("property", "properties"),
                    ("method", "methods"),
                ):
                    for sub_name, sub_dict in entity_dict.get(sub_key, {}).items():
                        add_blank()
                        _wapi_write_class_child(
                            lines, sub_keyword, sub_name, sub_dict, _wapi_indent
                        )
            else:
                _wapi_write_element(
                    lines, f"{keyword} {name}", entity_dict.get("doc", ""), _wapi_indent
                )
                for field_name, field_dict in entity_dict.get("fields", {}).items():
                    _wapi_write_field(
                        lines, keyword, field_name, field_dict, _wapi_indent
                    )

    return "\n".join(lines).lstrip() + "\n"


def _wapi_comment_line(line: str) -> str:
    """Write a line of meta text or doc text as a comment. A line that
    looks like a banner is escaped with an extra space; a blank line
    becomes an empty comment (a paragraph break).
    """
    if not line:
        return "#"
    elif re.match(r"^[-=]{2}", line):
        return "#  " + line
    else:
        return ("# " + line).rstrip()


def _wapi_write_element(lines, element_line, doc, doc_indent, doc_on_new_line=False):
    """Write an element line, with its doc as a trailing comment (when the
    doc is a single line) or as comment lines below it (multi-line doc, and
    always when doc_on_new_line is True).
    """
    if doc and "\n" not in doc and not doc_on_new_line:
        lines.append(f"{element_line}  # {doc}")
    else:
        lines.append(element_line)
        if doc:
            for line in doc.split("\n"):
                comment = _wapi_comment_line(line)
                lines.append((doc_indent + comment).rstrip())


def _wapi_write_class_child(lines, keyword, name, d, indent):
    """Write a property or method of a class, including the method's args."""
    doc_indent = indent + _wapi_indent
    if d.get("diff") == "REMOVE":
        _wapi_write_element(
            lines, f"{indent}remove {keyword} {name}", d.get("doc", ""), doc_indent
        )
        return
    if keyword == "method":
        return_type = d.get("return_type")
        type_str = f" of {return_type}" if return_type else ""
        _wapi_write_element(
            lines,
            f"{indent}method {name}{type_str}",
            d.get("doc", ""),
            doc_indent,
            doc_on_new_line=True,
        )
        for arg_name, arg_dict in d.get("args", {}).items():
            _wapi_write_arg(lines, arg_name, arg_dict, doc_indent)
    else:
        type_str = f" of {d['type']}" if d.get("type") else ""
        _wapi_write_element(
            lines, f"{indent}property {name}{type_str}", d.get("doc", ""), doc_indent
        )


def _wapi_write_field(lines, kind, name, d, indent):
    """Write a field of a flag, enum, or struct."""
    doc_indent = indent + _wapi_indent
    if d.get("diff") == "REMOVE":
        _wapi_write_element(
            lines, f"{indent}remove field {name}", d.get("doc", ""), doc_indent
        )
        return
    if kind == "flag":
        value_str = f" = {d['value']}" if "value" in d else ""
        line = f"{indent}field {name}{value_str}"
    elif kind == "enum":
        value_str = f" = {d['value']}" if "value" in d else ""
        line = f"{indent}field {name}{value_str}"
    else:  # struct
        parts = [f"{indent}field {name}"]
        if d.get("type"):
            parts.append(f"of {d['type']}")
        default_part = _wapi_default_part(d)
        if default_part:
            parts.append(default_part)
        line = " ".join(parts)
    _wapi_write_element(lines, line, d.get("doc", ""), doc_indent)


def _wapi_write_arg(lines, name, d, indent):
    """Write an arg of a method."""
    doc_indent = indent + _wapi_indent
    if d.get("diff") == "REMOVE":
        _wapi_write_element(
            lines, f"{indent}remove arg {name}", d.get("doc", ""), doc_indent
        )
        return
    parts = [f"{indent}arg {name}"]
    if d.get("type"):
        parts.append(f"of {d['type']}")
    default_part = _wapi_default_part(d)
    if default_part:
        parts.append(default_part)
    _wapi_write_element(lines, " ".join(parts), d.get("doc", ""), doc_indent)


def _wapi_default_part(d):
    """The "default <value>" or "nodefault" part of an element line, or None
    when the element does not define a default (leaving whatever a base
    definition defines).
    """
    if "default" not in d:
        return None
    default_str = d["default"].strip()
    return f"default {default_str}" if default_str else "nodefault"

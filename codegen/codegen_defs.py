import json
import re
import tomllib

from codegen_utils import read_file, write_file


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
    elif fname.endswith(".toml"):
        structure = tomllib.loads(source)
    elif fname.endswith(".wapi"):
        structure = wapi_to_structure(source)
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
        raise RuntimeError(f"structure_to_toml(): unknown section(s): {unknown!r}")

    # Put sections in predefined order, with an ordered meta at the top
    meta = {"filename": fname}
    for meta_key in ["description", "notes"]:
        meta[meta_key] = structure["meta"][meta_key]
    s = {"meta": meta}
    for section in _section_names:
        s[section] = structure.get(section, {})

    check_definition_structure(s)

    if fname.endswith(".json"):
        text = structure_to_json(s)
    elif fname.endswith(".toml"):
        text = structure_to_toml(s)
    elif fname.endswith(".wapi"):
        text = structure_to_wapi(s)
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
                assert k in ("filename", "description", "notes")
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
                                elif method_dict_key == "returns":
                                    assert isinstance(method_dict_val, dict)
                                    for (
                                        return_dict_key,
                                        return_dict_val,
                                    ) in method_dict_val.items():
                                        if return_dict_key == "doc":
                                            assert isinstance(return_dict_val, str)
                                        elif return_dict_key == "type":
                                            assert isinstance(return_dict_val, str)
                                        else:
                                            raise RuntimeError(
                                                f"Invalid method returns dict key {return_dict_key!r}"
                                            )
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


# ----- TOML --------------------

_scalar_key_order = ("doc", "diff", "value", "type", "default", "bases")
_section_names = ("flags", "enums", "structs", "classes")
_child_table_keys = ("methods", "properties")
_banner_width = 100


def structure_to_toml(structure: dict) -> str:
    """Generate a nicely readable TOML representation of the given structure
    (the shape checked by check_definition_structure()).

    The "meta" section is written as a table first, so it survives a
    roundtrip. Each named entity becomes a table: flags, enums, structs,
    classes (e.g. "[flags.TextureUsageFlags]"), and the methods and
    properties of a class (e.g. "[classes.GPU.methods.foo]"). Deeper
    sub-dicts (fields, method args, returns) are written as dotted keys
    inside the entity's table, e.g. "args.width.type = 'int'", with blank
    lines between groups. Empty sub-dicts are written as inline tables
    (e.g. "args = {}"), so that the TOML parses back into the exact same
    structure.
    """

    lines = []

    # Write the meta section as a table, in a fixed key order
    meta = structure.get("meta", {})
    if meta:
        meta = {
            key: meta[key]
            for key in ("filename", "description", "notes")
            if key in meta
        }
        _toml_write_entity_table(lines, ["meta"], meta)

    # Write each section, separated by a banner
    for section, section_dict in structure.items():
        if section == "meta" or not section_dict:
            continue
        lines.append("")
        lines.extend(_toml_banner_lines(section, double=True))
        for name, item_dict in section_dict.items():
            if section == "classes":
                lines.append("")
                lines.extend(_toml_banner_lines(name))
            _toml_write_entity_table(lines, [section, name], item_dict)

    return "\n".join(lines).lstrip() + "\n"


def _toml_banner_lines(title: str, double: bool = False) -> list:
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


def _toml_write_entity_table(lines: list, path: list, d: dict) -> None:
    """Write the given dict as a TOML table, e.g. "[classes.GPU.methods.foo]".
    Non-dict values become plain keys, deeper sub-dicts become dotted keys,
    and the keys in _child_table_keys become tables of their own. The header
    is only written when the table has content of its own.
    """
    scalar_keys = [k for k in d if not isinstance(d[k], dict)]
    empty_keys = [k for k in d if isinstance(d[k], dict) and not d[k]]
    dotted_dict = {
        k: v
        for k, v in d.items()
        if isinstance(v, dict) and v and k not in _child_table_keys
    }
    child_keys = [k for k in d if k in _child_table_keys and d[k]]

    if scalar_keys or empty_keys or dotted_dict or not d:
        lines.append("")
        lines.append("[" + ".".join(_toml_key(p) for p in path) + "]")
        scalar_keys = [k for k in _scalar_key_order if k in scalar_keys] + [
            k for k in scalar_keys if k not in _scalar_key_order
        ]
        for key in scalar_keys:
            lines.append(f"{_toml_key(key)} = {_value_to_toml(d[key])}")
        for key in empty_keys:
            lines.append(f"{_toml_key(key)} = {{}}")

    if dotted_dict:
        _toml_write_dotted_dict(lines, [], dotted_dict)

    for key in child_keys:
        for sub_name, sub_dict in d[key].items():
            _toml_write_entity_table(lines, [*path, key, sub_name], sub_dict)


def _toml_write_dotted_dict(lines: list, path: list, d: dict) -> None:
    """Write the given dict as dotted keys under the given path, e.g.
    "args.width.type = 'int'". Sub-dict groups are separated by blank lines.
    """
    scalar_keys = [k for k in d if not isinstance(d[k], dict) or not d[k]]
    scalar_keys = [k for k in _scalar_key_order if k in scalar_keys] + [
        k for k in scalar_keys if k not in _scalar_key_order
    ]
    for key in scalar_keys:
        prefix = ".".join([*path, _toml_key(key)]) if path else _toml_key(key)
        val = d[key]
        if isinstance(val, dict):  # an empty dict, written inline
            lines.append(f"{prefix} = {{}}")
        else:
            lines.append(f"{prefix} = {_value_to_toml(val)}")

    first = True
    for key, val in d.items():
        if isinstance(val, dict) and val:
            if not first:
                lines.append("")
            first = False
            _toml_write_dotted_dict(lines, [*path, key], val)


def _toml_key(key: str) -> str:
    """Represent a dict key in TOML syntax, quoting it when it cannot be a bare key."""
    if re.match(r"^[A-Za-z0-9_-]+$", key):
        return key
    else:
        return json.dumps(key)


def _value_to_toml(val):
    """Represent a leaf value (or a list of leaf values) in TOML syntax.
    Multi-line strings are written as literal (triple-single-quoted) strings.
    """
    if isinstance(val, bool):
        return ["false", "true"][val]
    elif isinstance(val, (int, float)):
        return repr(val)
    elif isinstance(val, list):
        return "[" + ", ".join(_value_to_toml(v) for v in val) + "]"
    elif isinstance(val, str):
        if "\n" in val and "'''" not in val and not val.endswith("'"):
            return "'''\n" + val + "'''"
        elif "'" in val:
            return json.dumps(val)  # basic string, i.e. with escapes
        else:
            return f"'{val}'"
    else:
        raise RuntimeError(f"Only expected leaf values, not {val.__class__.__name__}")


# ----- WAPI (custom definitions format) --------------------

_wapi_section_keywords = {
    "flags": "flag",
    "enums": "enum",
    "structs": "struct",
    "classes": "class",
}
_wapi_keyword_sections = {v: k for k, v in _wapi_section_keywords.items()}
_wapi_indent = " " * 4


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
    if rest is not None:
        if rest == "nodefault":
            return the_type, ""
        elif rest.startswith("default ") and rest[8:].strip():
            return the_type, rest[8:].strip()
        else:
            raise RuntimeError(f"Invalid tail on {name!r}: {tail!r}")
    return the_type, None


def wapi_to_structure(text: str) -> dict:
    """Parse the wapi format for API definitions into a structure
    dict (the shape checked by check_definition_structure()).

    The format is keyword-driven; indentation is only cosmetic:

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

        delete class GPUFoo

    Keywords: class, flag, enum, struct, method, property, field, arg,
    with an "of <type>" tail for types, a "default <value>" tail for
    defaults (or "nodefault" for an explicitly empty default), and the
    "delete" keyword to mark an element as removed. Docs are comments:
    a trailing comment on the element line, and/or comment lines below it
    (classes and methods always get the latter). A doc on the return value is
    not supported; it belongs in the method doc. Types, defaults and bases
    are all optional - an element can e.g. be a doc-only override.
    """

    structure = {"meta": {}}
    meta = structure["meta"]
    desc_lines = []
    note_lines = []
    in_notes = False

    cls = None  # the dict of the current class
    method = None  # the dict of the current method
    field_parent = None  # the dict of the current flag / enum / struct
    field_kind = None
    last = None  # the dict that following comment lines are attached to

    def add_doc(d, line):
        d["doc"] = f"{d.get('doc', '')}\n{line}" if d.get("doc") else line

    for raw_line in text.replace("\r\n", "\n").split("\n"):
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith("#"):
            content = line[1:]
            if content.startswith(" "):
                content = content[1:]
            if re.match(r"^[-=]{2}", content):  # a banner
                continue
            elif last is None:  # still in the meta block at the top
                if not content:
                    in_notes = True
                elif in_notes:
                    note_lines.append(content)
                else:
                    desc_lines.append(content)
            else:
                add_doc(last, content)
            continue

        # Split off a trailing doc, e.g. "field MAP_READ = 1  # Can be read"
        m = re.match(r"^(.*?\S)\s+#\s?(.*)$", line)
        trailing_doc = m.group(2) if m else None
        body = m.group(1) if m else line

        keyword, _, rest = body.partition(" ")
        rest = rest.strip()
        delete = keyword == "delete"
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
                        f"Nothing expected after delete {keyword} {name}, got {tail!r}"
                    )
            elif keyword == "class":
                if tail:
                    entity["bases"] = [b.strip() for b in tail.split(",")]
            elif tail:
                raise RuntimeError(
                    f"Nothing expected after {keyword} {name}, got {tail!r}"
                )
            structure.setdefault(section, {})[name] = entity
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
                        f"Nothing expected after delete {keyword} {name}, got {rest!r}"
                    )
            elif tail:
                if keyword == "method":
                    entity["returns"] = {"type": tail.strip()}
                else:
                    entity["type"] = tail.strip()
            sub_key = "methods" if keyword == "method" else "properties"
            cls.setdefault(sub_key, {})[name] = entity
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
                        f"Nothing expected after delete field {name}, got {tail!r}"
                    )
            elif field_kind == "flag":
                if tail:
                    if not tail.startswith("= "):
                        raise RuntimeError(
                            f"Expected '= <value>' after flag field {name}, got {tail!r}"
                        )
                    entity["value"] = int(tail[2:])
            elif field_kind == "enum":
                if tail:
                    raise RuntimeError(
                        f"Nothing expected after enum field {name}, got {tail!r}"
                    )
            else:  # struct
                if tail:
                    the_type, default = _wapi_parse_type_and_default(name, tail)
                    if the_type is not None:
                        entity["type"] = the_type
                    if default is not None:
                        entity["default"] = default
            field_parent.setdefault("fields", {})[name] = entity
            last = entity

        elif keyword == "arg":
            if method is None:
                raise RuntimeError(f"Encountered an arg outside of a method: {body!r}")
            name, _, tail = rest.partition(" ")
            entity = {"diff": "REMOVE"} if delete else {}
            if delete:
                if tail:
                    raise RuntimeError(
                        f"Nothing expected after delete arg {name}, got {tail!r}"
                    )
            elif tail:
                the_type, default = _wapi_parse_type_and_default(name, tail)
                if the_type is not None:
                    entity["type"] = the_type
                if default is not None:
                    entity["default"] = default
            method.setdefault("args", {})[name] = entity
            last = entity

        else:
            raise RuntimeError(f"Unknown keyword {keyword!r} in: {body!r}")

        if trailing_doc is not None:
            add_doc(entity, trailing_doc)

    meta["description"] = "\n".join(desc_lines)
    meta["notes"] = "\n".join(note_lines)
    return structure


def prepare_structure_for_wapi(structure: dict) -> dict:
    """Prepare a structure for the wapi format, returning a new structure:

    * Any returns doc is folded into the method's doc, as a "Returns: ..."
      paragraph (dropping trivial None-docs), and a returns dict without a
      type is dropped - the wapi format has no place for a doc on the
      return value.
    * Entities marked with diff REMOVE are reduced to just that marker.
    * Empty doc strings, empty sub-dicts, and the meta filename are dropped
      - the wapi format does not store them. An empty default is kept: it
      is written as "nodefault", and means "no default" (removing a
      default that a base definition may have defined).
    """
    s = json.loads(json.dumps(structure))
    s.get("meta", {}).pop("filename", None)

    for enum_dict in s.get("enums", {}).values():
        for field_name, field_dict in enum_dict.get("fields", {}).items():
            value = field_dict.pop("value", None)
            if value is not None and value != enum_name_to_value(field_name):
                raise RuntimeError(
                    f"Enum field {field_name!r} has a non-derived value {value!r}"
                )

    for class_dict in s.get("classes", {}).values():
        for method_dict in class_dict.get("methods", {}).values():
            returns = method_dict.get("returns")
            if returns:
                rdoc = returns.pop("doc", "").strip()
                if rdoc and rdoc not in ("None", "None."):
                    doc = method_dict.get("doc", "").rstrip()
                    method_dict["doc"] = f"{doc}\n\nReturns: {rdoc}".strip()
                if not returns:
                    del method_dict["returns"]

    # Sub-dicts that hold named entities (args, fields, methods, ...) are
    # not representable when empty, unlike an entity dict that is empty
    # (e.g. "field red" for a field that has no attributes).
    container_keys = [
        *_section_names,
        "args",
        "fields",
        "properties",
        "methods",
        "returns",
    ]

    def fix(d):
        for key, val in list(d.items()):
            if key == "diff" and val == "REMOVE":
                d.clear()
                d["diff"] = "REMOVE"
            elif isinstance(val, dict):
                fix(val)
                if not val and key in container_keys:
                    del d[key]
            elif key == "doc" and val == "":
                del d[key]
            elif key == "bases" and val == []:
                del d[key]

    fix(s)
    return s


def structure_to_wapi(structure: dict) -> str:
    """Generate the wapi format for the given structure (the shape
    checked by check_definition_structure()). This is the inverse of
    wapi_to_structure(): parsing the result reproduces the structure.

    The meta section is written as a comment block at the top. Docs are
    written as a trailing comment (single line) or as comment lines below
    the element (multi-line doc, and always for classes and methods).
    Elements are written in a fixed indentation (4 spaces per level), and
    sections are separated by banner comments.
    """

    lines = []

    def add_blank():
        if lines and lines[-1] != "":
            lines.append("")

    # Write the meta section as a comment block at the top
    meta = structure.get("meta", {})
    for line in meta.get("description", "").split("\n"):
        lines.append(("# " + line).rstrip())
    if meta.get("notes"):
        lines.append("#")
        for line in meta["notes"].split("\n"):
            lines.append(("# " + line).rstrip())

    for section, section_dict in structure.items():
        if section == "meta" or not section_dict:
            continue
        keyword = _wapi_section_keywords[section]
        add_blank()
        lines.extend(_toml_banner_lines(section, double=True))
        for name, entity_dict in section_dict.items():
            add_blank()
            if entity_dict.get("diff") == "REMOVE":
                lines.append(f"delete {keyword} {name}")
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
                lines.append((doc_indent + "# " + line).rstrip())


def _wapi_write_class_child(lines, keyword, name, d, indent):
    """Write a property or method of a class, including the method's args."""
    doc_indent = indent + _wapi_indent
    if d.get("diff") == "REMOVE":
        lines.append(f"{indent}delete {keyword} {name}")
        return
    if keyword == "method":
        returns_type = d.get("returns", {}).get("type")
        type_str = f" of {returns_type}" if returns_type else ""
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
        lines.append(f"{indent}delete field {name}")
        return
    if kind == "flag":
        value_str = f" = {d['value']}" if "value" in d else ""
        line = f"{indent}field {name}{value_str}"
    elif kind == "enum":
        line = f"{indent}field {name}"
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
        lines.append(f"{indent}delete arg {name}")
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

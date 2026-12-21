import json

from codegen_utils import print, dict_deep_merge
from codegen_defs import read_definition_file, write_definition_file


def merge_defs():
    """Merge the structure definitions into a single definition for the base API."""

    # Read
    webgpu = read_definition_file("webgpu.toml")
    diff_docs = read_definition_file("diff_docs.toml")
    diff_base = read_definition_file("diff_base.toml")

    # Combine
    print("Merging")

    _report_dropped(diff_docs, webgpu, "diff_docs", allow_add=False)
    _check_args(diff_docs, webgpu, "diff_docs")
    api = dict_deep_merge(webgpu, diff_docs, allow_add=False)

    _report_dropped(diff_base, api, "diff_base", allow_add=True)
    _check_args(diff_base, api, "diff_base")
    api = dict_deep_merge(api, diff_base)

    print("Adding async props and methods")
    add_sync_properties_and_methods(api)

    api["meta"] = {
        "description": "Definition of the base wgpu API, derived from 'webgpu.toml', 'diff_base.toml', 'diff_docs.toml'.",
        "notes": "The full API, including docs, in one file. This does *not* include enums/flags/structs from any of the backends.",
    }

    write_definition_file(api, "wgpu_api.toml")
    write_definition_file(api, "wgpu_api.json")


def _report_dropped(diff: dict, base: dict, path: str, allow_add: bool):
    """Report diff content that the upcoming merge would silently drop,
    because its target is not present in the base - e.g. a typo, or a
    doc for an entity that another diff removes.
    """
    for key, val in diff.items():
        if val == "REMOVE":
            if key not in base:
                print(f"Warning: REMOVE, but not in base: {path}.{key}")
        elif isinstance(val, dict):
            if isinstance(base.get(key), dict):
                _report_dropped(val, base[key], f"{path}.{key}", allow_add)
            elif not allow_add:
                print(f"Warning: dropped in the merge, not in base: {path}.{key}")


def _check_args(diff: dict, base: dict, path: str):
    """Check that a diff does not add positional args to an existing method,
    and does not change kwonly of an existing arg - both change the signature
    and would break callers that pass the args positionally.
    """
    for cls_name, cls_diff in diff.get("classes", {}).items():
        if cls_diff == "REMOVE":
            continue
        for method_name, method_diff in cls_diff.get("methods", {}).items():
            if method_diff == "REMOVE":
                continue
            method_base = (
                base.get("classes", {})
                .get(cls_name, {})
                .get("methods", {})
                .get(method_name)
            )
            if method_base is None:
                continue  # the method as a whole is new; its args are free
            for arg_name, arg_diff in method_diff.get("args", {}).items():
                if arg_diff == "REMOVE":
                    continue
                arg_base = method_base.get("args", {}).get(arg_name)
                stub = f"{path}: {cls_name}.{method_name}.{arg_name}"
                if arg_base is None:
                    if not arg_diff.get("kwonly"):
                        raise RuntimeError(
                            f"{stub}: a diff cannot add a positional arg to an"
                            " existing method; give it kwonly = true"
                        )
                elif "kwonly" in arg_diff and arg_diff["kwonly"] != arg_base.get(
                    "kwonly", False
                ):
                    raise RuntimeError(
                        f"{stub}: a diff cannot change kwonly of an existing arg"
                    )


def add_sync_properties_and_methods(api: dict):
    """For every async method, add a sync variant."""
    for _class_name, class_dict in api["classes"].items():
        current_properties = class_dict.get("properties", {})
        current_prop_names = set(current_properties.keys())
        new_properties = {}
        for prop_name, prop_dict in current_properties.items():
            new_properties[prop_name] = prop_dict
            _make_prop_or_method_async(
                prop_name, prop_dict, current_prop_names, new_properties
            )
        class_dict["properties"] = new_properties

        current_methods = class_dict.get("methods", {})
        current_method_names = set(current_methods.keys())
        new_methods = {}
        for method_name, method_dict in current_methods.items():
            _make_prop_or_method_async(
                method_name, method_dict, current_method_names, new_methods
            )
        class_dict["methods"] = new_methods


def _make_prop_or_method_async(the_name, the_dict, current_names, new_collection):
    # Add the current dict as-is
    new_collection[the_name] = the_dict
    # Need to replace?
    type_str = the_dict["type"] if "type" in the_dict else the_dict["return_type"]
    if type_str.startswith(("GPUPromise[", "Promise[")):
        # Establish base name
        base_name = the_name
        if the_name.lower().endswith("async"):
            base_name = base_name[:-5].rstrip("_")
            if base_name in current_names:
                return  # no need to replicate, e.g. create_compute_pipeline
        # Create alt sync version
        sync_type = type_str.split("Promise[")[1].rstrip("]")
        sync_dict = json.loads(json.dumps(the_dict))
        if "type" in sync_dict:
            sync_dict["type"] = sync_type
        else:
            sync_dict["return_type"] = sync_type
        sync_dict["doc"] = f"The synchronous variant of {base_name}_async()."
        # Replace
        new_collection.pop(the_name)
        new_collection[base_name + "_async"] = the_dict
        new_collection[base_name + "_sync"] = sync_dict


if __name__ == "__main__":
    merge_defs()

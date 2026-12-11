import json
import re

from codegen_utils import print, dict_deep_merge
from codegen_defs import complete_structure, read_definition_file, write_definition_file


def merge_defs():
    """Merge the structure definitions into a single definition for the base API."""

    # Read
    webgpu = read_definition_file("webgpu.wapi")
    diff_base = read_definition_file("diff_base.wapi")
    diff_docs = read_definition_file("diff_docs.wapi")

    # Combine
    print("Merging")
    api = dict_deep_merge(webgpu, diff_base)
    _report_dropped(diff_docs, api, "diff_docs")
    api = dict_deep_merge(api, diff_docs, allow_add=False)

    print("Adding async props and methods")
    add_sync_properties_and_methods(api)

    # Make the json output a complete artifact: all canonical keys present
    # (also when empty), in a canonical order - including the value of enum
    # fields that the wapi files specify explicitly. The wapi writer
    # ignores the empty containers.
    api = complete_structure(api)

    api["meta"] = {
        "description": "Definition of the base wgpu API, derived from 'webgpu.wapi', 'diff_base.wapi', 'diff_docs.wapi'.\n\nThe full API, including docs, in one file. This does *not* include enums/flags/structs from any of the backends.",
    }

    write_definition_file(api, "wgpu_api.wapi")
    write_definition_file(api, "wgpu_api.json")


def _report_dropped(diff: dict, base: dict, path: str):
    """Report diff content that the upcoming merge (with allow_add=False)
    will silently drop, because its target is not present in the base -
    e.g. a typo, or a doc for an entity that another diff removes.
    """
    for key, val in diff.items():
        if isinstance(val, dict):
            if isinstance(base.get(key), dict):
                _report_dropped(val, base[key], f"{path}.{key}")
            else:
                print(f"Warning: dropped in the merge, not in base: {path}.{key}")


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
    type_str = the_dict.get("type") or the_dict.get("return_type")
    if not type_str:
        raise RuntimeError(
            f"Element {the_name!r} has no type, so no sync variant can be made"
        )
    if type_str.startswith(("GPUPromise[", "Promise[")):
        # Establish base name
        base_name = the_name
        if the_name.lower().endswith("async"):
            base_name = base_name[:-5].rstrip("_")
            if base_name in current_names:
                return  # no need to replicate, e.g. create_compute_pipeline
        # Create alt sync version. The promise wrapper is dropped, also
        # when it is part of a union (e.g. "GPUPromise[X] | None").
        sync_type = re.sub(r"\w*Promise\[([^\]]*)\]", r"\1", type_str)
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

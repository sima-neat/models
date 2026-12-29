"""Provide compile.py with Faster R-CNN's MPK audit and build outputs."""

import json
import math
import shutil

from model_registry.fetch import sha256_file
from model_utils.compile import find_one_mpk, read_mpk_manifest
from surgery import BACKBONE_SHAPE, BOX_HEAD_OUTPUTS, GRID_SHAPE, IMAGE, INPUT_SHAPE, REGION_GRID

COMPONENTS = ("backbone", "box_head")
INPUTS = {"backbone": (IMAGE, INPUT_SHAPE), "box_head": (REGION_GRID, GRID_SHAPE)}
# The EV74 steps that inference.py replaces with raw reads and writes. Any other, such as a tessellation, would reorder
# the values it reads as rows. A slice only drops the channel padding, which RawFormat.rows steps over.
HOST_KERNELS = {
    "quantization_transform",
    "dequantization_transform",
    "cast_transform",
    "slice_transform",
    "pass_through",
}
OUTPUT_SHAPES = {"backbone": [BACKBONE_SHAPE], "box_head": list(BOX_HEAD_OUTPUTS.values())}


def audit_mpk(archive, component):
    """Require one MLA segment, no host code, and the component's float32 inputs and outputs.

    model_utils.compile's audits expect one terminal kernel. The backbone's single output ends in its own
    dequantization or cast, and the box head's two end in a pass-through.
    """
    names, manifest = read_mpk_manifest(archive)
    plugins = sorted(manifest["plugins"], key=lambda plugin: plugin["sequence"])

    processors = [plugin["processor"] for plugin in plugins]
    elfs = [name for name in names if name.endswith(".elf")]
    libraries = [name for name in names if name.endswith(".so") or ".so." in name]
    if processors.count("MLA") != 1 or set(processors) != {"MLA", "EV74"} or len(elfs) != 1 or libraries:
        raise ValueError(f"Expected {component} in one MLA segment, got {processors}, {elfs} and {libraries}")

    check_host_steps(plugins, component)

    name, shape = INPUTS[component]
    inputs = {node["name"]: node["size"] for node in manifest["input_nodes"]}
    outputs = [node["size"] for node in plugins[-1]["output_nodes"]]
    if inputs != {name: float32_bytes(shape)} or outputs != [float32_bytes(size) for size in OUTPUT_SHAPES[component]]:
        raise ValueError(f"Unexpected {component} interface: inputs {inputs}, outputs {outputs}")


def check_host_steps(plugins, component):
    """Accept only EV74 steps that keep the order of the raw values."""
    for plugin in plugins:
        if plugin["processor"] != "EV74":
            continue

        kernel, parameters = plugin["config_params"]["kernel"], plugin["config_params"].get("params", {})
        if kernel not in HOST_KERNELS:
            raise ValueError(f"Unexpected {component} step on the EV74: {kernel}")

        if kernel == "slice_transform":
            begin, end, shape = parameters["begin"], parameters["end"], parameters["input_shape"]
            if any(begin) or end[:-1] != shape[:-1]:
                raise ValueError(f"Expected {component}'s slice to drop only channels, got {begin} to {end} of {shape}")


def float32_bytes(shape):
    return math.prod(shape) * 4


def save_outputs(work, output_dir, model_id, profile, graphs):
    """Copy the audited MPKs and record each one with the graph it came from."""
    output_dir.mkdir(parents=True)
    archives, outputs, derived_graphs = {}, [], []
    for component, graph in graphs.items():
        built = find_one_mpk(work / component)
        archive = output_dir / component / built.name
        archive.parent.mkdir()
        shutil.copyfile(built, archive)

        archives[component] = archive
        outputs.append(
            {
                "component_id": component,
                "mpk_path": f"{component}/{archive.name}",
                "mpk_sha256": sha256_file(archive)[0],
            }
        )
        derived_graphs.append({"component_id": component, "sha256": sha256_file(graph)[0]})

    document = {
        "model_id": model_id,
        "build_profile_id": profile,
        "compile_invocation_id": profile,
        "outputs": outputs,
        "derived_graphs": derived_graphs,
    }
    (output_dir / "compile-outputs.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

    return archives

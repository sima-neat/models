"""Join separately compiled parts of one component into one MPK, and check what an MPK reads, runs and returns."""

from __future__ import annotations

import copy
import io
import json
import math
import tarfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from model_utils.compile import read_mpk_manifest

Shapes = Mapping[str, Sequence[int]]  # tensor name to channels-last shape, in the graph's order


def merge_mpks(parts: Mapping[Path, Sequence[str]], destination: Path, inputs: Shapes, outputs: Shapes) -> None:
    """Write one MPK that runs the parts in order. parts maps each part's MPK to its graph's output names, and inputs
    follow the order the first ELF reads them, because Model.inference() binds tensors to that order.

    The first part reads every package input. A later part reads outputs of any earlier part, by name, but no package
    input, because Neat 0.6.2 hands those to the first ELF only. The first part has to return such an input again,
    joined to a tensor it computes, because the compiler copies an unchanged input on the A65 instead. Neat returns
    only what the last ELF writes, so some part must read every earlier output.
    """
    known: dict[str, tuple[str, list[int]]] = {}  # graph name to the name and shape in the joined MPK
    unread = set(inputs)
    casts, programs, tail = [], [], []

    for index, (archive, output_names) in enumerate(parts.items()):
        before, program, after = _steps(archive)
        names, types = {}, {}

        for cast in before:
            name, shape = cast["input_nodes"][0]["name"], _cast_shape(cast, "float32", "bfloat16", archive)
            if name in inputs:
                _require(index == 0, f"{archive.name} reads the package input {name}, only the first part can")
                known[name] = f"input/{name}", list(inputs[name])
                casts.append(_renamed(cast, f"input/{name}", {cast["output_nodes"][0]["name"]: f"input/{name}"}))
            _require(name in known, f"{archive.name} reads {name}, which no earlier part or package input gives")
            joined_name, written_shape = known[name]
            _require(shape == written_shape, f"{name} is {written_shape} where written and {shape} where read")
            _require(index == 0 or shape[-1] % 16 == 0, f"{name} {shape} needs a last axis that is a multiple of 16")
            unread.discard(name)
            names[cast["output_nodes"][0]["name"]], types[cast["output_nodes"][0]["name"]] = joined_name, shape

        for node in program["output_nodes"]:
            names[node["name"]], types[node["name"]] = f"MLA_{index}/{node['name']}", _shape_read(after, node)

        joined = _renamed(program, f"MLA_{index}", names)
        # Neat needs the type of each tensor between two ELFs. The compiler writes only its name and size.
        for key, nodes in (("input_types", "input_nodes"), ("output_types", "output_nodes")):
            joined["config_params"][key] = [
                {"scalar": "bfloat16", "shape": types[node["name"]]} for node in program[nodes]
            ]
        programs.append(joined)

        if index == len(parts) - 1:
            tail = [_renamed(step, step["name"], names) for step in after]
            break
        returned = [step for step in after if step["config_params"]["kernel"] != "pass_through"]
        _require(len(returned) == len(output_names), f"{archive.name} returns {len(returned)} of {list(output_names)}")
        for cast in returned:
            shape = _cast_shape(cast, "bfloat16", "float32", archive)
            # The compiler leaves the graph's name out when a part has one output.
            name = output_names[0] if len(returned) == 1 else cast["output_nodes"][0]["name"].rpartition("/")[2]
            _require(name in output_names, f"{archive.name} returns {name}, expected {list(output_names)}")
            _require(name not in known and name not in inputs, f"two tensors are called {name}")
            known[name] = names[cast["input_nodes"][0]["name"]], shape
            unread.add(name)

    _require(not unread, f"no part reads {sorted(unread)}")
    steps = [step | {"sequence": number} for number, step in enumerate([*casts, *programs, *tail], start=1)]
    _write(list(parts), destination, inputs, steps)
    audit_mpk(destination, inputs, outputs, elf_count=len(parts))


def audit_mpk(archive: Path, inputs: Shapes, outputs: Shapes, *, elf_count: int = 1) -> None:
    """Require elf_count ELFs in a row, no A65 step, and exactly the given FP32 inputs and outputs, in order."""
    files, manifest = read_mpk_manifest(archive)
    steps = sorted(manifest["plugins"], key=lambda step: step["sequence"])
    processors = "".join({"MLA": "M", "EV74": "e"}.get(step["processor"], "?") for step in steps)
    _require(
        processors.strip("e") == "M" * elf_count,
        f"{archive.name} has steps {processors} (M is MLA, e is EV74), expected {elf_count} M in a row",
    )
    elfs = [name for name in files if name.endswith(".elf")]
    executables = [step["resources"]["executable"] for step in steps if step["processor"] == "MLA"]
    _require(sorted(executables) == sorted(elfs), f"{archive.name} runs {executables} and holds {elfs}")

    read = [(node["name"], node["size"]) for node in manifest["input_nodes"]]
    expected = [(name, 4 * math.prod(shape)) for name, shape in inputs.items()]
    _require(read == expected, f"{archive.name} lists inputs {read}, expected {expected}")
    order = _input_order(steps)
    _require(order == list(inputs), f"{archive.name}'s first ELF reads {order}, expected {list(inputs)}")

    returned = [node["size"] for node in steps[-1]["output_nodes"]]
    _require(
        returned == [4 * math.prod(shape) for shape in outputs.values()], f"{archive.name} returns {returned} bytes"
    )
    # Model Compiler 3.0.1.0 does not list a package's outputs, and Neat takes them from the last step.
    if "output_nodes" in manifest:
        published = [(node["name"], node["size"]) for node in manifest["output_nodes"]]
        written = [(node["name"], node["size"]) for node in steps[-1]["output_nodes"]]
        _require(published == written, f"{archive.name} lists outputs {published}, but its last step writes {written}")
    if len(outputs) > 1:
        names = [node["name"].rpartition("/")[2] for node in steps[-1]["input_nodes"]]
        _require(names == list(outputs), f"{archive.name} returns {names}, expected {list(outputs)}")


def _steps(archive: Path) -> tuple[list[dict], dict, list[dict]]:
    """The steps before a part's one ELF, the ELF, and the steps after it."""
    steps = sorted(read_mpk_manifest(archive)[1]["plugins"], key=lambda step: step["sequence"])
    programs = [index for index, step in enumerate(steps) if step["processor"] == "MLA"]
    _require(len(programs) == 1, f"{archive.name} has {len(programs)} ELFs, expected 1")
    others = [step["name"] for step in steps if step["processor"] not in ("MLA", "EV74")]
    _require(not others, f"{archive.name} runs {others} outside the MLA and the EV74, such as a copy of an input")
    return steps[: programs[0]], steps[programs[0]], steps[programs[0] + 1 :]


def _input_order(steps: list[dict]) -> list[str]:
    """The package inputs in the order the first ELF reads them, each through its cast."""
    program = next(index for index, step in enumerate(steps) if step["processor"] == "MLA")
    source = {cast["output_nodes"][0]["name"]: cast["input_nodes"][0]["name"] for cast in steps[:program]}
    return [source[node["name"]] for node in steps[program]["input_nodes"]]


def _cast_shape(step: dict, source: str, target: str, archive: Path) -> list[int]:
    """The shape of a cast that joining removes or shares. Any other step there would change the values."""
    parameters = step["config_params"].get("params", {})
    found = step["config_params"]["kernel"], parameters.get("in_dtype"), parameters.get("out_dtype")
    _require(
        found == ("cast_transform", source, target) and parameters["input_shapes"] == parameters["output_shapes"],
        f"{archive.name}: expected a cast from {source} to {target} at the part's edge, found {step['name']} {found}",
    )
    return parameters["input_shapes"][0]


def _shape_read(steps: list[dict], node: dict) -> list[int]:
    """The shape of an ELF's output, which only the step that reads it states."""
    for step in steps:
        for read, shape in zip(step["input_nodes"], step["config_params"].get("params", {}).get("input_shapes", [])):
            if read["name"] == node["name"] and 2 * math.prod(shape) == node["size"]:
                return shape
    raise ValueError(f"no step reads {node} as BF16")


def _renamed(step: dict, name: str, tensors: Mapping[str, str]) -> dict:
    step = copy.deepcopy(step) | {"name": name}
    for node in [*step["input_nodes"], *step["output_nodes"]]:
        node["name"] = tensors.get(node["name"], node["name"])
    return step


def _write(parts: Sequence[Path], destination: Path, inputs: Shapes, steps: list[dict]) -> None:
    name = destination.name.removesuffix("_mpk.tar.gz")
    # When the compiler lists a package's outputs, the last part's manifest has them.
    manifest = read_mpk_manifest(parts[-1])[1]
    manifest |= {"name": name, "model_path": None, "model_checksum": None, "plugins": steps}
    manifest["input_nodes"] = [
        {"name": key, "type": "buffer", "size": 4 * math.prod(shape), "input_range": None}
        for key, shape in inputs.items()
    ]
    text = json.dumps(manifest, indent=4).encode()
    entry = tarfile.TarInfo(f"{name}_mpk.json")
    entry.size = len(text)

    written = set()
    with tarfile.open(destination, "w:gz") as target:
        target.addfile(entry, io.BytesIO(text))
        for part in parts:
            with tarfile.open(part, "r:gz") as source:
                for member in source.getmembers():
                    # Each part's ELF, and the layer statistics the compiler names after it.
                    if member.name.endswith((".elf", "_mla_stats.yaml")):
                        _require(member.name not in written, f"two parts hold {member.name}")
                        written.add(member.name)
                        target.addfile(member, source.extractfile(member))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)

"""Run EdgeTAM's compilation workers, profile checks, precision-annotation plumbing, MPK audit and output saving."""

from __future__ import annotations

import json
import multiprocessing
import shutil
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from calibration import calibration_sets
from model_registry.fetch import sha256_file
from model_registry.model import load_model as load_metadata
from model_utils.compile import find_one_mpk, read_mpk_manifest
from surgery import COMPONENTS, INTERFACES

# The terminal EV74 plugin only converts the MLA result to the float32 interface.
OUTPUT_KERNELS = {"pass_through", "cast_transform", "dequantization_transform"}


def profile_parameters(model_dir: Path, profile_id: str) -> dict[str, dict[str, Any]]:
    """Each component's parameters in a build profile, which must bind the four components in COMPONENTS order."""
    profiles = [profile for profile in load_metadata(model_dir)["build_profiles"] if profile["id"] == profile_id]
    if len(profiles) != 1:
        raise ValueError(f"model.yaml declares no build profile {profile_id!r}")

    parameters = {binding["id"]: binding["parameters"] for binding in profiles[0]["components"]}
    if list(parameters) != COMPONENTS:
        raise ValueError(f"build profile {profile_id} must bind {', '.join(COMPONENTS)} in order")

    return parameters


def check_profile_id(profile_id: str, parameters: dict[str, dict[str, Any]]) -> None:
    """The profile ID is each component's precision token, in component order and with a repeated token written once
    (naming-conventions.yaml)."""
    tokens = []
    for component in COMPONENTS:
        token = parameters[component]["precision"]
        if not tokens or tokens[-1] != token:
            tokens.append(token)
    if profile_id != "_".join(tokens):
        raise ValueError(f"build profile {profile_id!r} must be named {'_'.join(tokens)!r} after its precisions")


def save_calibration_sets(
    graphs: dict[str, Path],
    dataset: Path,
    clips: int,
    sample_counts: dict[str, int],
    check_frames: int,
    build_dir: Path,
) -> dict[str, Path]:
    """Save each component's CalibrationSet in build_dir and return the paths.

    The sets wait on disk and go out of scope here, so this process holds no calibration data while a component
    builds.
    """
    paths = {}
    for component, calibration in calibration_sets(graphs, dataset, clips, sample_counts, check_frames).items():
        paths[component] = build_dir / f"{component}-calibration.pkl"
        calibration.save(paths[component])
    return paths


def value_readers(model: onnx.ModelProto) -> dict[str, list[onnx.NodeProto]]:
    """Map each tensor value name in model to the list of nodes that read it."""
    readers: dict[str, list[onnx.NodeProto]] = defaultdict(list)
    for node in model.graph.node:
        for value in node.input:
            readers[value].append(node)
    return readers


def fused_operation(node: onnx.NodeProto, readers: dict[str, list[onnx.NodeProto]]) -> onnx.NodeProto:
    """The operation a precision annotation follows: the Relu the compiler fuses into a convolution, or the node."""
    after = readers[node.output[0]]
    return after[0] if node.op_type == "Conv" and [reader.op_type for reader in after] == ["Relu"] else node


def first_operations(
    readers: dict[str, list[onnx.NodeProto]], value: str, layout_ops: set[str]
) -> list[onnx.NodeProto]:
    """The operations that read value, looking through layout operations."""
    operations = []
    for reader in readers[value]:
        if reader.op_type in layout_ops:
            for output in reader.output:
                operations.extend(first_operations(readers, output, layout_ops))
        else:
            operations.append(reader)
    return operations


def insert_precision_annotations(model: onnx.ModelProto, marks: dict[str, str]) -> None:
    """Annotate each marked operation's output with its precision for the compiler, in place."""
    nodes = []
    for node in model.graph.node:
        nodes.append(node)
        if node.name in marks:
            value = node.output[0]
            node.output[0] = f"{value}/unannotated"
            nodes.append(
                onnx.helper.make_node(
                    "AnnotatePrecision",
                    [node.output[0]],
                    [value],
                    name=f"{node.name}/AnnotatePrecision",
                    domain="ai.sima",
                    precision=marks[node.name],
                )
            )
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.opset_import.append(onnx.helper.make_opsetid("ai.sima", 1))


def annotated_precisions(graph: onnx.ModelProto) -> Counter[str]:
    """How many AnnotatePrecision nodes in graph give each precision."""
    return Counter(
        onnx.helper.get_attribute_value(attribute).decode()
        for node in graph.graph.node
        if node.op_type == "AnnotatePrecision"
        for attribute in node.attribute
        if attribute.name == "precision"
    )


def run_in_subprocess(target: Callable[..., None], component: str, **arguments: Any) -> None:
    """Run target(component, **arguments) in its own process, so the compiler's memory returns to the system after it.

    A process that raises or is killed, as one out of memory is, exits with a nonzero code, which fails the build.
    """
    process = multiprocessing.get_context("spawn").Process(target=run_worker, args=(target, component, arguments))
    process.start()
    process.join()

    if process.exitcode != 0:
        raise RuntimeError(f"{target.__name__} failed for {component} with exit code {process.exitcode}")


def run_worker(target: Callable[..., None], component: str, arguments: dict[str, Any]) -> None:
    # The Model Compiler can report a failure as SystemExit(None), which would end this process with code 0.
    try:
        target(component, **arguments)
    except BaseException as error:
        raise RuntimeError(f"{target.__name__} failed for {component}; the log above names the cause") from error


def reference_outputs(graph: Path, names: list[str], inputs: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """The converted FP32 graph's outputs in ONNX Runtime, each stacked over the inputs."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
    results = [session.run(names, feeds) for feeds in inputs]

    return {name: np.stack(values) for name, values in zip(names, zip(*results), strict=True)}


def channels_first(value: np.ndarray, shape: list[int]) -> np.ndarray:
    """A compiled component's output, whose 4D values are channels-last, as the float32 value the ONNX graph gives."""
    value = np.asarray(value, np.float32)
    if len(shape) == 4:
        value = value.reshape(shape[0], shape[2], shape[3], shape[1]).transpose(0, 3, 1, 2)
    return value.reshape(shape)


def cosine(expected: np.ndarray, actual: np.ndarray) -> float:
    expected, actual = expected.ravel().astype(np.float64), actual.ravel().astype(np.float64)
    return float(expected @ actual / max(np.linalg.norm(expected) * np.linalg.norm(actual), 1e-12))


def read_single_mla_mpk(archive: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Require one MLA segment with no host code, and return the manifest and its last plugin."""
    names, manifest = read_mpk_manifest(archive)
    elfs = [name for name in names if name.endswith(".elf")]
    # A shared object is host code, whatever plugin loads it.
    shared_objects = [name for name in names if name.endswith(".so") or ".so." in name]
    plugins = sorted(manifest.get("plugins", []), key=lambda item: item.get("sequence", 0))
    processors = [str(plugin.get("processor", "")).upper() for plugin in plugins]

    # Only the MLA and EV74 may run a plugin, so CPU, A65, APU and an unnamed processor all fail.
    if len(elfs) != 1 or shared_objects or processors.count("MLA") != 1 or set(processors) - {"MLA", "EV74"}:
        raise RuntimeError(
            f"invalid MPK {archive.name}: {len(elfs)} ELF(s), shared objects {shared_objects}, "
            f"plugins run on {processors}"
        )

    return manifest, plugins[-1]


def save_outputs(
    build_dir: Path, output_dir: Path, model_id: str, profile_id: str, compiled_graphs: dict[str, Path]
) -> dict[str, Path]:
    """Copy each component's audited MPK from build_dir and record it with the graph it was compiled from."""
    graph_hashes = {component: sha256_file(compiled_graphs[component])[0] for component in COMPONENTS}

    archives = {}
    for component in COMPONENTS:
        built = find_one_mpk(build_dir / component)
        archives[component] = output_dir / component / built.name
        archives[component].parent.mkdir(parents=True)
        shutil.copyfile(built, archives[component])

    document = {
        "model_id": model_id,
        "build_profile_id": profile_id,
        "compile_invocation_id": profile_id,
        "outputs": [
            {
                "component_id": component,
                "mpk_path": f"{component}/{archives[component].name}",
                "mpk_sha256": sha256_file(archives[component])[0],
            }
            for component in COMPONENTS
        ],
        "derived_graphs": [{"component_id": component, "sha256": graph_hashes[component]} for component in COMPONENTS],
    }
    (output_dir / "compile-outputs.json").write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    return archives


def audit_mpk(archive: Path, component: str) -> None:
    """Require the whole component on one MLA segment, with no host code, and its declared float32 interface."""
    manifest, terminal = read_single_mla_mpk(archive)
    interface = INTERFACES[component]

    inputs = {node.get("name"): node.get("size") for node in manifest.get("input_nodes", [])}
    expected = {name: int(np.prod(shape)) * 4 for name, shape in interface["inputs"].items()}
    if inputs != expected:
        raise RuntimeError(f"{component} MPK input interface {inputs}, expected {expected}")

    kernel = str(terminal.get("config_params", {}).get("kernel", ""))
    outputs = sorted(node.get("size") for node in terminal.get("output_nodes", []))
    if kernel not in OUTPUT_KERNELS or outputs != sorted(
        int(np.prod(shape)) * 4 for shape in interface["outputs"].values()
    ):
        raise RuntimeError(f"{component} MPK output interface mismatch: kernel {kernel!r}, sizes {outputs}")

#!/usr/bin/env python3
r"""Quantize EdgeTAM's four converted per-frame graphs and compile each into a Modalix MPK.

Run it from the repository root in a Model Compiler environment with this checkout's tools installed (step 5 of
docs/getting-started.md), on the four graphs the conversion wrote (step 4). Pass them in conversion.outputs order.
$calibration is the davis-2017-cal archive that step 3 fetches, or its extracted davis directory with cal.txt, the
cal/<sequence>/ frames and the annotations/<sequence>/ masks.

    python models/edgetam/scripts/compile.py \
        --model build/edgetam/onnx/image_encoder.onnx \
        --model build/edgetam/onnx/memory_attention.onnx \
        --model build/edgetam/onnx/mask_decoder.onnx \
        --model build/edgetam/onnx/memory_encoder.onnx \
        --build-profile w16a16_w8a16_w16a16_w8a8 \
        --dataset "$calibration" \
        --output-dir build/edgetam/w16a16_w8a16_w16a16_w8a8

calibration.py tracks one object through each of 12 seeded cal sequences with the FP32 graphs. Every component
calibrates on 20 of its inputs from the first 11 clips, and the run prints each quantized component's agreement with
FP32 on 8 frames of the 12th. A W16A16 image encoder runs its GELUs as INT8 lookup tables, marked by
quantize.apply_mixed_precision on a copy of its graph. Each component quantizes and compiles in its own process. The run
writes, under build/edgetam/w16a16_w8a16_w16a16_w8a8:

    image_encoder/edgetam_w16a16_w8a16_w16a16_w8a8_image_encoder_mpk.tar.gz
    memory_attention/edgetam_w16a16_w8a16_w16a16_w8a8_memory_attention_mpk.tar.gz
    mask_decoder/edgetam_w16a16_w8a16_w16a16_w8a8_mask_decoder_mpk.tar.gz
    memory_encoder/edgetam_w16a16_w8a16_w16a16_w8a8_memory_encoder_mpk.tar.gz
    compile-outputs.json

Prepare a local build for inference in docs/local-development.md lays these files out as the package inference.py reads,
and the benchmarks take each MPK as an --mpk.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import shutil
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from afe.apis.defines import InputName, gen2_target
from afe.apis.loaded_net import load_model
from afe.core.configs import QuantizationPrecision
from afe.load.importers.general_importer import onnx_source
from calibration import CalibrationSet, calibration_sets, channels_last, prepare_calibration_data
from model_registry.fetch import sha256_file
from model_registry.model import load_model as load_metadata
from model_utils.compile import (
    compiler_log_level,
    find_one_mpk,
    parse_arguments,
    read_mpk_manifest,
    temporary_build_dir,
)
from quantize import INT8_GELUS, apply_mixed_precision, int8_gelus, quantization_config
from surgery import COMPONENTS, INTERFACES

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "edgetam"
# Cal sequences tracked for calibration, the first frame of each prompted. The last one only checks the quantized
# components, on CHECK_FRAMES of its frames, and is not calibrated on.
CALIBRATION_CLIPS = 12
CHECK_FRAMES = 8
# The terminal EV74 plugin only converts the MLA result to the float32 interface.
OUTPUT_KERNELS = {"pass_through", "cast_transform", "dequantization_transform"}


def compile_model(graphs: dict[str, Path], output_dir: Path, profile_id: str, dataset: Path | None) -> dict[str, Path]:
    """Track the calibration clips, then quantize, check and compile each component in its own process, in
    COMPONENTS order; return each component's audited MPK."""
    parameters = _component_parameters(profile_id)
    check_profile_id(profile_id, parameters)
    if dataset is None:
        raise ValueError(
            "every EdgeTAM component calibrates; pass --dataset, the davis-2017-cal archive or its extracted directory"
        )
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    sample_counts = {component: int(parameters[component]["calibration_samples"]) for component in COMPONENTS}
    with temporary_build_dir() as build_dir:
        calibration_paths = save_calibration_sets(graphs, dataset, sample_counts, build_dir)
        archives, graph_hashes = {}, {}
        for component in COMPONENTS:
            build = ComponentBuild(
                component=component,
                graph=graphs[component],
                marked_graph=build_dir / f"{component}-annotated.onnx",
                calibration=calibration_paths[component],
                build_dir=build_dir / "mpk" / component,
                profile_id=profile_id,
                model_name=f"{MODEL_ID}_{profile_id}_{component}",
                parameters=parameters[component],
            )
            run_in_process(build_component, build)
            # Hash the graph the compiler imported: the marked copy when the GELUs run in INT8.
            compiled_graph = build.marked_graph if int8_gelus(component, build.parameters) else build.graph
            graph_hashes[component] = sha256_file(compiled_graph)[0]
            built = find_one_mpk(build.build_dir)
            archives[component] = output_dir / component / built.name
            archives[component].parent.mkdir(parents=True)
            shutil.copyfile(built, archives[component])
        write_compile_outputs(output_dir, profile_id, archives, graph_hashes)
    return archives


def save_calibration_sets(
    graphs: dict[str, Path], dataset: Path, sample_counts: dict[str, int], build_dir: Path
) -> dict[str, Path]:
    """Save each component's CalibrationSet in build_dir and return the paths.

    The sets wait on disk and go out of scope here, so this process holds no calibration data while a component
    builds.
    """
    paths = {}
    for component, calibration in calibration_sets(
        graphs, dataset, CALIBRATION_CLIPS, sample_counts, CHECK_FRAMES
    ).items():
        paths[component] = build_dir / f"{component}-calibration.pkl"
        calibration.save(paths[component])
    return paths


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    image_encoder, memory_attention, mask_decoder, memory_encoder = arguments.models
    graphs = {
        "image_encoder": image_encoder,
        "memory_attention": memory_attention,
        "mask_decoder": mask_decoder,
        "memory_encoder": memory_encoder,
    }
    archives = compile_model(graphs, arguments.output_dir, arguments.build_profile, arguments.dataset)
    for component, archive in archives.items():
        print(f"Compiled {component} MPK: {archive}", flush=True)
    return 0


@dataclass(frozen=True)
class ComponentBuild:
    """What the process that quantizes and compiles one component needs."""

    component: str
    graph: Path
    # Where a component that runs its GELUs in INT8 writes its graph with them marked, in the temporary directory.
    marked_graph: Path
    calibration: Path
    build_dir: Path
    profile_id: str
    model_name: str
    parameters: dict[str, Any]


def build_component(build: ComponentBuild) -> None:
    """Quantize, check and compile one component into its build_dir."""
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    calibration = CalibrationSet.load(build.calibration)
    quantized = quantize_component(build, calibration.samples)
    check_against_fp32(quantized, build, calibration.checks)
    compile_component(quantized, build)


def quantize_component(build: ComponentBuild, samples: list[dict[str, np.ndarray]]) -> Any:
    """Import the component's graph, with its GELUs marked INT8 if it runs them so, and quantize it on the samples."""
    component, parameters = build.component, build.parameters
    gelus = int8_gelus(component, parameters)
    source = build.graph
    if gelus:
        converted = onnx.load(build.graph)
        marked = apply_mixed_precision(converted, build.profile_id)
        if marked is converted:
            raise RuntimeError(f"{build.profile_id} runs the {component} GELUs in INT8, but none were marked")
        source = build.marked_graph
        onnx.save(marked, source)
        marks = annotated_precisions(marked)
        print(f"Marked {marks['int8']} {component} GELUs INT8 and the {marks['bfloat16']} operations after them BF16")
    importer = onnx_source(
        str(source),
        shape_dict={key: tuple(shape) for key, shape in INTERFACES[component]["inputs"].items()},
        layout="NCHW",
        flexible_batch_size=False,
    )
    print(f"Quantizing {component} as {parameters['precision']} with {len(samples)} samples", flush=True)
    try:
        quantized = load_model(importer, target=gen2_target).quantize(
            calibration_data=prepare_calibration_data(component, samples),
            quantization_config=quantization_config(parameters),
            model_name=build.model_name,
            log_level=compiler_log_level(),
        )
    except SystemExit as error:
        raise RuntimeError(f"quantizing {component} failed; the AFE log above names the cause") from error
    if gelus:
        require_int8_gelus(quantized, component)
    return quantized


def compile_component(quantized: Any, build: ComponentBuild) -> None:
    """Compile the quantized component into build_dir and audit its MPK."""
    build.build_dir.mkdir(parents=True)
    try:
        quantized.compile(output_path=str(build.build_dir), log_level=compiler_log_level())
    except SystemExit as error:
        raise RuntimeError(f"compiling {build.component} failed; the AFE log above names the cause") from error
    audit_mpk(find_one_mpk(build.build_dir), build.component)


def _component_parameters(profile_id: str) -> dict[str, dict[str, Any]]:
    profiles = [profile for profile in load_metadata(MODEL_DIR)["build_profiles"] if profile["id"] == profile_id]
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


def annotated_precisions(graph: onnx.ModelProto) -> Counter[str]:
    """How many AnnotatePrecision nodes in graph give each precision."""
    return Counter(
        onnx.helper.get_attribute_value(attribute).decode()
        for node in graph.graph.node
        if node.op_type == "AnnotatePrecision"
        for attribute in node.attribute
        if attribute.name == "precision"
    )


def require_int8_gelus(quantized: Any, component: str) -> None:
    """Fail unless every listed GELU runs in INT8; ignored annotations would silently build the BF16 erf."""
    gelus = sum(
        getattr(node.ir, "quant_config", None) is not None
        and type(node.ir.operation).__name__ == "GeluOp"
        and node.ir.quant_config.quantization_precision.value == QuantizationPrecision.INT_8
        for node in quantized._net.iter_nodes_recursive()
    )
    if gelus != INT8_GELUS[component][1]:
        raise RuntimeError(f"{gelus} of {INT8_GELUS[component][1]} {component} GELUs run in INT8")


def check_against_fp32(quantized: Any, build: ComponentBuild, checks: list[dict[str, np.ndarray]]) -> None:
    """Print each quantized output's cosine with the FP32 graph's on the check clip; fail when one is not finite.

    The cosine is a diagnostic of one component on FP32 inputs. accuracy.py measures what the build profile's
    components do together.
    """
    import onnxruntime as ort

    outputs = INTERFACES[build.component]["outputs"]
    session = ort.InferenceSession(str(build.graph), providers=["CPUExecutionProvider"])
    expected, actual = {key: [] for key in outputs}, {key: [] for key in outputs}
    for feeds in checks:
        # JAX execution: the TensorFlow kernels of fast_mode have no CPU AvgPool3D, which the image encoder needs.
        result = quantized.execute(
            inputs={InputName(key): channels_last(value) for key, value in feeds.items()}, use_jax=True
        )
        for key, reference, value in zip(outputs, session.run(list(outputs), feeds), result):
            expected[key].append(reference)
            actual[key].append(channels_first(value, outputs[key]))
    similarity = {key: cosine(np.stack(expected[key]), np.stack(actual[key])) for key in outputs}
    print(f"{build.component} quantized/FP32 cosine on the check clip: {similarity}", flush=True)
    if not all(np.isfinite(value) for value in similarity.values()):
        raise RuntimeError(f"{build.component} quantized outputs are not finite on the check clip: {similarity}")


def channels_first(value: np.ndarray, shape: list[int]) -> np.ndarray:
    value = np.asarray(value, np.float32)
    if len(shape) == 4:
        value = value.reshape(shape[0], shape[2], shape[3], shape[1]).transpose(0, 3, 1, 2)
    return value.reshape(shape)


def cosine(expected: np.ndarray, actual: np.ndarray) -> float:
    expected, actual = expected.ravel().astype(np.float64), actual.ravel().astype(np.float64)
    return float(expected @ actual / max(np.linalg.norm(expected) * np.linalg.norm(actual), 1e-12))


def audit_mpk(archive: Path, component: str) -> None:
    """Require the whole component on one MLA segment, with no host code, and its declared float32 interface."""
    names, manifest = read_mpk_manifest(archive)
    elfs = [name for name in names if name.endswith(".elf")]
    # A shared object is host code, whatever plugin loads it.
    shared_objects = [name for name in names if name.endswith(".so") or ".so." in name]
    plugins = sorted(manifest.get("plugins", []), key=lambda item: item.get("sequence", 0))
    processors = [str(plugin.get("processor", "")).upper() for plugin in plugins]
    # Only the MLA and EV74 may run a plugin, so CPU, A65, APU and an unnamed processor all fail.
    if len(elfs) != 1 or shared_objects or processors.count("MLA") != 1 or set(processors) - {"MLA", "EV74"}:
        raise RuntimeError(
            f"invalid {component} MPK: {len(elfs)} ELF(s), shared objects {shared_objects}, plugins run on {processors}"
        )
    interface = INTERFACES[component]
    inputs = {node.get("name"): node.get("size") for node in manifest.get("input_nodes", [])}
    expected = {name: int(np.prod(shape)) * 4 for name, shape in interface["inputs"].items()}
    if inputs != expected:
        raise RuntimeError(f"{component} MPK input interface {inputs}, expected {expected}")
    terminal = plugins[-1] if plugins else {}
    kernel = str(terminal.get("config_params", {}).get("kernel", ""))
    outputs = sorted(node.get("size") for node in terminal.get("output_nodes", []))
    if kernel not in OUTPUT_KERNELS or outputs != sorted(
        int(np.prod(shape)) * 4 for shape in interface["outputs"].values()
    ):
        raise RuntimeError(f"{component} MPK output interface mismatch: kernel {kernel!r}, sizes {outputs}")


def run_in_process(target: Callable[..., None], *arguments: Any) -> None:
    """Run target in its own process, so the compiler's memory returns to the system after it.

    A process that raises or is killed, as one out of memory is, exits with a nonzero code, which fails the build.
    """
    process = multiprocessing.get_context("spawn").Process(target=target, args=arguments)
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"{target.__name__} failed with exit code {process.exitcode}")


def write_compile_outputs(
    output_dir: Path, profile_id: str, archives: dict[str, Path], graph_hashes: dict[str, str]
) -> None:
    manifest = {
        "model_id": MODEL_ID,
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
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    raise SystemExit(main())

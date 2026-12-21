#!/usr/bin/env python3
"""Compile PointPillars' converted pillar feature network and backbone into one MPK each, and require each quantized
graph to keep its ONNX outputs on a seeded synthetic input."""

from __future__ import annotations

import json
import logging
import math
import multiprocessing
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from model_registry.compile_script import compiler_log_level, parse_arguments, read_mpk_manifest
from model_registry.fetch import sha256_file
from model_registry.model import load_model as load_metadata
from model_registry.model import mpk_filename
from surgery import COMPONENT_IDS, INPUTS, OUTPUTS, SYNTHETIC_INPUTS

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "pointpillars"
# The synthetic input each quantized graph is compared on: the export check's generator with a seed outside its SEEDS.
VERIFICATION_SEED = 1
# The lowest cosine each quantized output keeps with its ONNX. Model Compiler 3.0.1.0's w16a16 build kept 0.999996
# for pillar_features, 0.999998 for cls, 0.99994 for box and 0.9998 for dir.
MIN_COSINE = {"pillar_features": 0.9999, "cls": 0.9999, "box": 0.999, "dir": 0.999}
# Where each component's phase leaves its MPK name and derived graph hash for _write_outputs; not an output.
PHASE_RESULT = "phase-result.json"


def _float32_bytes(shape: list[int]) -> int:
    return math.prod(shape) * 4


# MPK manifests record each public tensor's size in bytes; the MPK keeps the ONNX float32 interface.
COMPONENT_INTERFACES = {
    component_id: {
        "inputs": {name: _float32_bytes(shape) for name, shape in INPUTS[component_id].items()},
        "outputs": [_float32_bytes(shape) for shape in OUTPUTS[component_id].values()],
    }
    for component_id in COMPONENT_IDS
}


def _component_parameters(metadata: dict[str, Any], profile_id: str) -> dict[str, dict[str, Any]]:
    profiles = [profile for profile in metadata["build_profiles"] if profile["id"] == profile_id]
    if len(profiles) != 1:
        raise ValueError(f"model.yaml declares no build profile {profile_id!r}")
    return {binding["id"]: binding["parameters"] for binding in profiles[0]["components"]}


def _quantization(parameters: dict[str, Any]) -> Any:
    """The compiler's activation and weight formats for a component's precision."""
    from afe.apis.defines import QuantizationParams, SkipCalibration, bfloat16_scheme

    precision = parameters["precision"]
    if precision == "w16a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
        )
    raise ValueError(f"unsupported precision: {precision}")


def _metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    if not np.isfinite(candidate).all():
        raise RuntimeError("the quantized graph returned a non-finite value")
    reference, candidate = reference.astype(np.float64).ravel(), candidate.astype(np.float64).ravel()
    cosine = reference @ candidate / (np.linalg.norm(reference) * np.linalg.norm(candidate))
    return {"cosine_similarity": float(cosine), "max_absolute_error": float(np.abs(reference - candidate).max())}


def check_outputs(component_id: str, metrics: dict[str, dict[str, float]]) -> None:
    """Fail the compile when a quantized output falls below its MIN_COSINE."""
    # Written as "not >=" so that a NaN cosine, from an all-zero output, counts as low.
    low = {
        output: values["cosine_similarity"]
        for output, values in metrics.items()
        if not values["cosine_similarity"] >= MIN_COSINE[output]
    }
    if low:
        raise RuntimeError(f"{component_id} quantized outputs below their MIN_COSINE: {low}")


def _to_nchw(value: Any, shape: list[int]) -> np.ndarray:
    """A quantized output in the graph's NCHW layout. AFE returns each output channels-last, [N, H, W, C], which
    fidelity.compare_with_onnx would reshape, not transpose, because its size matches."""
    batch, channels, height, width = shape
    value = np.array(value)
    if value.shape != (batch, height, width, channels):
        raise RuntimeError(f"unexpected quantized output shape {value.shape} for NCHW {shape}")
    return value.transpose(0, 3, 1, 2)


def _verify(graph: Path, component_id: str, quantized: Any) -> dict[str, dict[str, float]]:
    import onnxruntime as ort
    from afe.apis.defines import InputName

    (name,) = INPUTS[component_id]
    sample = SYNTHETIC_INPUTS[component_id](VERIFICATION_SEED)
    session = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
    reference = session.run(None, {name: sample})
    candidate = quantized.execute(inputs={InputName(name): sample.transpose(0, 2, 3, 1)}, use_jax=True)
    metrics = {
        output: _metrics(expected, _to_nchw(actual, shape))
        for (output, shape), expected, actual in zip(OUTPUTS[component_id].items(), reference, candidate, strict=True)
    }
    check_outputs(component_id, metrics)
    return metrics


def audit_mpk(archive: Path, component_id: str) -> dict[str, Any]:
    """Require the whole graph on one MLA segment, with no host code, and the declared interface."""
    contract = COMPONENT_INTERFACES[component_id]
    names, manifest = read_mpk_manifest(archive)
    elfs = [name for name in names if name.endswith(".elf")]
    shared_objects = [name for name in names if name.endswith(".so") or ".so." in name]
    plugins = sorted(manifest.get("plugins", []), key=lambda item: item.get("sequence", 0))
    mla_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() == "MLA"]
    host_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() in {"A65", "APU"}]
    if len(elfs) != 1 or len(mla_plugins) != 1 or shared_objects or host_plugins:
        raise RuntimeError(
            f"invalid {component_id} MPK: MLA={len(mla_plugins)}, ELF={len(elfs)}, "
            f"host={len(host_plugins)}, shared_objects={shared_objects}"
        )
    public_inputs = {node.get("name"): node.get("size") for node in manifest.get("input_nodes", [])}
    if public_inputs != contract["inputs"]:
        raise RuntimeError(f"{component_id} MPK input interface mismatch: {public_inputs}")
    terminal = plugins[-1] if plugins else {}
    output_sizes = [node.get("size") for node in terminal.get("output_nodes", [])]
    if output_sizes != contract["outputs"]:
        raise RuntimeError(f"{component_id} MPK output interface mismatch: {output_sizes}")
    return {"elf": elfs[0], "mla_plugins": len(mla_plugins), "output_sizes": output_sizes}


def _component_phase(
    graph: Path, component_id: str, profile_id: str, parameters: dict[str, Any], temporary_dir: Path
) -> None:
    """Quantize, verify and compile one converted graph into <temporary_dir>/<component_id>/."""
    from afe.apis.defines import gen2_target
    from afe.apis.loaded_net import load_model
    from afe.apis.model import L2CachingMode
    from afe.load.importers.general_importer import onnx_source

    work_dir = temporary_dir / component_id
    build_dir = work_dir / "mpk"
    build_dir.mkdir(parents=True)
    model_name = mpk_filename(load_metadata(MODEL_DIR), profile_id, component_id).removesuffix("_mpk.tar.gz")
    shapes = {name: tuple(shape) for name, shape in INPUTS[component_id].items()}
    loaded = load_model(onnx_source(str(graph), shape_dict=shapes, layout="NCHW"), target=gen2_target)
    quantized = loaded.quantize(
        calibration_data=None,
        quantization_config=_quantization(parameters),
        model_name=model_name,
        log_level=compiler_log_level(),
    )
    verification = _verify(graph, component_id, quantized)
    # Printed, because logging.info from this phase did not reach the compile log with Model Compiler 3.0.1.
    print(f"{component_id} quantized against ONNX: {verification}", flush=True)
    quantized.compile(
        output_path=str(build_dir),
        batch_size=1,
        compress=True,
        log_level=compiler_log_level(),
        tessellate_parameters=None,
        l2_caching_mode=L2CachingMode.NONE,
    )
    archives = sorted(build_dir.glob("*_mpk.tar.gz"))
    if len(archives) != 1:
        raise RuntimeError(f"expected one {component_id} MPK, found {len(archives)}")
    print(f"{component_id} MPK audit: {audit_mpk(archives[0], component_id)}", flush=True)
    result = {"derived_graph_sha256": sha256_file(graph)[0], "mpk": archives[0].name}
    (work_dir / PHASE_RESULT).write_text(json.dumps(result, sort_keys=True) + "\n", encoding="utf-8")


def _execute_phase(target: Callable[..., None], arguments: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    try:
        target(**arguments)
    except SystemExit as error:
        # AFE reports a failed quantization or compilation by raising SystemExit(), which exits with code 0.
        raise RuntimeError(f"{target.__name__} stopped in AFE; the AFE log above names the cause") from error


def _run_phase(name: str, target: Callable[..., None], **arguments: Any) -> None:
    """Run one phase in its own process, so each component's compiler memory is released before the next."""
    logging.info("Starting %s", name)
    process = multiprocessing.get_context("spawn").Process(name=name, target=_execute_phase, args=(target, arguments))
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"{name} failed with exit code {process.exitcode}")
    logging.info("Completed %s", name)


def _write_outputs(temporary_dir: Path, profile_id: str, output_dir: Path) -> dict[str, Path]:
    """Copy each MPK to <output_dir>/<component>/ and write compile-outputs.json."""
    reports = {
        component_id: json.loads((temporary_dir / component_id / PHASE_RESULT).read_text(encoding="utf-8"))
        for component_id in COMPONENT_IDS
    }
    output_dir.mkdir(parents=True)
    archives = {}
    for component_id, report in reports.items():
        (output_dir / component_id).mkdir()
        archives[component_id] = output_dir / component_id / report["mpk"]
        shutil.copyfile(temporary_dir / component_id / "mpk" / report["mpk"], archives[component_id])
    outputs = {
        "model_id": MODEL_ID,
        "build_profile_id": profile_id,
        "compile_invocation_id": profile_id,
        "outputs": [
            {
                "component_id": component_id,
                "mpk_path": f"{component_id}/{archive.name}",
                "mpk_sha256": sha256_file(archive)[0],
            }
            for component_id, archive in archives.items()
        ],
        "derived_graphs": [
            {"component_id": component_id, "sha256": report["derived_graph_sha256"]}
            for component_id, report in reports.items()
        ],
    }
    (output_dir / "compile-outputs.json").write_text(json.dumps(outputs, indent=2, sort_keys=True) + "\n", "utf-8")
    return archives


def compile_model(pfn_graph: Path, backbone_graph: Path, profile_id: str, output_dir: Path) -> dict[str, Path]:
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    parameters = _component_parameters(load_metadata(MODEL_DIR), profile_id)
    graphs = {"pfn": pfn_graph, "backbone": backbone_graph}
    with tempfile.TemporaryDirectory(prefix=f"{MODEL_ID}-", dir=os.environ.get("RUNNER_TEMP")) as temporary:
        temporary_dir = Path(temporary)
        for component_id in COMPONENT_IDS:
            _run_phase(
                f"PointPillars {component_id} compilation",
                _component_phase,
                graph=graphs[component_id],
                component_id=component_id,
                profile_id=profile_id,
                parameters=parameters[component_id],
                temporary_dir=temporary_dir,
            )
        return _write_outputs(temporary_dir, profile_id, output_dir)


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    pfn_graph, backbone_graph = arguments.models
    archives = compile_model(pfn_graph, backbone_graph, arguments.build_profile, arguments.output_dir)
    for component_id, archive in archives.items():
        logging.info("Compiled %s MPK: %s", component_id, archive)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

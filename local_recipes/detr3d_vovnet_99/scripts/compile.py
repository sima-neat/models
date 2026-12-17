"""Compile from the original ONNX on another machine; the local recipe is not a registry build.

Each component has its own spawned compiler process. BF16 activations need no
activation calibration in these components. An MPK audit rejects host fallback.
Run surgery.py and validate.py first to inspect and verify the split independently.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import shutil
import tempfile
from pathlib import Path

from model_registry.compile_script import compiler_log_level, read_mpk_manifest
from surgery import COMPONENTS, INTERFACES, prepare_model, sha256

RECIPE = Path(__file__).resolve().parents[1] / "recipe.json"


def profile_parameters(profile: str) -> dict:
    profiles = json.loads(RECIPE.read_text())["profiles"]
    if profile not in profiles:
        raise ValueError(f"Unknown build profile {profile!r}; choose from {list(profiles)}")
    return profiles[profile]


def audit_mpk(archive: Path, component: str) -> None:
    names, manifest = read_mpk_manifest(archive)
    plugins = sorted(manifest.get("plugins", []), key=lambda p: p.get("sequence", 0))
    mla = [p for p in plugins if str(p.get("processor", "")).upper() == "MLA"]
    host = [p for p in plugins if str(p.get("processor", "")).upper() in {"A65", "APU", "ARM"}]
    if len(mla) != 1 or len([n for n in names if n.endswith(".elf")]) != 1 or host or any(".so" in n for n in names):
        raise ValueError(f"{component}: expected one MLA segment plus EV74 boundary adapters, without host fallback")
    inputs, outputs = INTERFACES[component]
    expected_inputs = {k: math.prod(v) * 4 for k, v in inputs.items()}
    actual_inputs = {v["name"]: v["size"] for v in manifest.get("input_nodes", [])}
    actual_outputs = [v["size"] for v in plugins[-1].get("output_nodes", [])]
    if actual_inputs != expected_inputs or actual_outputs != [math.prod(v) * 4 for v in outputs.values()]:
        raise ValueError(f"{component}: compiled FP32 logical interface differs from surgery.py")


def compile_component(graph: str, component: str, precision: str, work: str, destination: str) -> None:
    from afe.apis.defines import QuantizationParams, SkipCalibration, bfloat16_scheme, gen2_target, quantization_scheme
    from afe.apis.loaded_net import LoadedNet
    from afe.ir.tensor_type import ScalarType
    from afe.load.importers.general_importer import ImporterParams, ModelFormat, import_from_import_params

    shapes = {k: tuple(v) for k, v in INTERFACES[component][0].items()}
    # These are batch-one components, with cameras handled by the scene orchestrator.
    # The public constructor fixes batch size without relying on import-wrapper defaults.
    params = ImporterParams(
        format=ModelFormat.onnx,
        file_paths=[graph],
        input_names=list(shapes),
        input_shapes=list(shapes.values()),
        input_types=[ScalarType.float32] * len(shapes),
        output_names=list(INTERFACES[component][1]),
        layout="NCHW",
    )
    imported, completed = import_from_import_params(params)
    loaded = LoadedNet(
        imported, "NCHW", gen2_target, output_labels=completed.output_names, model_path=graph, flexible_batch_size=False
    )
    if precision == "w16a16":
        weights = bfloat16_scheme()
    elif precision == "w8a16":
        weights = quantization_scheme(asymmetric=False, per_channel=True, bits=8)
    else:
        raise ValueError(f"Unsupported precision: {precision}")
    quantized = loaded.quantize(
        quantization_config=QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=weights,
        ),
        model_name=component,
        log_level=compiler_log_level(),
    )
    quantized.compile(output_path=work, batch_size=1, compress=True, log_level=compiler_log_level())
    archives = list(Path(work).glob("*_mpk.tar.gz"))
    if len(archives) != 1:
        raise ValueError(f"{component}: expected one compiled archive, found {len(archives)}")
    audit_mpk(archives[0], component)
    shutil.copyfile(archives[0], destination)


def compile_model(source: Path, output: Path, profile: str) -> None:
    parameters = profile_parameters(profile)
    declared = json.loads(RECIPE.read_text())["source"]
    if sha256(source) != declared["sha256"]:
        raise ValueError("The source differs from the original model pinned by recipe.json")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}; use a fresh directory")
    output.mkdir(parents=True)
    completed = False
    try:
        with tempfile.TemporaryDirectory(prefix="detr3d-", dir=os.environ.get("RUNNER_TEMP")) as temporary:
            work = Path(temporary)
            parts = work / "parts"
            prepare_model(source, parts)
            partitions = json.loads((parts / "partitions.json").read_text())
            outputs = []
            context = multiprocessing.get_context("spawn")
            for component in COMPONENTS:
                precision = parameters["backbone" if component == "camera_backbone" else "decoder"]
                destination = output / component / f"{component}_mpk.tar.gz"
                destination.parent.mkdir()
                process = context.Process(
                    target=compile_component,
                    args=(
                        str(parts / f"{component}.onnx"),
                        component,
                        precision,
                        str(work / component),
                        str(destination),
                    ),
                )
                process.start()
                try:
                    process.join()
                finally:
                    if process.is_alive():
                        process.terminate()
                        process.join()
                if process.exitcode != 0:
                    raise RuntimeError(f"{component} compiler process failed ({process.exitcode})")
                outputs.append(
                    {
                        "component_id": component,
                        "mpk_path": destination.relative_to(output).as_posix(),
                        "mpk_sha256": sha256(destination),
                    }
                )
            for name in ["initial_query.bin", "initial_references.bin", "partitions.json"]:
                shutil.copyfile(parts / name, output / name)
            manifest = {
                "model_id": "detr3d_vovnet_99",
                "build_profile_id": profile,
                "compile_invocation_id": profile,
                "source_sha256": sha256(source),
                "outputs": outputs,
                "derived_graphs": [{"component_id": v["id"], "sha256": v["sha256"]} for v in partitions["components"]],
                "runtime_files": [
                    {"path": n, "sha256": sha256(output / n)}
                    for n in ["initial_query.bin", "initial_references.bin", "partitions.json"]
                ],
            }
            (output / "compile-outputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
            completed = True
    finally:
        if not completed:
            (output / "INCOMPLETE").write_text("Compilation failed. Do not deploy this directory.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--build-profile", default="w8a16_w16a16")
    parser.add_argument("--compile-invocation", help="when supplied, must equal --build-profile")
    args = parser.parse_args()
    if args.compile_invocation and args.compile_invocation != args.build_profile:
        parser.error("--compile-invocation must equal --build-profile")
    compile_model(args.model.resolve(), args.output_dir.resolve(), args.build_profile)

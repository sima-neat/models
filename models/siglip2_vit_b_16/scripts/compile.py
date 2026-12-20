#!/usr/bin/env python3
r"""Compile SigLIP 2's two converted encoders with BF16 activations and no calibration, then measure their fidelity.

It takes one --model per conversion output: both encoder graphs, the tokenizer and token embedding table that ship
beside the text encoder MPK, and the fidelity prompts. Run it from the repository root in a Model Compiler environment
with this checkout's tools installed (step 5 of docs/getting-started.md), on the outputs the conversion wrote (step 4).
$fidelity is the imagenet-2012 cal archive (dataset-registry resolve imagenet-2012 --variant cal), or a directory with
at least 55 .jpeg images in a cal2012/ folder. Image fidelity compares images 50 to 54 of its seeded shuffle, and text
fidelity compares all 64 prompts in prompts.npz.

    python models/siglip2_vit_b_16/scripts/compile.py \
        --model build/siglip2_vit_b_16/onnx/image_encoder.onnx \
        --model build/siglip2_vit_b_16/onnx/text_encoder.onnx \
        --model build/siglip2_vit_b_16/onnx/tokenizer.json \
        --model build/siglip2_vit_b_16/onnx/token_embeddings.npy \
        --model build/siglip2_vit_b_16/onnx/prompts.npz \
        --build-profile w8a16 \
        --fidelity-dataset "$fidelity" \
        --output-dir build/siglip2_vit_b_16/w8a16

Each encoder quantizes and compiles in its own process. The run writes, under build/siglip2_vit_b_16/w8a16:

    image_encoder/siglip2_vit_b_16_w8a16_image_encoder_mpk.tar.gz
    text_encoder/siglip2_vit_b_16_w8a16_text_encoder_mpk.tar.gz
    text_encoder/tokenizer.json
    text_encoder/token_embeddings.npy
    fidelity.json
    compile-outputs.json

Prepare a local build for inference in docs/local-development.md lays these files out as the package inference.py reads,
and the benchmarks take each MPK as an --mpk. w16a16 takes the same arguments and a fresh output directory.
"""

from __future__ import annotations

import json
import logging
import math
import multiprocessing
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from afe.apis.defines import InputName, gen2_target
from afe.apis.loaded_net import load_model
from afe.load.importers.general_importer import onnx_source
from calibration import load_images, select_names
from model_registry.fetch import sha256_file
from model_registry.model import conversion_outputs
from model_registry.model import load_model as load_metadata
from model_utils.compile import (
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    read_mpk_manifest,
    temporary_build_dir,
)
from quantize import quantization_config
from surgery import (
    COMPONENT_GRAPHS,
    FIDELITY_PROMPTS,
    GRAPH_FILES,
    PROMPTS_FILE,
    RUNTIME_FILES,
)

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "siglip2_vit_b_16"
COMPONENT_IDS = tuple(COMPONENT_GRAPHS)
# Files the compilation phases pass to each other in the temporary directory.
REFERENCE_OUTPUTS = "reference_outputs.npz"
FIDELITY_REPORT = "fidelity.json"


def compile_model(
    converted: dict[str, Path], profile_id: str, fidelity_dataset: Path, output_dir: Path
) -> dict[str, Path]:
    """Compile both encoders and measure their fidelity, from the conversion outputs keyed by file name."""
    metadata = load_metadata(MODEL_DIR)
    parameters = {
        component_id: component_parameters(MODEL_DIR, profile_id, component_id) for component_id in COMPONENT_IDS
    }
    precision = _precision_label(parameters)
    fidelity_config = metadata["numerical_fidelity"]
    selection = fidelity_config["selection"]
    seed, offset, samples = (int(selection[key]) for key in ("seed", "offset", "samples"))
    fidelity_names = select_names(fidelity_dataset, seed, offset, samples)
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    graphs = {component_id: converted[filename] for component_id, filename in GRAPH_FILES.items()}
    graph_hashes = {component_id: sha256_file(path)[0] for component_id, path in graphs.items()}
    with temporary_build_dir() as temporary_dir:
        _run_phase(
            "SigLIP 2 FP32 reference outputs",
            _reference_phase,
            graphs=graphs,
            prompts_file=converted[PROMPTS_FILE],
            fidelity_dataset=fidelity_dataset,
            fidelity_names=fidelity_names,
            temporary_dir=temporary_dir,
        )
        _run_phase(
            "SigLIP 2 image encoder compilation and fidelity",
            _image_phase,
            graph=graphs["image_encoder"],
            temporary_dir=temporary_dir,
            profile_id=profile_id,
            parameters=parameters["image_encoder"],
            fidelity_dataset=fidelity_dataset,
            fidelity_names=fidelity_names,
        )
        _run_phase(
            "SigLIP 2 text encoder compilation and fidelity",
            _text_phase,
            graph=graphs["text_encoder"],
            prompts_file=converted[PROMPTS_FILE],
            temporary_dir=temporary_dir,
            profile_id=profile_id,
            parameters=parameters["text_encoder"],
        )
        _write_fidelity(temporary_dir, profile_id, fidelity_config, precision)
        output_dir.mkdir(parents=True)
        archives = _copy_component_archives(temporary_dir, profile_id, output_dir)
        ship_application_files(converted, output_dir / "text_encoder")
        shutil.copyfile(temporary_dir / FIDELITY_REPORT, output_dir / FIDELITY_REPORT)
        _write_compile_outputs(output_dir, profile_id, archives, graph_hashes)
        return archives


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    # Keyed by declared name: a resolved path may be a content-addressed file without it.
    converted = dict(zip(conversion_outputs(MODEL_DIR), arguments.models, strict=True))
    outputs = compile_model(converted, arguments.build_profile, arguments.fidelity_dataset, arguments.output_dir)
    for component_id, archive in outputs.items():
        print(f"Compiled {component_id} MPK: {archive}", flush=True)
    return 0


def _float32_bytes(shape: tuple[int, ...]) -> int:
    return math.prod(shape) * 4


def _component_name(profile_id: str, component_id: str) -> str:
    """Name a component's quantized model and its build directory."""
    return f"{MODEL_ID}_{profile_id}_{component_id}"


def _afe_layout(array: np.ndarray) -> np.ndarray:
    """AFE takes images in NHWC order and other tensors as they are."""
    return np.ascontiguousarray(array.transpose(0, 2, 3, 1) if array.ndim == 4 else array)


def _quantize_component(graph: Path, name: str, component_id: str, parameters: dict[str, Any]) -> Any:
    shapes = COMPONENT_GRAPHS[component_id]["inputs"]
    importer = onnx_source(str(graph), shape_dict=shapes, layout="NCHW", flexible_batch_size=True)
    loaded = load_model(importer, target=gen2_target)
    return loaded.quantize(
        calibration_data=None,
        quantization_config=quantization_config(parameters),
        model_name=name,
        log_level=compiler_log_level(),
    )


def audit_mpk(archive: Path, component_id: str) -> dict[str, Any]:
    """Require one MLA plugin, no CPU plugins and the component's input."""
    names, manifest = read_mpk_manifest(archive)
    elfs = [name for name in names if name.endswith(".elf")]
    shared_objects = [name for name in names if name.endswith(".so") or ".so." in name]
    plugins = manifest.get("plugins", [])
    mla_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() == "MLA"]
    host_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() in {"A65", "APU", "CPU"}]
    if len(elfs) != 1 or len(mla_plugins) != 1 or shared_objects or host_plugins:
        raise RuntimeError(
            f"invalid {component_id} MPK: MLA={len(mla_plugins)}, ELF={len(elfs)}, "
            f"host={len(host_plugins)}, shared_objects={shared_objects}"
        )
    public_inputs = {node.get("name"): node.get("size") for node in manifest.get("input_nodes", [])}
    expected = {name: _float32_bytes(shape) for name, shape in COMPONENT_GRAPHS[component_id]["inputs"].items()}
    if public_inputs != expected:
        raise RuntimeError(f"{component_id} MPK input interface mismatch: {public_inputs}")
    return {"elf": elfs[0], "mla_plugins": len(mla_plugins)}


def _compile_component(quantized: Any, build_dir: Path, component_id: str) -> Path:
    build_dir.mkdir(parents=True, exist_ok=False)
    quantized.compile(
        output_path=str(build_dir),
        log_level=compiler_log_level(),
        # Keep FP32 LayerNorm intermediates in both BF16-activation profiles.
        layer_norm_use_fp32_intermediates=True,
    )
    archive = find_one_mpk(build_dir)
    audit_mpk(archive, component_id)
    return archive


@dataclass
class _OutputError:
    """Running sums of one output's error against the converted ONNX, over every fidelity sample."""

    name: str
    count: int = 0
    dot: float = 0.0
    expected_squared: float = 0.0
    actual_squared: float = 0.0
    error_squared: float = 0.0
    error_absolute: float = 0.0
    max_absolute_error: float = 0.0

    def add(self, expected: np.ndarray, actual: np.ndarray) -> None:
        expected = np.asarray(expected, dtype=np.float64)
        actual = np.asarray(actual, dtype=np.float64)
        if expected.shape != actual.shape:
            raise RuntimeError(f"{self.name} shape mismatch: {expected.shape} != {actual.shape}")
        if not np.isfinite(expected).all() or not np.isfinite(actual).all():
            raise RuntimeError(f"{self.name} contains non-finite values")
        error = actual - expected
        absolute = np.abs(error)
        self.count += expected.size
        self.dot += float(np.dot(expected.ravel(), actual.ravel()))
        self.expected_squared += float(np.sum(np.square(expected)))
        self.actual_squared += float(np.sum(np.square(actual)))
        self.error_squared += float(np.sum(np.square(error)))
        self.error_absolute += float(np.sum(absolute))
        self.max_absolute_error = max(self.max_absolute_error, float(np.max(absolute)))

    def summary(self) -> dict[str, Any]:
        expected_rms = max(np.sqrt(self.expected_squared / self.count), np.finfo(np.float64).eps)
        norm = np.sqrt(self.expected_squared * self.actual_squared)
        cosine = self.dot / norm if norm else float(self.expected_squared == self.actual_squared)
        return {
            "name": self.name,
            "cosine_similarity": float(np.clip(cosine, -1.0, 1.0)),
            "normalized_rmse": float(np.sqrt(self.error_squared / self.count) / expected_rms),
            "mean_absolute_error": float(self.error_absolute / self.count),
            "max_absolute_error": self.max_absolute_error,
        }


def _session(path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _reference_phase(
    graphs: dict[str, Path], prompts_file: Path, fidelity_dataset: Path, fidelity_names: list[str], temporary_dir: Path
) -> None:
    """Record the converted encoders' FP32 outputs on the fidelity images and prompts."""
    image_encoder, text_encoder = _session(graphs["image_encoder"]), _session(graphs["text_encoder"])
    with np.load(prompts_file, allow_pickle=False) as saved:
        prompts = saved["prompts"]
    if prompts.shape != (FIDELITY_PROMPTS, *COMPONENT_GRAPHS["text_encoder"]["inputs"]["token_embeds"][1:]):
        raise RuntimeError(f"unexpected fidelity prompts: {prompts.shape}")

    images = load_images(fidelity_dataset, fidelity_names).transpose(0, 3, 1, 2)
    outputs: dict[str, list[np.ndarray]] = {"image_embeds": [], "text_embeds": []}
    for image in images:
        (image_embeds,) = image_encoder.run(["image_embeds"], {"pixel_values": image[None]})
        outputs["image_embeds"].append(image_embeds)
    for prompt in prompts:
        (text_embeds,) = text_encoder.run(["text_embeds"], {"token_embeds": prompt[None]})
        outputs["text_embeds"].append(text_embeds)
    np.savez(temporary_dir / REFERENCE_OUTPUTS, **{name: np.concatenate(values) for name, values in outputs.items()})


def _execute(model: Any, input_name: str, value: np.ndarray) -> dict[tuple[int, ...], np.ndarray]:
    """Run a quantized encoder on one sample; its outputs, keyed by their distinct shapes."""
    outputs = model.execute(inputs={InputName(input_name): _afe_layout(value)}, use_jax=True)
    return {np.asarray(output).shape: np.asarray(output) for output in outputs}


def _output(outputs: dict[tuple[int, ...], np.ndarray], component_id: str, name: str) -> np.ndarray:
    shape = COMPONENT_GRAPHS[component_id]["outputs"][name]
    if shape not in outputs:
        raise RuntimeError(f"the quantized {component_id} returned no {name} of shape {shape}: {list(outputs)}")
    return outputs[shape]


def _image_phase(
    graph: Path,
    temporary_dir: Path,
    profile_id: str,
    parameters: dict[str, Any],
    fidelity_dataset: Path,
    fidelity_names: list[str],
) -> None:
    """Compile the image encoder and compare its outputs on the fidelity images."""
    name = _component_name(profile_id, "image_encoder")
    encoder = _quantize_component(graph, name, "image_encoder", parameters)
    _compile_component(encoder, temporary_dir / name, "image_encoder")
    with np.load(temporary_dir / REFERENCE_OUTPUTS) as saved:
        reference = {key: saved[key] for key in ("image_embeds",)}
    errors = [_OutputError(key) for key in reference]
    for index, image in enumerate(load_images(fidelity_dataset, fidelity_names).transpose(0, 3, 1, 2)):
        outputs = _execute(encoder, "pixel_values", image[None])
        for error in errors:
            error.add(reference[error.name][index : index + 1], _output(outputs, "image_encoder", error.name))
    (temporary_dir / "image_encoder_fidelity.json").write_text(json.dumps([error.summary() for error in errors]))


def _text_phase(
    graph: Path, prompts_file: Path, temporary_dir: Path, profile_id: str, parameters: dict[str, Any]
) -> None:
    """Compile the text encoder and compare every fidelity prompt's pooled embedding."""
    with np.load(prompts_file) as saved:
        prompts = saved["prompts"]
    name = _component_name(profile_id, "text_encoder")
    encoder = _quantize_component(graph, name, "text_encoder", parameters)
    _compile_component(encoder, temporary_dir / name, "text_encoder")
    with np.load(temporary_dir / REFERENCE_OUTPUTS) as saved:
        reference = saved["text_embeds"]
    error = _OutputError("text_embeds")
    for index, prompt in enumerate(prompts):
        text_embeds = _output(_execute(encoder, "token_embeds", prompt[None]), "text_encoder", "text_embeds")
        error.add(reference[index : index + 1], text_embeds)
    (temporary_dir / "text_encoder_fidelity.json").write_text(json.dumps([error.summary()]))


def _execute_phase(target: Callable[..., None], arguments: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    try:
        target(**arguments)
    except SystemExit as error:
        # AFE reports a failed quantization or compilation by raising SystemExit(), which exits with code 0.
        raise RuntimeError(f"{target.__name__} stopped in AFE; the AFE log above names the cause") from error


def _run_phase(name: str, target: Callable[..., None], **arguments: Any) -> None:
    logging.info("Starting %s", name)
    process = multiprocessing.get_context("spawn").Process(name=name, target=_execute_phase, args=(target, arguments))
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"{name} failed with exit code {process.exitcode}")
    logging.info("Completed %s", name)


def _precision_label(component_parameters: dict[str, dict[str, Any]]) -> str:
    precisions = {parameters["precision"].upper() for parameters in component_parameters.values()}
    if len(precisions) != 1:
        raise ValueError("both encoders of a build profile use one precision")
    return precisions.pop()


def _write_fidelity(temporary_dir: Path, profile_id: str, config: dict[str, Any], precision: str) -> None:
    metrics = [
        *json.loads((temporary_dir / "image_encoder_fidelity.json").read_text()),
        *json.loads((temporary_dir / "text_encoder_fidelity.json").read_text()),
    ]
    report = {
        "schema_version": 1,
        "model_id": MODEL_ID,
        "build_profile_id": profile_id,
        "status": config["status"],
        "reference": "Converted FP32 image and text encoder ONNX (ONNX Runtime)",
        "candidate": f"AFE {precision} image encoder and text encoder (JAX execute)",
        "dataset": {key: config["dataset"][key] for key in ("id", "variant", "sha256")},
        "selection": config["selection"],
        "samples": config["selection"]["samples"],
        "metrics": metrics,
    }
    (temporary_dir / FIDELITY_REPORT).write_text(
        json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _copy_component_archives(temporary_dir: Path, profile_id: str, output_dir: Path) -> dict[str, Path]:
    """Copy each component's MPK to <output_dir>/<component>/."""
    archives = {}
    for component_id in COMPONENT_IDS:
        built = find_one_mpk(temporary_dir / _component_name(profile_id, component_id))
        component_dir = output_dir / component_id
        component_dir.mkdir()
        archives[component_id] = component_dir / built.name
        shutil.copyfile(built, archives[component_id])
    return archives


def _write_compile_outputs(
    output_dir: Path, profile_id: str, archives: dict[str, Path], graph_hashes: dict[str, str]
) -> None:
    """Write compile-outputs.json, which records each MPK and derived graph."""
    manifest = {
        "model_id": MODEL_ID,
        "build_profile_id": profile_id,
        "compile_invocation_id": profile_id,
        "outputs": [
            {
                "component_id": component_id,
                "mpk_path": f"{component_id}/{archives[component_id].name}",
                "mpk_sha256": sha256_file(archives[component_id])[0],
            }
            for component_id in COMPONENT_IDS
        ],
        "runtime_files": [
            {"path": f"text_encoder/{name}", "sha256": sha256_file(output_dir / "text_encoder" / name)[0]}
            for name in RUNTIME_FILES
        ],
        "derived_graphs": [
            {"component_id": component_id, "sha256": graph_hashes[component_id]} for component_id in COMPONENT_IDS
        ],
    }
    (output_dir / "compile-outputs.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def ship_application_files(converted: dict[str, Path], component_dir: Path) -> None:
    """Ship the converted tokenizer and token embedding table unchanged beside the text encoder MPK."""
    for name in RUNTIME_FILES:
        shutil.copyfile(converted[name], component_dir / name)


if __name__ == "__main__":
    raise SystemExit(main())

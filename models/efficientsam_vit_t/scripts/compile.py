#!/usr/bin/env python3
"""Compile EfficientSAM ViT-T's image encoder and prompt decoder from the author's ONNX files, and measure fidelity.

surgery.py makes both graphs static and checks them against the original files. The encoder compiles without AFE's
simulator check of its MLA code, which does not fit in the compile runner's memory at 4096 tokens. Numerical fidelity
runs the quantized encoder into the quantized decoder on coco-2017 cal images with the box of each image's largest
annotated object, against the original float32 graphs.
"""

from __future__ import annotations

import functools
import json
import logging
import math
import multiprocessing
import os
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from afe.apis.defines import (
    HistogramMSEMethod,
    InputName,
    QuantizationParams,
    bfloat16_scheme,
    gen2_target,
    quantization_scheme,
)
from afe.apis.loaded_net import load_model
from afe.apis.model import L2CachingMode
from afe.core.utils import convert_data_generator_to_iterable
from afe.load.importers.general_importer import onnx_source
from calibration import load_samples, select_samples
from model_registry.compile_script import compiler_log_level, parse_arguments, read_mpk_manifest
from model_registry.fetch import sha256_file
from model_registry.model import load_model as load_metadata
from sima_utils.data.data_generator import DataGenerator
from surgery import COMPONENT_GRAPHS, COMPONENT_IDS, SOURCE_FILES, graph_paths, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "efficientsam_vit_t"
# Files the compilation phases pass to each other in the temporary directory.
REFERENCE_OUTPUTS = "reference_outputs.npz"
CALIBRATION_EMBEDDINGS = "calibration_embeddings.npz"
QUANTIZED_EMBEDDINGS = "quantized_embeddings.npz"
FIDELITY_REPORT = "fidelity.json"


def _float32_bytes(shape: tuple[int, ...]) -> int:
    return math.prod(shape) * 4


def _component_parameters(metadata: dict[str, Any], profile_id: str) -> dict[str, dict[str, Any]]:
    """Return each component's build parameters in the build profile."""
    profiles = [profile for profile in metadata["build_profiles"] if profile["id"] == profile_id]
    if len(profiles) != 1:
        raise ValueError(f"model.yaml declares no build profile {profile_id!r}")
    return {binding["id"]: binding["parameters"] for binding in profiles[0]["components"]}


def _calibration_count(component_parameters: dict[str, dict[str, Any]]) -> int:
    """Both components calibrate on the same images, so they declare one calibration_samples."""
    counts = {int(parameters["calibration_samples"]) for parameters in component_parameters.values()}
    if len(counts) != 1:
        raise ValueError("both components of a build profile calibrate on the same images")
    return counts.pop()


def _precision_label(component_parameters: dict[str, dict[str, Any]]) -> str:
    precisions = {parameters["precision"].upper() for parameters in component_parameters.values()}
    if len(precisions) != 1:
        raise ValueError("both components of a build profile use one precision")
    return precisions.pop()


def _component_name(profile_id: str, component_id: str) -> str:
    """Name a component's quantized model and its build directory."""
    return f"{MODEL_ID}_{profile_id}_{component_id}"


def _session(model: Path) -> ort.InferenceSession:
    return ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])


def _prepare_phase(
    source_dir: Path,
    temporary_dir: Path,
    calibration_dataset: Path,
    calibration: list[tuple[str, list[float]]],
    fidelity_dataset: Path,
    fidelity: list[tuple[str, list[float]]],
) -> None:
    """Build and check both graphs, and save the float32 references the later phases need."""
    paths = prepare_model(source_dir / SOURCE_FILES["image_encoder"], temporary_dir / "graphs")
    encoder = _session(source_dir / SOURCE_FILES["image_encoder"])
    decoder = _session(paths["prompt_decoder"])

    def embed(image: np.ndarray) -> np.ndarray:
        return encoder.run(None, {"batched_images": image[None]})[0]

    calibration_samples = load_samples(calibration_dataset, calibration)
    np.savez(
        temporary_dir / CALIBRATION_EMBEDDINGS,
        embeddings=np.concatenate([embed(image) for image, _ in calibration_samples]),
    )
    references: dict[str, list[np.ndarray]] = {"image_embeddings": [], "iou_predictions": [], "low_res_masks": []}
    names = [output.name for output in decoder.get_outputs()]
    for image, prompt in load_samples(fidelity_dataset, fidelity):
        embeddings = embed(image)
        outputs = dict(zip(names, decoder.run(None, {"image_embeddings": embeddings, **prompt})))
        references["image_embeddings"].append(embeddings)
        for name in ("iou_predictions", "low_res_masks"):
            references[name].append(outputs[name])
    np.savez(temporary_dir / REFERENCE_OUTPUTS, **{name: np.concatenate(values) for name, values in references.items()})


# Quantization and compilation.


def _quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    """The compiler's calibration and its activation and weight formats for a precision.

    Both precisions calibrate: with BF16 activations the decoder's Sin and Cos still run as INT8 lookup tables, and the
    operator database lists the Sqrt in the encoder's neck normalizations and in the decoder's as INT8 only.
    """
    precision = parameters["precision"]
    calibration_method = HistogramMSEMethod(int(parameters["calibration_bins"]))
    if precision == "w8a8":
        return QuantizationParams(
            calibration_method=calibration_method,
            activation_quantization_scheme=quantization_scheme(asymmetric=True, per_channel=False, bits=8),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
        )
    if precision == "w16a16":
        return QuantizationParams(
            calibration_method=calibration_method,
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
        )
    raise ValueError(f"unsupported precision: {precision}")


def _afe_layout(array: np.ndarray) -> np.ndarray:
    """AFE takes 4-D tensors in NHWC order and other tensors as they are."""
    return np.ascontiguousarray(array.transpose(0, 2, 3, 1) if array.ndim == 4 else array)


def _quantize_component(
    graph: Path, name: str, component_id: str, parameters: dict[str, Any], calibration: dict[str, np.ndarray]
) -> Any:
    shapes = COMPONENT_GRAPHS[component_id]["inputs"]
    importer = onnx_source(str(graph), shape_dict=shapes, layout="NCHW", flexible_batch_size=True)
    loaded = load_model(importer, target=gen2_target)
    data = {InputName(input_name): _afe_layout(calibration[input_name]) for input_name in shapes}
    return loaded.quantize(
        calibration_data=convert_data_generator_to_iterable(DataGenerator(data)),
        quantization_config=_quantization_config(parameters),
        model_name=name,
        log_level=compiler_log_level(),
    )


def audit_mpk(archive: Path, component_id: str) -> dict[str, Any]:
    """Require one MLA plugin, no CPU plugins and the component's inputs and outputs."""
    names, manifest = read_mpk_manifest(archive)
    elfs = [name for name in names if name.endswith(".elf")]
    shared_objects = [name for name in names if name.endswith(".so") or ".so." in name]
    plugins = manifest.get("plugins", [])
    mla_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() == "MLA"]
    host_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() in {"A65", "APU"}]
    if len(elfs) != 1 or len(mla_plugins) != 1 or shared_objects or host_plugins:
        raise RuntimeError(
            f"invalid {component_id} MPK: MLA={len(mla_plugins)}, ELF={len(elfs)}, "
            f"host={len(host_plugins)}, shared_objects={shared_objects}"
        )
    public_inputs = {node.get("name"): node.get("size") for node in manifest.get("input_nodes", [])}
    expected = {name: _float32_bytes(shape) for name, shape in COMPONENT_GRAPHS[component_id]["inputs"].items()}
    if public_inputs != expected:
        raise RuntimeError(f"{component_id} MPK input interface mismatch: {public_inputs}")
    outputs = [node.get("size") for node in plugins[-1].get("output_nodes", [])]
    if outputs != [_float32_bytes(shape) for shape in COMPONENT_GRAPHS[component_id]["outputs"].values()]:
        raise RuntimeError(f"{component_id} MPK output interface mismatch: {outputs}")
    return {"elf": elfs[0], "mla_plugins": len(mla_plugins)}


def _skip_simulator_check() -> None:
    """Compile without AFE's check that replays the generated MLA code in the MLA simulator.

    At 1024x1024 the encoder attends over 4096 tokens, and the simulator runs out of memory on the 32 GiB compile
    runner. The check only verifies the generated code and does not change it. performance.py checks the compiled
    encoder on a DevKit instead, through the mask the compiled models segment.
    """
    from afe.backends.mla.afe_to_n2a_compiler.n2a_compiler_operations import MLACompilerConfig
    from afe.core import compile_networks

    if getattr(compile_networks, "MLACompilerConfig", None) is not MLACompilerConfig:
        raise RuntimeError("this Model Compiler configures the MLA compile differently; revisit the simulator check")
    compile_networks.MLACompilerConfig = functools.partial(MLACompilerConfig, verify_mlc_files=False)


def _find_mpk(build_dir: Path, component_id: str) -> Path:
    archives = sorted(build_dir.glob("*_mpk.tar.gz"))
    if len(archives) != 1:
        raise RuntimeError(f"expected one {component_id} MPK, found {len(archives)}")
    return archives[0]


def _compile_component(quantized: Any, build_dir: Path, component_id: str, precision: str) -> Path:
    build_dir.mkdir(parents=True, exist_ok=False)
    quantized.compile(
        output_path=str(build_dir),
        batch_size=1,
        compress=True,
        log_level=compiler_log_level(),
        tessellate_parameters=None,
        l2_caching_mode=L2CachingMode.NONE,
        preserve=True,
        # The option applies to every layer norm, and INT8 ones reject it.
        layer_norm_use_fp32_intermediates=precision == "w16a16",
    )
    archive = _find_mpk(build_dir, component_id)
    audit_mpk(archive, component_id)
    return archive


@dataclass
class _OutputError:
    """Running sums of one output's error against the original float32 graphs, over every fidelity sample."""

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


def _execute(model: Any, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
    outputs = model.execute(
        inputs={InputName(name): _afe_layout(value) for name, value in inputs.items()}, use_jax=True
    )
    return [np.asarray(output) for output in outputs]


def _by_shape(outputs: list[np.ndarray], component_id: str, name: str) -> np.ndarray:
    """A quantized component's output, matched by its shape, which differs between the outputs; 4-D outputs come back
    NHWC."""
    shape = COMPONENT_GRAPHS[component_id]["outputs"][name]
    for output in outputs:
        if output.shape == shape:
            return output
        if output.ndim == 4 and output.transpose(0, 3, 1, 2).shape == shape:
            return output.transpose(0, 3, 1, 2)
    raise RuntimeError(
        f"the quantized {component_id} returned no {name} of shape {shape}: {[o.shape for o in outputs]}"
    )


def _encoder_phase(
    graph: Path,
    temporary_dir: Path,
    profile_id: str,
    parameters: dict[str, Any],
    calibration_dataset: Path,
    calibration: list[tuple[str, list[float]]],
    fidelity_dataset: Path,
    fidelity: list[tuple[str, list[float]]],
) -> None:
    """Compile the encoder, and save its embeddings of the fidelity images for the decoder phase."""
    images = np.stack([image for image, _ in load_samples(calibration_dataset, calibration)])
    name = _component_name(profile_id, "image_encoder")
    encoder = _quantize_component(graph, name, "image_encoder", parameters, {"batched_images": images})
    _skip_simulator_check()
    _compile_component(encoder, temporary_dir / name, "image_encoder", parameters["precision"])
    embeddings = [
        _by_shape(_execute(encoder, {"batched_images": image[None]}), "image_encoder", "image_embeddings")
        for image, _ in load_samples(fidelity_dataset, fidelity)
    ]
    np.savez(temporary_dir / QUANTIZED_EMBEDDINGS, embeddings=np.concatenate(embeddings))


def _decoder_phase(
    graph: Path,
    temporary_dir: Path,
    profile_id: str,
    parameters: dict[str, Any],
    calibration_dataset: Path,
    calibration: list[tuple[str, list[float]]],
    fidelity_dataset: Path,
    fidelity: list[tuple[str, list[float]]],
) -> None:
    """Compile the decoder on the float32 encoder's embeddings, then run it on the quantized encoder's embeddings of
    the fidelity images and compare every output with the float32 chain."""
    with np.load(temporary_dir / CALIBRATION_EMBEDDINGS) as saved:
        calibration_embeddings = saved["embeddings"]
    prompts = [prompt for _, prompt in load_samples(calibration_dataset, calibration)]
    data = {
        "image_embeddings": calibration_embeddings,
        "points": np.concatenate([prompt["points"] for prompt in prompts]),
    }
    name = _component_name(profile_id, "prompt_decoder")
    decoder = _quantize_component(graph, name, "prompt_decoder", parameters, data)
    _compile_component(decoder, temporary_dir / name, "prompt_decoder", parameters["precision"])
    with np.load(temporary_dir / QUANTIZED_EMBEDDINGS) as saved:
        quantized_embeddings = saved["embeddings"]
    with np.load(temporary_dir / REFERENCE_OUTPUTS) as saved:
        reference = {key: saved[key] for key in saved.files}
    errors = {name: _OutputError(name) for name in ("image_embeddings", "iou_predictions", "low_res_masks")}
    for index, (_, prompt) in enumerate(load_samples(fidelity_dataset, fidelity)):
        errors["image_embeddings"].add(
            reference["image_embeddings"][index : index + 1], quantized_embeddings[index : index + 1]
        )
        outputs = _execute(decoder, {"image_embeddings": quantized_embeddings[index : index + 1], **prompt})
        for output in ("iou_predictions", "low_res_masks"):
            errors[output].add(reference[output][index : index + 1], _by_shape(outputs, "prompt_decoder", output))
    (temporary_dir / "decoder_fidelity.json").write_text(json.dumps([error.summary() for error in errors.values()]))


def _execute_phase(target: Callable[..., None], arguments: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    try:
        target(**arguments)
    except SystemExit as error:
        # AFE reports a failed quantization or compilation by raising SystemExit(), which exits with code 0.
        raise RuntimeError(f"{target.__name__} stopped in AFE; the AFE log above names the cause") from error


def _run_phase(name: str, target: Callable[..., None], **arguments: Any) -> None:
    """Run one phase in its own process, so the next starts with the memory the previous one used."""
    logging.info("Starting %s", name)
    process = multiprocessing.get_context("spawn").Process(name=name, target=_execute_phase, args=(target, arguments))
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"{name} failed with exit code {process.exitcode}")
    logging.info("Completed %s", name)


# Outputs.


def _write_fidelity(temporary_dir: Path, profile_id: str, config: dict[str, Any], precision: str) -> None:
    report = {
        "schema_version": 1,
        "model_id": MODEL_ID,
        "build_profile_id": profile_id,
        "status": config["status"],
        "reference": "Original float32 ONNX encoder and decoder (ONNX Runtime)",
        "candidate": f"AFE {precision} image encoder feeding the prompt decoder (JAX execute)",
        "dataset": {key: config["dataset"][key] for key in ("id", "variant", "sha256")},
        "selection": config["selection"],
        "samples": config["selection"]["samples"],
        "metrics": json.loads((temporary_dir / "decoder_fidelity.json").read_text()),
    }
    (temporary_dir / FIDELITY_REPORT).write_text(
        json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _copy_component_archives(temporary_dir: Path, profile_id: str, output_dir: Path) -> dict[str, Path]:
    """Copy each component's MPK to <output_dir>/<component>/."""
    archives = {}
    for component_id in COMPONENT_IDS:
        built = _find_mpk(temporary_dir / _component_name(profile_id, component_id), component_id)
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
        "derived_graphs": [
            {"component_id": component_id, "sha256": graph_hashes[component_id]} for component_id in COMPONENT_IDS
        ],
    }
    (output_dir / "compile-outputs.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def compile_model(
    source: Path, profile_id: str, calibration_dataset: Path | None, fidelity_dataset: Path | None, output_dir: Path
) -> dict[str, Path]:
    if source.name != SOURCE_FILES["image_encoder"]:
        raise ValueError(f"--model must be the pinned {SOURCE_FILES['image_encoder']}")
    if not (source.parent / SOURCE_FILES["prompt_decoder"]).is_file():
        raise ValueError(f"{SOURCE_FILES['prompt_decoder']} must sit beside the encoder")
    if calibration_dataset is None or fidelity_dataset is None:
        raise ValueError("EfficientSAM ViT-T requires --dataset and --fidelity-dataset from dataset-registry")
    metadata = load_metadata(MODEL_DIR)
    component_parameters = _component_parameters(metadata, profile_id)
    precision = _precision_label(component_parameters)
    fidelity_config = metadata["numerical_fidelity"]
    selection = fidelity_config["selection"]
    seed, offset, samples = (int(selection[key]) for key in ("seed", "offset", "samples"))
    count = _calibration_count(component_parameters)
    if offset < count:
        raise ValueError("the fidelity selection must begin after the calibration images")
    calibration = select_samples(calibration_dataset, seed, 0, count)
    fidelity = select_samples(fidelity_dataset, seed, offset, samples)
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    with tempfile.TemporaryDirectory(prefix=f"{MODEL_ID}-", dir=os.environ.get("RUNNER_TEMP")) as temporary:
        temporary_dir = Path(temporary)
        graphs = graph_paths(temporary_dir / "graphs")
        datasets = {
            "calibration_dataset": calibration_dataset,
            "calibration": calibration,
            "fidelity_dataset": fidelity_dataset,
            "fidelity": fidelity,
        }
        _run_phase(
            "EfficientSAM graph preparation",
            _prepare_phase,
            source_dir=source.parent,
            temporary_dir=temporary_dir,
            **datasets,
        )
        graph_hashes = {component_id: sha256_file(path)[0] for component_id, path in graphs.items()}
        _run_phase(
            "EfficientSAM image encoder compilation",
            _encoder_phase,
            graph=graphs["image_encoder"],
            temporary_dir=temporary_dir,
            profile_id=profile_id,
            parameters=component_parameters["image_encoder"],
            **datasets,
        )
        _run_phase(
            "EfficientSAM prompt decoder compilation and fidelity",
            _decoder_phase,
            graph=graphs["prompt_decoder"],
            temporary_dir=temporary_dir,
            profile_id=profile_id,
            parameters=component_parameters["prompt_decoder"],
            **datasets,
        )
        _write_fidelity(temporary_dir, profile_id, fidelity_config, precision)
        output_dir.mkdir(parents=True)
        archives = _copy_component_archives(temporary_dir, profile_id, output_dir)
        shutil.copyfile(temporary_dir / FIDELITY_REPORT, output_dir / FIDELITY_REPORT)
        _write_compile_outputs(output_dir, profile_id, archives, graph_hashes)
        return archives


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    outputs = compile_model(
        arguments.model, arguments.build_profile, arguments.dataset, arguments.fidelity_dataset, arguments.output_dir
    )
    for component_id, archive in outputs.items():
        logging.info("Compiled %s MPK: %s", component_id, archive)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

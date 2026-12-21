"""Provide compile.py with SigLIP 2 ViT-B/16's compilation workers, FP32 reference, MPK audit and output packaging."""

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
from calibration import load_images
from model_registry.fetch import sha256_file
from model_utils.compile import read_mpk_manifest
from surgery import COMPONENT_GRAPHS, FIDELITY_PROMPTS, RUNTIME_FILES

FIDELITY_REPORT = "fidelity.json"
# The FP32 outputs the reference process saves for the two compile processes.
REFERENCE_OUTPUTS = "reference_outputs.npz"


def precision_label(component_parameters: dict[str, dict[str, Any]]) -> str:
    """Return the shared precision name of both encoders, or fail if the profile mixes precisions."""
    precisions = {parameters["precision"].upper() for parameters in component_parameters.values()}
    if len(precisions) != 1:
        raise ValueError("both encoders of a build profile use one precision")

    return precisions.pop()


def component_name(model_id: str, profile_id: str, component_id: str) -> str:
    """Name a component's quantized model and its build directory."""
    return f"{model_id}_{profile_id}_{component_id}"


def afe_layout(array: np.ndarray) -> np.ndarray:
    """AFE takes images in NHWC order and other tensors as they are."""
    return np.ascontiguousarray(array.transpose(0, 2, 3, 1) if array.ndim == 4 else array)


def select_output(outputs: dict[tuple[int, ...], np.ndarray], component_id: str, name: str) -> np.ndarray:
    shape = COMPONENT_GRAPHS[component_id]["outputs"][name]
    if shape not in outputs:
        raise RuntimeError(f"the quantized {component_id} returned no {name} of shape {shape}: {list(outputs)}")

    return outputs[shape]


def run_in_subprocess(target: Callable[..., None], **arguments: Any) -> None:
    """Run a module-level function in its own process, which releases its memory when it ends."""
    logging.info("Starting %s", target.__name__)
    process = multiprocessing.get_context("spawn").Process(
        name=target.__name__, target=run_worker, args=(target, arguments)
    )
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"{target.__name__} failed with exit code {process.exitcode}")
    logging.info("Completed %s", target.__name__)


def run_worker(target: Callable[..., None], arguments: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    try:
        target(**arguments)
    except SystemExit as error:
        # AFE reports a failed quantization or compilation by raising SystemExit(), which exits with code 0.
        raise RuntimeError(f"{target.__name__} stopped in AFE; the AFE log above names the cause") from error


def save_reference(
    graphs: dict[str, Path], prompts_file: Path, fidelity_dataset: Path, fidelity_names: list[str], work: Path
) -> None:
    """Save the converted encoders' FP32 outputs on the fidelity images and prompts."""
    with np.load(prompts_file, allow_pickle=False) as saved:
        prompts = saved["prompts"]
    if prompts.shape != (FIDELITY_PROMPTS, *COMPONENT_GRAPHS["text_encoder"]["inputs"]["token_embeds"][1:]):
        raise RuntimeError(f"unexpected fidelity prompts: {prompts.shape}")

    images = load_images(fidelity_dataset, fidelity_names).transpose(0, 3, 1, 2)
    np.savez(work / REFERENCE_OUTPUTS, **reference_outputs(graphs, images, prompts))


def reference_outputs(graphs: dict[str, Path], images: np.ndarray, prompts: np.ndarray) -> dict[str, np.ndarray]:
    """The converted encoders' FP32 outputs: each image's embedding and each prompt's pooled embedding."""
    import onnxruntime as ort

    image_encoder = ort.InferenceSession(str(graphs["image_encoder"]), providers=["CPUExecutionProvider"])
    text_encoder = ort.InferenceSession(str(graphs["text_encoder"]), providers=["CPUExecutionProvider"])

    image_rows, text_rows = [], []
    for image in images:
        (image_embeds,) = image_encoder.run(["image_embeds"], {"pixel_values": image[None]})
        image_rows.append(image_embeds)
    for prompt in prompts:
        (text_embeds,) = text_encoder.run(["text_embeds"], {"token_embeds": prompt[None]})
        text_rows.append(text_embeds)

    return {"image_embeds": np.concatenate(image_rows), "text_embeds": np.concatenate(text_rows)}


@dataclass
class OutputError:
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


def write_output_error(work: Path, error: OutputError) -> None:
    """Save one output's fidelity summary for the parent process to combine into fidelity.json."""
    (work / f"{error.name}.json").write_text(json.dumps(error.summary()), encoding="utf-8")


def write_fidelity_report(
    work: Path, model_id: str, profile_id: str, config: dict[str, Any], *, reference: str, candidate: str
) -> None:
    """Write fidelity.json from the metrics each encoder's process saved, in the order model.yaml lists the outputs."""
    report = {
        "schema_version": 1,
        "model_id": model_id,
        "build_profile_id": profile_id,
        "status": config["status"],
        "reference": reference,
        "candidate": candidate,
        "dataset": {key: config["dataset"][key] for key in ("id", "variant", "sha256")},
        "selection": config["selection"],
        "samples": config["selection"]["samples"],
        "metrics": [json.loads((work / f"{output}.json").read_text()) for output in config["outputs"]],
    }
    (work / FIDELITY_REPORT).write_text(
        json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def save_outputs(
    work: Path,
    output_dir: Path,
    model_id: str,
    profile_id: str,
    graphs: dict[str, Path],
    built: dict[str, Path],
    converted: dict[str, Path],
) -> dict[str, Path]:
    """Copy each audited MPK, the application files and the fidelity report, and write compile-outputs.json."""
    output_dir.mkdir(parents=True)

    archives = {}
    for component_id, archive in built.items():
        component_dir = output_dir / component_id
        component_dir.mkdir()
        archives[component_id] = component_dir / archive.name
        shutil.copyfile(archive, archives[component_id])

    ship_application_files(converted, output_dir / "text_encoder")
    shutil.copyfile(work / FIDELITY_REPORT, output_dir / FIDELITY_REPORT)

    manifest = {
        "model_id": model_id,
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
        "runtime_files": [
            {"path": f"text_encoder/{name}", "sha256": sha256_file(output_dir / "text_encoder" / name)[0]}
            for name in RUNTIME_FILES
        ],
        "derived_graphs": [
            {"component_id": component_id, "sha256": sha256_file(graph)[0]} for component_id, graph in graphs.items()
        ],
    }
    (output_dir / "compile-outputs.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    return archives


def ship_application_files(converted: dict[str, Path], component_dir: Path) -> None:
    """Ship the converted tokenizer and token embedding table unchanged beside the text encoder MPK."""
    for name in RUNTIME_FILES:
        shutil.copyfile(converted[name], component_dir / name)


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
    expected = {name: math.prod(shape) * 4 for name, shape in COMPONENT_GRAPHS[component_id]["inputs"].items()}
    if public_inputs != expected:
        raise RuntimeError(f"{component_id} MPK input interface mismatch: {public_inputs}")

    return {"elf": elfs[0], "mla_plugins": len(mla_plugins)}

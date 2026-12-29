"""Provide compile.py with the saved component outputs, the pipeline's FP32 comparison and the build directory."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from model_registry.fetch import sha256_file
from model_registry.model import load_model
from model_utils.compile import find_one_mpk
from model_utils.fidelity import REPORT_FILE, write_fidelity_report
from prompt_inputs import one_hot, pack_text, tokenize
from surgery import COMPONENTS, OUTPUTS, TOKENIZER_FILE


def component_name(model_id: str, profile_id: str, component: str) -> str:
    """Name a component's quantized model, its MPK and its build directory."""
    return f"{model_id}_{profile_id}_{component}"


def save_outputs(work: Path, component: str, samples: list[dict[str, Any]]) -> None:
    """Save each fidelity sample's outputs for a later process, in the ONNX graph's NCHW shapes."""
    arrays = {}
    for index, outputs in enumerate(samples):
        for name, shape in OUTPUTS[component].items():
            value = np.asarray(outputs[name], np.float32)
            if len(shape) == 4 and value.shape == (shape[0], *shape[2:], shape[1]):
                # The compiler returns a 4D output channels-last.
                value = value.transpose(0, 3, 1, 2)
            if value.shape != shape:
                raise RuntimeError(f"the quantized {component} returned {name} of shape {value.shape}, not {shape}")
            arrays[f"{index}.{name}"] = value
    np.savez(work / f"{component}.npz", **arrays)


def load_outputs(work: Path, component: str) -> list[dict[str, np.ndarray]]:
    names = list(OUTPUTS[component])
    with np.load(work / f"{component}.npz", allow_pickle=False) as saved:
        count = len(saved.files) // len(names)
        return [{name: saved[f"{index}.{name}"] for name in names} for index in range(count)]


def compare_with_onnx(
    model_dir: Path, graphs: dict[str, Path], profile_id: str, tokenizer: Path, dataset: Path, work: Path
) -> None:
    """Run the FP32 graphs on the fidelity samples and write the quantized pipeline's fidelity report."""
    from calibration import fidelity_samples
    from model_utils.onnx_graph import open_session

    sessions = {component: open_session(graphs[component]) for component in COMPONENTS}
    samples = fidelity_samples(dataset, load_model(model_dir)["numerical_fidelity"]["selection"])
    encoded, predicted = (load_outputs(work, component) for component in COMPONENTS)

    compared = []
    for (pixels, prompt), features, prediction in zip(samples, encoded, predicted, strict=True):
        tokens = tokenize(prompt, tokenizer)
        (expected,) = sessions["text_encoder"].run(None, {"token_one_hot": one_hot(tokens)})
        feeds = {"pixel_values": pixels.transpose(0, 3, 1, 2), "text": pack_text(expected, tokens)}
        outputs = sessions["image_model"].run(None, feeds)

        # The image model masks padding rows, so only the prompt's own rows are compared.
        pairs = {"text_features": (expected[:, : len(tokens)], features["text_features"][:, : len(tokens)])}
        for name, value in zip(OUTPUTS["image_model"], outputs, strict=True):
            pairs[name] = (value, prediction[name])
        compared.append(pairs)

    write_fidelity_report(
        model_dir,
        profile_id,
        compared,
        work,
        reference="Converted FP32 text encoder and image model ONNX (ONNX Runtime)",
        candidate="AFE text encoder, CPU text packing and AFE image model (JAX execute)",
    )


def save_build(
    work: Path, output_dir: Path, model_id: str, profile_id: str, graphs: dict[str, Path], tokenizer: Path
) -> dict[str, Path]:
    """Copy each audited MPK, the tokenizer and the fidelity report, and write compile-outputs.json."""
    output_dir.mkdir(parents=True)

    archives = {}
    for component in COMPONENTS:
        built = find_one_mpk(work / component_name(model_id, profile_id, component))
        archives[component] = output_dir / component / built.name
        archives[component].parent.mkdir()
        shutil.copyfile(built, archives[component])

    runtime_file = output_dir / "tokenizer" / TOKENIZER_FILE
    runtime_file.parent.mkdir()
    shutil.copyfile(tokenizer, runtime_file)
    shutil.copyfile(work / REPORT_FILE, output_dir / REPORT_FILE)

    manifest = {
        "model_id": model_id,
        "build_profile_id": profile_id,
        "compile_invocation_id": profile_id,
        "outputs": [
            {
                "component_id": component,
                "mpk_path": archive.relative_to(output_dir).as_posix(),
                "mpk_sha256": sha256_file(archive)[0],
            }
            for component, archive in archives.items()
        ],
        "runtime_files": [
            {"path": runtime_file.relative_to(output_dir).as_posix(), "sha256": sha256_file(runtime_file)[0]}
        ],
        "derived_graphs": [
            {"component_id": component, "sha256": sha256_file(graph)[0]} for component, graph in graphs.items()
        ],
    }
    (output_dir / "compile-outputs.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    return archives

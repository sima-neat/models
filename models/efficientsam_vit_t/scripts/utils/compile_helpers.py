"""Provide compile.py with EfficientSAM ViT-T's float32 fidelity reference, output matching and packaging."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from model_registry.fetch import sha256_file
from model_utils.compile import find_one_mpk
from model_utils.onnx_graph import open_session
from surgery import COMPONENT_GRAPHS

MODEL_ID = "efficientsam_vit_t"
# Files the compilation steps pass to each other in the temporary build directory.
CALIBRATION_DATA = "calibration_data.npz"
REFERENCE_OUTPUTS = "reference_outputs.npz"
QUANTIZED_EMBEDDINGS = "quantized_embeddings.npz"


def component_name(profile_id: str, component_id: str) -> str:
    """Name a component's quantized model and its build directory."""
    return f"{MODEL_ID}_{profile_id}_{component_id}"


def save_reference(
    encoder_graph: Path, decoder_graph: Path, samples: list[tuple[np.ndarray, dict[str, np.ndarray]]], build_dir: Path
) -> None:
    """Run the converted float32 encoder into the converted decoder on each fidelity image and its box's points, and
    save those inputs with the embedding and the decoder's outputs for the compile steps."""
    encoder, decoder = open_session(encoder_graph), open_session(decoder_graph)
    names = [output.name for output in decoder.get_outputs()]
    saved: dict[str, list[np.ndarray]] = {
        name: [] for name in ("batched_images", "points", "image_embeddings", "iou_predictions", "low_res_masks")
    }
    for image, prompt in samples:
        embeddings = encoder.run(None, {"batched_images": image[None]})[0]
        outputs = dict(zip(names, decoder.run(None, {"image_embeddings": embeddings, **prompt}), strict=True))
        saved["batched_images"].append(image[None])
        saved["points"].append(prompt["points"])
        saved["image_embeddings"].append(embeddings)
        for name in ("iou_predictions", "low_res_masks"):
            saved[name].append(outputs[name])

    np.savez(build_dir / REFERENCE_OUTPUTS, **{name: np.concatenate(values) for name, values in saved.items()})


def load_reference(build_dir: Path) -> dict[str, np.ndarray]:
    with np.load(build_dir / REFERENCE_OUTPUTS) as saved:
        return dict(saved)


def select_output(outputs: list[np.ndarray], component_id: str, name: str) -> np.ndarray:
    """A quantized component's output in the ONNX layout, matched by its shape, which differs between the outputs.
    The compiler returns four-axis outputs NHWC."""
    shape = COMPONENT_GRAPHS[component_id]["outputs"][name]
    for output in outputs:
        if output.shape == shape:
            return output
        if output.ndim == 4 and output.transpose(0, 3, 1, 2).shape == shape:
            return output.transpose(0, 3, 1, 2)

    raise RuntimeError(
        f"the quantized {component_id} returned no {name} of shape {shape}: {[o.shape for o in outputs]}"
    )


def save_outputs(build_dir: Path, output_dir: Path, profile_id: str, graphs: dict[str, Path]) -> dict[str, Path]:
    """Publish the audited MPKs and the fidelity report, and return the published MPKs in graphs' order.

    compile-outputs.json records each MPK and the SHA-256 of the graph it was compiled from in the same order.
    """
    compiled = {
        component_id: find_one_mpk(build_dir / component_name(profile_id, component_id)) for component_id in graphs
    }

    output_dir.mkdir(parents=True)
    archives = {}
    for component_id, archive in compiled.items():
        archives[component_id] = output_dir / component_id / archive.name
        archives[component_id].parent.mkdir()
        shutil.copyfile(archive, archives[component_id])

    shutil.copyfile(build_dir / "fidelity.json", output_dir / "fidelity.json")

    manifest = {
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
            {"component_id": component_id, "sha256": sha256_file(graph)[0]} for component_id, graph in graphs.items()
        ],
    }
    (output_dir / "compile-outputs.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return archives

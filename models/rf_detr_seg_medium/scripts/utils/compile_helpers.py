"""The bookkeeping around RF-DETR Seg Medium's compile recipe: the process each compilation phase runs in, what the
backbone phase hands the decoder phase, the converted-ONNX reference and the fidelity pairing, and the published
compile outputs.

Only compile.py imports this module. The recipe, its Model Compiler calls and the MPK audit stay in compile.py.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from afe.apis.defines import InputName
from calibration import select_top_proposals, to_afe_layout
from model_registry.fetch import sha256_file
from surgery import BOUNDARY_SHAPES, FEATURES, INPUT, OUTPUT_SHAPES, OUTPUTS, PROPOSALS


def run_phase(name: str, target: Callable[..., None], **arguments: Any) -> None:
    """Run one compilation phase in a fresh process, so the compiler frees its memory before the next phase."""
    logging.info("Starting %s", name)
    process = multiprocessing.get_context("spawn").Process(name=name, target=_execute_phase, args=(target, arguments))
    process.start()
    process.join()

    if process.exitcode != 0:
        raise RuntimeError(f"{name} failed with exit code {process.exitcode}")
    logging.info("Completed %s", name)


def _execute_phase(target: Callable[..., None], arguments: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    try:
        target(**arguments)
    except SystemExit as error:
        # AFE reports a failed quantization or compilation by raising SystemExit(), which exits with code 0.
        raise RuntimeError(f"{target.__name__} stopped in AFE; the AFE log above names the cause") from error


@dataclass
class BackboneOutputs:
    """What the backbone phase hands the decoder phase, saved to a file between their processes."""

    evaluation_features: np.ndarray
    evaluation_scores: np.ndarray
    evaluation_boxes: np.ndarray
    # Only when the decoder calibrates: the features and top proposals of each calibration image.
    calibration_features: np.ndarray | None = None
    calibration_proposals: np.ndarray | None = None

    def save(self, path: Path) -> None:
        np.savez(path, **{name: value for name, value in vars(self).items() if value is not None})

    @classmethod
    def load(cls, path: Path) -> BackboneOutputs:
        with np.load(path) as saved:
            return cls(**saved)


def features_to_nchw(features: np.ndarray) -> np.ndarray:
    """Return backbone features in the NCHW layout of the ONNX boundary, whichever layout AFE returns."""
    batch, channels, height, width = BOUNDARY_SHAPES[FEATURES]
    if features.shape == (batch, height, width, channels):
        return features.transpose(0, 3, 1, 2)

    if features.shape != (batch, channels, height, width):
        raise RuntimeError(f"unexpected backbone feature shape: {features.shape}")

    return features


def masks_to_nchw(masks: np.ndarray) -> np.ndarray:
    """Return the decoder's mask logits in the NCHW layout of the ONNX output, whichever layout AFE returns."""
    batch, queries, height, width = OUTPUT_SHAPES["masks"]
    if masks.shape == (batch, height, width, queries):
        return masks.transpose(0, 3, 1, 2)

    if masks.shape != (batch, queries, height, width):
        raise RuntimeError(f"unexpected mask logit shape: {masks.shape}")

    return masks


def reference_outputs(backbone: Path, decoder: Path, images: np.ndarray) -> dict[str, np.ndarray]:
    """Run the converted backbone and decoder ONNX on the fidelity images, selecting the top proposals between them."""
    backbone_session = ort.InferenceSession(str(backbone), providers=["CPUExecutionProvider"])
    decoder_session = ort.InferenceSession(str(decoder), providers=["CPUExecutionProvider"])

    outputs = {name: [] for name in OUTPUTS}
    for image in images:
        features, scores, boxes = backbone_session.run(None, {INPUT: image[None]})
        inputs = {FEATURES: features, PROPOSALS: select_top_proposals(scores, boxes)}
        for name, value in zip(OUTPUTS, decoder_session.run(None, inputs), strict=True):
            outputs[name].append(value[0])

    return {name: np.stack(values) for name, values in outputs.items()}


def measure_fidelity(
    decoder: Any,
    backbone_outputs: BackboneOutputs,
    reference: dict[str, np.ndarray],
) -> list[dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Pair the compiled pipeline's outputs on each fidelity image with the converted ONNX's."""
    compared = []
    for index, (features, scores, boxes) in enumerate(
        zip(
            backbone_outputs.evaluation_features,
            backbone_outputs.evaluation_scores,
            backbone_outputs.evaluation_boxes,
            strict=True,
        )
    ):
        inputs = {
            InputName(FEATURES): to_afe_layout(features[None]),
            InputName(PROPOSALS): select_top_proposals(scores[None], boxes[None]),
        }
        # Copied, because the compiler may reuse an output's storage on the next execute.
        dets, labels, masks = (np.array(output) for output in decoder.execute(inputs=inputs, use_jax=True))
        outputs = (dets, labels, masks_to_nchw(masks))
        compared.append(
            {name: (reference[name][index][None], output) for name, output in zip(OUTPUTS, outputs, strict=True)}
        )

    return compared


def pipeline_description(component_parameters: dict[str, dict[str, Any]]) -> str:
    """Name the compiled pipeline that fidelity compares with the converted ONNX."""
    backbone = _precision_label(component_parameters["backbone"])
    decoder = _precision_label(component_parameters["decoder"])

    return f"AFE {backbone} backbone → CPU TopK/Gather → AFE {decoder} decoder (JAX execute)"


def _precision_label(parameters: dict[str, Any]) -> str:
    """Name a component's precision, such as W8A16 per-token or W8A8 mixed (BF16 residual)."""
    label = parameters["precision"].upper() + (" per-token" if parameters.get("per_token") else "")
    regions = parameters.get("bf16_regions")

    return label + (f" mixed (BF16 {', '.join(regions)})" if regions else "")


def copy_component_archives(archives: dict[str, Path], output_dir: Path) -> dict[str, Path]:
    """Copy each component's MPK to <output_dir>/<component>/ and return the copies, in the order given."""
    copies = {}
    for component_id, archive in archives.items():
        component_dir = output_dir / component_id
        component_dir.mkdir()
        copies[component_id] = component_dir / archive.name
        shutil.copyfile(archive, copies[component_id])

    return copies


def write_compile_outputs(
    output_dir: Path, model_id: str, profile_id: str, archives: dict[str, Path], graph_hashes: dict[str, str]
) -> None:
    """Write compile-outputs.json, which records each MPK and the graph it was compiled from, in component order."""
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
        "derived_graphs": [
            {"component_id": component_id, "sha256": graph_hashes[component_id]} for component_id in archives
        ],
    }
    (output_dir / "compile-outputs.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

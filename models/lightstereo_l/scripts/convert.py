"""Export LightStereo-L from its pinned OpenStereo checkpoint with surgery.py, and check the exported ONNX against the
network built with OpenStereo's own operations.

surgery.py rebuilds the network in PyTorch with its MLA rewrites and exports it to a temporary directory. The graph is
moved into --output-dir only after it matched on every seeded synthetic pair.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this
script in it with --conversion default:

    scripts/run_model_conversion.sh models/lightstereo_l default build/lightstereo_l/onnx

It writes build/lightstereo_l/onnx/model.onnx and prints
"Synthetic-pair PyTorch/ONNX disparity check passed with seeds 123-127 (max <error> px): <path>".
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from model_utils.convert import fetch_source, parse_arguments
from scene_flow import HEIGHT, INPUT, WIDTH
from surgery import MAX_DISP, OUTPUT, TOP_PAD, load_network, prepare_model
from utils.convert_helpers import compare_disparity, open_session, synthetic_frame

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "LightStereo-L-SceneFlow.ckpt"
SEEDS = range(123, 128)
# The rewrites reorder float sums. On real pairs they differ from upstream by under 0.005 px, a hundredth of the
# model's own error there.
TOLERANCE_PIXELS = 0.01


def convert(checkpoint: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    with tempfile.TemporaryDirectory(prefix="lightstereo_l-") as temporary:
        graph = prepare_model(checkpoint, Path(temporary))
        parity_errors = compare_with_upstream(checkpoint, graph)
        shutil.move(graph, output_graph)
    print(
        f"Synthetic-pair PyTorch/ONNX disparity check passed with seeds {SEEDS.start}-{SEEDS.stop - 1} "
        f"(max {max(parity_errors):.2e} px): {output_graph}"
    )
    return output_graph


def validate_source(source: dict[str, Any]) -> None:
    declared = PurePosixPath(str(source.get("uri", ""))).name
    if declared != CHECKPOINT:
        raise ValueError(f"Expected the checkpoint file {CHECKPOINT}, model.yaml declares {declared!r}")


def run_upstream(reference: Any, stereo: np.ndarray) -> np.ndarray:
    """Run upstream's evaluation of one frame: each view edge-padded to 544x960 at the top, the disparity's padded rows
    dropped."""
    import torch

    padded = np.pad(stereo, ((0, 0), (0, 0), (TOP_PAD, 0), (0, 0)), mode="edge")
    with torch.inference_mode():
        disparity = reference(torch.from_numpy(padded[..., :WIDTH]), torch.from_numpy(padded[..., WIDTH:]))
    return disparity.numpy()[:, :, TOP_PAD:]


def compare_with_upstream(checkpoint: Path, graph: Path) -> list[float]:
    """Run the network with OpenStereo's own operations and the graph on each seeded synthetic pair. Raises when they
    differ by more than TOLERANCE_PIXELS; returns the largest disparity difference of each pair."""
    import torch

    torch.set_num_threads(4)
    reference = load_network(checkpoint, export=False)
    session = open_session(graph)
    errors = []
    for seed in SEEDS:
        stereo = synthetic_frame(seed, HEIGHT, WIDTH, MAX_DISP)
        expected = run_upstream(reference, stereo)
        errors.append(compare_disparity(expected, session.run([OUTPUT], {INPUT: stereo})[0], TOLERANCE_PIXELS))
    return errors


def main() -> None:
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()

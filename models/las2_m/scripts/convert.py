"""Export LAS2-M with surgery.py and verify disparity parity against upstream's operations in ONNX Runtime.

See docs/getting-started.md for setup and commands.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import open_session
from scene_flow import HEIGHT, INPUT, MAX_DISPARITY, WIDTH
from surgery import OUTPUT, load_network, prepare_model
from utils.convert_helpers import compare_disparity, synthetic_frame

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "LAS2_M.pth"
SEEDS = range(123, 126)
# The rewrites reorder float sums.
TOLERANCE_PIXELS = 0.01


def convert(checkpoint: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    with tempfile.TemporaryDirectory(prefix="las2_m-") as temporary:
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


def compare_with_upstream(checkpoint: Path, graph: Path) -> list[float]:
    """Compare the exported graph with upstream's operations on seeded synthetic pairs and return max pixel errors."""
    import torch

    torch.set_num_threads(4)
    reference = load_network(checkpoint, export=False)
    session = open_session(graph)
    errors = []
    for seed in SEEDS:
        stereo = synthetic_frame(seed, HEIGHT, WIDTH, MAX_DISPARITY)
        left, right = (torch.from_numpy(view) for view in np.split(stereo, 2, axis=2))
        with torch.inference_mode():
            expected = reference(left, right).numpy()
        errors.append(compare_disparity(expected, session.run([OUTPUT], {INPUT: stereo})[0], TOLERANCE_PIXELS))
    return errors


def main() -> None:
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()

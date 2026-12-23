"""Export LAS2-M with surgery.py at each input width and verify disparity parity with upstream's own operations.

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
from scene_flow import HEIGHT, INPUT, MAX_DISPARITY, WIDTHS
from surgery import OUTPUT, load_network, prepare_model
from utils.convert_helpers import compare_disparity, synthetic_frame

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "LAS2_M.pth"
SEEDS = range(123, 126)
# The rewrites reorder float sums.
TOLERANCE_PIXELS = 0.01


def convert(checkpoint: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="las2_m-") as temporary:
        graphs = [prepare_model(checkpoint, Path(temporary), width) for width in WIDTHS]
        for graph, width in zip(graphs, WIDTHS, strict=True):
            parity_errors = compare_with_upstream(checkpoint, graph, width)
            print(
                f"Synthetic-pair PyTorch/ONNX disparity check passed for {graph.name} with seeds "
                f"{SEEDS.start}-{SEEDS.stop - 1} (max {max(parity_errors):.2e} px)"
            )
        for graph in graphs:
            shutil.move(graph, output_dir / graph.name)
    return output_dir / graphs[0].name


def validate_source(source: dict[str, Any]) -> None:
    declared = PurePosixPath(str(source.get("uri", ""))).name
    if declared != CHECKPOINT:
        raise ValueError(f"Expected the checkpoint file {CHECKPOINT}, model.yaml declares {declared!r}")


def compare_with_upstream(checkpoint: Path, graph: Path, width: int) -> list[float]:
    """Compare the exported graph with upstream's operations on seeded synthetic pairs and return max pixel errors."""
    import torch

    torch.set_num_threads(4)
    reference = load_network(checkpoint, export=False)
    session = open_session(graph)
    errors = []
    for seed in SEEDS:
        stereo = synthetic_frame(seed, HEIGHT, width, MAX_DISPARITY)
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

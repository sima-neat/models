"""Export RAFT-Stereo's realtime network from its pinned checkpoint with surgery.py as one static graph, and check the
exported ONNX against the network's iterative form.

surgery.py rebuilds the network in PyTorch with its MLA rewrites and exports it to a temporary directory. The graph is
moved into --output-dir only after it matched on every seeded synthetic pair.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this
script in it with --conversion default:

    scripts/run_model_conversion.sh models/raft_stereo_realtime default build/raft_stereo_realtime/onnx

It writes build/raft_stereo_realtime/onnx/model.onnx and prints
"Seeded stereo-pair iterative/ONNX disparity check passed with seeds 123-125 (max <error> px): <path>".
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from model_utils.convert import fetch_source, parse_arguments
from scene_flow import HEIGHT, INPUT, MEAN, STD, WIDTH
from surgery import ITERATIONS, LEVELS, OUTPUT, PAD, RADIUS, load_network, prepare_model
from utils.convert_helpers import compare_disparity, normalize, open_session, stereo_pair

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "raftstereo-realtime.pth"
SEEDS = range(123, 126)
# The rewrites reorder float sums, which 7 iterations compound. On Scene Flow pairs the export differs from upstream
# by under 0.002 px.
TOLERANCE_PIXELS = 0.01


def convert(checkpoint: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    with tempfile.TemporaryDirectory(prefix="raft_stereo_realtime-") as temporary:
        graph = prepare_model(checkpoint, Path(temporary))
        parity_errors = compare_with_upstream(checkpoint, graph)
        shutil.move(graph, output_graph)
    print(
        f"Seeded stereo-pair iterative/ONNX disparity check passed with seeds {SEEDS.start}-{SEEDS.stop - 1} "
        f"(max {max(parity_errors):.1e} px): {output_graph}"
    )
    return output_graph


def validate_source(source: dict[str, Any]) -> None:
    declared = (source.get("type"), PurePosixPath(str(source.get("uri", ""))).name)
    if declared != ("file", CHECKPOINT):
        raise ValueError(f"Expected the checkpoint file {CHECKPOINT}, model.yaml declares {declared}")


def reference(model: Any, left: Any, right: Any) -> Any:
    """Upstream's iterative forward for the realtime model: both views as a batch of 2, absolute coordinates, the
    grid_sample lookup and unfold's convex upsampling. Images are [1, 3, H, W] in [0, 255]; returns the disparity."""
    import torch
    import torch.nn.functional as F

    images = torch.cat([2 * (left / 255) - 1, 2 * (right / 255) - 1], 0)
    features = model.cnet.features(images)
    net, inp = model.context(features[:1])
    fmap1, fmap2 = model.conv2(features).split(1, 0)
    _, depth, height, width = fmap1.shape
    corr = torch.einsum("aijk,aijh->ajkh", fmap1, fmap2).reshape(height * width, 1, 1, width) / depth**0.5
    pyramid = [corr]
    for _ in range(LEVELS - 1):
        pyramid.append(F.avg_pool2d(pyramid[-1], [1, 2], stride=[1, 2]))
    x = torch.arange(width, dtype=torch.float32).repeat(height, 1)
    coords = x.clone()
    offsets = torch.linspace(-RADIUS, RADIUS, 2 * RADIUS + 1).view(2 * RADIUS + 1, 1)
    for _ in range(ITERATIONS):
        samples = []
        for level, volume in enumerate(pyramid):
            columns = volume.shape[-1]
            sample_x = offsets + coords.reshape(height * width, 1, 1, 1) / 2**level
            grid = torch.cat([2 * sample_x / (columns - 1) - 1, torch.zeros_like(sample_x)], -1)
            samples.append(F.grid_sample(volume, grid, align_corners=True).view(1, height, width, -1))
        corr_features = torch.cat(samples, -1).permute(0, 3, 1, 2)
        flow = (coords - x)[None, None]
        net = model.update_block.slow(net, inp)
        net, mask, delta = model.update_block(net, inp, corr_features, torch.cat([flow, torch.zeros_like(flow)], 1))
        coords = coords + delta[0, 0]
    flow = (coords - x)[None, None]
    mask = torch.softmax(mask.view(1, 1, 9, 8, 8, height, width), 2)
    neighbours = F.unfold(8 * flow, [3, 3], padding=1).view(1, 1, 9, 1, 1, height, width)
    up = torch.sum(mask * neighbours, 2).permute(0, 1, 4, 2, 5, 3).reshape(1, 1, 8 * height, 8 * width)
    return -up


def run_upstream(model: Any, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Run upstream's evaluation of one pair of HWC RGB views: each view padded with replication to 544 rows, the
    disparity's padded rows dropped."""
    import torch
    import torch.nn.functional as F

    def padded(image: np.ndarray) -> torch.Tensor:
        return F.pad(torch.from_numpy(image.transpose(2, 0, 1).copy())[None], (0, 0, PAD, PAD), mode="replicate")

    with torch.inference_mode():
        return reference(model, padded(left), padded(right))[:, :, PAD : PAD + HEIGHT].numpy()


def compare_with_upstream(checkpoint: Path, graph: Path) -> list[float]:
    """Run the iterative network and the graph on each seeded synthetic pair. Raises when they differ by more than
    TOLERANCE_PIXELS; returns the largest disparity difference of each pair."""
    import torch

    torch.set_num_threads(4)
    model = load_network(checkpoint)
    session = open_session(graph)
    differences = []
    for seed in SEEDS:
        left, right = stereo_pair(seed, HEIGHT, WIDTH)
        expected = run_upstream(model, left, right)
        actual = session.run([OUTPUT], {INPUT: normalize(left, right, MEAN, STD)})[0]
        differences.append(compare_disparity(expected, actual, TOLERANCE_PIXELS))
    return differences


def main() -> None:
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()

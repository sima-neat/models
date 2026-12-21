r"""Measure LightStereo-L's disparity error on the Scene Flow finalpass test pairs with its MPK on a Modalix board.

Run from /media/nvme/neat-tests/lightstereo_l on a DevKit set up as in step 8 of docs/getting-started.md.

    ~/pyneat/bin/python models/lightstereo_l/scripts/accuracy.py \
        --mpk model=build/lightstereo_l/w8a8_mixed/model/lightstereo_l_w8a8_mixed_mpk.tar.gz \
        --dataset scene-flow-val=/media/nvme/datasets/scene-flow-val \
        --output results/accuracy

It writes results/accuracy/model-report.json. Add --limit 100 for a quick trial on a seeded subset.

Each pair the test list names runs through the MPK as one side-by-side RGB frame, the left view beside the right one.
Neat scales the pixels to [0, 1] and applies ImageNet normalization, as OpenStereo's evaluation does. The views are
960x540, the size the model takes, so Neat's resize keeps every pixel. The MPK pads each view to 544x960 itself, as
OpenStereo's RightTopPad does, and infer() returns the 540x960 left view's disparity. It is scored against the pair's
true disparity with OpenStereo's per-image metrics (stereo/evaluation/metric_per_image.py):

- a pixel counts when its true disparity is above 0 and under 192, the config's EVALUATOR MAX_DISP;
- EPE is the mean absolute disparity error over a pair's counted pixels, in pixels;
- D1-all is the percentage of a pair's counted pixels whose error exceeds both 3 px and 5% of the true disparity;
- each metric is the mean of its per-pair values, and a pair without a counted pixel scores 0 for both.
"""

# Copied from models/lightstereo_s/scripts/accuracy.py

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
from model_inputs import subset
from model_inputs.package import model_package
from scene_flow import HEIGHT, MAX_DISPARITY, WIDTH, Pair, end_point_error, preprocess_image, read_pfm
from utils.accuracy_helpers import (
    RunnerQueue,
    log_progress,
    parse_args,
    parse_mpks,
    prefetched,
    read_view,
    save_report,
)

# Host scoring and the FP32 baseline can load without the DevKit runtime.
try:
    import pyneat
    from inference import LightstereoL
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

DATASET = "scene-flow-val"
# Each line names a pair's left view, right view and left-view disparity, relative to the dataset directory.
TEST_LIST = "sceneflow_finalpass_test.txt"
SPLIT = "test"
# D1 counts a pixel whose error exceeds both D1_PIXELS and D1_FRACTION of its true disparity.
D1_PIXELS, D1_FRACTION = 3.0, 0.05
# Overlap transfers with execution while retaining at most four submitted inputs.
QUEUE_DEPTH = 4


def listed_pairs(dataset: Path) -> list[Pair]:
    """The (left, right, disparity) paths of every pair the test list names, in list order."""
    lines = (dataset / TEST_LIST).read_text(encoding="utf-8").splitlines()
    pairs = [tuple(line.split()) for line in lines if line.strip()]
    if not pairs or any(len(pair) != 3 for pair in pairs):
        raise SystemExit(f"{dataset / TEST_LIST} must name a left view, a right view and a disparity per line")
    return pairs


def read_pair(dataset: Path, pair: Pair) -> tuple[np.ndarray, np.ndarray]:
    """One pair's FP32 model input, the [left | right] side-by-side HWC frame, and its left view's true disparity."""
    left, right, disparity = (dataset / name for name in pair)
    frame = np.concatenate([preprocess_image(left.read_bytes()), preprocess_image(right.read_bytes())], axis=1)
    return frame, read_pfm(disparity.read_bytes())


def d1_all(disparity: np.ndarray, truth: np.ndarray) -> float:
    """The percentage of the counted pixels whose error exceeds both 3 px and 5% of the true disparity, and 0 for a
    pair without a counted pixel."""
    counted = (truth > 0) & (truth < MAX_DISPARITY)
    if not counted.any():
        return 0.0
    error = np.abs(disparity.reshape(truth.shape) - truth)[counted]
    return float(100 * np.mean((error > D1_PIXELS) & (error / truth[counted] > D1_FRACTION)))


def mean_errors(pairs: list[Pair], predictions: Iterable[tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    """Score each pair's (disparity, true disparity) in list order: mean EPE and D1-all."""
    epe, d1 = [], []
    started = time.monotonic()
    # zip stops at the last pair without asking for another prediction, so the caller's runner closes afterwards.
    for count, (pair, (disparity, truth)) in enumerate(zip(pairs, predictions), start=1):
        if disparity.size != HEIGHT * WIDTH or not np.isfinite(disparity).all():
            raise ValueError(f"unexpected disparity for {pair[0]}: shape {disparity.shape}")
        epe.append(end_point_error(disparity, truth))
        d1.append(d1_all(disparity, truth))
        log_progress(count, len(pairs), started)
    if len(epe) != len(pairs):
        raise RuntimeError(f"scored {len(epe)} of {len(pairs)} pairs")
    return {"epe": float(np.mean(epe)), "d1_all": float(np.mean(d1))}


def evaluate(dataset: Path, pairs: list[Pair], disparity_of: Callable[[np.ndarray], np.ndarray]) -> dict[str, float]:
    """Score disparity_of, which maps one read_pair() frame to its 540x960 disparity, on the pairs: mean EPE and
    D1-all. baseline_accuracy.py scores the ONNX through it."""
    with contextlib.closing(prefetched(lambda pair: read_pair(dataset, pair), pairs)) as frames:
        return mean_errors(pairs, ((disparity_of(frame), truth) for frame, truth in frames))


def predict(model: LightstereoL, dataset: Path, pairs: list[Pair]) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Queue pairs on the model's configured runner and yield each disparity with its true disparity in list order.

    The runner returns results in push order, so each result belongs to the oldest pair in flight. Close the
    generator to release the runner when scoring stops early.
    """

    def load_pair(pair: Pair) -> tuple[Any, np.ndarray]:
        left, right, disparity = (dataset / name for name in pair)
        return model.stereo_tensor(read_view(left), read_view(right)), read_pfm(disparity.read_bytes())

    def collect() -> tuple[np.ndarray, np.ndarray]:
        """Return the oldest queued pair's disparity with its true disparity."""
        tensors, truth = queue.pull()
        return model.disparity_map(tensors), truth

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    with RunnerQueue(model.model, options) as queue:
        with contextlib.closing(prefetched(load_pair, pairs)) as samples:
            for pair, (tensor, truth) in zip(pairs, samples, strict=True):
                if queue.full:
                    yield collect()
                queue.push(tensor, pair[0], truth)

        queue.close_input()
        while queue.in_flight:
            yield collect()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv, __doc__, DATASET)
    mpk = parse_mpks(args.mpk)

    available = listed_pairs(args.dataset_dir)
    pairs = subset.sample(available, args.limit)

    with (
        model_package("lightstereo_l", {"model": mpk}) as model_package_dir,
        LightstereoL(model_package_dir) as model,
        contextlib.closing(predict(model, args.dataset_dir, pairs)) as predictions,
    ):
        # The interval starts after loading the model and ends at the last scored pair, before the runner closes.
        started = time.monotonic()
        metrics = mean_errors(pairs, predictions)
        inference_seconds = time.monotonic() - started

    save_report(
        args.output,
        args.dataset_id,
        metrics,
        split=SPLIT,
        evaluated=len(pairs),
        available=len(available),
        details={"inference_seconds": round(inference_seconds, 1)},
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

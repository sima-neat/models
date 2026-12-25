"""Score LightStereo-S's disparity error on the Scene Flow finalpass test pairs on a DevKit.

See docs/getting-started.md for DevKit setup. Scores OpenStereo's per-image EPE and D1-all (error > 3 px and > 5% of
true disparity) over pixels with true disparity in (0, 192), averaged across pairs (pairs with no counted pixels score
0).
"""

# Copied from models/raft_stereo_realtime/scripts/accuracy.py

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
from model_inputs import subset
from model_inputs.package import model_package
from model_report.accuracy import (
    RunnerQueue,
    log_progress,
    parse_accuracy_args,
    parse_mpk,
    prefetched,
    save_accuracy_report,
)
from scene_flow import HEIGHT, MAX_DISPARITY, WIDTH, Pair, end_point_error, preprocess_image, read_pfm
from utils.accuracy_helpers import read_view

# Host scoring and the FP32 baseline can load without the DevKit runtime.
try:
    import pyneat
    from inference import LightstereoS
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
    lines = (dataset / TEST_LIST).read_text(encoding="utf-8").splitlines()
    pairs = [tuple(line.split()) for line in lines if line.strip()]
    if not pairs or any(len(pair) != 3 for pair in pairs):
        raise SystemExit(f"{dataset / TEST_LIST} must name a left view, a right view and a disparity per line")
    return pairs


def read_pair(dataset: Path, pair: Pair) -> tuple[np.ndarray, np.ndarray]:
    """Return a pair's [left | right] HWC float32 frame and left-view ground-truth disparity."""
    left, right, disparity = (dataset / name for name in pair)
    frame = np.concatenate([preprocess_image(left.read_bytes()), preprocess_image(right.read_bytes())], axis=1)
    return frame, read_pfm(disparity.read_bytes())


def d1_all(disparity: np.ndarray, truth: np.ndarray) -> float:
    counted = (truth > 0) & (truth < MAX_DISPARITY)
    if not counted.any():
        return 0.0
    error = np.abs(disparity.reshape(truth.shape) - truth)[counted]
    return float(100 * np.mean((error > D1_PIXELS) & (error / truth[counted] > D1_FRACTION)))


def mean_errors(pairs: list[Pair], predictions: Iterable[tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    epe, d1 = [], []
    started = time.monotonic()
    # zip stops at the last pair without asking for another prediction, so the caller's runner closes afterwards.
    for count, (pair, (disparity, truth)) in enumerate(zip(pairs, predictions), start=1):
        if disparity.size != HEIGHT * WIDTH or not np.isfinite(disparity).all():
            raise ValueError(f"unexpected disparity for {pair[0]}: shape {disparity.shape}")
        epe.append(end_point_error(disparity, truth))
        d1.append(d1_all(disparity, truth))
        log_progress(count, len(pairs), started, unit="pairs")
    if len(epe) != len(pairs):
        raise RuntimeError(f"scored {len(epe)} of {len(pairs)} pairs")
    return {"epe": float(np.mean(epe)), "d1_all": float(np.mean(d1))}


def evaluate(dataset: Path, pairs: list[Pair], disparity_of: Callable[[np.ndarray], np.ndarray]) -> dict[str, float]:
    with contextlib.closing(prefetched(lambda pair: read_pair(dataset, pair), pairs)) as frames:
        return mean_errors(pairs, ((disparity_of(frame), truth) for frame, truth in frames))


def predict(model: LightstereoS, dataset: Path, pairs: list[Pair]) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    def load_pair(pair: Pair) -> tuple[Any, np.ndarray]:
        left, right, disparity = (dataset / name for name in pair)
        return model.stereo_tensor(read_view(left), read_view(right)), read_pfm(disparity.read_bytes())

    def collect() -> tuple[np.ndarray, np.ndarray]:
        (_, truth), sample = queue.pull()
        return model.disparity_map(sample.tensors), truth

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    with RunnerQueue(model.model, options) as queue:
        with contextlib.closing(prefetched(load_pair, pairs)) as samples:
            for pair, (tensor, truth) in zip(pairs, samples, strict=True):
                if queue.full:
                    yield collect()
                queue.push(tensor, (pair[0], truth))

        queue.close_input()
        while queue.in_flight:
            yield collect()


def main(argv: list[str] | None = None) -> int:
    args = parse_accuracy_args(__doc__, argv)
    if args.dataset_id != DATASET:
        raise SystemExit(f"--dataset must be {DATASET}=<extracted directory>, got {args.dataset}")

    mpk = parse_mpk(args.mpk)

    available = listed_pairs(args.dataset_dir)
    pairs = subset.sample(available, args.limit)

    with (
        model_package("lightstereo_s", {"model": mpk}) as model_package_dir,
        LightstereoS(model_package_dir) as model,
        contextlib.closing(predict(model, args.dataset_dir, pairs)) as predictions,
    ):
        # The interval starts after loading the model and ends at the last scored pair, before the runner closes.
        started = time.monotonic()
        metrics = mean_errors(pairs, predictions)
        inference_seconds = time.monotonic() - started

    save_accuracy_report(
        args.output,
        args.dataset_id,
        metrics,
        split=SPLIT,
        evaluated_samples=len(pairs),
        available_samples=len(available),
        details={"inference_seconds": round(inference_seconds, 1)},
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

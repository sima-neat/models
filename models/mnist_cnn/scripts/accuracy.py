"""Measure MNIST CNN top-1 accuracy on the MNIST test digits with its MPK on a Modalix board.

See docs/getting-started.md for DevKit setup and commands.

Every one of the 10,000 test digits is one sample. They are already 28x28, white on black, so the CPU leaves them
unchanged and Neat scales them to 0-1. A digit counts when its highest score is its label.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from calibration import read_split
from model_inputs import subset
from model_inputs.package import model_package
from model_report.accuracy import RunnerQueue, log_progress, parse_accuracy_args, parse_mpk, save_accuracy_report

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import MnistCnn
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

SPLIT = "test"
# Digits on the board at once. At the bound, the oldest result is pulled before the next push.
QUEUE_DEPTH = 4


def load_dataset(dataset: Path, limit: int | None) -> tuple[np.ndarray, np.ndarray, list[int], int]:
    digits, labels = read_split(dataset, SPLIT)
    selected = subset.sample(range(len(digits)), limit)

    return digits, labels, selected, len(digits)


def score(predictions: Sequence[int], labels: np.ndarray, selected: Sequence[int]) -> dict[str, float]:
    return {"top1_accuracy": float(np.mean(np.asarray(predictions) == labels[selected]))}


def predict(model: MnistCnn, digits: np.ndarray, selected: Sequence[int]) -> tuple[list[int], float]:
    def collect() -> None:
        _, sample = queue.pull()
        predictions.append(model.prediction(sample.tensors).digit)
        log_progress(len(predictions), len(selected), started, every=1000)

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    predictions: list[int] = []
    started = time.monotonic()
    with RunnerQueue(model.model, options, timeout_ms=model.INFERENCE_TIMEOUT_MS) as queue:
        for index in selected:
            if queue.full:
                collect()
            queue.push(model.image_inputs(digits[index]), index)

        queue.close_input()
        while queue.in_flight:
            collect()

    return predictions, time.monotonic() - started


def main(argv: list[str] | None = None) -> int:
    args = parse_accuracy_args(__doc__, argv)
    mpk = parse_mpk(args.mpk)

    digits, labels, selected, available = load_dataset(args.dataset_dir, args.limit)

    with (
        model_package("mnist_cnn", {"model": mpk}) as model_package_dir,
        MnistCnn(model_package_dir) as model,
    ):
        predictions, inference_seconds = predict(model, digits, selected)

    save_accuracy_report(
        args.output,
        args.dataset_id,
        score(predictions, labels, selected),
        split=SPLIT,
        evaluated_samples=len(predictions),
        available_samples=available,
        details={"inference_seconds": round(inference_seconds, 1)},
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Measure SlowFast R50 4x16 Kinetics-400 top-1 and top-5 accuracy with its MPK on a Modalix board.

Each validation video is scored on one view, calibration.read_clip's center clip: the CPU decodes and preprocesses
its 32 frames, the MPK returns the 400 class logits, and the classes rank by logit, as they rank by PySlowFast's
softmax probability.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import model_report
import numpy as np
from calibration import CLASSES, VALIDATION_SPLIT, read_clip, stacked_pathways, validation_labels
from model_report import log

# Videos decode on worker threads while the MPK runs; OpenCV releases the GIL while it decodes and resizes.
WORKERS = 4
PREFETCH = 8
TIMEOUT_MS = 120000
# Runs one clip in (T, H, W, C) order and returns its logits.
Inference = Callable[[np.ndarray], np.ndarray]


def prefetched(load: Callable, items: Sequence) -> Iterator:
    """Yield load(item) in order, keeping at most PREFETCH items in flight."""
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = deque(pool.submit(load, item) for item in items[:PREFETCH])
        for item in items[PREFETCH:]:
            yield pending.popleft().result()
            pending.append(pool.submit(load, item))
        while pending:
            yield pending.popleft().result()


def decode(logits: np.ndarray, name: str) -> np.ndarray:
    """The 400 class logits of one clip, after checking their count and that each is finite."""
    if logits.size != CLASSES or not np.isfinite(logits).all():
        raise ValueError(f"unexpected logits for {name}: shape {logits.shape}")
    return logits.reshape(CLASSES)


def parse_mpks(values: list[str]) -> Path:
    mpks = dict(value.split("=", 1) for value in values)
    if set(mpks) != {"model"}:
        raise SystemExit("--mpk must name exactly model=<path>")
    return Path(mpks["model"])


def mpk_inference(mpk: Path) -> Inference:
    """Run the compiled model through PyNeat, building its runner from the first clip.

    Each input is one (1, T*H, W, C) float32 array, the slow frames first, in the MPK's input order.
    """
    import pyneat

    model = pyneat.Model(str(mpk))
    options = pyneat.RunOptions()
    options.output_memory = pyneat.OutputMemory.Owned
    runner = None

    def infer(clip: np.ndarray) -> np.ndarray:
        nonlocal runner
        tensors = [
            pyneat.Tensor.from_numpy(value[None], copy=True, layout=pyneat.TensorLayout.HWC)
            for value in stacked_pathways(clip)
        ]
        if runner is None:
            runner = model.build(tensors, run_options=options)
        return runner.run(tensors, timeout_ms=TIMEOUT_MS)[0].to_numpy(copy=False)

    return infer


def evaluate(dataset: Path, infer: Inference, limit: int | None = None) -> dict[str, Any]:
    """Score infer on the validation videos, or on a seeded sample of limit of them, as model_report expects."""
    labels = validation_labels(dataset)
    available = sorted(labels)
    names = sorted(random.Random(0).sample(available, limit)) if limit else available

    top1 = top5 = 0
    started = time.monotonic()
    clips = prefetched(lambda name: read_clip(dataset / name), names)
    for count, (name, clip) in enumerate(zip(names, clips), start=1):
        ranked = np.argsort(-decode(infer(clip), name), kind="stable")[:5]
        top1 += int(ranked[0] == labels[name])
        top5 += int(labels[name] in ranked)
        if count == 1 or count % 100 == 0 or count == len(names):
            log(f"{count}/{len(names)} videos, {(time.monotonic() - started) / count:.2f} s/video")
    return {
        "metrics": {"top1_accuracy": top1 / len(names), "top5_accuracy": top5 / len(names)},
        "split": VALIDATION_SPLIT,
        "evaluated_samples": len(names),
        "available_samples": len(available),
        "details": {"inference_seconds": round(time.monotonic() - started, 1)},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--dataset", required=True, help="kinetics-400-mini=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many videos")
    args = parser.parse_args(argv)
    dataset_id, dataset_dir = args.dataset.split("=", 1)

    result = evaluate(Path(dataset_dir), mpk_inference(parse_mpks(args.mpk)), args.limit)
    report = model_report.from_accuracy({dataset_id: result})
    report.save(args.output)
    measured = report.document["datasets"][dataset_id]["metrics"]
    print(json.dumps({name: round(value, 4) for name, value in measured.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

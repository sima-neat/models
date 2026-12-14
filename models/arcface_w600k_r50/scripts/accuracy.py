"""Measure ArcFace W600K R50 LFW verification accuracy with its MPK on a Modalix board, as InsightFace evaluates.

The dataset is LFW's 6,000 official pairs with the faces aligned to InsightFace's five-point template:

    pairs.tsv                     fold, label (same or different), first image, second image; one official pair per row
    images/<name>/<name>_0001.png the 112x112 aligned crops the rows name, relative to images/

InsightFace's verification.py protocol: embeddings scaled to unit length, the squared L2 distance of each pair,
and ten-fold cross-validation over the pairs' official folds. Each fold is scored at the distance threshold that
is most accurate on the other folds, and the reported accuracy is the mean over the folds.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import model_report
import numpy as np
import pyneat
from calibration import preprocess_image
from model_inputs import subset
from model_report import log

PAIRS = "pairs.tsv"
IMAGES = "images"
LABELS = {"same": True, "different": False}
SPLIT = "test"
EMBEDDING_SIZE = 512
# verification.py's threshold sweep over the squared L2 distance of unit embeddings, which ranges from 0 to 4.
THRESHOLDS = np.arange(0, 4, 0.01)


class Pair(NamedTuple):
    fold: int
    same: bool
    first: str
    second: str


def tensor_options() -> pyneat.ModelOptions:
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Tensor
    # The script already normalized the aligned crop; Neat still quantizes and tessellates.
    options.preprocess.resize.enable = pyneat.AutoFlag.Off
    options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
    options.preprocess.normalize.enable = pyneat.AutoFlag.Off
    return options


def parse_mpks(values: list[str]) -> Path:
    mpks = dict(value.split("=", 1) for value in values)
    if set(mpks) != {"model"}:
        raise SystemExit("--mpk must name exactly model=<path>")
    return Path(mpks["model"])


def read_pairs(dataset: Path) -> list[Pair]:
    """The official pairs in file order, each with its fold and whether both faces are one person."""
    pairs = []
    for number, line in enumerate((dataset / PAIRS).read_text(encoding="utf-8").splitlines(), start=1):
        fields = line.split("\t")
        if len(fields) != 4 or fields[1] not in LABELS:
            raise ValueError(f"{PAIRS} line {number} must hold fold, same or different, and two images: {line!r}")
        pairs.append(Pair(int(fields[0]), LABELS[fields[1]], fields[2], fields[3]))
    if len({pair.fold for pair in pairs}) < 2:
        raise ValueError(f"{PAIRS} must hold pairs of at least two folds to cross-validate the threshold")
    return pairs


def embed(model: pyneat.Model, dataset: Path, names: Sequence[str]) -> dict[str, np.ndarray]:
    """Each image's embedding scaled to unit length, from one MPK run per image."""
    runner = None
    embeddings = {}
    started = time.monotonic()
    for index, name in enumerate(names):
        tensor = pyneat.Tensor.from_numpy(preprocess_image((dataset / IMAGES / name).read_bytes()), copy=False)
        if runner is None:
            runner = model.build([tensor])
        embedding = runner.run([tensor], timeout_ms=120000)[0].to_numpy(copy=False).reshape(-1)
        if embedding.shape != (EMBEDDING_SIZE,) or not np.isfinite(embedding).all():
            raise ValueError(f"unexpected embedding for {name}: shape {embedding.shape}")
        embeddings[name] = embedding / np.linalg.norm(embedding)
        if index == 0 or (index + 1) % 1000 == 0 or index + 1 == len(names):
            log(f"faces: {index + 1}/{len(names)}, {(time.monotonic() - started) / (index + 1) * 1000:.0f} ms/image")
    return embeddings


def squared_distances(pairs: Sequence[Pair], embeddings: dict[str, np.ndarray]) -> np.ndarray:
    """The squared L2 distance between the unit embeddings of each pair's two faces."""
    return np.asarray([np.sum((embeddings[pair.first] - embeddings[pair.second]) ** 2) for pair in pairs])


def verification_accuracy(distances: np.ndarray, same: np.ndarray, folds: np.ndarray) -> tuple[float, dict[int, float]]:
    """The mean accuracy over the folds, each scored at the threshold most accurate on the other folds, with that
    threshold per fold. A pair is called the same person when its distance is below the threshold."""
    calls = distances[None, :] < THRESHOLDS[:, None]
    correct = calls == same[None, :]
    accuracies, thresholds = [], {}
    for fold in sorted(set(folds.tolist())):
        held_out = folds == fold
        best = int(np.argmax(correct[:, ~held_out].mean(axis=1)))
        accuracies.append(float(correct[best, held_out].mean()))
        thresholds[fold] = float(THRESHOLDS[best])
    return float(np.mean(accuracies)), thresholds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--dataset", required=True, help="lfw-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many pairs")
    args = parser.parse_args(argv)
    dataset_id, dataset_dir = args.dataset.split("=", 1)
    dataset = Path(dataset_dir)

    pairs = read_pairs(dataset)
    scored = subset.sample(pairs, args.limit)
    names = sorted({name for pair in scored for name in (pair.first, pair.second)})
    model = pyneat.Model(str(parse_mpks(args.mpk)), tensor_options())
    started = time.monotonic()
    embeddings = embed(model, dataset, names)
    accuracy, thresholds = verification_accuracy(
        squared_distances(scored, embeddings),
        np.asarray([pair.same for pair in scored]),
        np.asarray([pair.fold for pair in scored]),
    )

    report = model_report.from_accuracy(
        {
            dataset_id: {
                "metrics": {"verification_accuracy": accuracy},
                "split": SPLIT,
                "evaluated_samples": len(scored),
                "available_samples": len(pairs),
                "details": {
                    "faces": len(names),
                    "fold_thresholds": {str(fold): round(value, 2) for fold, value in thresholds.items()},
                    "inference_seconds": round(time.monotonic() - started, 1),
                },
            },
        }
    )
    report.save(args.output)
    print(json.dumps({"verification_accuracy": round(accuracy, 4)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

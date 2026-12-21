"""Score EdgeTAM's DAVIS 2017 val J&F with its four MPKs on a DevKit.

See docs/getting-started.md for DevKit setup. Follows the DAVIS 2017 semi-supervised protocol: each object's memory
starts from its first-frame mask (and its first object pointer from the mask's bounding box), masks merge by highest
positive logit, and J (region overlap), F (boundary F-measure), and J&F are averaged over objects across middle frames.
"""

from __future__ import annotations

import contextlib
import time
from pathlib import Path

import cv2
import numpy as np
from model_inputs import subset
from model_inputs.frame import read_rgb
from model_inputs.package import model_package
from model_report import log
from model_report.accuracy import parse_accuracy_args, parse_mpks, prefetched, save_accuracy_report
from utils.accuracy_helpers import read_object_ids

# Host scoring can load without the DevKit runtime.
try:
    from inference import Edgetam
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

DATASET = "davis-2017-val"
COMPONENTS = ["image_encoder", "memory_attention", "mask_decoder", "memory_encoder"]
SPLIT = "val"
# DAVIS counts a boundary pixel as matched within this fraction of the frame's diagonal.
BOUNDARY_TOLERANCE = 0.008
# Frames decode on a worker thread while the MPKs run, because OpenCV releases the GIL while it decodes.
PREFETCH = 4


def load_dataset(dataset: Path, limit: int | None) -> tuple[list[str], int]:
    available = (dataset / f"{SPLIT}.txt").read_text(encoding="utf-8").split()
    return subset.sample(available, limit), len(available)


def score_sequences(model: Edgetam, dataset: Path, sequences: list[str]) -> list[tuple[float, float]]:
    object_scores: list[tuple[float, float]] = []
    for count, sequence in enumerate(sequences, start=1):
        scores = score_sequence(model, dataset, sequence)
        object_scores += scores.values()

        overlap, f_measure = np.mean(list(scores.values()), axis=0)
        log(f"{count}/{len(sequences)} {sequence}: {len(scores)} objects, J {overlap:.3f}, F {f_measure:.3f}")

    return object_scores


def score_sequence(model: Edgetam, dataset: Path, sequence: str) -> dict[int, tuple[float, float]]:
    """Each object's mean J and mean F over the sequence's frames, the first and the last left out.

    Frames run in order through infer() on one fresh state, because each frame reads the memory the frames before
    it wrote. Only frame decoding runs ahead.
    """
    frames = sorted((dataset / SPLIT / sequence).glob("*.jpg"))
    first = read_object_ids(dataset / "annotations" / sequence / f"{frames[0].stem}.png")
    object_ids = np.unique(first[first > 0])
    state = model.new_state()
    scores = {object_id: [] for object_id in object_ids.tolist()}

    with contextlib.closing(prefetched(read_rgb, frames, workers=1, prefetch=PREFETCH)) as images:
        model.infer(next(images), state, mask=first[None] == object_ids[:, None, None])

        for frame, image in zip(frames[1:], images, strict=True):
            logits = model.infer(image, state)
            # The last frame is tracked like the others and left unscored.
            if frame == frames[-1]:
                continue
            truth = read_object_ids(dataset / "annotations" / sequence / f"{frame.stem}.png")
            labels = label_map(logits, object_ids)
            for object_id, values in scores.items():
                predicted, expected = labels == object_id, truth == object_id
                values.append((region_overlap(predicted, expected), boundary_f_measure(predicted, expected)))

    return {object_id: tuple(np.mean(values, axis=0).tolist()) for object_id, values in scores.items()}


def label_map(logits: np.ndarray, object_ids: np.ndarray) -> np.ndarray:
    """The frame's predicted object IDs, 0 for background, from [N, H, W] mask logits in object_ids order: each
    pixel goes to the object with the highest logit when that is positive, as EdgeTAM's VOS inference keeps masks
    from overlapping."""
    return np.where(logits.max(0) > 0, object_ids[logits.argmax(0)], 0).astype(np.uint8)


def region_overlap(predicted: np.ndarray, truth: np.ndarray) -> float:
    """DAVIS J: the masks' intersection over union, 1 when both are empty."""
    union = (predicted | truth).sum()
    return float((predicted & truth).sum() / union) if union else 1.0


def boundary_f_measure(predicted: np.ndarray, truth: np.ndarray) -> float:
    """DAVIS F: the F-measure of the two masks' boundaries, a pixel matching within BOUNDARY_TOLERANCE of the
    diagonal."""
    radius = int(np.ceil(BOUNDARY_TOLERANCE * np.linalg.norm(predicted.shape)))
    offsets = np.arange(-radius, radius + 1)
    disk = (offsets[:, None] ** 2 + offsets[None, :] ** 2 <= radius**2).astype(np.uint8)
    predicted_edges, true_edges = boundary(predicted), boundary(truth)
    predicted_count, true_count = predicted_edges.sum(), true_edges.sum()
    if not predicted_count or not true_count:
        precision, recall = float(not predicted_count), float(not true_count)
    else:
        near_truth = cv2.dilate(true_edges.astype(np.uint8), disk).astype(bool)
        near_predicted = cv2.dilate(predicted_edges.astype(np.uint8), disk).astype(bool)
        precision = (predicted_edges & near_truth).sum() / predicted_count
        recall = (true_edges & near_predicted).sum() / true_count
    return float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0


def boundary(mask: np.ndarray) -> np.ndarray:
    """The mask's boundary pixels, as the DAVIS evaluation's seg2bmap marks them: a pixel that differs from its
    right, lower or lower-right neighbour."""
    east, south, south_east = np.zeros_like(mask), np.zeros_like(mask), np.zeros_like(mask)
    east[:, :-1], south[:-1, :], south_east[:-1, :-1] = mask[:, 1:], mask[1:, :], mask[1:, 1:]
    edges = (mask ^ east) | (mask ^ south) | (mask ^ south_east)
    edges[-1, :] = mask[-1, :] ^ east[-1, :]
    edges[:, -1] = mask[:, -1] ^ south[:, -1]
    edges[-1, -1] = False
    return edges


def evaluate(object_scores: list[tuple[float, float]]) -> dict[str, float]:
    j_mean, f_mean = np.mean(object_scores, axis=0).tolist()

    return {"jf_mean": (j_mean + f_mean) / 2, "j_mean": j_mean, "f_mean": f_mean}


def main(argv: list[str] | None = None) -> int:
    args = parse_accuracy_args(__doc__, argv)
    if args.dataset_id != DATASET:
        raise SystemExit(f"--dataset must be {DATASET}=<extracted directory>")

    mpks = parse_mpks(args.mpk, COMPONENTS)
    sequences, available = load_dataset(args.dataset_dir, args.limit)

    started = time.monotonic()
    with model_package("edgetam", mpks) as model_package_dir, Edgetam(model_package_dir) as model:
        object_scores = score_sequences(model, args.dataset_dir, sequences)
    metrics = evaluate(object_scores)

    details = {"objects": len(object_scores), "seconds": round(time.monotonic() - started, 1)}
    save_accuracy_report(
        args.output,
        args.dataset_id,
        metrics,
        split=SPLIT,
        evaluated_samples=len(sequences),
        available_samples=available,
        details=details,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

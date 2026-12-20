r"""Measure EdgeTAM's DAVIS 2017 J&F with its four MPKs on a Modalix board.

Run from /media/nvme/neat-tests/edgetam on a DevKit set up as in step 8 of docs/getting-started.md.

    build=build/edgetam/w16a16_w8a16_w16a16_w8a8
    ~/pyneat/bin/python models/edgetam/scripts/accuracy.py \
        --mpk image_encoder=$build/image_encoder/edgetam_w16a16_w8a16_w16a16_w8a8_image_encoder_mpk.tar.gz \
        --mpk memory_attention=$build/memory_attention/edgetam_w16a16_w8a16_w16a16_w8a8_memory_attention_mpk.tar.gz \
        --mpk mask_decoder=$build/mask_decoder/edgetam_w16a16_w8a16_w16a16_w8a8_mask_decoder_mpk.tar.gz \
        --mpk memory_encoder=$build/memory_encoder/edgetam_w16a16_w8a16_w16a16_w8a8_memory_encoder_mpk.tar.gz \
        --dataset davis-2017-val=/media/nvme/datasets/davis-2017-val \
        --output results/accuracy

It writes results/accuracy/model-report.json. Add --limit 10 for a quick trial on a seeded subset.

Each val sequence is tracked as the DAVIS semi-supervised protocol asks: every object starts from its mask on the
first frame and is tracked through the later frames on its own, sharing one image encoder run per frame. The objects'
masks merge into one label map, the object with the highest logit winning an overlap, and each object is scored on
every frame but the first and the last: J is its region overlap, F its boundary F-measure, and J&F their mean,
averaged over the objects of all sequences as the official DAVIS evaluation does.

Frames go to the Edgetam class as decoded RGB, which Neat stretches to 1024x1024 and normalizes with the ImageNet mean
and standard deviation. The first frame's memory comes from each object's ground-truth mask, as upstream's. Its object
pointer comes from a mask decoder run prompted with the mask's box, because the mask decoder MPK takes points and boxes
but no mask, where upstream prompts it with the mask itself. That one pointer of the 16 is the only difference from the
published protocol.

Sources: the DAVIS 2017 semi-supervised evaluation (https://github.com/davisvideochallenge/davis2017-evaluation) and
EdgeTAM's VOS inference (https://github.com/facebookresearch/EdgeTAM). One sequence is one sample, --limit draws a
seeded sample of them, and every frame of a drawn sequence is tracked.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import json
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import model_report
import numpy as np
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log
from PIL import Image

# Host scoring can load without the DevKit runtime.
try:
    from inference import Edgetam
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

COMPONENTS = ["image_encoder", "memory_attention", "mask_decoder", "memory_encoder"]
SPLIT = "val"
# DAVIS counts a boundary pixel as matched within this fraction of the frame's diagonal.
BOUNDARY_TOLERANCE = 0.008
# Frames decode on a worker thread while the MPKs run; OpenCV releases the GIL while it decodes.
PREFETCH = 4


def read_rgb(path: Path) -> np.ndarray:
    """Decode a frame to RGB as inference.py does."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise SystemExit(f"could not read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def prefetched(load: Callable, items: Sequence) -> Iterator:
    """Yield load(item) in order, keeping at most PREFETCH items in flight."""
    with ThreadPoolExecutor(1) as pool:
        pending = collections.deque(pool.submit(load, item) for item in items[:PREFETCH])
        for item in items[PREFETCH:]:
            yield pending.popleft().result()
            pending.append(pool.submit(load, item))
        while pending:
            yield pending.popleft().result()


def label_map(logits: np.ndarray, object_ids: np.ndarray) -> np.ndarray:
    """The frame's predicted object IDs, 0 for background, from [N, H, W] mask logits in object_ids order: each
    pixel goes to the object with the highest logit when that is positive, as EdgeTAM's VOS inference keeps masks
    from overlapping."""
    return np.where(logits.max(0) > 0, object_ids[logits.argmax(0)], 0).astype(np.uint8)


def region_overlap(predicted: np.ndarray, truth: np.ndarray) -> float:
    """DAVIS J: the masks' intersection over union, 1 when both are empty."""
    union = (predicted | truth).sum()
    return float((predicted & truth).sum() / union) if union else 1.0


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


def read_object_ids(path: Path) -> np.ndarray:
    """A frame's palette annotation: 0 is background, value k is object k."""
    return np.asarray(Image.open(path))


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

    with contextlib.closing(prefetched(read_rgb, frames)) as images:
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


def parse_mpks(values: list[str]) -> dict[str, Path]:
    mpks = dict(value.split("=", 1) for value in values if "=" in value)
    if len(mpks) != len(values) or set(mpks) != set(COMPONENTS) or not all(mpks.values()):
        raise SystemExit(f"--mpk must name exactly <component>=<path> for {', '.join(COMPONENTS)}")
    return {name: Path(mpks[name]) for name in COMPONENTS}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="component=path, for each component")
    parser.add_argument("--dataset", required=True, help="davis-2017-val=<extracted davis directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--resources", type=Path, help="package resource directory (license only)")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many sequences")
    args = parser.parse_args(argv)
    dataset_id, _, directory = args.dataset.partition("=")
    if dataset_id != "davis-2017-val" or not directory:
        parser.error("--dataset must be davis-2017-val=<extracted directory>")

    args.dataset_id = dataset_id
    args.dataset_dir = Path(directory)
    return args


def load_dataset(dataset: Path, limit: int | None) -> tuple[list[str], int]:
    available = (dataset / f"{SPLIT}.txt").read_text(encoding="utf-8").split()
    return subset.sample(available, limit), len(available)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mpks = parse_mpks(args.mpk)
    sequences, available = load_dataset(args.dataset_dir, args.limit)

    object_scores: list[tuple[float, float]] = []
    started = time.monotonic()
    with model_package("edgetam", mpks) as model_package_dir, Edgetam(model_package_dir) as model:
        for count, sequence in enumerate(sequences, start=1):
            scores = score_sequence(model, args.dataset_dir, sequence)
            object_scores += scores.values()
            overlap, f_measure = np.mean(list(scores.values()), axis=0)
            log(f"{count}/{len(sequences)} {sequence}: {len(scores)} objects, J {overlap:.3f}, F {f_measure:.3f}")

    j_mean, f_mean = np.mean(object_scores, axis=0).tolist()

    report = model_report.from_accuracy({
        args.dataset_id: {
            "metrics": {"jf_mean": (j_mean + f_mean) / 2, "j_mean": j_mean, "f_mean": f_mean},
            "split": SPLIT, "evaluated_samples": len(sequences), "available_samples": available,
            "details": {"objects": len(object_scores), "seconds": round(time.monotonic() - started, 1)},
        },
    })  # fmt: skip
    report.save(args.output)
    measured = report.document["datasets"][args.dataset_id]["metrics"]
    print(json.dumps({name: round(value, 4) for name, value in measured.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

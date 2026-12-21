r"""Measure D-FINE Nano COCO bounding-box AP and AR with both MPKs on a Modalix board.

Set up the DevKit as in step 8 of docs/getting-started.md, then run from /media/nvme/neat-tests/dfine_n:

    ~/pyneat/bin/python models/dfine_n/scripts/accuracy.py \
        --mpk backbone=build/dfine_n/w8a8_mixed_w16a16/backbone/dfine_n_w8a8_mixed_w16a16_backbone_mpk.tar.gz \
        --mpk decoder=build/dfine_n/w8a8_mixed_w16a16/decoder/dfine_n_w8a8_mixed_w16a16_decoder_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --output results/accuracy

It writes results/accuracy/model-report.json.

Evaluation protocol, after D-FINE's COCO evaluation (https://github.com/Peterande/D-FINE) and the COCO detection
evaluation (https://cocodataset.org/#detection-eval):

- Split: COCO 2017 val, one image per sample, drawn by `subset.sample` when `--limit` is set.
- Transforms: decode to RGB with Pillow at the original size, without applying EXIF orientation, as the annotations
  do. Neat stretches each image to the 640x640 input and scales it to [0, 1].
- Decoding: the class's `infer()` path. The CPU passes the backbone's 300 best queries to the decoder, and
  `decode_boxes` keeps the 300 best sigmoid query-class pairs as boxes clipped to the original image, without NMS.
- Metrics: COCOeval bbox AP and AR at maxDets 1, 10 and 100, over every sampled image, including images without
  a detection.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import model_report
import numpy as np
from faster_coco_eval import COCO, COCOeval_faster
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log
from PIL import Image

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import DfineN
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

ANNOTATIONS = "annotations/instances_val2017.json"
IMAGES = "val2017"
# Metric name in model.yaml -> COCOeval_faster.stats_as_dict label. With maxDets [1, 10, 100], AR_all,
# AR_second and AR_third are the recall at 1, 10 and 100 detections per image.
METRICS = {
    "coco_map": "AP_all",
    "coco_ap50": "AP_50",
    "coco_ap75": "AP_75",
    "coco_ap_small": "AP_small",
    "coco_ap_medium": "AP_medium",
    "coco_ap_large": "AP_large",
    "coco_ar1": "AR_all",
    "coco_ar10": "AR_second",
    "coco_ar100": "AR_third",
    "coco_ar_small": "AR_small",
    "coco_ar_medium": "AR_medium",
    "coco_ar_large": "AR_large",
}
MAX_DETECTIONS = [1, 10, 100]
# Images decode on worker threads while the MPKs run. Pillow releases the GIL while it decodes.
WORKERS = 4
PREFETCH = 8
# Frames each runner keeps in flight, as in performance.py.
QUEUE_DEPTH = 4
# DfineN.infer()'s default per-component timeout.
PULL_TIMEOUT_MS = 120_000


def read_rgb(path: Path, record: dict) -> np.ndarray:
    """Original RGB pixels, never pre-resized before the measured native pipeline."""
    with Image.open(io.BytesIO(path.read_bytes())) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()

    if rgb.shape[:2] != (record["height"], record["width"]):
        raise SystemExit(
            f"{path} is {rgb.shape[1]}x{rgb.shape[0]}, but its annotations say {record['width']}x{record['height']}"
        )

    return rgb


def prefetched(load: Callable, items: Sequence) -> Iterator:
    """Yield load(item) in order, keeping at most PREFETCH items in flight."""
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = deque(pool.submit(load, item) for item in items[:PREFETCH])

        for item in items[PREFETCH:]:
            yield pending.popleft().result()
            pending.append(pool.submit(load, item))

        while pending:
            yield pending.popleft().result()


def coco_rows(boxes: np.ndarray, image_id: int) -> np.ndarray:
    """Convert float32 [x1, y1, x2, y2, score, category_id] boxes into COCO result rows."""
    x1, y1, x2, y2, scores, categories = boxes.T
    ids = np.full(len(boxes), image_id)

    return np.stack([ids, x1, y1, x2 - x1, y2 - y1, scores, categories], axis=1)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="backbone=<path> and decoder=<path>")
    parser.add_argument("--dataset", required=True, help="coco-2017-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many images")
    args = parser.parse_args(argv)

    args.dataset_id, _, dataset_dir = args.dataset.partition("=")
    if args.dataset_id != "coco-2017-val" or not dataset_dir:
        parser.error("--dataset must be coco-2017-val=<extracted directory>")
    args.dataset_dir = Path(dataset_dir)

    return args


def parse_mpks(values: list[str]) -> dict[str, Path]:
    mpks = dict(value.split("=", 1) for value in values if "=" in value)
    if len(values) != 2 or not mpks.get("backbone") or not mpks.get("decoder"):
        raise SystemExit("--mpk must name exactly backbone=<path> and decoder=<path>")

    return {name: Path(path) for name, path in mpks.items()}


def load_dataset(dataset_dir: Path, limit: int | None) -> tuple[COCO, list[int], int]:
    """Return the ground truth, the sampled image IDs, and the available count."""
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO(str(dataset_dir / ANNOTATIONS))

    available = sorted(ground_truth.getImgIds())
    image_ids = subset.sample(available, limit)

    return ground_truth, image_ids, len(available)


def predict(model: DfineN, image_dir: Path, records: list[dict]) -> tuple[np.ndarray, float]:
    """Queue images through the class's backbone and decoder, collect rows in dataset order and time the loop.

    Each step of infer() runs on the class's configured models, but on local queued runners, so the backbone works
    on the next images while the decoder works on the current one. A runner returns results in push order, so each
    result belongs to the oldest image it holds. The timed loop includes image loading, runner builds, inference
    and decoding.
    """

    def load_image(record: dict) -> np.ndarray:
        path = image_dir / record["file_name"]
        return read_rgb(path, record)

    def push(name: str, inputs: list, record: dict) -> None:
        if name not in runners:
            runners[name] = components[name].build(inputs, run_options=options)
            built.callback(runners[name].close)

        if not runners[name].push(inputs):
            raise RuntimeError(f"the {name} rejected image {record['id']}")
        # Keep the inputs until their result arrives. The runner may still read them, and the decoder's inputs
        # include the backbone's attention memory buffer.
        in_flight[name].append((record, inputs))

    def collect(name: str) -> None:
        record, _ = in_flight[name].popleft()
        sample = runners[name].pull(PULL_TIMEOUT_MS)
        if sample is None or not sample.tensors:
            raise RuntimeError(f"no {name} result for image {record['id']} within {PULL_TIMEOUT_MS} ms")

        if name == "backbone":
            push("decoder", model.decoder_inputs(sample.tensors), record)
            # Each decoder input retains a backbone buffer. Free one before the next backbone push or pull.
            if len(in_flight["decoder"]) == QUEUE_DEPTH:
                collect("decoder")
            return

        boxes = model.decode_boxes(sample.tensors, record["width"], record["height"])
        rows.append(coco_rows(boxes, record["id"]))

        count = len(rows)
        if count == 1 or count % 250 == 0 or count == total:
            ms_per_image = (time.monotonic() - started) * 1000 / count
            log(f"{count}/{total} images, {ms_per_image:.0f} ms/image")

    def finish(name: str) -> None:
        """Close input and collect the remaining results for this component."""
        if name not in runners:
            return

        runners[name].close_input()
        while in_flight[name]:
            collect(name)

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH
    options.output_memory = pyneat.OutputMemory.ZeroCopy

    components = {"backbone": model.backbone, "decoder": model.decoder}
    runners = {}
    in_flight = {"backbone": deque(), "decoder": deque()}
    rows = []
    total = len(records)

    started = time.monotonic()
    with contextlib.ExitStack() as built:
        with contextlib.closing(prefetched(load_image, records)) as images:
            for record, image in zip(records, images, strict=True):
                if len(in_flight["backbone"]) == QUEUE_DEPTH:
                    collect("backbone")
                push("backbone", [model.frame_tensor(image)], record)

        finish("backbone")
        finish("decoder")
        elapsed = time.monotonic() - started

    if not any(len(row) for row in rows):
        raise SystemExit("the model produced no detections")

    detections = np.concatenate(rows)

    return detections, elapsed


def coco_stats(scorer: COCOeval_faster) -> dict[str, float]:
    """Return every declared metric by its COCOeval label; COCOeval reports -1 for an empty object-size range."""
    if list(scorer.params.maxDets) != MAX_DETECTIONS:
        raise ValueError(f"expected COCOeval maxDets {MAX_DETECTIONS}, got {scorer.params.maxDets}")

    labelled = scorer.stats_as_dict
    stats = {name: float(labelled[label]) for name, label in METRICS.items()}

    empty = [name for name, value in stats.items() if value < 0]
    if empty:
        raise SystemExit(f"no ground-truth objects to score for: {', '.join(empty)}")

    return stats


def evaluate(ground_truth: COCO, detections: np.ndarray, image_ids: list[int]) -> tuple[dict[str, float], float]:
    """Score COCO result rows on the sampled images, including those with no detection."""
    started = time.monotonic()
    with contextlib.redirect_stdout(io.StringIO()):
        results = ground_truth.loadRes(detections)

    scorer = COCOeval_faster(ground_truth, results, "bbox", print_function=log)
    scorer.params.imgIds = image_ids
    scorer.evaluate()
    scorer.accumulate()
    scorer.summarize()

    stats = coco_stats(scorer)
    scoring_seconds = time.monotonic() - started

    return stats, scoring_seconds


def save_report(
    args: argparse.Namespace, stats: dict[str, float], evaluated: int, available: int, details: dict
) -> None:
    """Save model-report.json and print the rounded metrics as the last line on stdout."""
    report = model_report.from_accuracy(
        {
            args.dataset_id: {
                "metrics": stats,
                "split": IMAGES,
                "evaluated_samples": evaluated,
                "available_samples": available,
                "details": details,
            }
        }
    )
    report.save(args.output)

    rounded = {name: round(value, 4) for name, value in stats.items()}
    print(json.dumps(rounded))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mpks = parse_mpks(args.mpk)

    ground_truth, image_ids, available = load_dataset(args.dataset_dir, args.limit)
    records = ground_truth.loadImgs(image_ids)

    categories = sorted(ground_truth.getCatIds())
    if categories != list(DfineN.CATEGORY_IDS):
        raise SystemExit(f"expected the 80 COCO categories {DfineN.CATEGORY_IDS}, got {categories}")

    # Size the backbone's input buffer to the largest sampled image.
    max_frame_width = max(record["width"] for record in records)
    max_frame_height = max(record["height"] for record in records)

    with (
        model_package("dfine_n", mpks) as model_package_dir,
        DfineN(model_package_dir, max_frame_width=max_frame_width, max_frame_height=max_frame_height) as model,
    ):
        detections, inference_seconds = predict(model, args.dataset_dir / IMAGES, records)

    stats, scoring_seconds = evaluate(ground_truth, detections, image_ids)

    details = {
        "detections": len(detections),
        "preprocessing": "original RGB -> native stretch to 640x640, RGB/255",
        "postprocessing": "CPU: sigmoid scores, top 300 query/class pairs, float boxes clipped to the image",
        "inference_seconds": round(inference_seconds, 1),
        "scoring_seconds": round(scoring_seconds, 1),
    }
    save_report(args, stats, len(image_ids), available, details)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

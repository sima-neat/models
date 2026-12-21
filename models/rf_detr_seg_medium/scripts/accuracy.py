r"""Measure RF-DETR Seg Medium COCO mask and box AP with both MPKs on a Modalix board.

Set up the DevKit as in step 8 of docs/getting-started.md, then run from /media/nvme/neat-tests/rf_detr_seg_medium:

    build=build/rf_detr_seg_medium/w8a16_w16a16
    ~/pyneat/bin/python models/rf_detr_seg_medium/scripts/accuracy.py \
        --mpk backbone=$build/backbone/rf_detr_seg_medium_w8a16_w16a16_backbone_mpk.tar.gz \
        --mpk decoder=$build/decoder/rf_detr_seg_medium_w8a16_w16a16_decoder_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --limit 2000 \
        --output results/accuracy

--limit 2000 is the dataset's samples in model.yaml, which CI passes. It writes results/accuracy/model-report.json.

Evaluation protocol, after RF-DETR's COCO evaluation (https://github.com/roboflow/rf-detr) and the COCO detection
evaluation (https://cocodataset.org/#detection-eval):

- Split: COCO 2017 val, one image per sample, drawn by `subset.sample` when `--limit` is set.
- Transforms: decode to RGB with Pillow ignoring EXIF orientation, as the annotations do. The class stretches each
  image to 432x432 with Pillow's antialiased bilinear resampling and applies ImageNet normalization on the CPU.
- Decoding: the class's `infer()` path. The CPU passes the backbone's 200 best proposals to the decoder, and
  `decode` keeps the 200 best sigmoid box-class pairs with boxes in source pixels and masks resized bilinearly to
  the source image and thresholded at logit 0.
- Metrics: COCOeval segm AP and AR at maxDets 1, 10 and 100, and bbox AP and AP50, over every sampled image,
  including images without a detection. Masks are encoded as RLE.
- Deviations: the class drops pairs scoring below 0.001 and the logit slots that are not COCO categories, which
  COCOeval would not score. Each IoU type gets results without the other's field, so COCO takes a mask's area from
  the mask rather than its box.
"""

# Copied from models/rf_detr_seg_nano/scripts/accuracy.py

from __future__ import annotations

import argparse
import contextlib
import io
import json
import multiprocessing
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import model_report
import numpy as np
import PIL
from faster_coco_eval import COCO, COCOeval_faster
from faster_coco_eval.core import mask as mask_util
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log
from PIL import Image, UnidentifiedImageError

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import RfDetrSegMedium, SegPredictions
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

ANNOTATIONS = "annotations/instances_val2017.json"
IMAGES = "val2017"
MASK_CHUNK = 32
# Metric name in model.yaml -> COCOeval_faster.stats_as_dict label, per COCO IoU type. With maxDets [1, 10, 100],
# AR_all, AR_second and AR_third are the recall at 1, 10 and 100 detections per image.
METRICS = {
    "segm": {
        "coco_mask_map": "AP_all",
        "coco_mask_ap50": "AP_50",
        "coco_mask_ap75": "AP_75",
        "coco_mask_ap_small": "AP_small",
        "coco_mask_ap_medium": "AP_medium",
        "coco_mask_ap_large": "AP_large",
        "coco_mask_ar1": "AR_all",
        "coco_mask_ar10": "AR_second",
        "coco_mask_ar100": "AR_third",
        "coco_mask_ar_small": "AR_small",
        "coco_mask_ar_medium": "AR_medium",
        "coco_mask_ar_large": "AR_large",
    },
    "bbox": {"coco_box_map": "AP_all", "coco_box_ap50": "AP_50"},
}
MAX_DETECTIONS = [1, 10, 100]
# Images decode on worker threads while the MPKs run; Pillow releases the GIL while decoding.
WORKERS = 4
PREFETCH = 8
# Images each runner keeps in flight, as in performance.py.
QUEUE_DEPTH = 4
# Decode and encode the masks in parallel while the next images run on the board.
DECODERS = 8


def read_rgb(path: Path, record: dict) -> np.ndarray:
    """Decode an original image to RGB with Pillow without applying EXIF orientation, matching COCO's annotations."""
    try:
        with Image.open(path) as source:
            image = np.asarray(source.convert("RGB"))
    except (OSError, UnidentifiedImageError) as error:
        raise SystemExit(f"could not read image: {path} ({error})") from None

    if image.shape[:2] != (record["height"], record["width"]):
        raise SystemExit(
            f"{path} is {image.shape[1]}x{image.shape[0]}, but its annotations say {record['width']}x{record['height']}"
        )

    return image


def prefetched(load: Callable, items: Sequence) -> Iterator:
    """Yield load(item) in order, keeping at most PREFETCH items in flight."""
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = deque(pool.submit(load, item) for item in items[:PREFETCH])

        for item in items[PREFETCH:]:
            yield pending.popleft().result()
            pending.append(pool.submit(load, item))

        while pending:
            yield pending.popleft().result()


def coco_detections(predictions: SegPredictions, image_id: int) -> list[dict]:
    """Convert public SegPredictions into COCO detection and RLE mask results."""
    count = len(predictions.scores)
    if not count:
        return []

    rles = []
    # Encode masks in bounded chunks so large frames keep a small Fortran uint8 working set.
    for start in range(0, count, MASK_CHUNK):
        chunk = predictions.masks[start : start + MASK_CHUNK]
        binary = np.asfortranarray(chunk.transpose(1, 2, 0).astype(np.uint8))
        rles.extend(mask_util.encode(binary))

    return [
        {
            "image_id": image_id,
            "category_id": int(category_id),
            "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
            "score": float(score),
            "segmentation": rle,
        }
        for (x1, y1, x2, y2), score, category_id, rle in zip(
            predictions.boxes, predictions.scores, predictions.category_ids, rles, strict=True
        )
    ]


def decoded_detections(
    outputs: tuple[np.ndarray, np.ndarray, np.ndarray], record: dict, top_k: int, score_threshold: float
) -> list[dict]:
    """Decode one image's copied decoder outputs with RfDetrSegMedium.decode and return its COCO results.

    Runs in a decoder process, with the limits of the configured model, so infer() and this script share one decode.
    """
    dets, labels, masks = outputs
    # The MPK returns mask logits channels-last: [1, height, width, query].
    if masks.shape[:1] != (1,):
        raise ValueError(f"unexpected mask logits: {masks.shape}")

    predictions = RfDetrSegMedium.decode(
        dets,
        labels,
        masks[0],
        record["width"],
        record["height"],
        top_k=top_k,
        score_threshold=score_threshold,
    )
    return coco_detections(predictions, record["id"])


def coco_results(detections: list[dict], iou_type: str) -> list[dict]:
    """Return copies of the results with only the box or only the mask.

    COCO.loadRes takes each result's area from its box when it has one, which would sort masks into the
    small, medium and large ranges by box size.
    """
    dropped = "segmentation" if iou_type == "bbox" else "bbox"
    return [{key: value for key, value in result.items() if key != dropped} for result in detections]


def coco_stats(scorer: COCOeval_faster, metrics: dict[str, str]) -> dict[str, float]:
    """Return every declared metric by its COCOeval label; COCOeval reports -1 for an empty object-size range."""
    if list(scorer.params.maxDets) != MAX_DETECTIONS:
        raise ValueError(f"expected COCOeval maxDets {MAX_DETECTIONS}, got {scorer.params.maxDets}")

    labelled = scorer.stats_as_dict
    stats = {name: float(labelled[label]) for name, label in metrics.items()}

    empty = [name for name, value in stats.items() if value < 0]
    if empty:
        raise SystemExit(f"no ground-truth objects to score for: {', '.join(empty)}")

    return stats


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="component=path, for backbone and decoder")
    parser.add_argument("--dataset", required=True, help="coco-2017-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many images")
    args = parser.parse_args(argv)

    args.dataset_id, _, dataset_dir = args.dataset.partition("=")
    if not args.dataset_id or not dataset_dir:
        parser.error("--dataset must be <id>=<extracted directory>")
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


def predict(model: RfDetrSegMedium, image_dir: Path, records: list[dict]) -> tuple[list[dict], float]:
    """Queue images through the class's backbone and decoder, decode them in worker processes, collect public
    predictions in dataset order and time the loop.

    Each step of infer() runs on the class's configured models, but on local queued runners, so the backbone works
    on the next images while the decoder works on the current one. A runner returns results in push order, so each
    result belongs to the oldest image it holds, and decoded results are collected in the same order. The timed loop
    includes image loading, runner builds, inference, decoding and worker startup. It excludes shutdown.
    """

    def load_image(record: dict) -> np.ndarray:
        path = image_dir / record["file_name"]
        return read_rgb(path, record)

    def push(name: str, inputs: list, record: dict) -> None:
        if name not in runners:
            runners[name] = components[name].build(inputs, run_options=options)
            built.callback(runners[name].close)

        if len(in_flight[name]) == QUEUE_DEPTH:
            collect(name)

        if not runners[name].push(inputs):
            raise RuntimeError(f"the {name} rejected image {record['id']}")
        # Keep the inputs until their result arrives: the runner may still read them.
        in_flight[name].append((record, inputs))

    def collect(name: str) -> None:
        record, _ = in_flight[name].popleft()
        sample = runners[name].pull(model.INFERENCE_TIMEOUT_MS)
        if sample is None or not sample.tensors:
            raise RuntimeError(f"no {name} result for image {record['id']} within {model.INFERENCE_TIMEOUT_MS} ms")

        if name == "backbone":
            push("decoder", model.decoder_inputs(sample.tensors), record)
            return

        # Copies, because the runner reuses its output buffers while a decoder process may still read them.
        outputs = tuple(tensor.to_numpy(copy=True) for tensor in sample.tensors)
        decoding.append(decoders.submit(decoded_detections, outputs, record, model.top_k, model.score_threshold))
        if len(decoding) >= 2 * DECODERS:
            collect_decoded()

    def collect_decoded() -> None:
        nonlocal count
        detections.extend(decoding.popleft().result())
        count += 1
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

    components = {"backbone": model.backbone, "decoder": model.decoder}
    runners = {}
    in_flight = {"backbone": deque(), "decoder": deque()}
    decoding: deque = deque()
    detections: list[dict] = []
    count = 0
    total = len(records)

    started = time.monotonic()
    with contextlib.ExitStack() as built:
        spawn = multiprocessing.get_context("spawn")
        decoders = built.enter_context(ProcessPoolExecutor(DECODERS, mp_context=spawn))
        with contextlib.closing(prefetched(load_image, records)) as images:
            for record, image in zip(records, images, strict=True):
                push("backbone", [model.frame_tensor(image)], record)

        finish("backbone")
        finish("decoder")
        while decoding:
            collect_decoded()
        elapsed = time.monotonic() - started

    if not detections:
        raise SystemExit("the model produced no detections")

    return detections, elapsed


def evaluate(ground_truth: COCO, detections: list[dict], image_ids: list[int]) -> tuple[dict[str, float], float]:
    """Score COCO mask and box results on all sampled images, including those with no detection."""
    started = time.monotonic()
    stats: dict[str, float] = {}

    for iou_type, metrics in METRICS.items():
        with contextlib.redirect_stdout(io.StringIO()):
            results = ground_truth.loadRes(coco_results(detections, iou_type))

        scorer = COCOeval_faster(ground_truth, results, iou_type, print_function=log)
        scorer.params.imgIds = image_ids
        scorer.evaluate()
        scorer.accumulate()
        scorer.summarize()
        stats.update(coco_stats(scorer, metrics))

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

    measured = report.document["datasets"][args.dataset_id]["metrics"]
    rounded = {name: round(value, 4) for name, value in measured.items()}
    print(json.dumps(rounded))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mpks = parse_mpks(args.mpk)

    log(f"COCO image decoding with Pillow {PIL.__version__}, NumPy {np.__version__}")

    ground_truth, image_ids, available = load_dataset(args.dataset_dir, args.limit)
    records = ground_truth.loadImgs(image_ids)

    with model_package("rf_detr_seg_medium", mpks) as model_package_dir, RfDetrSegMedium(model_package_dir) as model:
        detections, inference_seconds = predict(model, args.dataset_dir / IMAGES, records)

    stats, scoring_seconds = evaluate(ground_truth, detections, image_ids)

    details = {
        "detections": len(detections),
        "inference_seconds": round(inference_seconds, 1),
        "scoring_seconds": round(scoring_seconds, 1),
    }
    save_report(args, stats, len(image_ids), available, details)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Measure Mask2Former's COCO mask AP and AR with its MPKs on a Modalix board.

Given one --mpk <component>=<path> per component and --dataset coco-2017-val=<extracted directory>, the script
runs each val2017 image through the sixteen components, each input taking the earlier output of the same name, and
decodes instances as Mask2Former's instance inference does: the top 100 (query, class) pairs by class probability,
each mask upsampled to the image and thresholded at 0, each score the class probability times the mean mask
probability inside the mask. The instances are scored with COCO's mask AP and AR.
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

import cv2
import model_report
import numpy as np
import pyneat
from calibration import IMAGE_SIZE, preprocess_image
from faster_coco_eval import COCO, COCOeval_faster
from faster_coco_eval.core import mask as mask_util
from model_inputs import subset
from model_report import log

PIXEL_LAYERS = 6  # same as surgery.PIXEL_LAYERS
# Each component's inputs and outputs by name, in the order the components run, same as surgery.INTERFACES: each
# deformable layer runs as two components, the first returning its heads' share of the output projection (partial),
# the second completing the layer (tokens).
INPUTS = {
    "backbone_0": ("image",),
    "backbone_1": ("stage3_input",),
    "pixel_decoder_0": ("features1", "features2", "features3"),
    **{f"pixel_decoder_{2 * layer}": (f"tokens{layer - 1}",) for layer in range(1, PIXEL_LAYERS)},
    **{
        f"pixel_decoder_{2 * layer + 1}": ("embedded" if layer == 0 else f"tokens{layer - 1}", f"partial{layer}")
        for layer in range(PIXEL_LAYERS)
    },
    f"pixel_decoder_{2 * PIXEL_LAYERS}": (f"tokens{PIXEL_LAYERS - 1}", "features0"),
    "transformer_decoder": ("mask_features", f"tokens{PIXEL_LAYERS - 1}"),
}
OUTPUTS = {
    "backbone_0": ("features0", "features1", "stage3_input"),
    "backbone_1": ("features2", "features3"),
    "pixel_decoder_0": ("embedded", "partial0"),
    **{f"pixel_decoder_{2 * layer}": (f"partial{layer}",) for layer in range(1, PIXEL_LAYERS)},
    **{f"pixel_decoder_{2 * layer + 1}": (f"tokens{layer}",) for layer in range(PIXEL_LAYERS)},
    f"pixel_decoder_{2 * PIXEL_LAYERS}": ("mask_features",),
    "transformer_decoder": ("class_logits", "mask_logits"),
}
COMPONENTS = (
    "backbone_0",
    "backbone_1",
    *(f"pixel_decoder_{index}" for index in range(2 * PIXEL_LAYERS + 1)),
    "transformer_decoder",
)
QUERIES = 100  # same as surgery.QUERIES
CLASSES = 80  # same as surgery.CLASSES
MASK_SIZE = IMAGE_SIZE // 4  # same as surgery.MASK_SIZE
ANNOTATIONS = "annotations/instances_val2017.json"
IMAGES = "val2017"
TIMEOUT_MS = 120000
# Metric name in model.yaml -> COCOeval_faster.stats_as_dict label. With maxDets [1, 10, 100], AR_all, AR_second
# and AR_third are the recall at 1, 10 and 100 masks per image.
METRICS = {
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
}
MAX_DETECTIONS = [1, 10, 100]
# How many (query, class) pairs Mask2Former's instance inference keeps per image.
TOP_K = 100
# Images decode and instances decode on worker threads while the MPKs run; OpenCV releases the GIL.
WORKERS = 4
PREFETCH = 8


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise SystemExit(f"could not read {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def prefetched(load: Callable, items: Sequence) -> Iterator:
    """Yield load(item) in order, keeping at most PREFETCH items in flight."""
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = deque(pool.submit(load, item) for item in items[:PREFETCH])
        for item in items[PREFETCH:]:
            yield pending.popleft().result()
            pending.append(pool.submit(load, item))
        while pending:
            yield pending.popleft().result()


def tensor_options() -> pyneat.ModelOptions:
    """Every component's: the script prepares the inputs; Neat still quantizes and tessellates them."""
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Tensor
    options.preprocess.resize.enable = pyneat.AutoFlag.Off
    options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
    options.preprocess.normalize.enable = pyneat.AutoFlag.Off
    return options


def without_batch(array: np.ndarray) -> np.ndarray:
    """An MPK output as HWC. Neat 0.6 gives a 4D output a leading batch axis."""
    return array[0] if array.ndim == 4 else array


def as_input(array: np.ndarray) -> pyneat.Tensor:
    return pyneat.Tensor.from_numpy(np.ascontiguousarray(array), copy=True, layout=pyneat.TensorLayout.HWC)


def board_pipeline(mpks: dict[str, Path]) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Load every component on the board. The returned function takes the backbone's HWC input and returns the
    transformer decoder's class and mask logits, as HWC."""
    models = {name: pyneat.Model(str(mpks[name]), tensor_options()) for name in COMPONENTS}
    runners: dict[str, pyneat.ModelRunner] = {}

    def infer(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tensors = {"image": image}
        for component in COMPONENTS:
            inputs = [as_input(tensors[name]) for name in INPUTS[component]]
            # Each runner is built from its first real input.
            if component not in runners:
                runners[component] = models[component].build(inputs)
            outputs = runners[component].run(inputs, timeout_ms=TIMEOUT_MS)
            # Copies, because the runner reuses its output buffers, and its own views of them are read-only, which
            # from_numpy rejects.
            tensors.update(zip(OUTPUTS[component], (without_batch(output.to_numpy(copy=True)) for output in outputs)))
        return tensors["class_logits"], tensors["mask_logits"]

    return infer


def decode(class_logits: np.ndarray, mask_logits: np.ndarray, record: dict, category_ids: list[int]) -> list[dict]:
    """Return the COCO results, each with an RLE mask, for the image that record describes.

    class_logits holds each query's logits as [1, query, class], with "no object" last, and mask_logits each query's
    mask logits as [height, width, query]. The masks are resized with OpenCV, which resizes bilinearly as
    transformers does and is faster on the board's CPU.
    """
    if class_logits.shape != (1, QUERIES, CLASSES + 1) or mask_logits.shape != (MASK_SIZE, MASK_SIZE, QUERIES):
        raise ValueError(f"unexpected decoder outputs: classes={class_logits.shape}, masks={mask_logits.shape}")
    if not (np.isfinite(class_logits).all() and np.isfinite(mask_logits).all()):
        raise ValueError("MPK output contains non-finite values")
    logits = class_logits[0] - class_logits[0].max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    probabilities = (probabilities / probabilities.sum(axis=1, keepdims=True))[:, :CLASSES].ravel()
    width, height = record["width"], record["height"]
    results = []
    for index in np.argsort(-probabilities, kind="stable")[:TOP_K]:
        query, label = divmod(int(index), CLASSES)
        # As transformers does: to the model input first, then to the image.
        upsampled = cv2.resize(
            np.ascontiguousarray(mask_logits[:, :, query]), (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR
        )
        logit = cv2.resize(upsampled, (width, height), interpolation=cv2.INTER_LINEAR)
        binary = logit > 0
        mask_score = float((1 / (1 + np.exp(-logit[binary]))).sum() / (binary.sum() + 1e-6))
        rle = mask_util.encode(np.asfortranarray(binary[:, :, None].astype(np.uint8)))[0]
        rle["counts"] = rle["counts"].decode("ascii") if isinstance(rle["counts"], bytes) else rle["counts"]
        results.append(
            {
                "image_id": record["id"],
                "category_id": category_ids[label],
                "segmentation": rle,
                "score": float(probabilities[index]) * mask_score,
            }
        )
    return results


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


def evaluate(infer: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]], dataset: Path, limit: int | None) -> dict:
    """Run infer on every val2017 image and return the dataset's mask result for the accuracy report."""
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO(str(dataset / ANNOTATIONS))
    category_ids = sorted(ground_truth.getCatIds())
    if len(category_ids) != CLASSES:
        raise SystemExit(f"expected {CLASSES} COCO categories, found {len(category_ids)}")
    available = sorted(ground_truth.getImgIds())
    image_ids = subset.sample(available, limit)
    records = ground_truth.loadImgs(image_ids)

    results: list[dict] = []
    started = time.monotonic()
    images = prefetched(lambda record: preprocess_image(read_rgb(dataset / IMAGES / record["file_name"])), records)
    # Worker threads decode earlier images while the next ones run; results keep image order.
    with ThreadPoolExecutor(WORKERS) as decoders:
        pending: deque = deque()
        for count, (record, image) in enumerate(zip(records, images), start=1):
            class_logits, mask_logits = infer(image)
            pending.append(decoders.submit(decode, class_logits, mask_logits, record, category_ids))
            if len(pending) > 2 * WORKERS:
                results.extend(pending.popleft().result())
            if count == 1 or count % 250 == 0 or count == len(records):
                log(f"{count}/{len(records)} images, {(time.monotonic() - started) / count * 1000:.0f} ms/image")
        while pending:
            results.extend(pending.popleft().result())
    inference_seconds = time.monotonic() - started

    if not results:
        raise SystemExit("the model found no instances")
    started = time.monotonic()
    with contextlib.redirect_stdout(io.StringIO()):
        loaded = ground_truth.loadRes(results)
    scorer = COCOeval_faster(ground_truth, loaded, "segm", print_function=log)
    scorer.params.imgIds = image_ids
    scorer.evaluate()
    scorer.accumulate()
    scorer.summarize()
    stats = coco_stats(scorer)
    scoring_seconds = time.monotonic() - started

    return {
        "metrics": stats,
        "split": IMAGES,
        "evaluated_samples": len(image_ids),
        "available_samples": len(available),
        "details": {
            "instances_per_image": TOP_K,
            "inference_seconds": round(inference_seconds, 1),
            "scoring_seconds": round(scoring_seconds, 1),
        },
    }


def parse_mpks(values: list[str]) -> dict[str, Path]:
    mpks = dict(value.split("=", 1) for value in values if "=" in value)
    if len(mpks) != len(values) or set(mpks) != set(COMPONENTS):
        raise SystemExit(f"--mpk must name exactly {', '.join(f'{name}=<path>' for name in COMPONENTS)}")
    return {name: Path(path) for name, path in mpks.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", action="append", required=True, help="component=path, for each component")
    parser.add_argument("--dataset", required=True, help="coco-2017-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many images")
    args = parser.parse_args(argv)
    dataset_id, dataset_dir = args.dataset.split("=", 1)
    result = evaluate(board_pipeline(parse_mpks(args.mpk)), Path(dataset_dir), args.limit)
    model_report.from_accuracy({dataset_id: result}).save(args.output)
    print(json.dumps({name: round(value, 4) for name, value in result["metrics"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

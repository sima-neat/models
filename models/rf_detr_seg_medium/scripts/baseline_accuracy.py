r"""Score RF-DETR Seg Medium's converted FP32 backbone and decoder on COCO val2017 masks and boxes.

Run it on a host from the repository root, in the environment that "Baseline" in docs/local-accuracy-development.md
sets up. --model-dir is the directory that step 4 of docs/getting-started.md writes. $dataset is a directory with
val2017/ and annotations/instances_val2017.json.

    python models/rf_detr_seg_medium/scripts/baseline_accuracy.py \
        --model-dir build/rf_detr_seg_medium/onnx \
        --dataset "coco-2017-val=$dataset" \
        --output build/rf_detr_seg_medium/baseline

It writes reference.json and reference-metrics.yaml to build/rf_detr_seg_medium/baseline.

Use accuracy.py's image selection, RGB reader, COCO results and mask and box scorer, and RfDetrSegMedium's
proposal selection and box and mask decoding with its default limits, as infer() runs them. Pillow's antialiased
bilinear stretch stands in for Neat's, but rounds the resized image to whole pixel values, which Neat does not. ONNX
Runtime runs the backbone and decoder in FP32.
"""

from __future__ import annotations

import multiprocessing
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import accuracy
import numpy as np
import onnxruntime as ort
import surgery
from calibration import MEAN, STD
from inference import RfDetrSegMedium
from model_report import detr_baseline, onnx_baseline, preproc
from PIL import Image

CONDITIONS = (
    "432x432 Pillow bilinear stretch, ImageNet normalization, 200 proposals, top 200 box-class pairs, "
    "threshold 0.001, masks resized bilinearly and cut at logit 0"
)


class Fp32RfDetrSegMedium(RfDetrSegMedium):
    """The class with its preprocessing on the host, where Neat's is not available."""

    @classmethod
    def prepare_image(cls, image: np.ndarray) -> np.ndarray:
        """Stretch an HWC uint8 RGB image to the model input and normalize it, as HWC float32."""
        resized = Image.fromarray(image).resize((cls.IMAGE_SIZE, cls.IMAGE_SIZE), Image.Resampling.BILINEAR)

        return preproc.normalize(np.asarray(resized), MEAN.ravel(), STD.ravel())


def run_graphs(
    backbone: ort.InferenceSession, decoder: ort.InferenceSession, image: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return one NCHW image's boxes, class logits and channels-last mask logits, as the MPKs return them."""
    features, scores, boxes = backbone.run([surgery.FEATURES, surgery.SCORES, surgery.BOXES], {surgery.INPUT: image})
    proposals = RfDetrSegMedium.select_top_proposals(scores, boxes)
    dets, labels, masks = decoder.run(surgery.OUTPUTS, {surgery.FEATURES: features, surgery.PROPOSALS: proposals})

    return dets, labels, masks[0].transpose(1, 2, 0)


def decode(outputs: tuple[np.ndarray, np.ndarray, np.ndarray], record: dict, limits: dict[str, Any]) -> list[dict]:
    """Decode one image's boxes and masks to COCO results, in a worker process."""
    predictions = RfDetrSegMedium.decode(*outputs, record["width"], record["height"], **limits)

    return accuracy.coco_detections(predictions, record["id"])


def predict(
    backbone: ort.InferenceSession, decoder: ort.InferenceSession, dataset_dir: Path, records: list[dict]
) -> list[dict]:
    """Run the two ONNX components with the DevKit's proposal selection, and decode masks in worker processes."""
    limits = detr_baseline.model_settings(RfDetrSegMedium)
    detections: list[dict] = []
    decoding: deque = deque()

    with ProcessPoolExecutor(accuracy.DECODERS, mp_context=multiprocessing.get_context("spawn")) as decoders:

        def detect(record: dict, image: np.ndarray) -> None:
            batch = np.ascontiguousarray(image.transpose(2, 0, 1)[None])
            outputs = run_graphs(backbone, decoder, batch)
            decoding.append(decoders.submit(decode, outputs, record, limits))
            # Bound the images waiting for a worker, and keep their results in dataset order.
            if len(decoding) >= 2 * accuracy.DECODERS:
                detections.extend(decoding.popleft().result())

        detr_baseline.predict(accuracy, dataset_dir, records, Fp32RfDetrSegMedium.prepare_image, detect)
        while decoding:
            detections.extend(decoding.popleft().result())

    return detections


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    ground_truth, image_ids, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    records = onnx_baseline.coco_records(ground_truth, image_ids, validate_only=args.validate_only)

    backbone_graph = args.model_dir / "backbone.onnx"
    decoder_graph = args.model_dir / "decoder.onnx"
    backbone = onnx_baseline.open_session(backbone_graph)
    decoder = onnx_baseline.open_session(decoder_graph)

    detections = predict(backbone, decoder, args.dataset_dir, records)
    if args.validate_only:
        return 0

    if not len(detections):
        raise SystemExit(f"{args.model_id} produced no detections on the selected COCO images")

    metrics, _ = accuracy.evaluate(ground_truth, detections, image_ids)
    onnx_baseline.save(
        args, {backbone_graph: backbone, decoder_graph: decoder}, image_ids, available, metrics, CONDITIONS
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

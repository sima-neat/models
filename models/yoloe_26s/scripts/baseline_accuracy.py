"""Score YOLOE-26's converted FP32 text encoder and detector on COCO val2017.

See docs/local-accuracy-development.md for host baseline setup and commands.

The image selection, prompt names, category order and COCO scorer are accuracy.py's. The tokenizer, RGB reader and
letterbox are calibration.py's, which the inference class's prepare_image repeats on the CPU. The FP32 text encoder
encodes the 80 COCO names once, as the class's encode_prompts() does with the BF16 MPK. boxdecode.py stands in for
Neat's YOLO26 BoxDecode with the class's defaults: the best class of each cell (single label, unlike Ultralytics
val's multi_label NMS), class-wise NMS and whole letterbox pixels, which the class's detections() maps back to the
image. FP64 decoding can round differently than the DevKit.
"""

# Copied from models/yolo_world_s/scripts/baseline_accuracy.py.

from __future__ import annotations

from functools import partial
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
from calibration import letterbox_geometry, preprocess_image, tokenize
from inference import Yoloe26s
from model_registry.model import conversion_outputs
from model_report import boxdecode, onnx_baseline
from model_report import yolo_detection_baseline as baseline
from surgery import EMBEDDING, IMAGE_SIZE, PROMPT_SLOTS, STRIDES, token_lookup

MODEL_DIR = Path(__file__).resolve().parents[1]
# The settings accuracy.py measures with, the inference class's defaults.
SELECTION = boxdecode.Selection(
    top_k=Yoloe26s.TOP_K, score_threshold=Yoloe26s.SCORE_THRESHOLD, iou_threshold=Yoloe26s.IOU_THRESHOLD
)
CONDITIONS = (
    f"FP32 MobileCLIP2-B text encoder, all {accuracy.COCO_CLASS_COUNT} COCO prompts, {IMAGE_SIZE}x{IMAGE_SIZE} "
    f"letterbox (rect=False), single label per cell unlike Ultralytics val's multi_label, {SELECTION}"
)


def encode_prompts(
    text_encoder: ort.InferenceSession, token_ids: np.ndarray, table: np.ndarray
) -> dict[str, np.ndarray]:
    """Return the detector's text_embeddings [1, 80, 512] of unit class embeddings, one per slot, and prompt_mask."""
    vectors = np.zeros((1, PROMPT_SLOTS, EMBEDDING), np.float32)
    mask = np.zeros((1, PROMPT_SLOTS), np.float32)
    for slot, ids in enumerate(token_ids):
        (vector,) = text_encoder.run(None, token_lookup(ids, table))
        vector = vector.reshape(EMBEDDING)

        norm = np.linalg.norm(vector)
        if not np.isfinite(vector).all() or abs(norm - 1) > 0.02:
            raise RuntimeError(f"invalid class embedding for prompt slot {slot}")

        vectors[0, slot] = vector / norm
        mask[0, slot] = 1

    return {"text_embeddings": vectors, "prompt_mask": mask}


def detect(
    detector: ort.InferenceSession, prompts: dict[str, np.ndarray], image: np.ndarray, width: int, height: int
) -> np.ndarray:
    """Return [x1, y1, x2, y2, score, class] rows in the pixels of the original width x height image."""
    # bbox_0..2 then class_logit_0..2, the box distances in strides and the class logits of each level.
    heads = detector.run(None, {"images": image, **prompts})
    boxes = boxdecode.decode_ltrb(heads[: len(STRIDES)], heads[len(STRIDES) :], STRIDES, SELECTION)
    # The inference class gives BoxDecode the letterbox itself as the image, then removes the padding on the CPU.
    boxes = boxdecode.restore(boxes, IMAGE_SIZE, IMAGE_SIZE, IMAGE_SIZE)

    return baseline.undo_letterbox(boxes, letterbox_geometry(width, height), width, height)


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    ground_truth, image_ids, available, prompt_names, categories = accuracy.load_dataset(args.dataset_dir, args.limit)
    records = onnx_baseline.coco_records(ground_truth, image_ids, validate_only=args.validate_only)

    text_graph_name, _, detector_graph_name, tokenizer_name, table_name = conversion_outputs(MODEL_DIR)
    text_graph = args.model_dir / text_graph_name
    detector_graph = args.model_dir / detector_graph_name
    text_encoder = onnx_baseline.open_session(text_graph)
    detector = onnx_baseline.open_session(detector_graph)

    table = np.load(args.model_dir / table_name, mmap_mode="r", allow_pickle=False)
    prompts = encode_prompts(text_encoder, tokenize(prompt_names, args.model_dir / tokenizer_name), table)
    detections = baseline.predict(
        args.dataset_dir, records, categories, accuracy, preprocess_image, partial(detect, detector, prompts)
    )

    if args.validate_only:
        return 0

    if not len(detections):
        raise SystemExit(f"{args.model_id} produced no detections on the selected COCO images")

    metrics, _ = accuracy.evaluate(ground_truth, detections, image_ids)
    graphs = {text_graph: text_encoder, detector_graph: detector}
    onnx_baseline.save(args, graphs, image_ids, available, metrics, CONDITIONS)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

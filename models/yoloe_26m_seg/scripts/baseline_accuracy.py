"""Score YOLOE-26-seg's converted FP32 text encoder and detector on COCO val2017.

See docs/local-accuracy-development.md for host baseline setup and commands.

The image selection, prompt names, category order, RGB reader, COCO results and scorer are accuracy.py's. The
tokenizer and letterbox are calibration.py's, which the inference class's prepare_image repeats on the CPU. The FP32
text encoder encodes the 80 COCO names once, as the class's encode_prompts() does with the BF16 MPK.
yolo_instance_baseline.py stands in for Neat's YOLO26 segmentation BoxDecode with the class's defaults: the best class
of each cell (single label, unlike Ultralytics val's multi_label NMS), class-wise NMS, whole letterbox pixels and
160x160 masks, which the class's source_boxes() and restore_masks() map back to the image. FP64 decoding can round
differently than the DevKit. Masks are restored in this process instead of accuracy.py's worker processes.
"""

# Copied from models/yoloe_26s/scripts/baseline_accuracy.py, with the masks of
# models/yolo26s_seg/scripts/baseline_accuracy.py.

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
from calibration import letterbox_geometry, preprocess_image, tokenize
from inference import Yoloe26mSeg
from model_registry.model import conversion_outputs
from model_report import boxdecode, log, onnx_baseline, yolo_instance_baseline
from PIL import Image
from surgery import EMBEDDING, IMAGE_SIZE, PROMPT_SLOTS, STRIDES, token_lookup

MODEL_DIR = Path(__file__).resolve().parents[1]
# The settings accuracy.py measures with, the inference class's defaults.
SELECTION = boxdecode.Selection(
    top_k=Yoloe26mSeg.TOP_K, score_threshold=Yoloe26mSeg.SCORE_THRESHOLD, iou_threshold=Yoloe26mSeg.IOU_THRESHOLD
)
CONDITIONS = (
    f"FP32 MobileCLIP2-B text encoder, all {accuracy.COCO_CLASS_COUNT} COCO prompts, {IMAGE_SIZE}x{IMAGE_SIZE} "
    f"letterbox (rect=False), single label per cell unlike Ultralytics val's multi_label, {SELECTION}, masks cropped "
    f"at {Yoloe26mSeg.MASK_SIZE}x{Yoloe26mSeg.MASK_SIZE}, then resized bilinearly to source pixels"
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


def segment(
    detector: ort.InferenceSession, prompts: dict[str, np.ndarray], image: np.ndarray, width: int, height: int
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Return [x1, y1, x2, y2, score, class] rows in whole pixels of the original width x height image, and the bool
    mask covering each row's box."""
    # bbox_0..2, class_logit_0..2 and mask_coeff_0..2 per level, then mask_proto.
    heads = detector.run(None, {"images": image, **prompts})
    # The inference class gives BoxDecode the letterbox itself as the image, then removes the padding on the CPU.
    boxes, input_masks = yolo_instance_baseline.decode_yolo26_segmentation(
        heads, STRIDES, SELECTION, IMAGE_SIZE, IMAGE_SIZE
    )
    gain, _, (left, top, _, _) = letterbox_geometry(width, height)
    geometry = (gain, left, top, width, height)
    boxes = Yoloe26mSeg.source_boxes(boxes, geometry)

    return boxes, Yoloe26mSeg.restore_masks(boxes, input_masks, geometry)


def predict(
    dataset_dir: Path,
    records: list[dict],
    categories: np.ndarray,
    detector: ort.InferenceSession,
    prompts: dict[str, np.ndarray],
) -> list[dict]:
    """Return the COCO results accuracy.py scores for the images, in record order. An image may have no detection."""
    image_dir = dataset_dir / accuracy.IMAGES

    def load_image(record: dict) -> np.ndarray:
        path = image_dir / record["file_name"]
        content = path.read_bytes()

        # The boxes and masks are mapped with the annotated size, so a different file would score shifted results.
        annotated = (record["width"], record["height"])
        with Image.open(io.BytesIO(content)) as header:
            if header.size != annotated:
                raise ValueError(f"{path}: expected COCO image size {annotated}, got {header.size}")

        return np.ascontiguousarray(preprocess_image(content).transpose(2, 0, 1)[None])

    results = []
    total = len(records)
    with contextlib.closing(accuracy.prefetched(load_image, records)) as images:
        for count, (record, image) in enumerate(zip(records, images, strict=True), start=1):
            boxes, masks = segment(detector, prompts, image, record["width"], record["height"])
            results.extend(accuracy.coco_segmentations(boxes, masks, record, categories))

            if count == 1 or count % 250 == 0 or count == total:
                log(f"{count}/{total} images")

    return results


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
    detections = predict(args.dataset_dir, records, categories, detector, prompts)

    if args.validate_only:
        return 0

    if not detections:
        raise SystemExit(f"{args.model_id} produced no detections on the selected COCO images")

    metrics, _ = accuracy.evaluate(ground_truth, detections, image_ids)
    graphs = {text_graph: text_encoder, detector_graph: detector}
    onnx_baseline.save(args, graphs, image_ids, available, metrics, CONDITIONS)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

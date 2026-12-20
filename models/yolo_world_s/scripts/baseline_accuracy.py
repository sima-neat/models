r"""Score YOLO-World S's converted FP32 text encoder and detector on COCO val2017.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/yolo_world_s/scripts/requirements-accuracy.txt

    python models/yolo_world_s/scripts/baseline_accuracy.py \
        --model-dir converted --dataset coco-2017-val=/path/to/coco --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's image selection, prompt names, category order and COCO scorer, and calibration.py's
tokenizer, RGB reader and letterbox, which YoloWorldS.prepare_image repeats. The FP32 text encoder
encodes the 80 COCO names once, as YoloWorldS.encode_prompts() does with the BF16 MPK. NumPy stands in
for Neat's YoloV8 BoxDecode: the best class per cell when it scores at least 0.001, class-wise NMS at
IoU 0.7 and the best 300, in letterbox pixels that YoloWorldS.detections maps back to the image.
BoxDecode can round boxes and order equal scores differently.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
from calibration import IMAGE_SIZE, letterbox_geometry, preprocess_image, tokenize
from model_report import log, onnx_baseline
from surgery import DETECTOR_GRAPH, SLOTS, TEXT_ENCODER_GRAPH, TOKEN_TABLE_FILE, TOKENIZER_FILE

# YoloWorldS's default detection settings, which accuracy.py measures with.
TOP_K = 300
SCORE_THRESHOLD = 0.001
IOU_THRESHOLD = 0.7
STRIDES = (8, 16, 32)
# Each box edge is a distribution over REG_MAX bins. Its expected bin is the edge distance in cells.
REG_MAX = 16
# Boxes of different classes sit this many pixels apart, so one NMS pass never compares two classes.
CLASS_OFFSET = 7680
GRIDS = [IMAGE_SIZE // stride for stride in STRIDES]
# bbox_dfl_s8/16/32 then class_prob_s8/16/32, in NCHW. Cells run row-major from stride 8 to stride 32.
OUTPUT_SHAPES = [(1, channels, size, size) for channels in (4 * REG_MAX, SLOTS) for size in GRIDS]
CELL_CENTERS = np.concatenate(
    [np.stack(np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5), axis=-1).reshape(-1, 2) for size in GRIDS]
)
CELL_STRIDES = np.repeat(STRIDES, [size * size for size in GRIDS])[:, None]


def encode_prompts(session: ort.InferenceSession, model_dir: Path, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return the [1, 80, 512] unit CLIP vectors of names and their [1, 80] mask, one name per slot."""
    table = np.load(model_dir / TOKEN_TABLE_FILE, mmap_mode="r", allow_pickle=False)
    lookup, selectors = tokenize(names, model_dir / TOKENIZER_FILE, table)

    vectors = np.zeros((1, SLOTS, 512), np.float32)
    mask = np.zeros((1, SLOTS), np.float32)
    for slot, (name, tokens, selector) in enumerate(zip(names, lookup, selectors, strict=True)):
        # The graph takes NCHW: [1, 512, 1, 77] token vectors and a [1, 1, 1, 96] end-of-text selector.
        inputs = {
            "token_embeddings": np.ascontiguousarray(tokens.transpose(2, 0, 1)[None]),
            "eos_selector": np.ascontiguousarray(selector.transpose(0, 2, 1)[None]),
        }
        (vector,) = session.run(None, inputs)
        vector = vector.reshape(512)

        norm = np.linalg.norm(vector)
        if not np.isfinite(vector).all() or abs(norm - 1) > 0.02:
            raise RuntimeError(f"invalid CLIP result for {name!r}")

        vectors[0, slot] = vector / norm
        mask[0, slot] = 1

    return vectors, mask


def iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU of one x1, y1, x2, y2 box with each of boxes."""
    width = (np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0])).clip(0)
    height = (np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1])).clip(0)
    overlap = width * height

    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

    return overlap / (area + areas - overlap + 1e-9)


def class_nms(corners: np.ndarray, scores: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Indices of the best TOP_K boxes, best first, after dropping each box that overlaps a better one of its class.

    Greedy NMS over all classes at once, with boxes offset by class, keeps the same boxes as NMS per class.
    """
    shifted = corners + (classes * CLASS_OFFSET)[:, None]
    order = np.argsort(-scores, kind="stable")
    kept = []
    while len(order) and len(kept) < TOP_K:
        best, order = order[0], order[1:]
        kept.append(best)
        order = order[iou(shifted[best], shifted[order]) <= IOU_THRESHOLD]

    return np.array(kept, dtype=np.int64)


def decode(heads: list[np.ndarray], width: int, height: int) -> np.ndarray:
    """Return original-image [x1, y1, x2, y2, score, class_index] rows as YoloWorldS.infer does."""
    shapes = [head.shape for head in heads]
    if shapes != OUTPUT_SHAPES:
        raise ValueError(f"unexpected detector outputs: {shapes}")

    distributions = np.concatenate([head[0].reshape(4 * REG_MAX, -1).T for head in heads[:3]])
    probabilities = np.concatenate([head[0].reshape(SLOTS, -1).T for head in heads[3:]])
    if not (np.isfinite(distributions).all() and np.isfinite(probabilities).all()):
        raise ValueError("detector output contains non-finite values")

    classes = probabilities.argmax(axis=1)
    scores = probabilities.max(axis=1)
    (cells,) = np.nonzero(scores >= SCORE_THRESHOLD)

    # The expected bin of each edge's softmax is its distance from the cell center, in cells.
    logits = distributions[cells].reshape(-1, 4, REG_MAX).astype(np.float64)
    weights = np.exp(logits - logits.max(axis=2, keepdims=True))
    distances = (weights / weights.sum(axis=2, keepdims=True)) @ np.arange(REG_MAX)

    centers = CELL_CENTERS[cells]
    corners = np.hstack([centers - distances[:, :2], centers + distances[:, 2:]]) * CELL_STRIDES[cells]
    kept = class_nms(corners, scores[cells], classes[cells])

    gain, _, (left, top, _, _) = letterbox_geometry(width, height)
    boxes = (corners[kept] - [left, top, left, top]) / gain
    boxes[:, 0::2] = boxes[:, 0::2].clip(0, width)
    boxes[:, 1::2] = boxes[:, 1::2].clip(0, height)

    return np.column_stack([boxes, scores[cells][kept], classes[cells][kept]])


def predict(
    session: ort.InferenceSession,
    prompts: dict[str, np.ndarray],
    image_dir: Path,
    records: list[dict],
    categories: np.ndarray,
) -> np.ndarray:
    def load_image(record: dict) -> np.ndarray:
        image = preprocess_image((image_dir / record["file_name"]).read_bytes())
        if image.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"{record['file_name']}: expected a {IMAGE_SIZE}x{IMAGE_SIZE} letterbox")

        return np.ascontiguousarray(image.transpose(2, 0, 1)[None])

    rows = []
    total = len(records)
    with contextlib.closing(accuracy.prefetched(load_image, records)) as images:
        for count, (record, image) in enumerate(zip(records, images, strict=True), start=1):
            heads = session.run(None, {"images": image, **prompts})
            boxes = decode(heads, record["width"], record["height"])
            rows.append(accuracy.coco_rows(boxes, record["id"], categories))

            if count == 1 or count % 250 == 0 or count == total:
                log(f"{count}/{total} images")

    return np.concatenate(rows)


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    ground_truth, image_ids, available, prompt_names, categories = accuracy.load_dataset(args.dataset_dir, args.limit)
    records = onnx_baseline.coco_records(ground_truth, image_ids, validate_only=args.validate_only)

    text_graph = args.model_dir / TEXT_ENCODER_GRAPH
    detector_graph = args.model_dir / DETECTOR_GRAPH
    text_encoder = onnx_baseline.open_session(text_graph)
    detector = onnx_baseline.open_session(detector_graph)

    vectors, mask = encode_prompts(text_encoder, args.model_dir, prompt_names)
    prompts = {"text_embeddings": vectors, "prompt_mask": mask}

    detections = predict(detector, prompts, args.dataset_dir / accuracy.IMAGES, records, categories)

    if args.validate_only:
        return 0

    if not len(detections):
        raise SystemExit("YOLO-World S produced no detections on the selected COCO images")

    metrics, _ = accuracy.evaluate(ground_truth, detections, image_ids)

    conditions = (
        f"FP32 CLIP text encoder, all {len(prompt_names)} COCO prompts, {IMAGE_SIZE}x{IMAGE_SIZE} letterbox, "
        f"best class per cell, threshold {SCORE_THRESHOLD}, class-wise NMS IoU {IOU_THRESHOLD}, top {TOP_K}"
    )
    graphs = {text_graph: text_encoder, detector_graph: detector}
    onnx_baseline.save(args, graphs, image_ids, available, metrics, conditions)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

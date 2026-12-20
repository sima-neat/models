r"""Score YOLO-World M's converted FP32 text encoder and detector on COCO val2017.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/yolo_world_m/scripts/requirements-accuracy.txt

    python models/yolo_world_m/scripts/baseline_accuracy.py \
        --model-dir converted --dataset coco-2017-val=/path/to/coco --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's image selection, prompt names, category order and COCO scorer, and calibration.py's tokenizer, RGB
reader and letterbox, which YoloWorldM.prepare_image repeats. The FP32 text encoder encodes the 80 COCO names once,
as YoloWorldM.encode_prompts() does with the BF16 MPK, so this score differs from the published baseline,
which uses the BF16 vectors. NumPy stands in for Neat's YoloV8 BoxDecode with inference.py's defaults: the best class
probability per cell when it scores at least 0.001, class-wise NMS at IoU 0.7 and the best 300, in letterbox pixels
that YoloWorldM.detections maps back to the image. BoxDecode can round boxes and order equal scores differently.
"""

from __future__ import annotations

import accuracy
import numpy as np
from calibration import IMAGE_SIZE, letterbox_geometry, preprocess_image, tokenize
from model_report import onnx_baseline
from model_report import yolo_detection_baseline as baseline
from surgery import DETECTOR_GRAPH, SLOTS, TEXT_ENCODER_GRAPH, TOKEN_TABLE_FILE, TOKENIZER_FILE

# YoloWorldM's default detection settings, which accuracy.py measures with.
SELECTION = baseline.Selection(top_k=300, score_threshold=0.001, iou_threshold=0.7)
STRIDES = (8, 16, 32)


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)
    ground_truth, image_ids, available, prompt_names, categories = accuracy.load_dataset(args.dataset_dir, args.limit)

    text_graph = args.model_dir / TEXT_ENCODER_GRAPH
    detector_graph = args.model_dir / DETECTOR_GRAPH
    text_encoder = onnx_baseline.open_session(text_graph)
    detector = onnx_baseline.open_session(detector_graph)

    table = np.load(args.model_dir / TOKEN_TABLE_FILE, mmap_mode="r", allow_pickle=False)
    lookup, selectors = tokenize(prompt_names, args.model_dir / TOKENIZER_FILE, table)
    prompts = baseline.encode_prompts(text_encoder, lookup, selectors, SLOTS)

    def detect(image, width, height):
        # bbox_dfl_s8/16/32 then class_prob_s8/16/32, sigmoid probabilities.
        heads = detector.run(None, {"images": image, **prompts})
        boxes = baseline.decode_dfl(heads[:3], heads[3:], STRIDES, SELECTION, logits=False)
        return baseline.restore(boxes, letterbox_geometry(width, height), width, height)

    conditions = (
        f"FP32 CLIP text encoder, all {len(prompt_names)} COCO prompts, {IMAGE_SIZE}x{IMAGE_SIZE} letterbox, "
        f"best class per cell, {SELECTION}"
    )
    graphs = {text_graph: text_encoder, detector_graph: detector}
    dataset = (ground_truth, image_ids, available, categories)
    return baseline.score(args, accuracy, dataset, graphs, preprocess_image, detect, conditions)


if __name__ == "__main__":
    raise SystemExit(main())

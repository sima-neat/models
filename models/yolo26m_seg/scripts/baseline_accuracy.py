r"""Score YOLO26m-seg's ten converted FP32 heads and mask prototypes on COCO val2017.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/yolo26m_seg/scripts/requirements-accuracy.txt

    python models/yolo26m_seg/scripts/baseline_accuracy.py \
        --model-dir converted --dataset coco-2017-val=/path/to/coco --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's image selection, RGB reader, COCO results with RLE masks and scorer, and inference.py's letterbox
and decoder. ONNX Runtime runs the graph instead of the MPK, and its NCHW outputs are transposed to the MPK's NHWC
layout. Masks decode in this process rather than in accuracy.py's decoder pool.
"""

from __future__ import annotations

import accuracy
import calibration
import surgery
from inference import IMAGE_SIZE, Yolo26mSeg
from model_report import yolo_instance_baseline

CONDITIONS = (
    f"{IMAGE_SIZE}x{IMAGE_SIZE} letterbox, top {Yolo26mSeg.TOP_K} anchors then anchor/class pairs, "
    f"threshold {Yolo26mSeg.SCORE_THRESHOLD}, no NMS"
)


def main(argv: list[str] | None = None) -> int:
    return yolo_instance_baseline.segmentation(
        __file__,
        __doc__,
        argv,
        accuracy=accuracy,
        calibration=calibration,
        surgery=surgery,
        model=Yolo26mSeg,
        conditions=CONDITIONS,
    )


if __name__ == "__main__":
    raise SystemExit(main())

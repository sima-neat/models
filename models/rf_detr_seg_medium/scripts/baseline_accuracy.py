r"""Score RF-DETR Seg Medium's converted FP32 backbone and decoder on COCO val2017 masks and boxes.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/rf_detr_seg_medium/scripts/requirements-accuracy.txt

    python models/rf_detr_seg_medium/scripts/baseline_accuracy.py \
        --model-dir converted --dataset coco-2017-val=/path/to/coco --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's image selection, RGB reader, COCO results and mask and box scorer, and RfDetrSegMedium's
proposal selection and box and mask decoding with its default limits, as infer() runs them. Pillow's antialiased
bilinear stretch stands in for Neat's, but rounds the resized image to whole pixel values, which Neat does not. ONNX
Runtime runs the backbone and decoder in FP32.
"""

from __future__ import annotations

import accuracy
import numpy as np
import surgery
from calibration import MEAN, STD
from inference import RfDetrSegMedium
from model_report import detr_baseline, preproc
from PIL import Image


class Fp32RfDetrSegMedium(RfDetrSegMedium):
    """The class with its preprocessing on the host, where Neat's is not available."""

    @classmethod
    def prepare_image(cls, image: np.ndarray) -> np.ndarray:
        """Stretch an HWC uint8 RGB image to the model input and normalize it, as HWC float32."""
        resized = Image.fromarray(image).resize((cls.IMAGE_SIZE, cls.IMAGE_SIZE), Image.Resampling.BILINEAR)

        return preproc.normalize(np.asarray(resized), MEAN.ravel(), STD.ravel())


def main(argv: list[str] | None = None) -> int:
    return detr_baseline.rf_detr_seg_main(__file__, __doc__, argv, Fp32RfDetrSegMedium, accuracy, surgery)


if __name__ == "__main__":
    raise SystemExit(main())

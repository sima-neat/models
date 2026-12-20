r"""Score ResNet-18's converted FP32 graph on ImageNet-2012 val2012 top-1 and top-5 accuracy.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/resnet_18/scripts/requirements-accuracy.txt

    python models/resnet_18/scripts/baseline_accuracy.py \
        --model-dir converted --dataset imagenet-2012-val=/path/to/imagenet-2012-val --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's image selection, labels and top-1/top-5 ranking. calibration.preprocess_image decodes with Pillow,
resizes, crops and normalizes as Resnet18.prepare_image does on the DevKit's CPU, then the image moves from HWC to
the graph's NCHW layout. The DevKit quantizes that input; the baseline runs it in FP32.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
from calibration import CLASSES, CROP, SHORTEST_EDGE, preprocess_image
from model_report import log, onnx_baseline

INPUT = "pixel_values"
OUTPUT = "logits"


def predict(session: ort.InferenceSession, dataset: Path, names: list[str], labels: dict[str, int]) -> dict[str, float]:
    """Classify the images in selection order and return top-1 and top-5 accuracy."""

    def load_image(name: str) -> np.ndarray:
        image = preprocess_image((dataset / name).read_bytes())
        channels = image.transpose(2, 0, 1)
        return np.ascontiguousarray(channels[None], dtype=np.float32)

    top1 = 0
    top5 = 0
    total = len(names)
    with contextlib.closing(accuracy.prefetched(load_image, names)) as images:
        for count, (name, image) in enumerate(zip(names, images, strict=True), start=1):
            (logits,) = session.run([OUTPUT], {INPUT: image})
            if logits.dtype != np.float32 or logits.shape != (1, CLASSES) or not np.isfinite(logits).all():
                raise ValueError(f"expected {CLASSES} finite FP32 logits for one image")
            ranked = np.argsort(-logits.reshape(-1), kind="stable")[:5]
            label = labels[name]
            top1 += int(ranked[0] == label)
            top5 += int(label in ranked)

            if count == 1 or count % 1000 == 0 or count == total:
                log(f"{count}/{total} images")

    return {"top1_accuracy": top1 / total, "top5_accuracy": top5 / total}


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    labels, names, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    selected = names[:1] if args.validate_only else names

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    metrics = predict(session, args.dataset_dir, selected, labels)

    if args.validate_only:
        return 0

    conditions = f"shorter side {SHORTEST_EDGE}, center crop {CROP}x{CROP}, Pillow bilinear, ImageNet normalization"
    onnx_baseline.save(args, {graph: session}, names, available, metrics, conditions)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

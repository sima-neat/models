# Copied from models/dinov3_vit_s_16/scripts/baseline_accuracy.py

r"""Score DINOv3 ConvNeXt Large's converted FP32 ONNX on ImageNet val with accuracy.py's k-NN protocol.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/dinov3_convnext_large/scripts/requirements-accuracy.txt

    python models/dinov3_convnext_large/scripts/baseline_accuracy.py \
        --model-dir converted --dataset imagenet-2012-val=/path/to/imagenet --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's seeded sample of whole classes and its leave-one-out k-NN on the class embeddings. On the host,
calibration.py's Pillow transform stands in for Neat's preprocessing. It rounds the resized image to whole pixel values,
which Neat does not, and it resizes an image over 4096 pixels in one step, which infer() halves first. ONNX Runtime
reads the image in NCHW layout.
"""

from __future__ import annotations

import accuracy
import numpy as np
import onnxruntime as ort
from calibration import preprocess_image
from model_report import onnx_baseline

INPUT = "pixel_values"
OUTPUT = "class_embedding"


def class_embedding(session: ort.InferenceSession) -> accuracy.Embed:
    """The class embedding of one preprocessed HWC image, as Dinov3ConvnextLarge.embeddings reads it."""

    def embed(image: np.ndarray) -> np.ndarray:
        (embedding,) = session.run([OUTPUT], {INPUT: image.transpose(2, 0, 1)[None]})

        return embedding.reshape(-1)

    return embed


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    labels, names = accuracy.load_dataset(args.dataset_dir, args.limit)

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)
    embed = class_embedding(session)

    # k-NN needs more than one image, so validation embeds the first selected image only.
    if args.validate_only:
        embedding = embed(preprocess_image((args.dataset_dir / names[0]).read_bytes()))
        if not np.isfinite(embedding).all() or not embedding.any():
            raise ValueError(f"unexpected class embedding for {names[0]}")

        return 0

    result = accuracy.evaluate(args.dataset_dir, embed, args.limit)
    if result["evaluated_samples"] != len(names):
        raise ValueError(f"expected {len(names)} scored images, got {result['evaluated_samples']}")

    conditions = (
        f"224x224 antialiased bilinear stretch; leave-one-out k-NN on the class embedding with cosine similarity, "
        f"{accuracy.NEIGHBOURS} neighbours and temperature {accuracy.TEMPERATURE}; "
        f"{result['details']['evaluated_classes']} whole classes drawn with the shared seed"
    )
    onnx_baseline.save(args, {graph: session}, names, len(labels), result["metrics"], conditions)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

r"""Score DINOv3 ConvNeXt Small's converted FP32 graph on ImageNet-2012 val2012 with accuracy.py's k-NN protocol.

Run it on a host from the repository root, in the environment that "Baseline" in docs/local-accuracy-development.md
sets up with this model's requirements-accuracy.txt. --model-dir is the directory that step 4 of
docs/getting-started.md writes. $dataset is a directory with val2012/ and annotations/labels_val2012.json.

    python models/dinov3_convnext_small/scripts/baseline_accuracy.py \
        --model-dir build/dinov3_convnext_small/onnx \
        --dataset "imagenet-2012-val=$dataset" \
        --output build/dinov3_convnext_small/baseline

It writes reference.json and reference-metrics.yaml to build/dinov3_convnext_small/baseline. Add --validate-only to
embed one image and write nothing.

It scores accuracy.py's seeded sample of whole classes with leave-one-out k-NN on the class embeddings. On the host,
calibration.py follows the upstream model's antialiased Pillow bilinear resize, while inference.py on the DevKit uses
Neat's ResizeInterpolation.Bilinear. ONNX Runtime reads the image in NCHW layout.
"""

# Copied from models/dinov3_vit_s_16/scripts/baseline_accuracy.py

from __future__ import annotations

import accuracy
import numpy as np
import onnxruntime as ort
from calibration import preprocess_image
from model_report import onnx_baseline

INPUT = "pixel_values"
OUTPUT = "class_embedding"


def class_embedding(session: ort.InferenceSession) -> accuracy.Embed:
    """The class embedding of one preprocessed HWC image, as Dinov3ConvnextSmall.embeddings reads it."""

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

r"""Score ViT-B/16's converted FP32 graph on ImageNet-2012 val2012 top-1 and top-5 accuracy.

Run it on a host from the repository root, in the environment that "Baseline" in docs/local-accuracy-development.md sets
up with this model's requirements-accuracy.txt. --model-dir is the directory that step 4 of docs/getting-started.md
writes. $dataset is a directory with val2012/ and annotations/labels_val2012.json.

    python models/vit_b_16/scripts/baseline_accuracy.py \
        --model-dir build/vit_b_16/onnx \
        --dataset "imagenet-2012-val=$dataset" \
        --output build/vit_b_16/baseline

It writes reference.json and reference-metrics.yaml to build/vit_b_16/baseline. Add --validate-only to run one image and
write nothing.

It scores the images accuracy.py scores and ranks the classes the same way. On the host, calibration.py follows the
upstream model's antialiased Pillow bilinear resize, while inference.py on the DevKit uses Neat's
ResizeInterpolation.Bilinear.
"""

from __future__ import annotations

from contextlib import closing

import accuracy
import numpy as np
from calibration import SIZE, preprocess_image
from model_report import imagenet_baseline, onnx_baseline
from utils.accuracy_helpers import prefetched

CONDITIONS = f"resize to {SIZE}x{SIZE} without crop, Pillow bilinear, mean and std 0.5"


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)
    labels, names, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    selected = names[:1] if args.validate_only else names

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    def load_image(name: str) -> np.ndarray:
        return preprocess_image((args.dataset_dir / name).read_bytes())

    # Top-1 and top-5 rank the raw logits as accuracy.py does, with ties to the lower class index.
    with closing(prefetched(load_image, selected)) as images:
        metrics = imagenet_baseline.predict(session, selected, labels, images)

    if not args.validate_only:
        onnx_baseline.save(args, {graph: session}, names, available, metrics, CONDITIONS)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Score ResNet-50's pinned FP32 source graph on ImageNet-2012 val2012 top-1 and top-5 accuracy.

See docs/local-accuracy-development.md for host setup and commands.

It scores the images accuracy.py scores and ranks the classes the same way. calibration.py resizes, crops and normalizes
them, because model_report.preproc rounds a half-pixel crop offset to the even pixel and this checkpoint's processor
rounds it down.
"""

from __future__ import annotations

from contextlib import closing

import accuracy
import numpy as np
from calibration import CROP, SHORTEST_EDGE, preprocess_image
from model_report import imagenet_baseline, onnx_baseline
from model_report.accuracy import prefetched

CONDITIONS = f"shorter side {SHORTEST_EDGE}, center crop {CROP}x{CROP}, Pillow bicubic, ImageNet normalization"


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

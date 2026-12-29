"""Score MNIST CNN's pinned FP32 source graph on the MNIST test digits.

See docs/local-accuracy-development.md for host setup and commands.

It scores the digits accuracy.py scores, in the same way.
"""

from __future__ import annotations

import accuracy
import numpy as np
from calibration import preprocess
from model_report import onnx_baseline

CONDITIONS = "28x28 grayscale scaled to 0-1"


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)
    digits, labels, selected, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    if args.validate_only:
        selected = selected[:1]

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)
    (model_input,) = session.get_inputs()

    # The graph takes one digit at a time, as [1, 1, 28, 28].
    images = preprocess(digits[selected])[:, np.newaxis, np.newaxis]
    predictions = [int(np.argmax(session.run(None, {model_input.name: image})[0])) for image in images]
    metrics = accuracy.score(predictions, labels, selected)

    if not args.validate_only:
        onnx_baseline.save(args, {graph: session}, selected, available, metrics, CONDITIONS, split=accuracy.SPLIT)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

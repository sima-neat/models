"""Score OpenFlyV2's converted FP32 ONNX graphs on recorded flights.

See docs/local-accuracy-development.md for host setup. Shares accuracy.py's flights, predictions and scorer, and the
inference class's image, text, memory and denoising steps. Replaces Neat with FP32 ONNX Runtime.
"""

from __future__ import annotations

from pathlib import Path

import accuracy
import numpy as np
from inference import OpenflyV2
from model_report import onnx_baseline
from surgery import COMPONENTS, INPUTS, OUTPUTS, parts

CONDITIONS = "open loop, 12 recorded steps per request, seeded noise"


class FP32Policy(OpenflyV2):
    """The inference class with its three components on the host. Its tensors are FP32 arrays, never rounded to BF16."""

    def __init__(self, converted_dir: Path) -> None:
        self.load_policy_files(converted_dir, accuracy.ENVIRONMENT)
        self.graphs = {
            component: {
                path: onnx_baseline.open_session(path)
                for path in (converted_dir / f"{name}.onnx" for name in parts(component))
            }
            for component in COMPONENTS
        }
        self._runners = {}

    def text_embeddings(self, text: str, max_tokens: int | None = None) -> np.ndarray:
        # The table holds BF16 bits, the upper halves of FP32 values.
        return (super().text_embeddings(text, max_tokens).astype(np.uint32) << 16).view(np.float32)

    @staticmethod
    def tensor(array: np.ndarray) -> np.ndarray:
        return np.array(array, np.float32)

    # The inference class reads image tokens as BF16 bits and the other outputs as numbers.
    bf16_bits = array = tensor

    def frame_tensor(self, frame: np.ndarray) -> np.ndarray:
        """Neat normalizes the frame before the compiled vision encoder. The graph takes it normalized."""
        return self.tensor(self.resize_frame(frame)[None] / 127.5 - 1)

    def run(self, component: str, inputs: list[np.ndarray]) -> list[np.ndarray]:
        # The graphs hold their channels second, Neat's tensors last.
        tensors = {name: tensor.transpose(0, 3, 1, 2) for name, tensor in zip(INPUTS[component], inputs, strict=True)}
        for session in self.graphs[component].values():
            feed = {value.name: tensors[value.name] for value in session.get_inputs()}
            tensors |= zip((value.name for value in session.get_outputs()), session.run(None, feed), strict=True)
        return [tensors[name].transpose(0, 2, 3, 1) for name in OUTPUTS[component]]


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    recorded, flights, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    if args.validate_only:
        flights = flights[:1]

    policy = FP32Policy(args.model_dir)
    metrics = accuracy.evaluate(policy, recorded, flights)

    if not args.validate_only:
        graphs = {path: session for sessions in policy.graphs.values() for path, session in sessions.items()}
        names = [str(index) for index in flights]
        onnx_baseline.save(args, graphs, names, available, metrics, CONDITIONS, split=accuracy.SPLIT)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

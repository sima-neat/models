"""Score π0.5 LIBERO's converted FP32 ONNX graphs on recorded demonstrations.

See docs/local-accuracy-development.md for host setup. Shares accuracy.py's episodes, predictions and scorer, and the
inference class's prompt and denoising steps. Replaces Neat with openpi's image step on the CPU and FP32 ONNX Runtime.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from pathlib import Path

import accuracy
import cv2
import numpy as np
from inference import Pi05Libero
from model_report import onnx_baseline
from surgery import COMPONENTS, IMAGE_SIZE, INPUTS, OUTPUTS, parts

CONDITIONS = "open loop, the first 10 of 50 actions per prediction, seeded noise"


class FP32Policy(Pi05Libero):
    """The inference class with its three components on the host."""

    def __init__(self, converted_dir: Path) -> None:
        self.load_policy_files(converted_dir)
        self.graphs = {
            component: {
                path: onnx_baseline.open_session(path)
                for path in (converted_dir / f"{name}.onnx" for name in parts(component))
            }
            for component in COMPONENTS
        }
        self.results: dict[str, deque] = {component: deque() for component in COMPONENTS}
        self._runners = {}

    def frame_tensors(self, images: Sequence[np.ndarray]) -> list[np.ndarray]:
        """Fit each image into the center of a black square, as openpi does, with values in [-1, 1]."""
        frames = []
        for image in images:
            ratio = max(image.shape[:2]) / IMAGE_SIZE
            height, width = (int(side / ratio) for side in image.shape[:2])
            top, left = (IMAGE_SIZE - height) // 2, (IMAGE_SIZE - width) // 2
            pixels = image.astype(np.float32) / 255
            frame = np.zeros((1, IMAGE_SIZE, IMAGE_SIZE, 3), np.float32)
            frame[0, top : top + height, left : left + width] = cv2.resize(
                pixels, (width, height), interpolation=cv2.INTER_LINEAR
            )
            frames.append(frame * 2 - 1)
        return frames

    @staticmethod
    def tensor(array: np.ndarray) -> np.ndarray:
        return np.array(array, np.float32)

    @staticmethod
    def array(tensor: np.ndarray) -> np.ndarray:
        return tensor

    def push(self, component: str, inputs: list[np.ndarray]) -> None:
        # The graphs hold their channels second, Neat's tensors last.
        tensors = {name: tensor.transpose(0, 3, 1, 2) for name, tensor in zip(INPUTS[component], inputs, strict=True)}
        for session in self.graphs[component].values():
            feed = {value.name: tensors[value.name] for value in session.get_inputs()}
            tensors |= zip((value.name for value in session.get_outputs()), session.run(None, feed), strict=True)
        self.results[component].append([tensors[name].transpose(0, 2, 3, 1) for name in OUTPUTS[component]])

    def pull(self, component: str) -> list[np.ndarray]:
        return self.results[component].popleft()


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    demonstrations, episodes, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    if args.validate_only:
        episodes = episodes[:1]

    policy = FP32Policy(args.model_dir)
    metrics = accuracy.evaluate(policy, demonstrations, episodes)

    if not args.validate_only:
        graphs = {path: session for sessions in policy.graphs.values() for path, session in sessions.items()}
        names = [str(index) for index in episodes]
        onnx_baseline.save(args, graphs, names, available, metrics, CONDITIONS, split=accuracy.SPLIT)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Score GR00T N1.6 RoboCasa's converted FP32 ONNX graphs on recorded demonstrations.

See docs/local-accuracy-development.md for host setup. Shares accuracy.py's episodes, predictions and scorer, and the
inference class's image, text, state and denoising steps. Replaces Neat with FP32 ONNX Runtime and scales the pixels to
[-1, 1] in NumPy.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Sequence
from pathlib import Path

import accuracy
import numpy as np
from inference import Gr00t_N1_6_Robocasa
from model_report import onnx_baseline
from surgery import INPUTS, OUTPUTS, PARTS, graph_name

CONDITIONS = "open loop, 16 actions per prediction, seeded noise"


class FP32Policy(Gr00t_N1_6_Robocasa):
    """The inference class with its three components on the host."""

    def __init__(self, converted_dir: Path) -> None:
        self.load_policy_files(converted_dir)
        self.graphs = {
            component: {
                path: onnx_baseline.open_session(path)
                for path in (converted_dir / graph_name(component, layers) for layers in parts)
            }
            for component, parts in PARTS.items()
        }
        self.results: dict[str, deque] = {component: deque() for component in PARTS}
        self._runners = {}

    @staticmethod
    def tensor(array: np.ndarray) -> np.ndarray:
        return np.asarray(array, np.float32)

    @staticmethod
    def array(tensor: np.ndarray) -> np.ndarray:
        return tensor

    def frame_tensors(self, images: Sequence[np.ndarray]) -> Iterator[np.ndarray]:
        for image in images:
            yield self.tensor(self.camera_view(image).transpose(2, 0, 1)[None] / 127.5 - 1)

    def push(self, component: str, inputs: list[np.ndarray]) -> None:
        tensors = dict(zip(INPUTS[component], inputs, strict=True))
        for session in self.graphs[component].values():
            feed = {value.name: tensors[value.name] for value in session.get_inputs()}
            tensors |= zip((value.name for value in session.get_outputs()), session.run(None, feed), strict=True)
        self.results[component].append([tensors[name] for name in OUTPUTS[component]])

    def pull(self, component: str) -> list[np.ndarray]:
        return self.results[component].popleft()


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    paths, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    if args.validate_only:
        paths = paths[:1]

    policy = FP32Policy(args.model_dir)
    metrics = accuracy.evaluate(policy, paths)

    if not args.validate_only:
        graphs = {path: session for sessions in policy.graphs.values() for path, session in sessions.items()}
        episodes = [str(path.relative_to(args.dataset_dir)) for path in paths]
        onnx_baseline.save(args, graphs, episodes, available, metrics, CONDITIONS, split=accuracy.SPLIT)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

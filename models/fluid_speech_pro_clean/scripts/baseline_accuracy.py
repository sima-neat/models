"""Score Fluid Speech Pro Clean's FP32 ONNX graphs on FLEURS English test and LibriSpeech test-other on a host.

See docs/local-accuracy-development.md for host setup. Shares accuracy.py's selection, timing, and scorer plus
FluidSpeechProClean's windowing, log-mel frontend, and greedy decoding; replaces Neat and the INT8 CPU graphs with FP32
ONNX Runtime on model.onnx, predictor.onnx, and joiner.onnx.
"""

from __future__ import annotations

from pathlib import Path

import accuracy
import numpy as np
from inference import FluidSpeechProClean
from model_report import onnx_baseline, speech_baseline

CONDITIONS = (
    "clean mode; 14-second windows with a 2-second chunk, log-mel features normalized per window; greedy decoding; "
    "no language given; word-for-word references"
)


class FP32Transcriber(FluidSpeechProClean):
    """inference.py's FluidSpeechProClean with the FP32 ONNX graphs on the host."""

    def __init__(self, converted_dir: Path) -> None:
        self.config, self.frontend, self.tokenizer = self._load_assets(converted_dir)

        self.graphs = {
            converted_dir / name: onnx_baseline.open_session(converted_dir / name)
            for name in ("model.onnx", *(f"{graph}.onnx" for graph in self.CPU_GRAPHS))
        }
        self.encoder, self.predictor, self.joiner = self.graphs.values()
        self.runner = None

    def encode(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        # The Model API takes a 4D tensor channels last and the ONNX graph channels first. Every encoder input
        # has one channel, so the reshape keeps the element order.
        feeds = {port.name: inputs[port.name].reshape(port.shape) for port in self.encoder.get_inputs()}
        (encoded,) = self.encoder.run(None, feeds)

        return self._encoded_rows(encoded)


def main(argv: list[str] | None = None) -> int:
    args = speech_baseline.parse_args(__file__, __doc__, argv)

    samples = {
        name: accuracy.load_dataset(name, dataset_dir, args.limits[name]) for name, dataset_dir in args.datasets.items()
    }
    if args.validate_only:
        samples = {name: (recordings[:1], available) for name, (recordings, available) in samples.items()}

    results = {}
    with FP32Transcriber(args.model_dir) as transcriber:
        for name, (recordings, available) in samples.items():
            transcripts, inference_seconds = accuracy.predict(transcriber, name, args.datasets[name], recordings)
            results[name] = accuracy.evaluate(name, recordings, available, transcripts, inference_seconds)

    if not args.validate_only:
        speech_baseline.save(args, transcriber.graphs, samples, results, CONDITIONS)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

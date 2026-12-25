"""Score Nemotron 3.5 ASR Streaming (320 ms)'s FP32 ONNX graphs on FLEURS English test, LibriSpeech test-other and
FLEURS Japanese test.

See docs/local-accuracy-development.md for host setup. Shares accuracy.py's selection, timing, and scorer plus
Nemotron_3_5_AsrStreaming_0_6b_320ms's windowing, log-mel frontend, and greedy decoding; replaces Neat and the INT8 CPU
graphs with FP32 ONNX Runtime on model.onnx, predictor.onnx, and joiner.onnx.
"""

from __future__ import annotations

from pathlib import Path

import accuracy
import numpy as np
from inference import Nemotron_3_5_AsrStreaming_0_6b_320ms
from model_report import onnx_baseline, speech_baseline

ENCODER_GRAPH = "model.onnx"


class FP32Transcriber(Nemotron_3_5_AsrStreaming_0_6b_320ms):
    """inference.py's Nemotron_3_5_AsrStreaming_0_6b_320ms with the FP32 ONNX graphs on the host."""

    def __init__(self, converted_dir: Path) -> None:
        self.config, self.prompts, self.filters, self.window, self.tokenizer = self._load_assets(converted_dir)

        self.graphs = {
            converted_dir / name: onnx_baseline.open_session(converted_dir / name)
            for name in (ENCODER_GRAPH, *(f"{graph}.onnx" for graph in self.CPU_GRAPHS))
        }
        self.encoder, self.predictor, self.joiner = self.graphs.values()

        self.input_shapes = {value.name: list(value.shape) for value in self.encoder.get_inputs()}
        self.output_names = [value.name for value in self.encoder.get_outputs()]

        # new_state() copies these for each recording, so every recording starts from zero states, as on the DevKit.
        self.zero_states = {name: np.zeros(shape, np.float32) for name, shape in self.input_shapes.items()}
        self.run = None
        self._active_state = None

    def tensor(self, value: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(value, dtype=np.float32)

    def encode(self, inputs: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        feeds = {}
        for name, shape in self.input_shapes.items():
            value = np.asarray(inputs[name], dtype=np.float32)
            # The runtime lays tensors out for the accelerator. Only axes of size 1 move, so a reshape keeps
            # every element in place.
            if [dim for dim in value.shape if dim != 1] != [dim for dim in shape if dim != 1]:
                raise ValueError(f"{name}: {value.shape} does not reshape to the FP32 encoder input {shape}")
            feeds[name] = value.reshape(shape)

        outputs = dict(zip(self.output_names, self.encoder.run(None, feeds), strict=True))
        encoded = outputs[self.config["encoded_output"]]
        if not np.isfinite(encoded).all():
            raise RuntimeError("the encoder returned non-finite features")

        return encoded, outputs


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
            languages = {name: language for name, (_, language) in accuracy.DATASETS.items()}
            conditions = {
                name: f"320 ms cached chunks, {language} language prompt" for name, language in languages.items()
            }
            speech_baseline.save(args, transcriber.graphs, samples, results, conditions, languages)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

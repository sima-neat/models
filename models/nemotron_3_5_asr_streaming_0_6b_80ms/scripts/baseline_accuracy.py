r"""Score the FP32 graphs of Nemotron 3.5 ASR Streaming 0.6B (80 ms chunks) on FLEURS English test on the host, the
way accuracy.py scores the package.

The script reads the FP32 encoder, predictor and joiner graphs and the runtime files convert.py writes in
--model-dir. inference.py's Nemotron_3_5_AsrStreaming_0_6b_80ms then runs unchanged except where the tensors go: ONNX
Runtime runs the FP32 encoder in place of the BF16 MPK, and the predictor and joiner run unquantized in place of INT8.
The windows, log-mel frontend, greedy decoding, language prompt, fresh states per recording, recording selection,
clock and scorer are the ones accuracy.py uses, so the scores differ from the DevKit's only by the BF16 encoder and
the INT8 CPU graphs.

The recordings are the seeded sample that the dataset's samples in model.yaml sets, 200 of the 647 FLEURS recordings.

Set fleurs to the extracted fleurs-en-us-test directory. From the repository root, with convert.py's output in
converted/:

    python -m pip install -e . \
        -r models/nemotron_3_5_asr_streaming_0_6b_80ms/scripts/requirements-accuracy.txt
    python models/nemotron_3_5_asr_streaming_0_6b_80ms/scripts/baseline_accuracy.py --model-dir converted \
        --dataset "fleurs-en-us-test=$fleurs" --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package. It writes results/reference.json and
results/reference-metrics.yaml, with aggregate scores and no transcripts. --validate-only transcribes the first
selected recording and writes nothing.
"""

from __future__ import annotations

from pathlib import Path

import accuracy
import numpy as np
from inference import Nemotron_3_5_AsrStreaming_0_6b_80ms
from model_inputs import fleurs
from model_report import onnx_baseline, speech_baseline

CONDITIONS = f"80 ms cached chunks; {accuracy.PROMPT_LANGUAGE} language prompt"


class FP32Transcriber(Nemotron_3_5_AsrStreaming_0_6b_80ms):
    """inference.py's Nemotron_3_5_AsrStreaming_0_6b_80ms with the FP32 ONNX graphs on the host."""

    def __init__(self, converted_dir: Path) -> None:
        self.config, self.prompts, self.filters, self.window, self.tokenizer = self._load_assets(converted_dir)

        self.graphs = {
            converted_dir / name: onnx_baseline.open_session(converted_dir / name)
            for name in ("model.onnx", *(f"{graph}.onnx" for graph in self.CPU_GRAPHS))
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
        name: accuracy.load_dataset(dataset_dir, args.limits[name]) for name, dataset_dir in args.datasets.items()
    }
    if args.validate_only:
        samples = {name: (recordings[:1], available) for name, (recordings, available) in samples.items()}

    results = {}
    with FP32Transcriber(args.model_dir) as transcriber:
        for name, (recordings, available) in samples.items():
            transcripts, _ = accuracy.predict(transcriber, args.datasets[name], recordings)
            results[name] = {
                "metrics": accuracy.evaluate(recordings, transcripts),
                "split": fleurs.SPLIT,
                "evaluated_samples": len(recordings),
                "available_samples": available,
            }

    if not args.validate_only:
        speech_baseline.save(args, transcriber.graphs, samples, results, CONDITIONS)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

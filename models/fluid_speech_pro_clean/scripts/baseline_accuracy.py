r"""Score the FP32 graphs of Fluid Speech Pro Clean on FLEURS English test and LibriSpeech test-other on the host, the
way accuracy.py scores the package.

The script reads the FP32 encoder, predictor and joiner graphs and the runtime files convert.py writes in
--model-dir. inference.py's FluidSpeechProClean then runs unchanged except where the tensors go: ONNX Runtime runs the
FP32 encoder in place of the compiled package, and the predictor and joiner run unquantized. The windows, log-mel
frontend, greedy decoding, recording selection, clock and scorer are the ones accuracy.py uses, so the scores differ
from the DevKit's only by the BF16 encoder and the INT8 CPU graphs.

Each dataset is capped at the seeded sample of accuracy.samples in model.yaml, and a dataset with fewer recordings
is scored whole: all 647 FLEURS recordings and 2,000 of the 2,939 LibriSpeech recordings.

Set fleurs and librispeech to the extracted fleurs-en-us-test and librispeech-val directories. From the repository
root, with convert.py's output in converted/:

    python -m pip install -e . -r models/fluid_speech_pro_clean/scripts/requirements-accuracy.txt
    python models/fluid_speech_pro_clean/scripts/baseline_accuracy.py --model-dir converted \
        --dataset "fleurs-en-us-test=$fleurs" --dataset "librispeech-val=$librispeech" --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package. It writes results/reference.json and
results/reference-metrics.yaml, with aggregate scores and no transcripts. --validate-only transcribes the first
selected recording of each dataset and writes nothing.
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

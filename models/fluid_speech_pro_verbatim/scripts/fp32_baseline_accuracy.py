r"""Score the FP32 graphs of Fluid Speech Pro Verbatim on FLEURS English test and LibriSpeech test-other on a host CPU,
the way accuracy.py scores the package.

The script reads the FP32 encoder, predictor and joiner graphs and the runtime files the conversion writes beside
--model. inference.py's FluidSpeechProVerbatim then runs unchanged except where the tensors go: ONNX Runtime runs
the FP32 encoder in place of the compiled package, and the predictor and joiner run unquantized. The windows,
log-mel frontend, greedy decoding, recording order, clock and scorer are the ones accuracy.py uses, so the scores
differ from the DevKit's only by the BF16 encoder and the INT8 CPU graphs.

--limit scores a seeded sample of that many recordings of each dataset, and a dataset with fewer recordings is
scored whole. The fp32_baseline entries in model.yaml score the sample that --limit 2000 selects, the number
accuracy.samples sets: all 647 FLEURS recordings and 2,000 of the 2,939 LibriSpeech recordings. Without --limit, the
script scores every recording.

Set fleurs and librispeech to the extracted fleurs-en-us-test and librispeech-val directories. From the repository
root, with convert.py's output in build/fluid_speech_pro_verbatim/onnx/:

    python -m pip install --no-deps -e .
    python -m pip install -r models/fluid_speech_pro_verbatim/scripts/requirements-accuracy.txt
    python models/fluid_speech_pro_verbatim/scripts/fp32_baseline_accuracy.py \
        --model build/fluid_speech_pro_verbatim/onnx/model.onnx \
        --dataset "fleurs-en-us-test=$fleurs" --dataset "librispeech-val=$librispeech" \
        --limit 2000 --output build/fluid_speech_pro_verbatim/fp32-baseline.json

It writes build/fluid_speech_pro_verbatim/fp32-baseline.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
import surgery
from inference import FluidSpeechProVerbatim


def session(path: Path, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1

    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class FP32Transcriber(FluidSpeechProVerbatim):
    """inference.py's FluidSpeechProVerbatim with the FP32 ONNX encoder, predictor and joiner on the host CPU."""

    def __init__(self, graphs: dict[str, Path], threads: int) -> None:
        self.config, self.frontend, self.tokenizer = self._load_assets(graphs["model"].parent)

        self.encoder = session(graphs["model"], threads)
        self.predictor, self.joiner = (session(graphs[name], 1) for name in self.CPU_GRAPHS)
        self.runner = None

    def encode(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        # The Model API takes a 4D tensor channels last and the ONNX graph channels first. Every encoder input
        # has one channel, so the reshape keeps the element order.
        feeds = {port.name: inputs[port.name].reshape(port.shape) for port in self.encoder.get_inputs()}
        (encoded,) = self.encoder.run(None, feeds)

        return self._encoded_rows(encoded)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="the converted model.onnx, with the rest beside it")
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        metavar="NAME=DIRECTORY",
        help=f"one per dataset to score, among {', '.join(accuracy.DATASETS)}",
    )
    parser.add_argument("--output", type=Path, required=True, help="JSON file for the metrics and transcripts")
    parser.add_argument("--threads", type=int, default=8, help="encoder ONNX Runtime threads")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many recordings of each dataset")
    args = parser.parse_args(argv)

    args.datasets = accuracy.parse_datasets(args.dataset, parser)

    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    converted_dir = args.model.resolve(strict=True).parent
    graphs = {name: converted_dir / filename for name, filename in surgery.GRAPHS.items()}

    samples = {
        name: accuracy.load_dataset(name, dataset_dir, args.limit) for name, dataset_dir in args.datasets.items()
    }

    results = {}
    with FP32Transcriber(graphs, args.threads) as transcriber:
        for name, (recordings, available) in samples.items():
            transcripts, inference_seconds = accuracy.predict(transcriber, name, args.datasets[name], recordings)
            results[name] = {
                **accuracy.evaluate(name, recordings, available, transcripts, inference_seconds),
                "precision": "fp32",
                "transcripts": [
                    {"file": recording.filename, "reference": recording.transcription, "transcript": text}
                    for recording, text in zip(recordings, transcripts, strict=True)
                ],
            }

    args.output.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")

    measured = {
        name: {metric: round(value, 4) for metric, value in result["metrics"].items()}
        for name, result in results.items()
    }
    print(json.dumps(measured))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

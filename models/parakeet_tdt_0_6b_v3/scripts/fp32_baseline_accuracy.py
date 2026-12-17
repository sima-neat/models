"""Score the FP32 Parakeet TDT 0.6B v3 graphs on FLEURS English test and LibriSpeech test-other as accuracy.py scores
the package, on a host CPU.

Run it from the repository root, on a host with the accuracy requirements installed:

    PYTHONPATH=tools python models/parakeet_tdt_0_6b_v3/scripts/fp32_baseline_accuracy.py \\
        --model <model.onnx from convert.py> \\
        --dataset fleurs-en-us-test=<extracted dataset> --dataset librispeech-val=<extracted dataset> \\
        --output fp32-baseline.json

It reads the FP32 encoder, predictor and joiner graphs and the runtime files the conversion publishes, which sit
beside --model. accuracy.py's Transcriber then runs unchanged except for where the tensors go: the encoder runs as
FP32 ONNX on ONNX Runtime in place of the compiled package, and the predictor and joiner run unquantized. The
windows, the log-mel frontend, the greedy decoding, the recording order and the scorer are the ones accuracy.py
uses, so the scores differ from the DevKit's only by the BF16 encoder and the INT8 CPU graphs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import accuracy
import onnxruntime as ort
import surgery
from tokenizers import Tokenizer


def session(path: Path, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class FP32Transcriber(accuracy.Transcriber):
    """accuracy.py's Transcriber with the FP32 ONNX encoder, predictor and joiner on the host CPU."""

    def __init__(self, graphs: dict[str, Path], threads: int):
        package = graphs["model"].parent
        self.config = json.loads((package / "runtime_config.json").read_text(encoding="utf-8"))
        self.frontend = accuracy.load_frontend(package)
        self.tokenizer = Tokenizer.from_file(str(package / "tokenizer.json"))
        self.encoder = session(graphs["model"], threads)
        self.predictor, self.joiner = (session(graphs[name], 1) for name in ("predictor", "joiner"))
        self.runner = None

    def encode(self, inputs):
        # The Model API takes a 4D tensor channels last and the ONNX graph channels first. Every encoder input
        # has one channel, so the reshape keeps the element order.
        feeds = {port.name: inputs[port.name].reshape(port.shape) for port in self.encoder.get_inputs()}
        (encoded,) = self.encoder.run(None, feeds)
        return accuracy.encoded_rows(self.config, encoded)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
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
    args = parser.parse_args()
    datasets = accuracy.parse_datasets(args.dataset, parser)
    converted_dir = args.model.resolve(strict=True).parent
    graphs = {name: converted_dir / filename for name, filename in surgery.GRAPHS.items()}

    with FP32Transcriber(graphs, args.threads) as transcriber:
        scored = {name: accuracy.score(transcriber, name, dataset, args.limit) for name, dataset in datasets.items()}
    result = {
        name: {
            **entry,
            "precision": "fp32",
            "transcripts": [
                {"file": recording.filename, "reference": recording.transcription, "transcript": text}
                for recording, text in pairs
            ],
        }
        for name, (entry, pairs) in scored.items()
    }
    args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                name: {metric: round(value, 4) for metric, value in entry["metrics"].items()}
                for name, (entry, _) in scored.items()
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Score the converted FP32 Cohere Transcribe 2.0 Nano graphs on FLEURS English test or LibriSpeech test-other.

Run from the repository root on a host with the accuracy requirements installed:

    PYTHONPATH=tools python models/cohere_transcribe_2_0_nano/scripts/fp32_baseline_accuracy.py \\
        --model <model.onnx from convert.py> \\
        --dataset fleurs-en-us-test=<extracted dataset> --output fp32-baseline.json

To reproduce the LibriSpeech baseline, use --dataset librispeech-val=<directory containing test-other>
with --limit 1000. Omit --limit to score all 2,939 recordings. The JSON includes every scored transcript.

Keep decoder.onnx and the conversion's runtime files beside model.onnx. ONNX Runtime runs both FP32 graphs
on the host CPU. The clip split, log-mel features, prompt, greedy decoding and scoring match accuracy.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import accuracy
import onnxruntime as ort
import surgery


def session(path: Path, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class FP32Transcriber(accuracy.Transcriber):
    """accuracy.py's Transcriber with the FP32 ONNX encoder and decoder step on the host CPU."""

    def __init__(self, graphs: dict[str, Path], threads: int, language: str):
        from tokenizers import Tokenizer

        package = graphs["model"].parent
        self.config = json.loads((package / "runtime_config.json").read_text(encoding="utf-8"))
        self.frontend = accuracy.load_frontend(package)
        self.tokenizer = Tokenizer.from_file(str(package / "tokenizer.json"))
        self.language = language
        self.encoder = session(graphs["model"], threads)
        prompt = accuracy.prompt_tokens(package, self.tokenizer, language)
        self.decoder = accuracy.Decoder(session(graphs["decoder"], accuracy.CPU_THREADS), self.config, prompt)
        self.runner = None

    def encode(self, inputs):
        # The Model API takes a 4D tensor channels last and the ONNX graph channels first. Every encoder input
        # has one channel, so the reshape keeps the element order.
        feeds = {port.name: inputs[port.name].reshape(port.shape) for port in self.encoder.get_inputs()}
        (encoded,) = self.encoder.run(None, feeds)
        return accuracy.encoded_rows(self.config, encoded)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="the converted model.onnx, with the rest beside it")
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        metavar="NAME=DIRECTORY",
        help=f"one dataset to score, among {', '.join(accuracy.DATASETS)}",
    )
    parser.add_argument("--output", type=Path, required=True, help="JSON file for the metrics and transcripts")
    parser.add_argument("--threads", type=int, default=8, help="encoder ONNX Runtime threads")
    parser.add_argument("--limit", type=int, help="score a seeded sample of recordings")
    args = parser.parse_args(argv)
    if len(args.dataset) != 1:
        parser.error("pass one --dataset per run")
    dataset_id, dataset = accuracy.parse_datasets(args.dataset, parser).popitem()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.model.name != surgery.GRAPHS["model"]:
        parser.error("--model must point to the converted model.onnx")
    converted_dir = args.model.resolve(strict=True).parent
    graphs = {name: converted_dir / filename for name, filename in surgery.GRAPHS.items()}

    with FP32Transcriber(graphs, args.threads, accuracy.TRANSCRIPT_LANGUAGE) as transcriber:
        entry, pairs = accuracy.score(transcriber, dataset_id, dataset, args.limit)
    result = {
        "dataset": dataset_id,
        "split": entry["split"],
        "evaluated_samples": entry["evaluated_samples"],
        "available_samples": entry["available_samples"],
        "precision": "fp32",
        "inference_seconds": entry["details"]["inference_seconds"],
        "metrics": entry["metrics"],
        "transcripts": [
            {"file": recording.filename, "reference": recording.transcription, "transcript": text}
            for recording, text in pairs
        ],
    }
    args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({name: round(value, 4) for name, value in result["metrics"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

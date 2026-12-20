r"""Score the FP32 graphs of Nemotron 3.5 ASR Streaming 0.6B (320 ms chunks) on FLEURS English test and LibriSpeech
test-other on the host, the way accuracy.py scores the package.

The script reads the FP32 encoder, predictor and joiner graphs and the runtime files convert.py writes in
--model-dir. inference.py's Nemotron_3_5_AsrStreaming_0_6b_320ms then runs unchanged except where the tensors go:
ONNX Runtime runs the FP32 encoder in place of the compiled package, and the predictor and joiner run unquantized.
The windows, log-mel frontend, greedy decoding, fresh states per recording, recording selection, clock and scorer are
the ones accuracy.py uses, so the scores differ from the DevKit's only by the BF16 encoder and the INT8 CPU graphs.

Each dataset is capped at the seeded sample of accuracy.samples in model.yaml, and a dataset with fewer recordings
is scored whole: all 647 FLEURS recordings and 1,000 of the 2,939 LibriSpeech recordings.

Set fleurs and librispeech to the extracted fleurs-en-us-test and librispeech-val directories. From the repository
root, with convert.py's output in converted/:

    python -m pip install -e . \
        -r models/nemotron_3_5_asr_streaming_0_6b_320ms/scripts/requirements-accuracy.txt
    python models/nemotron_3_5_asr_streaming_0_6b_320ms/scripts/baseline_accuracy.py --model-dir converted \
        --dataset "fleurs-en-us-test=$fleurs" --dataset "librispeech-val=$librispeech" --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package. It writes results/reference.json and
results/reference-metrics.yaml, with aggregate scores and no transcripts. --validate-only transcribes the first
selected recording of each dataset and writes nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import accuracy
import numpy as np
import onnxruntime as ort
import yaml
from inference import Nemotron_3_5_AsrStreaming_0_6b_320ms
from model_report import accuracy_value_error, onnx_baseline

MODEL_DIR = Path(__file__).resolve().parents[1]
ENCODER_GRAPH = "model.onnx"
OUTPUTS = ("reference.json", "reference-metrics.yaml")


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


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, required=True, help="directory produced by convert.py")
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        metavar="NAME=DIRECTORY",
        help=f"one per dataset to score, among {', '.join(accuracy.DATASETS)}",
    )
    parser.add_argument("--output", type=Path, required=True, help="directory for reference scores")
    parser.add_argument(
        "--validate-only", action="store_true", help="transcribe one selected recording of each dataset, write nothing"
    )
    args = parser.parse_args(argv)

    args.datasets = accuracy.parse_datasets(args.dataset, parser)
    for directory in args.datasets.values():
        if not directory.is_dir():
            parser.error(f"missing dataset directory: {directory}")

    declaration = yaml.safe_load((MODEL_DIR / "model.yaml").read_text(encoding="utf-8"))["accuracy"]
    args.limit = declaration.get("samples")
    args.pins = {f"{pin['id']}-{pin['variant']}": pin for pin in declaration["datasets"]}
    if undeclared := sorted(set(args.datasets) - set(args.pins)):
        parser.error(f"model.yaml's accuracy.datasets does not declare {', '.join(undeclared)}")

    if not args.validate_only:
        for filename in OUTPUTS:
            if (args.output / filename).exists():
                parser.error(f"{args.output / filename} already exists. Choose a fresh --output directory.")

    return args


def reference_entry(name: str, pin: dict[str, Any], result: dict[str, Any], provider: str) -> dict[str, Any]:
    """The candidate reference_metrics entry of one dataset, from accuracy.evaluate's result."""
    metrics = {metric: round(value, 4) for metric, value in result["metrics"].items()}
    for metric, value in metrics.items():
        if error := accuracy_value_error(metric, value):
            raise ValueError(f"{name}: {error}")

    evaluated, available = result["evaluated_samples"], result["available_samples"]
    recordings = f"all {available}" if evaluated == available else f"a seeded sample of {evaluated} of the {available}"
    conditions = (
        f"FP32 ONNX encoder, predictor and joiner on ONNX Runtime {provider}; 320 ms cached chunks; "
        f"{result['details']['language']} language prompt; {recordings} recordings of the {name} dataset; "
        "wer and cer after Whisper's English text normalization"
    )

    return {
        "origin": "baseline",
        "script": "scripts/baseline_accuracy.py",
        "dataset": {"id": pin["id"], "split": result["split"]},
        "conditions": conditions,
        "metrics": metrics,
    }


def sample_digest(recordings: list[accuracy.Recording]) -> str:
    """The SHA-256 of the scored recordings' filenames, in scoring order."""
    return hashlib.sha256(json.dumps([recording.filename for recording in recordings]).encode()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    samples = {
        name: accuracy.load_dataset(name, dataset_dir, args.pins[name].get("samples", args.limit))
        for name, dataset_dir in args.datasets.items()
    }
    if args.validate_only:
        samples = {name: (recordings[:1], available) for name, (recordings, available) in samples.items()}

    results = {}
    with FP32Transcriber(args.model_dir.resolve(strict=True)) as transcriber:
        for name, (recordings, available) in samples.items():
            transcripts, inference_seconds = accuracy.predict(transcriber, name, args.datasets[name], recordings)
            results[name] = accuracy.evaluate(name, recordings, available, transcripts, inference_seconds)
        graphs = transcriber.graphs

    if args.validate_only:
        return 0

    provider = graphs[args.model_dir.resolve(strict=True) / ENCODER_GRAPH].get_providers()[0]
    report = {
        "model": MODEL_DIR.name,
        "graphs": onnx_baseline.graph_sources(graphs),
        "versions": {"numpy": np.__version__, "onnxruntime": ort.__version__},
        "datasets": {
            name: {
                "declared_dataset": args.pins[name],
                "available_samples": result["available_samples"],
                "evaluated_samples": result["evaluated_samples"],
                "sample_ids_sha256": sample_digest(samples[name][0]),
            }
            for name, result in results.items()
        },
        "reference_metrics": [
            reference_entry(name, args.pins[name], result, provider) for name, result in results.items()
        ],
    }
    onnx_baseline.write_results(args.output, report)

    measured = {entry["dataset"]["id"]: entry["metrics"] for entry in report["reference_metrics"]}
    print(json.dumps(measured))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

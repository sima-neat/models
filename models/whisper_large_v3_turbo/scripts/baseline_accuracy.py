r"""Score the FP32 Whisper Large v3 Turbo checkpoint on FLEURS English test, LibriSpeech test-other and FLEURS Japanese
test on the host with OpenAI's standard Whisper decoding.

The script downloads the checkpoint files that compilation.source in model.yaml pins, or reuses them from the model
registry's cache, and refuses any file whose SHA-256 or size differs. It runs the checkpoint in FP32 with PyTorch and
transformers, on CUDA with TF32 disabled when PyTorch finds a GPU and otherwise on the CPU, using OpenAI's standard
decoding: beam search (5 beams), timestamps, automatic language detection, and temperature fallback on repetitive or
low-confidence windows. The log-mel features of one 30 s window, the recording order, the recordings left out as
longer than the window, the sample of each dataset and the scorer are the ones accuracy.py uses.

The Modalix deployment decodes greedily without timestamps or temperature fallback, so the gap to the DevKit's scores
includes decoding as well as quantization, and the candidate entries leave the accuracy gate off.
model.yaml keeps a dataset's row, gated, only where the DevKit stays within the gate's 8% of the FP32 score.

A dataset that declares samples in model.yaml is capped at that many seeded recordings, and one without is scored
whole: all 647 FLEURS English and 650 FLEURS Japanese recordings, and 650 of the 2,939 LibriSpeech recordings.

Set fleurs, librispeech and japanese to the extracted fleurs-en-us-test, librispeech-val and fleurs-ja-jp-test
directories. From the repository root, in an environment with
tools/model_report/requirements-genai-baseline.txt installed:

    python -m pip install -e .
    python models/whisper_large_v3_turbo/scripts/baseline_accuracy.py \
        --dataset "fleurs-en-us-test=$fleurs" --dataset "librispeech-val=$librispeech" \
        --dataset "fleurs-ja-jp-test=$japanese" --output results

Set MODEL_REGISTRY_CACHE to reuse a checkpoint cache. It writes results/reference.json and
results/reference-metrics.yaml, with aggregate scores and no transcripts. --validate-only transcribes the first
selected recording of each dataset and writes nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterator
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import accuracy
import numpy as np
import yaml
from model_inputs import fleurs, subset
from model_registry.fetch import Fetcher
from model_registry.model import load_and_validate_model
from model_report import accuracy_value_error, log
from model_report.speech_transcript import StageClock, Step

MODEL_DIR = Path(__file__).resolve().parents[1]
OUTPUTS = ("reference.json", "reference-metrics.yaml")
# The packages whose versions decide the features, the decoding and the model's numbers.
PACKAGES = ("numpy", "tokenizers", "torch", "transformers")

# OpenAI Whisper's standard decoding: beam search with timestamps and temperature fallback for repetition loops.
DECODE_OPTIONS = {
    "task": "transcribe",
    "return_timestamps": True,
    "num_beams": 5,
    "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    "compression_ratio_threshold": 2.4,
    "logprob_threshold": -1.0,
    "no_speech_threshold": 0.6,
}
DECODING = "OpenAI standard decoding (beam size 5, timestamps, temperature fallback, automatic language detection)"
# What each language's metrics are scored after, as the conditions of a reference_metrics entry state it.
SCORING = {
    "en": "wer and cer after Whisper's English text normalization",
    "ja": (
        "cer after the shared Japanese normalization (digits and the percent sign written as spoken, NFKC, punctuation"
        " and whitespace removed), the character error rate alone since Japanese is written without spaces"
    ),
}
NOTE = (
    "The Modalix deployment uses greedy decoding without timestamps or temperature fallback, so the gap includes "
    "decoding differences as well as quantization."
)


class FP32Transcriber:
    """The FP32 checkpoint on the host with OpenAI's standard Whisper decoding. Call transcribe() per recording."""

    def __init__(self, checkpoint: Path) -> None:
        import torch
        from transformers import AutoTokenizer, WhisperFeatureExtractor, WhisperForConditionalGeneration

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            # Keep FP32 inputs at full precision in matrix products and convolutions.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.features = WhisperFeatureExtractor.from_pretrained(checkpoint)
        self.window_seconds = self.features.n_samples / self.features.sampling_rate
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        model = WhisperForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.float32)
        self.model = model.to(self.device).eval()
        log(f"{checkpoint.name}: PyTorch {self.device}, FP32")

    def __enter__(self) -> FP32Transcriber:
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def transcribe(self, audio: np.ndarray) -> Iterator[Step]:
        """Yield one Step with the recording's whole transcript.

        Raises:
            ValueError: the recording is longer than the window, so its transcript would miss the rest.
        """
        if len(audio) > self.window_seconds * fleurs.SAMPLE_RATE:
            raise ValueError(
                f"a recording of {len(audio) / fleurs.SAMPLE_RATE:.1f} s is longer than the "
                f"{self.window_seconds:g} s window the deployment transcribes"
            )
        clock = StageClock()
        with self.torch.inference_mode():
            # Seed each recording so temperature fallback stays reproducible.
            self.torch.manual_seed(0)
            features = self.features(audio, sampling_rate=fleurs.SAMPLE_RATE, return_tensors="pt").input_features
            tokens = self.model.generate(features.to(self.device), **DECODE_OPTIONS)
        yield clock.step_without_stages(self.tokenizer.decode(tokens[0], skip_special_tokens=True).strip())


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """One NAME=DIRECTORY per dataset to score among those model.yaml declares, and each dataset's sample count."""
    declaration = yaml.safe_load((MODEL_DIR / "model.yaml").read_text(encoding="utf-8"))["accuracy"]
    pins = {f"{pin['id']}-{pin['variant']}": pin for pin in declaration["datasets"]}

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        metavar="NAME=DIRECTORY",
        help=f"one per dataset to score, among {', '.join(pins)}",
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
    args.pins = pins
    args.limits = {name: pins[name].get("samples") for name in args.datasets}

    if not args.validate_only:
        for filename in OUTPUTS:
            if (args.output / filename).exists():
                parser.error(f"{args.output / filename} already exists. Choose a fresh --output directory.")

    return args


def fetch_checkpoint() -> tuple[Path, dict[str, Any]]:
    """The folder of the checkpoint files compilation.source pins, each verified by SHA-256 and size."""
    model = load_and_validate_model(MODEL_DIR)
    (component,) = model["components"]
    source = component["source"]
    entrypoint, _, identity, _ = Fetcher().fetch_source(source)
    checkpoint = entrypoint.parent
    log(f"verified checkpoint {identity}: {checkpoint}")
    return checkpoint, {"identity": identity, "files": {item["path"]: item["sha256"] for item in source["files"]}}


def validate(transcriber: FP32Transcriber, name: str, dataset: Path, limit: int | None) -> None:
    """Transcribe the first recording of accuracy.score's selection that fits the window."""
    reader = accuracy.DATASETS[name]
    available = reader.recordings(dataset)
    recordings = subset.sample(available, None if limit is None else min(limit, len(available)))
    window_samples = transcriber.window_seconds * reader.SAMPLE_RATE
    recording = next((recording for recording in recordings if recording.sample_count <= window_samples), None)
    if recording is None:
        raise ValueError(f"{name}: no selected recording fits the {transcriber.window_seconds:g} s window")
    (_,) = transcriber.transcribe(reader.read_audio(dataset, recording))
    log(f"{name}: validated one recording")


def recordings_scored(name: str, entry: dict[str, Any], selected: int) -> str:
    """Which recordings of the dataset a score covers, as the conditions of a reference_metrics entry state it."""
    evaluated, available = entry["evaluated_samples"], entry["available_samples"]
    left_out = entry["details"]["longer_than_window"]
    if selected == available:
        scored = f"the {evaluated:,} recordings of the {name} dataset"
        if left_out:
            scored = f"the {evaluated:,} recordings of the {name} dataset's {available:,} that fit the window"
    else:
        scored = f"the {evaluated:,} recordings of a seeded sample of {selected:,}"
        scored += f" of the {name} dataset's {available:,}"
        if left_out:
            scored += " that fit the window"
    if left_out:
        scored += f", leaving out the {left_out:,} longer one{'s' if left_out > 1 else ''}"
    return scored


def reference_entry(name: str, pin: dict[str, Any], entry: dict[str, Any], selected: int, window: float) -> dict:
    """The candidate reference_metrics entry of one dataset's score."""
    return {
        "origin": "baseline",
        "script": "scripts/baseline_accuracy.py",
        "accuracy_gate": False,
        "dataset": {"id": pin["id"], "split": entry["split"]},
        "conditions": (
            f"FP32 checkpoint on PyTorch through transformers; {DECODING}; one {window:g}-second window per recording; "
            f"{recordings_scored(name, entry, selected)}; {SCORING[accuracy.TRANSCRIPT_LANGUAGES[name]]}"
        ),
        "note": NOTE,
        "metrics": {metric: round(value, 4) for metric, value in entry["metrics"].items()},
    }


def write_results(output: Path, report: dict[str, Any]) -> None:
    """Write aggregate results only, after validating every dataset's scores, as onnx_baseline.write_results does
    without needing ONNX Runtime."""
    references = report["reference_metrics"]
    if not references or any(not reference["metrics"] for reference in references):
        raise ValueError("missing reference scores")
    for reference in references:
        for metric, value in reference["metrics"].items():
            if error := accuracy_value_error(metric, value):
                raise ValueError(error)

    output.mkdir(parents=True, exist_ok=True)
    results = json.dumps(report, indent=2, allow_nan=False)
    proposal = yaml.safe_dump({"reference_metrics": references}, sort_keys=False, width=1000)
    for filename, text in zip(OUTPUTS, (results + "\n", proposal), strict=True):
        with (output / filename).open("x", encoding="utf-8") as stream:
            stream.write(text)
    print(proposal, end="")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    checkpoint, source = fetch_checkpoint()

    with FP32Transcriber(checkpoint) as transcriber:
        if args.validate_only:
            for name, dataset in args.datasets.items():
                validate(transcriber, name, dataset, args.limits[name])
            return 0
        scored = {
            name: accuracy.score(transcriber, name, dataset, args.limits[name])
            for name, dataset in args.datasets.items()
        }

    datasets, references = {}, []
    for name, (entry, pairs) in scored.items():
        limit, available = args.limits[name], entry["available_samples"]
        selected = available if limit is None else min(limit, available)
        evaluated = entry["evaluated_samples"]
        filenames = [recording.filename for recording, _ in pairs]
        if not evaluated or evaluated + entry["details"]["longer_than_window"] != selected:
            raise ValueError(f"{name}: expected {selected} selected recordings, scored {evaluated}")
        if len(filenames) != evaluated or len(set(filenames)) != evaluated:
            raise ValueError(f"{name}: expected {evaluated} unique recordings, got {len(filenames)}")
        datasets[name] = {
            "declared_dataset": args.pins[name],
            "available_samples": available,
            "selected_samples": selected,
            "evaluated_samples": evaluated,
            "details": entry["details"],
            "sample_ids_sha256": hashlib.sha256(json.dumps(filenames).encode()).hexdigest(),
        }
        references.append(reference_entry(name, args.pins[name], entry, selected, transcriber.window_seconds))

    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue

    report = {
        "model": MODEL_DIR.name,
        "checkpoint": source,
        "device": transcriber.device,
        "decode_options": DECODE_OPTIONS,
        "versions": versions,
        "datasets": datasets,
        "reference_metrics": references,
    }
    write_results(args.output, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

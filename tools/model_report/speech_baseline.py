"""Score a speech model's converted FP32 graphs on the host as its accuracy.py scores the package on a DevKit.

Each model's baseline_accuracy.py keeps its FP32 transcriber and runs every selected recording through accuracy.py's
own selection, transcription loop and scorer. This module reads the command line onnx_baseline defines, with one
--dataset per declared dataset, and turns each dataset's result into the candidate reference_metrics entry and the
reference.json that onnx_baseline.write_results saves.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import onnxruntime as ort
import yaml

from . import onnx_baseline

OUTPUTS = ("reference.json", "reference-metrics.yaml")
# The packages whose versions decide the frontend, the decoding and the encoder's numbers.
PACKAGES = ("numpy", "scipy", "tokenizers", "onnxruntime", "onnxruntime-gpu")
# What each language's metrics are scored after, as speech_error_rates.error_rates scores them, for the conditions of
# a reference_metrics entry.
SCORING = {
    "en": "wer and cer after Whisper's English text normalization",
    "ja": (
        "cer after the shared Japanese normalization (digits and the percent sign written as spoken, NFKC, punctuation"
        " and whitespace removed), the character error rate alone since Japanese is written without spaces"
    ),
}


def parse_args(script: str, description: str, argv: list[str] | None) -> argparse.Namespace:
    """The converted graphs, one NAME=DIRECTORY per dataset to score among those model.yaml declares, and each
    dataset's sample count from model.yaml."""
    model_dir = Path(script).resolve().parents[1]
    declaration = yaml.safe_load((model_dir / "model.yaml").read_text(encoding="utf-8"))["accuracy"]
    pins = {f"{pin['id']}-{pin['variant']}": pin for pin in declaration["datasets"]}

    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, required=True, help="directory produced by convert.py")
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

    if not args.model_dir.is_dir():
        parser.error(f"missing converted model directory: {args.model_dir}")
    args.model_dir = args.model_dir.resolve()

    args.datasets = {}
    for value in args.dataset:
        name, separator, directory = value.partition("=")
        if name not in pins or not separator or not directory:
            parser.error(f"--dataset must be <name>=<directory> with a name among {', '.join(pins)}, not {value!r}")
        if name in args.datasets:
            parser.error(f"--dataset names {name} twice")
        if not Path(directory).is_dir():
            parser.error(f"missing dataset directory: {directory}")
        args.datasets[name] = Path(directory)

    args.model_id = model_dir.name
    args.pins = pins
    args.limits = {name: pins[name].get("samples") for name in args.datasets}

    if not args.validate_only:
        for filename in OUTPUTS:
            if (args.output / filename).exists():
                parser.error(f"{args.output / filename} already exists. Choose a fresh --output directory.")

    return args


def save(
    args: argparse.Namespace,
    graphs: dict[Path, ort.InferenceSession],
    samples: dict[str, tuple[Sequence[Any], int]],
    results: dict[str, dict[str, Any]],
    conditions: str,
    languages: Mapping[str, str] | None = None,
) -> None:
    """Write reference.json and reference-metrics.yaml from each dataset's scored recordings, as accuracy.load_dataset
    returns them, and its result, which holds the metrics, split, evaluated_samples and available_samples.

    conditions: the model's protocol, between the runtime and the recordings, such as its windows and prompt.
    languages: each dataset's transcript language, as the script passes it to error_rates; English by default.
    """
    provider = next(iter(graphs.values())).get_providers()[0]

    datasets, entries = {}, []
    for name, result in results.items():
        evaluated, available = result["evaluated_samples"], result["available_samples"]
        limit = args.limits[name]
        expected = min(limit, available) if limit is not None else available
        if not expected or evaluated != expected:
            raise ValueError(f"{name}: expected {expected} recordings, scored {evaluated}")
        filenames = [recording.filename for recording in samples[name][0]]
        if len(filenames) != evaluated or len(set(filenames)) != evaluated:
            raise ValueError(f"{name}: expected {evaluated} unique recordings, got {len(filenames)}")

        datasets[name] = {
            "declared_dataset": args.pins[name],
            "available_samples": available,
            "evaluated_samples": evaluated,
            "sample_ids_sha256": hashlib.sha256(json.dumps(filenames).encode()).hexdigest(),
        }
        recordings = f"a seeded sample of {evaluated} of the {available}"
        if evaluated == available:
            recordings = f"all {available}"
        entries.append(
            {
                "origin": "baseline",
                "script": "scripts/baseline_accuracy.py",
                "dataset": {"id": args.pins[name]["id"], "split": result["split"]},
                "conditions": (
                    f"FP32 ONNX encoder, predictor and joiner on ONNX Runtime {provider}; {conditions}; "
                    f"{recordings} recordings of the {name} dataset; {SCORING[(languages or {}).get(name, 'en')]}"
                ),
                "metrics": {metric: round(value, 4) for metric, value in result["metrics"].items()},
            }
        )

    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue

    report = {
        "model": args.model_id,
        "graphs": onnx_baseline.graph_sources(graphs),
        "versions": versions,
        "datasets": datasets,
        "reference_metrics": entries,
    }
    onnx_baseline.write_results(args.output, report)

"""Support accuracy.py for Nemotron 3.5 ASR Streaming 320 ms: CLI argument parsing, --mpk validation and report saving.

Dataset selection, transcription and error-rate evaluation stay in accuracy.py.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Collection
from pathlib import Path
from typing import Any

import model_report


def parse_args(description: str | None, datasets: Collection[str], argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--resources", type=Path, help="the build's output folder; defaults to the MPK's folder")
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        metavar="NAME=DIRECTORY",
        help=f"one per dataset to score, among {', '.join(datasets)}",
    )
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="measure a seeded sample of this many recordings of each dataset")
    args = parser.parse_args(argv)

    args.datasets = parse_datasets(args.dataset, datasets, parser)
    if args.limit is not None and args.limit < 1:
        parser.error(f"--limit must be at least 1, not {args.limit}")

    return args


def parse_datasets(values: list[str], allowed: Collection[str], parser: argparse.ArgumentParser) -> dict[str, Path]:
    """Each --dataset as <name>=<directory>, for the names model.yaml declares, each at most once."""
    datasets: dict[str, Path] = {}
    for value in values:
        name, separator, directory = value.partition("=")
        if name not in allowed or not separator:
            parser.error(f"--dataset must be <name>=<directory> with a name among {', '.join(allowed)}, not {value!r}")
        if name in datasets:
            parser.error(f"--dataset names {name} twice")
        datasets[name] = Path(directory)

    return datasets


def parse_mpks(values: list[str]) -> Path:
    if len(values) != 1 or not values[0].startswith("model=") or values[0] == "model=":
        raise SystemExit("--mpk must name exactly model=<path>")

    return Path(values[0].removeprefix("model="))


def save_report(output: Path, results: dict[str, dict[str, Any]]) -> None:
    """Write model-report.json from each dataset's report entry, and print the measured rates."""
    report = model_report.from_accuracy(results)
    report.save(output)

    measured = {
        name: {metric: round(value, 4) for metric, value in result["metrics"].items()}
        for name, result in report.document["datasets"].items()
    }
    print(json.dumps(measured))

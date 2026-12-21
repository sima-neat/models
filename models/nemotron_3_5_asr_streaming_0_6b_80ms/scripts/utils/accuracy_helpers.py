"""Support accuracy.py for Nemotron 3.5 ASR Streaming 80 ms: CLI argument parsing, --mpk validation and report saving.

Dataset selection, transcription and error-rate evaluation stay in accuracy.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import model_report


def parse_args(description: str | None, dataset: str, argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--resources", type=Path, help="the build's output folder; defaults to the MPK's folder")
    parser.add_argument("--dataset", required=True, help=f"{dataset}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="measure a seeded sample of recordings")
    args = parser.parse_args(argv)

    dataset_id, separator, dataset_dir = args.dataset.partition("=")
    if dataset_id != dataset or not separator:
        parser.error(f"--dataset must be {dataset}=<extracted directory>")

    args.dataset_dir = Path(dataset_dir)

    return args


def parse_mpks(values: list[str]) -> Path:
    if len(values) != 1 or not values[0].startswith("model=") or values[0] == "model=":
        raise SystemExit("--mpk must name exactly model=<path>")

    return Path(values[0].removeprefix("model="))


def save_report(
    output: Path,
    dataset: str,
    split: str,
    metrics: dict[str, float],
    evaluated: int,
    available: int,
    details: dict[str, Any],
) -> None:
    """Save model-report.json and print the rounded metrics as the last line on stdout."""
    report = model_report.from_accuracy(
        {
            dataset: {
                "metrics": metrics,
                "split": split,
                "evaluated_samples": evaluated,
                "available_samples": available,
                "details": details,
            }
        }
    )
    report.save(output)

    measured = report.document["datasets"][dataset]["metrics"]
    rounded = {name: round(value, 4) for name, value in measured.items()}
    print(json.dumps(rounded))

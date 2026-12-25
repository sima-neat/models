"""Measure how fast the Qwen3-VL-2B Instruct deployment generates text on a DevKit, with MoLE.

Usage: PYTHONPATH=tools <MoLE's python> performance.py --deployment <deployment folder> --output <directory>

It times text prompts of doubling input lengths up to the deployment's context, and one image of the vision
encoder's size, asked "Describe what you see in the image."
model_report.generation_benchmark measures every VLM the same way, so their results compare.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from model_report import generation_benchmark


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=Path, required=True, help="the build's deployment folder")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    args = parser.parse_args(argv)

    generation_benchmark.measure(args.deployment.resolve(strict=True), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

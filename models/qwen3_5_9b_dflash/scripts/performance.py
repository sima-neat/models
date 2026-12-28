"""Measure how fast the Qwen3.5-9B DFlash deployment generates text on a DevKit, with MoLE.

Usage: PYTHONPATH=tools <MoLE's python> performance.py --deployment <deployment folder> \
    --baseline <benchmark-baseline.json> --output <directory>

This deployment and its ordinary baseline answer the same seeded prompts of GSM8K, BFCL v3 and AlpacaEval, and
of RealWorldQA, DocVQA and ChartQA images, as performance.samples in model.yaml selects. The report compares their
decode speed.
model_report.generation_benchmark measures every speculative VLM the same way, so their results compare.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from model_report import generation_benchmark


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=Path, required=True, help="the build's deployment folder")
    parser.add_argument("--baseline", type=Path, required=True,
                        help="the ordinary deployment's staged benchmark-baseline.json")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    args = parser.parse_args(argv)

    generation_benchmark.measure(args.deployment.resolve(strict=True), args.output, args.baseline)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

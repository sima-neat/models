"""Score the Llama 3.1 Swallow 8B Instruct v0.5 deployment on the datasets model.yaml declares, with MoLE.

Usage: PYTHONPATH=tools <MoLE's python> accuracy.py --deployment <deployment folder> \
    --dataset <name>=<extracted dataset> [--dataset ...] --output <directory> [--limit <name>=<samples> ...]

model_report.genai_accuracy scores every LLM and VLM the same way, on the same seeded samples of each dataset,
so their scores compare.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from model_report import genai_accuracy


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=Path, required=True, help="the build's deployment folder")
    parser.add_argument("--dataset", type=genai_accuracy.dataset_path, action="append", required=True,
                        help="<dataset name>=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=genai_accuracy.dataset_limit, action="append", default=[],
                        help="<dataset name>=<seeded samples to score>")
    args = parser.parse_args(argv)

    genai_accuracy.evaluate(args.deployment.resolve(strict=True), dict(args.dataset), dict(args.limit), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

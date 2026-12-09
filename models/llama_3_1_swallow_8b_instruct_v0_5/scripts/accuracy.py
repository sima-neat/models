"""Score the Llama 3.1 Swallow 8B Instruct v0.5 deployment's answers to GSM8K test, with MoLE.

Usage: PYTHONPATH=tools <MoLE's python> accuracy.py --deployment <deployment folder> \
    --dataset gsm8k-val=<extracted dataset> --output <directory> [--limit 80]

The model answers each word problem zero-shot in its chat template with thinking off, reasoning step by step,
and lm-eval scores the last number of its answer.
model_report.genai_accuracy scores every LLM the same way, on the same seeded questions, so their scores compare.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import model_report
from model_report import genai_accuracy

DATASET = "gsm8k-val"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=Path, required=True, help="the build's deployment folder")
    parser.add_argument("--dataset", required=True, help=f"{DATASET}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of questions")
    args = parser.parse_args(argv)
    dataset_id, separator, dataset_dir = args.dataset.partition("=")
    if dataset_id != DATASET or not separator:
        parser.error(f"--dataset must be {DATASET}=<directory>")

    deployment = args.deployment.resolve(strict=True)
    result = genai_accuracy.score_gsm8k(deployment, Path(dataset_dir), args.limit, args.output)
    model_report.from_accuracy({DATASET: result}, runtime=genai_accuracy.runtime()).save(args.output)
    print(json.dumps(result["metrics"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Score the original Llama 3.2 3B Instruct checkpoint in BF16 on the samples in model.yaml.

Run from the repository root with PYTHONPATH=tools. Pass --dataset NAME=DIRECTORY for each extracted
dataset and --output DIRECTORY. To reuse a local copy of the pinned checkpoint, pass --checkpoint DIRECTORY.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from model_report import genai_accuracy, genai_reference


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="local checkpoint folder, defaults to a pinned download")
    parser.add_argument("--dataset", type=genai_accuracy.dataset_path, action="append", required=True,
                        help="NAME=DIRECTORY for each extracted dataset")
    parser.add_argument("--output", type=Path, required=True, help="directory for reference scores")
    parser.add_argument("--validate-only", action="store_true", help="load the model and check inputs without scoring")
    args = parser.parse_args(argv)

    genai_reference.run(
        Path(__file__),
        repository="meta-llama/Llama-3.2-3B-Instruct",
        revision="0cb88a4f764b7a12671c53f0838cd831a0843b95",
        checkpoint=args.checkpoint,
        datasets=dict(args.dataset),
        output=args.output,
        validate_only=args.validate_only,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

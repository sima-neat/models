"""What every model's scripts/convert.py shares: its command line and the verified source it converts.

The conversion stays in the model: export, validation, surgery, and the output comparison. A model checks its
declared source with its own validate_source before fetch_source downloads it.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from model_registry.fetch import Fetcher
from model_registry.model import load_and_validate_model


def parse_arguments(
    description: str, model_dir: Path, argv: Sequence[str] | None = None
) -> tuple[dict[str, Any], Path]:
    """Parse the convert.py command line, and return the requested conversion's source and the resolved output_dir.

    The conversion is checked against model.yaml before anything is downloaded, and an unknown one stops through
    parser.error.
    """
    # Keep the docstring's line breaks, so its example command stays runnable in --help.
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conversion", default="default", help="conversion entry in model.yaml")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    conversions = load_and_validate_model(model_dir).get("conversion", {})
    if args.conversion not in conversions:
        parser.error(f"unknown conversion {args.conversion!r}; model.yaml declares: {', '.join(sorted(conversions))}")
    return conversions[args.conversion]["source"], args.output_dir.expanduser().resolve()


def fetch_source(source: dict[str, Any]) -> Path:
    """Download the declared source, verify its SHA-256, and return its file, or a source set's entrypoint."""
    path, *_ = Fetcher().fetch_source(source)
    return path

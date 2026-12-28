"""Generic performance-stage CLI and MPK-argument helpers.

Hashed import-scoped into performance fingerprints (PERFORMANCE_HELPER_TOOLING in
tools/model_registry/fingerprints.py) so an edit here never invalidates accuracy, compile, or
conversion stages. Imports only the Python standard library.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path


def _split_dataset(parser: argparse.ArgumentParser, raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        parser.error("--dataset must be <id>=<extracted directory>")
    dataset_id, dataset_dir = raw.split("=", 1)
    if not dataset_id or not dataset_dir:
        parser.error("--dataset must be <id>=<extracted directory>")
    return dataset_id, Path(dataset_dir)


def parse_performance_args(description: str, argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse standard single-component performance.py arguments."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help="<dataset-id>=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--resources", type=Path, help="directory holding package runtime files or licenses")
    args = parser.parse_args(argv)
    args.dataset_id, args.dataset_dir = _split_dataset(parser, args.dataset)
    return args


def parse_multi_performance_args(description: str, argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse standard multi-component performance.py arguments (--mpk <component>=<path>)."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="<component>=<compiled archive>")
    parser.add_argument("--dataset", required=True, help="<dataset-id>=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--resources", type=Path, help="directory holding package runtime files or licenses")
    args = parser.parse_args(argv)
    args.dataset_id, args.dataset_dir = _split_dataset(parser, args.dataset)
    return args


def parse_mpk(values: Sequence[str], component: str = "model") -> Path:
    """Validate and return the single <component>=<path> entry passed to --mpk."""
    prefix = f"{component}="
    if len(values) != 1 or not values[0].startswith(prefix) or values[0] == prefix:
        raise SystemExit(f"--mpk must name exactly {component}=<path>")
    return Path(values[0].removeprefix(prefix))


def parse_mpks(values: Sequence[str], components: Sequence[str]) -> dict[str, Path]:
    """Validate and map <component>=<path> entries passed to --mpk for every declared component."""
    expected = tuple(components)
    parsed: dict[str, Path] = {}
    for entry in values:
        if "=" not in entry:
            raise SystemExit(f"--mpk must be <component>=<path>, got {entry!r}")
        name, path = entry.split("=", 1)
        if not name or not path:
            raise SystemExit(f"--mpk must be <component>=<path>, got {entry!r}")
        if name in parsed:
            raise SystemExit(f"duplicate --mpk entry for {name!r}")
        parsed[name] = Path(path)
    if set(parsed) != set(expected):
        raise SystemExit(f"--mpk must name exactly {', '.join(f'{c}=<path>' for c in expected)}")
    return {name: parsed[name] for name in expected}

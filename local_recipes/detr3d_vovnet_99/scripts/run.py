"""Expand a local compile manifest into the standalone performance/accuracy arguments."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from performance import sha256


def command(stage: str, compiled: Path, runner: Path, dataset: Path, output: Path, extra: list[str]) -> list[str]:
    manifest = json.loads((compiled / "compile-outputs.json").read_text())
    result = [
        sys.executable,
        str(Path(__file__).with_name(f"{stage}.py")),
        "--resources",
        str(compiled.resolve()),
        "--runner",
        str(runner.resolve()),
        "--dataset",
        f"nuscenes-mini-val={dataset.resolve()}",
        "--output",
        str(output.resolve()),
    ]
    for item in manifest["outputs"]:
        if sha256(compiled / item["mpk_path"]) != item["mpk_sha256"]:
            raise ValueError(f"Compiled package checksum mismatch: {item['component_id']}")
        result += ["--mpk", f"{item['component_id']}={(compiled / item['mpk_path']).resolve()}"]
    return result + extra


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["performance", "accuracy"])
    parser.add_argument("--compiled", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args, remainder = parser.parse_known_args()
    raise SystemExit(
        subprocess.call(command(args.stage, args.compiled, args.runner, args.dataset, args.output, remainder))
    )

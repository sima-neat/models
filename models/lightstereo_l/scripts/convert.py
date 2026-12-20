"""Export LightStereo-L from its pinned OpenStereo checkpoint with surgery.py, and check the exported ONNX against the
network built with OpenStereo's own operations.

surgery.py rebuilds the network in PyTorch with its MLA rewrites and exports it to a temporary directory. The graph is
moved into --output-dir only after it matched on every seeded synthetic pair.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this
script in it with --conversion default:

    scripts/run_model_conversion.sh models/lightstereo_l default build/lightstereo_l/onnx

It writes build/lightstereo_l/onnx/model.onnx and prints
"Synthetic-pair PyTorch/ONNX disparity check passed with seeds 123-127 (max <error> px): <path>".
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from model_utils.convert import fetch_source, parse_arguments
from surgery import SEEDS, prepare_model, upstream_parity_errors

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "LightStereo-L-SceneFlow.ckpt"


def convert(checkpoint: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    with tempfile.TemporaryDirectory(prefix="lightstereo_l-") as temporary:
        graph = prepare_model(checkpoint, Path(temporary))
        parity_errors = upstream_parity_errors(checkpoint, graph)
        shutil.move(graph, output_graph)
    print(
        f"Synthetic-pair PyTorch/ONNX disparity check passed with seeds {SEEDS.start}-{SEEDS.stop - 1} "
        f"(max {max(parity_errors):.2e} px): {output_graph}"
    )
    return output_graph


def main() -> None:
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


def validate_source(source: dict[str, Any]) -> None:
    declared = PurePosixPath(str(source.get("uri", ""))).name
    if declared != CHECKPOINT:
        raise ValueError(f"Expected the checkpoint file {CHECKPOINT}, model.yaml declares {declared!r}")


if __name__ == "__main__":
    main()

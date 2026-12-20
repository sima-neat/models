"""Export RAFT-Stereo's realtime network from its pinned checkpoint with surgery.py as one static graph, and check the
exported ONNX against the network's iterative form.

surgery.py rebuilds the network in PyTorch with its MLA rewrites and exports it to a temporary directory. The graph is
moved into --output-dir only after it matched on every seeded synthetic pair.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this
script in it with --conversion default:

    scripts/run_model_conversion.sh models/raft_stereo_realtime default build/raft_stereo_realtime/onnx

It writes build/raft_stereo_realtime/onnx/model.onnx and prints
"Seeded stereo-pair iterative/ONNX disparity check passed with seeds 123-125 (max <error> px): <path>".
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from model_utils.convert import fetch_source, parse_arguments
from surgery import SEEDS, prepare_model, upstream_parity_errors

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "raftstereo-realtime.pth"


def convert(checkpoint: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    with tempfile.TemporaryDirectory(prefix="raft_stereo_realtime-") as temporary:
        graph = prepare_model(checkpoint, Path(temporary))
        parity_errors = upstream_parity_errors(checkpoint, graph)
        shutil.move(graph, output_graph)
    print(
        f"Seeded stereo-pair iterative/ONNX disparity check passed with seeds {SEEDS.start}-{SEEDS.stop - 1} "
        f"(max {max(parity_errors):.1e} px): {output_graph}"
    )
    return output_graph


def main() -> None:
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


def validate_source(source: dict[str, Any]) -> None:
    declared = (source.get("type"), PurePosixPath(str(source.get("uri", ""))).name)
    if declared != ("file", CHECKPOINT):
        raise ValueError(f"Expected the checkpoint file {CHECKPOINT}, model.yaml declares {declared}")


if __name__ == "__main__":
    main()

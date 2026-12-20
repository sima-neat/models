"""Export SuperGlue outdoor's matcher from the pinned checkpoint with surgery.py, and check the ONNX against
transformers' SuperGlue layers.

surgery.py rebuilds the matcher for the MLA in PyTorch and exports it. The export is written to a temporary directory
and moved into --output-dir only once its matches followed transformers' layers.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this
script in it with --conversion default:

    scripts/run_model_conversion.sh models/superglue_outdoor default build/superglue_outdoor/onnx

It writes build/superglue_outdoor/onnx/model.onnx and ends with

    Seeded-pair transformers/ONNX match check passed with seeds 123-128, largest coupling error <error>:
    .../build/superglue_outdoor/onnx/model.onnx
"""

import shutil
import tempfile
from pathlib import Path, PurePosixPath

from model_utils.convert import fetch_source, parse_arguments
from surgery import SEEDS, load_superglue, prepare_model, upstream_parity_errors

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "model.safetensors"


def convert(checkpoint, output_dir):
    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    superglue = load_superglue(checkpoint)
    with tempfile.TemporaryDirectory(prefix="superglue_outdoor-") as temporary:
        graph = prepare_model(checkpoint, Path(temporary))
        parity_errors = upstream_parity_errors(superglue, graph)
        shutil.move(graph, output_graph)
    print(
        f"Seeded-pair transformers/ONNX match check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, "
        f"largest coupling error {max(parity_errors):.1e}: {output_graph}"
    )
    return output_graph


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


def validate_source(source):
    declared = PurePosixPath(str(source.get("uri", ""))).name
    if declared != CHECKPOINT:
        raise ValueError(f"Expected the checkpoint file {CHECKPOINT}, model.yaml declares {declared!r}")


if __name__ == "__main__":
    main()

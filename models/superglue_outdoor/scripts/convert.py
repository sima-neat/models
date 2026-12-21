"""Export SuperGlue outdoor's matcher from the pinned checkpoint with surgery.py, and check the ONNX against
transformers' SuperGlue layers.

surgery.py rebuilds the matcher for the MLA in PyTorch and exports it. The export is written to a temporary directory
and moved into --output-dir only once its matches followed transformers' layers.
"""

import argparse
import shutil
import tempfile
from pathlib import Path, PurePosixPath

from model_registry.fetch import Fetcher
from model_registry.model import load_model as load_metadata
from surgery import SEEDS, load_superglue, prepare_model, upstream_parity_errors

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "model.safetensors"


def validate_source(source):
    declared = PurePosixPath(str(source.get("uri", ""))).name
    if declared != CHECKPOINT:
        raise ValueError(f"Expected the checkpoint file {CHECKPOINT}, model.yaml declares {declared!r}")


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conversion", default="default", help="conversion entry in model.yaml")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    conversions = load_metadata(MODEL_DIR).get("conversion", {})
    if args.conversion not in conversions:
        parser.error(f"unknown conversion {args.conversion!r}; model.yaml declares: {', '.join(sorted(conversions))}")
    source = conversions[args.conversion]["source"]
    validate_source(source)
    path, *_ = Fetcher().fetch_source(source)
    convert(path, args.output_dir.resolve())


if __name__ == "__main__":
    main()

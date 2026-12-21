"""Export PointPillars' pillar feature network and backbone from the pinned checkpoint with surgery.py, and check
both graphs against OpenPCDet's own code.

The checkpoint holds the weights of OpenPCDet's pointpillar_7728.pth under other parameter names, which surgery.py
maps to OpenPCDet's. The file set pins OpenPCDet's layer code beside it. The graphs are written to a temporary
directory and moved into --output-dir only once both matched OpenPCDet's layers on seeded synthetic points and
canvases. The reference is loaded on its own, so the export cannot change the modules it is checked against.
"""

import argparse
import shutil
import tempfile
from pathlib import Path

from model_registry.conversion import conversion_outputs
from model_registry.fetch import Fetcher
from model_registry.model import load_and_validate_model
from surgery import SEEDS, UPSTREAM_CODE, load_pointpillars, prepare_model, upstream_parity_errors

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "model.safetensors"
SOURCE = ("file_set", CHECKPOINT, [CHECKPOINT, *UPSTREAM_CODE])


def validate_source(source):
    declared = (source.get("type"), source.get("entrypoint"), [item.get("path") for item in source.get("files", [])])
    if declared != SOURCE:
        raise ValueError(f"Expected the file set {SOURCE}, model.yaml declares {declared}")


def convert(checkpoint, output_dir):
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_graphs = [output_dir / name for name in conversion_outputs(MODEL_DIR)]
    pointpillars = load_pointpillars(checkpoint)
    with tempfile.TemporaryDirectory(prefix="pointpillars-") as temporary:
        split_graphs = prepare_model(checkpoint, Path(temporary))
        parity_errors = upstream_parity_errors(pointpillars, split_graphs)
        output_dir.mkdir(parents=True)
        for graph, output_graph in zip(split_graphs, output_graphs, strict=True):
            shutil.move(graph, output_graph)
    print(
        f"Seeded-input OpenPCDet/ONNX check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, largest error "
        f"pfn {parity_errors['pfn']:.1e}, backbone {parity_errors['backbone']:.1e}: {output_graphs[0]}"
    )
    return output_graphs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conversion", default="default", help="conversion entry in model.yaml")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    conversions = load_and_validate_model(MODEL_DIR).get("conversion", {})
    if args.conversion not in conversions:
        parser.error(f"unknown conversion {args.conversion!r}; model.yaml declares: {', '.join(sorted(conversions))}")
    source = conversions[args.conversion]["source"]
    validate_source(source)
    path, *_ = Fetcher().fetch_source(source)
    convert(path, args.output_dir.resolve())


if __name__ == "__main__":
    main()

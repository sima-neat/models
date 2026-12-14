"""Export LightGlue's matcher from the pinned Hugging Face checkpoint with surgery.py, and check the ONNX against
transformers' LightGlue.

surgery.py rebuilds the matcher for the MLA in PyTorch and exports it. The checkpoint also holds SuperPoint, its
keypoint detector, which the export leaves out. config.json must declare the architecture surgery.py writes out. The
export is written to a temporary directory and moved into --output-dir only once it matched transformers' matcher.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from model_registry.fetch import Fetcher
from model_registry.model import load_and_validate_model
from surgery import SEEDS, load_lightglue, prepare_model, upstream_parity_errors

MODEL_DIR = Path(__file__).resolve().parents[1]

SOURCE = ("file_set", "model.safetensors", ["model.safetensors", "config.json"])
# The config.json values that decide the matcher's architecture; surgery.py builds LightGlue with them.
ARCHITECTURE = {
    "model_type": "lightglue",
    "descriptor_dim": 256,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 9,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "hidden_act": "gelu",
    "attention_bias": True,
    "filter_threshold": 0.1,
}


def validate_source(source):
    declared = (source.get("type"), source.get("entrypoint"), [item.get("path") for item in source.get("files", [])])
    if declared != SOURCE:
        raise ValueError(f"Expected the Hugging Face file set {SOURCE}, model.yaml declares {declared}")


def validate_config(directory):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    declared = {key: config.get(key) for key in ARCHITECTURE}
    if declared != ARCHITECTURE:
        raise ValueError(f"config.json declares {declared}, expected {ARCHITECTURE}")


def convert(checkpoint, output_dir):
    validate_config(checkpoint.parent)
    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    lightglue = load_lightglue(checkpoint)
    with tempfile.TemporaryDirectory(prefix="lightglue_superpoint-") as temporary:
        graph = prepare_model(checkpoint, Path(temporary))
        parity_errors = upstream_parity_errors(lightglue, graph)
        shutil.move(graph, output_graph)
    print(
        f"Seeded-pair transformers/ONNX assignment and match check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, "
        f"largest assignment error {max(parity_errors):.1e}: {output_graph}"
    )
    return output_graph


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

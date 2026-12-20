"""Export LightGlue's matcher from the pinned Hugging Face checkpoint with surgery.py, and check the ONNX against
transformers' LightGlue.

surgery.py rebuilds the matcher for the MLA in PyTorch and exports it. The checkpoint also holds SuperPoint, its
keypoint detector, which the export leaves out. config.json must declare the architecture surgery.py writes out. The
export is written to a temporary directory and moved into --output-dir only once it matched transformers' matcher.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this
script in it with --conversion default:

    scripts/run_model_conversion.sh models/lightglue_superpoint default build/lightglue_superpoint/onnx

It writes build/lightglue_superpoint/onnx/model.onnx and ends with

    Seeded-pair transformers/ONNX assignment and match check passed with seeds 123-127, largest assignment
    error <error>: .../build/lightglue_superpoint/onnx/model.onnx
"""

import json
import shutil
import tempfile
from pathlib import Path

from model_utils.convert import fetch_source, parse_arguments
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
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


def validate_source(source):
    declared = (source.get("type"), source.get("entrypoint"), [item.get("path") for item in source.get("files", [])])
    if declared != SOURCE:
        raise ValueError(f"Expected the Hugging Face file set {SOURCE}, model.yaml declares {declared}")


def validate_config(directory):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    declared = {key: config.get(key) for key in ARCHITECTURE}
    if declared != ARCHITECTURE:
        raise ValueError(f"config.json declares {declared}, expected {ARCHITECTURE}")


if __name__ == "__main__":
    main()

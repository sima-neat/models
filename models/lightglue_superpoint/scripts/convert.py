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

import shutil
import tempfile
from pathlib import Path

import numpy as np
from calibration import IMAGE_HEIGHT, IMAGE_WIDTH, KEYPOINTS
from model_utils.convert import fetch_source, parse_arguments
from surgery import INPUTS, OUTPUT, assignment_matrix, load_lightglue, prepare_model
from utils.convert_helpers import compare_assignment, onnx_inputs, sample_pair, validate_config, validate_export

MODEL_DIR = Path(__file__).resolve().parents[1]

SOURCE = ("file_set", "model.safetensors", ["model.safetensors", "config.json"])
# The config.json values that decide the matcher's architecture. surgery.py builds LightGlue with them.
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

INTERFACE = {**INPUTS, **OUTPUT}
# Synthetic pairs, and how far each exported assignment, a probability, may be from transformers' on them.
SEEDS = range(123, 128)
ATOL = 1e-3


def convert(checkpoint, output_dir):
    validate_config(checkpoint.parent, ARCHITECTURE)
    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"

    with tempfile.TemporaryDirectory(prefix="lightglue_superpoint-") as temporary:
        graph = prepare_model(checkpoint, Path(temporary))
        validate_export(graph, INTERFACE)
        max_error = compare_outputs(load_lightglue(checkpoint), graph)
        shutil.move(graph, output_graph)

    print(
        f"Seeded-pair transformers/ONNX assignment and match check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, "
        f"largest assignment error {max_error:.1e}: {output_graph}"
    )

    return output_graph


def validate_source(source):
    declared = (source.get("type"), source.get("entrypoint"), [item.get("path") for item in source.get("files", [])])
    if declared != SOURCE:
        raise ValueError(f"Expected the Hugging Face file set {SOURCE}, model.yaml declares {declared}")


def compare_outputs(lightglue, graph):
    """Run transformers' matcher and the exported graph on each seeded pair, require the same assignment and matches,
    and return the largest assignment error."""
    import onnxruntime as ort
    import torch

    # transformers' own matcher keeps its log assignment in the last match assignment layer's output.
    captured = {}
    lightglue.match_assignment_layers[-1].register_forward_hook(
        lambda module, inputs, scores: captured.update(scores=scores)
    )
    session = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
    errors = []

    for seed in SEEDS:
        pair = sample_pair(seed)
        (pixels0, descriptors0), (pixels1, descriptors1) = pair
        with torch.inference_mode():
            lightglue._match_image_pair(
                torch.from_numpy(np.stack([pixels0, pixels1]))[None],
                torch.from_numpy(np.stack([descriptors0, descriptors1]))[None],
                IMAGE_HEIGHT,
                IMAGE_WIDTH,
                mask=torch.ones((1, 2, KEYPOINTS)),
            )
        expected = captured["scores"][0, :-1, :-1].exp().numpy()
        actual = assignment_matrix(session.run(None, onnx_inputs(pair, INPUTS))[0])
        errors.append(compare_assignment(expected, actual, ATOL))

    return max(errors)


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()

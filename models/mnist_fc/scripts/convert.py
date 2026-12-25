"""Export the pinned MNIST MLP checkpoint and rewrite it for the MLA with surgery.py.

See docs/getting-started.md for environment setup and commands.
"""

import shutil
import tempfile
from pathlib import Path

import numpy as np
from model_registry.dependencies import onnx_opset_version
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import open_session, validate_export
from surgery import INPUT, INPUT_SHAPE, OUTPUT, OUTPUT_SHAPE, PIXELS, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]
CLASSES = 10
# The checkpoint and the upstream code that defines the network.
SOURCE = ("file_set", "config.json", {"config.json", "model.safetensors", "configuration_mlp.py", "modeling_mlp.py"})
SEEDS = range(1, 6)
# Float32 rounding of the folded normalization, on logits.
TOLERANCE = 1e-4


def convert(source, output_dir):
    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    model = load_model(source.parent)

    with tempfile.TemporaryDirectory(prefix="mnist_fc-") as temporary:
        exported = Path(temporary) / "export.onnx"
        export_model(model, exported)
        validate_export(exported, {"pixels": [1, PIXELS]}, {"probabilities": [1, CLASSES]})

        rewritten = prepare_model(exported, Path(temporary))
        validate_export(rewritten, {INPUT: INPUT_SHAPE}, {OUTPUT: OUTPUT_SHAPE})
        largest_difference = compare_outputs(model, rewritten)

        # Only a graph that passed every check reaches the output directory.
        shutil.move(rewritten, output_graph)

    print(
        f"PyTorch/ONNX check passed on {len(SEEDS)} synthetic digits, "
        f"largest log-probability difference {largest_difference:.2e}: {output_graph}"
    )

    return output_graph


def validate_source(source):
    declared = (source.get("type"), source.get("entrypoint"), {item.get("path") for item in source.get("files", [])})
    if declared != SOURCE:
        raise ValueError(f"Expected the Hugging Face file set {SOURCE}, model.yaml declares {declared}")


def load_model(checkpoint_dir):
    from transformers import AutoModel

    # model.yaml pins the SHA-256 of the upstream code that trust_remote_code runs.
    model, loading = AutoModel.from_pretrained(
        checkpoint_dir, trust_remote_code=True, local_files_only=True, output_loading_info=True
    )
    if loading["missing_keys"] or loading["unexpected_keys"] or loading["mismatched_keys"]:
        raise ValueError(f"The checkpoint does not match the network: {loading}")

    return model.float().eval()


def export_model(model, path):
    import torch

    with torch.inference_mode():
        torch.onnx.export(
            model,
            (torch.zeros(1, PIXELS),),
            str(path),
            input_names=["pixels"],
            output_names=["probabilities"],
            opset_version=onnx_opset_version(),
            dynamo=False,
        )


def compare_outputs(model, graph):
    """Compare log-probabilities with PyTorch on 0-1 images across SEEDS and return the largest difference."""
    import torch

    session = open_session(graph)

    largest_difference = 0.0
    for seed in SEEDS:
        image = np.random.default_rng(seed).random(INPUT_SHAPE, dtype=np.float32)
        # The model card's mean and standard deviation, written out so a wrong constant in surgery.py fails here.
        pixels = (image - np.float32(0.1307)) / np.float32(0.3081)
        with torch.inference_mode():
            probabilities = model(torch.from_numpy(pixels).flatten(1))
            expected = probabilities.log().numpy()
        logits = session.run([OUTPUT], {INPUT: image})[0]
        actual = torch.from_numpy(logits).flatten(1).log_softmax(dim=-1).numpy()

        np.testing.assert_allclose(actual, expected, rtol=TOLERANCE, atol=TOLERANCE, err_msg=f"seed {seed}")
        largest_difference = max(largest_difference, float(np.max(np.abs(actual - expected))))

    return largest_difference


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()

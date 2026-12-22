"""Export DINOv3 ViT-H+/16 from its pinned timm checkpoint with surgery.py and check it against timm.

See docs/getting-started.md for conversion setup and commands.
"""

import shutil
import tempfile
from pathlib import Path

from model_utils.convert import fetch_source, parse_arguments
from surgery import HIDDEN_SIZE, IMAGE_SIZE, INPUTS, OUTPUTS, REGISTERS, WEIGHTS_FILE, prepare_model
from utils.convert_helpers import compare_graph_with_timm, timm_outputs, validate_config

MODEL_DIR = Path(__file__).resolve().parents[1]
ARCHITECTURE = "vit_huge_plus_patch16_dinov3"
SOURCE = ("file_set", "model.safetensors", ["model.safetensors", "config.json", "LICENSE.md"])
# Standard-normal inputs the export is compared with timm on.
SEEDS = range(123, 127)
# The export's least cosine with timm's DINOv3 per output on the seeded inputs. Float32 rounding alone separates
# them, and both outputs measured 1.0000000.
MIN_COSINE = 0.99999


def convert(checkpoint, output_dir):
    import torch

    validate_config(checkpoint.parent, ARCHITECTURE, HIDDEN_SIZE)
    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"

    torch.set_num_threads(4)

    with tempfile.TemporaryDirectory(prefix=f"{output_dir.name}-", dir=output_dir.parent) as temporary:
        reference = embedding_model(load_model(checkpoint))
        expected_outputs = timm_outputs(reference, seeds=SEEDS, input_shape=INPUTS["pixel_values"])
        # Release timm's 3.4 GB weights before surgery.py loads the checkpoint again to rebuild and export.
        del reference

        graph = prepare_model(checkpoint, Path(temporary))
        similarity = compare_graph_with_timm(
            expected_outputs,
            graph,
            min_cosine=MIN_COSINE,
            inputs=INPUTS,
            outputs=OUTPUTS,
        )

        # Only a graph that passed the check reaches the output directory.
        shutil.move(graph, output_graph)
        shutil.move(Path(temporary) / WEIGHTS_FILE, output_dir / WEIGHTS_FILE)

    print(
        f"timm check passed on {len(SEEDS)} synthetic inputs, least cosine similarity {similarity:.6f}: {output_graph}"
    )

    return output_graph


def validate_source(source):
    declared = (source.get("type"), source.get("entrypoint"), [item.get("path") for item in source.get("files", [])])
    if declared != SOURCE:
        raise ValueError(f"Expected the Hugging Face file set {SOURCE}, model.yaml declares {declared}")


def load_model(checkpoint):
    import timm
    import torch
    from safetensors.torch import load_file

    # At a fixed 224x224 input timm computes the rotary embedding once, so the export holds it as a constant.
    model = timm.create_model(
        ARCHITECTURE, pretrained=False, num_classes=0, img_size=IMAGE_SIZE, dynamic_img_size=False
    )
    # strict=True raises on any missing or unexpected weight.
    model.load_state_dict(load_file(checkpoint), strict=True)
    if model.num_prefix_tokens != 1 + REGISTERS:
        raise ValueError(f"Expected a class token and {REGISTERS} registers, found {model.num_prefix_tokens} tokens")
    return model.to(torch.float32).eval()


def embedding_model(dinov3):
    from torch import nn

    class Embeddings(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.dinov3 = model
            self.prefix = model.num_prefix_tokens

        def forward(self, pixel_values):
            tokens = self.dinov3.forward_features(pixel_values)
            return tokens[:, 0], tokens[:, self.prefix :]

    return Embeddings(dinov3).eval()


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()

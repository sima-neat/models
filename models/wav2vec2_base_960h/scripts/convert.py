"""Export the complete pinned Wav2Vec2 CTC checkpoint to ONNX."""

import argparse
from pathlib import Path

from model_registry.conversion import conversion_outputs
from model_registry.dependencies import onnx_opset_version, require_onnx_opset_version
from model_registry.fetch import Fetcher
from model_registry.model import load_model as load_metadata

MODEL_DIR = Path(__file__).resolve().parents[1]
CHECKPOINT = "model.safetensors"
SOURCE_FILES = {CHECKPOINT, "config.json", "preprocessor_config.json", "vocab.json"}
SOURCE_REPOSITORY = "hf://models/facebook/wav2vec2-base-960h@"


def validate_source(source):
    files = source.get("files", [])
    paths = [item.get("path") for item in files]
    valid = source.get("type") == "file_set" and source.get("entrypoint") == CHECKPOINT
    valid = valid and len(paths) == len(SOURCE_FILES) and set(paths) == SOURCE_FILES
    valid = valid and all(
        item.get("uri", "").startswith(SOURCE_REPOSITORY) and item["uri"].endswith("/" + item["path"]) for item in files
    )
    if not valid:
        raise ValueError(f"Expected the Wav2Vec2 file set {sorted(SOURCE_FILES)}, model.yaml declares {source}")


def convert(source: Path, output_dir: Path) -> Path:
    import torch
    from transformers import Wav2Vec2ForCTC

    torch.set_num_threads(4)
    model = Wav2Vec2ForCTC.from_pretrained(source.parent, local_files_only=True).eval()

    class Outputs(torch.nn.Module):
        def __init__(self, wrapped):
            super().__init__()
            self.wrapped = wrapped

        def forward(self, audio):
            return self.wrapped(audio).logits

    output_dir.mkdir(parents=True, exist_ok=False)
    (filename,) = conversion_outputs(MODEL_DIR)
    output = output_dir / filename
    torch.onnx.export(
        Outputs(model),
        (torch.zeros((1, 80000), dtype=torch.float32),),
        str(output),
        input_names=["input_values"],
        output_names=["logits"],
        opset_version=onnx_opset_version(),
        do_constant_folding=True,
        dynamo=False,
    )
    import onnx

    require_onnx_opset_version(onnx.load(str(output), load_external_data=False))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conversion", default="default")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    conversions = load_metadata(MODEL_DIR)["conversion"]
    if args.conversion not in conversions:
        parser.error(f"Unknown conversion {args.conversion!r}")
    declaration = conversions[args.conversion]["source"]
    validate_source(declaration)
    source, *_ = Fetcher().fetch_source(declaration)
    convert(source, args.output_dir.resolve())


if __name__ == "__main__":
    main()

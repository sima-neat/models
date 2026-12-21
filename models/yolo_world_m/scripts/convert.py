"""Export YOLO-World's text encoder and detector graphs from the original checkpoint with surgery.py, check them
against PyTorch, and publish them with the tokenizer and token embedding table the build reads.

The fixed prompt mask, the inference adapters and the decoder cut are applied by surgery.py. The detector's
precision marks depend on the build profile, so compile.py adds them to a copy at compile time.
"""
import argparse
import shutil
import tempfile
from pathlib import Path

from model_registry.conversion import conversion_outputs
from model_registry.fetch import Fetcher
from model_registry.model import load_model as load_metadata
from surgery import TOKENIZER_FILE, prepare_model, pytorch_parity

MODEL_DIR = Path(__file__).resolve().parents[1]

# The pinned CLIP tokenizer, fetched beside the checkpoint.
TOKENIZER = "tokenizer/tokenizer.json"


def convert(source, output_dir):
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output_files = [output_dir / name for name in conversion_outputs(MODEL_DIR)]
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(prefix=f"{MODEL_DIR.name}-") as temporary:
        converted_dir = Path(temporary)
        # The text encoder, detector and text calibration graphs, and the token embedding table.
        converted = prepare_model(source, converted_dir)
        pytorch_parity(source, converted)
        shutil.copyfile(source.parent / TOKENIZER, converted_dir / TOKENIZER_FILE)
        for output_file in output_files:
            shutil.move(converted_dir / output_file.name, output_file)
    print(f"Seeded-input PyTorch/ONNX Runtime check of the text encoder, detector and calibration graphs passed: "
          f"{output_files[0]}")
    return output_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conversion", default="default")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    conversions = load_metadata(MODEL_DIR)["conversion"]
    if args.conversion not in conversions:
        parser.error(f"unknown conversion {args.conversion!r}")
    source, *_ = Fetcher().fetch_source(conversions[args.conversion]["source"])
    convert(source, args.output_dir.resolve())


if __name__ == "__main__":
    main()

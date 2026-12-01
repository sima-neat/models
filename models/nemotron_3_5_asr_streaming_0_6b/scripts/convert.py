"""Bundle the pinned Nemotron 3.5 ASR Streaming checkpoint, its processor files and its log-mel filters for surgery.py.

The bundle keeps every upstream tensor and file unchanged, so the conversion exports no ONNX: surgery.py restores
the checkpoint at compile time, rewrites the model in PyTorch and exports it there. The mel filters and the
analysis window are computed here because the upstream feature extractor builds its filters with librosa, which the
Model Compiler environment lacks.
"""

import argparse
from pathlib import Path

from model_registry.conversion import conversion_outputs
from model_registry.fetch import Fetcher
from model_registry.model import load_and_validate_model

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "model.safetensors"
# The processor and model files transformers reads beside the checkpoint. surgery.py restores them as files.
ASSETS = (
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
SOURCE = ("file_set", CHECKPOINT, sorted([CHECKPOINT, *ASSETS]))


def validate_source(source):
    declared = (
        source.get("type"),
        source.get("entrypoint"),
        sorted(item.get("path") for item in source.get("files", [])),
    )
    if declared != SOURCE:
        raise ValueError(f"Expected the Hugging Face file set {SOURCE}, model.yaml declares {declared}")


def frontend_arrays(directory):
    """The mel filters and the analysis window of the upstream feature extractor, as float32 tensors."""
    import torch
    from transformers import AutoProcessor

    extractor = AutoProcessor.from_pretrained(directory, local_files_only=True).feature_extractor
    return {
        "mel_filters": extractor.mel_filters.to(torch.float32),
        # The extractor builds this window inside its STFT call and keeps no copy of it.
        "window": torch.hann_window(extractor.win_length, periodic=False, dtype=torch.float32),
    }


def validate_bundle(path, source, frontend):
    """Require the saved bundle to hold every source tensor, every asset and the frontend arrays unchanged."""
    import torch
    from safetensors import safe_open

    bundle = torch.load(path, map_location="cpu", weights_only=True)
    with safe_open(source, framework="pt") as tensors:
        if set(bundle["state_dict"]) != set(tensors.keys()):
            raise ValueError(f"{path.name} does not hold the tensor names of {source.name}")
        for name, value in bundle["state_dict"].items():
            expected = tensors.get_tensor(name)
            if value.dtype != expected.dtype or not torch.equal(value, expected):
                raise ValueError(f"{path.name} changed the tensor {name}")
    for name in ASSETS:
        if bundle["assets"].get(name) != (source.parent / name).read_bytes().decode("utf-8"):
            raise ValueError(f"{path.name} changed the asset {name}")
    if set(bundle["assets"]) != set(ASSETS) or set(bundle["frontend"]) != set(frontend):
        raise ValueError(f"{path.name} holds assets {sorted(bundle['assets'])} and arrays {sorted(bundle['frontend'])}")
    for name, value in frontend.items():
        saved = bundle["frontend"][name]
        if saved.dtype != torch.float32 or not torch.equal(saved, value) or not torch.isfinite(saved).all():
            raise ValueError(f"{path.name} changed the frontend array {name}")
    return len(bundle["state_dict"])


def convert(source, output_dir):
    import torch
    from safetensors.torch import load_file

    output_dir.mkdir(parents=True, exist_ok=False)
    (filename,) = conversion_outputs(MODEL_DIR)
    output = output_dir / filename
    assets = {name: (source.parent / name).read_bytes().decode("utf-8") for name in ASSETS}
    frontend = frontend_arrays(source.parent)
    torch.save({"state_dict": load_file(source), "assets": assets, "frontend": frontend}, output)

    tensors = validate_bundle(output, source, frontend)
    print(
        f"Bundle check passed: {tensors} tensors, {len(ASSETS)} processor files and the log-mel filters and window "
        f"match the pinned checkpoint: {output}"
    )
    return output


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

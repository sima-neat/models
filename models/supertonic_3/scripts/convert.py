"""Rewrite Supertone's vector estimator and vocoder ONNX with surgery.py, and check each derived graph against
the official graph in ONNX Runtime."""

import argparse
import shutil
import tempfile
from pathlib import Path

from model_registry.conversion import conversion_outputs
from model_registry.fetch import Fetcher
from model_registry.model import load_and_validate_model
from surgery import DENOISING_STEPS, prepare_model, validate_against_source, validate_vocoder_against_source

MODEL_DIR = Path(__file__).resolve().parents[1]

SOURCE = ("file_set", "onnx/vector_estimator.onnx", ["onnx/vector_estimator.onnx", "onnx/vocoder.onnx"])


def validate_source(source):
    declared = (source.get("type"), source.get("entrypoint"), [item.get("path") for item in source.get("files", [])])
    if declared != SOURCE:
        raise ValueError(f"Expected the Hugging Face file set {SOURCE}, model.yaml declares {declared}")


def official_graphs(entrypoint):
    """Supertone's vector estimator and vocoder, in the source file set the entrypoint belongs to."""
    source_root = entrypoint.parents[len(Path(SOURCE[1]).parts) - 1]
    return tuple(source_root / path for path in SOURCE[2])


def convert(source, output_dir):
    output_dir.mkdir(parents=True, exist_ok=False)
    # The vector estimator, the vocoder, and the runtime data the compile verifies with and the package ships.
    output_files = [output_dir / name for name in conversion_outputs(MODEL_DIR)]
    official_estimator, official_vocoder = official_graphs(source)
    with tempfile.TemporaryDirectory(prefix="supertonic_3-") as temporary:
        derived_files = prepare_model((official_estimator, official_vocoder), Path(temporary) / "surgery")
        estimator, vocoder, runtime_data = derived_files
        estimator_check = validate_against_source(official_estimator, estimator, runtime_data, DENOISING_STEPS)
        vocoder_check = validate_vocoder_against_source(official_vocoder, vocoder)
        for derived_file, output_file in zip(derived_files, output_files, strict=True):
            shutil.move(derived_file, output_file)
    print(
        "Seeded ONNX Runtime check against the official graphs passed "
        f"(vector estimator max abs {estimator_check['worst']['max_absolute_error']:.1e}, "
        f"vocoder max abs {vocoder_check['max_absolute_error']:.1e}): {output_files[0]}"
    )
    return output_files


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

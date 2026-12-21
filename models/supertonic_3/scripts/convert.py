"""Rewrite Supertone's vector estimator and vocoder ONNX with surgery.py, and check each derived graph against
the official graph in ONNX Runtime.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this
script in it with --conversion default:

    scripts/run_model_conversion.sh models/supertonic_3 default build/supertonic_3/onnx

It writes vector_estimator.onnx, vocoder.onnx and supertonic_runtime_data.npz under build/supertonic_3/onnx and
prints

    Seeded ONNX Runtime check against the official graphs passed (vector estimator max abs <error>, vocoder max abs
    <error>): .../build/supertonic_3/onnx/vector_estimator.onnx
"""

import shutil
import tempfile
from pathlib import Path

from model_registry.model import conversion_outputs
from model_utils.convert import fetch_source, parse_arguments
from surgery import DENOISING_STEPS, prepare_model
from utils.convert_helpers import compare_estimator, compare_vocoder

MODEL_DIR = Path(__file__).resolve().parents[1]

SOURCE = ("file_set", "onnx/vector_estimator.onnx", ["onnx/vector_estimator.onnx", "onnx/vocoder.onnx"])

SEED = 1101
# Natural (latent, text) lengths and steps at which the derived vector estimator must reproduce Supertone's own.
ESTIMATOR_LENGTHS = ((1, 1), (24, 18), (160, 128), (192, 192))
ESTIMATOR_STEPS = (0, 3, 7)
# The derived graph measured at most 1.7e-5 max abs and 1.3e-6 relative L2 from the source graph.
ESTIMATOR_TOLERANCE = {"max_absolute_error": 1e-4, "relative_l2": 1e-5, "min_cosine_similarity": 0.9999999}
# Natural latent length at which the derived vocoder must reproduce Supertone's own.
VOCODER_LENGTH = 160
VOCODER_TOLERANCE = {"max_absolute_error": 3e-5, "relative_l2": 1e-5, "min_cosine_similarity": 0.999999999}


def convert(source, output_dir):
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    official_files = official_graphs(source)
    # The vector estimator, the vocoder, and the runtime data the compile verifies with and the package ships.
    output_files = [output_dir / name for name in conversion_outputs(MODEL_DIR)]

    with tempfile.TemporaryDirectory(prefix="supertonic_3-") as temporary:
        derived_files = prepare_model(official_files, Path(temporary) / "surgery")
        estimator_error, vocoder_error = compare_outputs(official_files, derived_files)

        output_dir.mkdir(parents=True)
        for derived_file, output_file in zip(derived_files, output_files, strict=True):
            shutil.move(derived_file, output_file)

    print(
        "Seeded ONNX Runtime check against the official graphs passed "
        f"(vector estimator max abs {estimator_error:.1e}, vocoder max abs {vocoder_error:.1e}): {output_files[0]}"
    )


def validate_source(source):
    declared = (source.get("type"), source.get("entrypoint"), [item.get("path") for item in source.get("files", [])])
    if declared != SOURCE:
        raise ValueError(f"Expected the Hugging Face file set {SOURCE}, model.yaml declares {declared}")


def official_graphs(entrypoint):
    """Supertone's vector estimator and vocoder, in the source file set the entrypoint belongs to."""
    source_root = entrypoint.parents[len(Path(SOURCE[1]).parts) - 1]
    return tuple(source_root / path for path in SOURCE[2])


def compare_outputs(official_files, derived_files):
    """Compare each derived graph with Supertone's official graph on seeded inputs.

    Raises when they differ by more than the tolerances, and returns each graph's largest absolute error.
    """
    official_estimator, official_vocoder = official_files
    estimator, vocoder, runtime_data = derived_files

    estimator_error = compare_estimator(
        official_estimator,
        estimator,
        runtime_data,
        lengths=ESTIMATOR_LENGTHS,
        steps=ESTIMATOR_STEPS,
        total_steps=DENOISING_STEPS,
        seed=SEED,
        tolerance=ESTIMATOR_TOLERANCE,
    )
    vocoder_error = compare_vocoder(
        official_vocoder, vocoder, length=VOCODER_LENGTH, seed=SEED, tolerance=VOCODER_TOLERANCE
    )

    return estimator_error["max_absolute_error"], vocoder_error["max_absolute_error"]


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()

"""Convert MediaPipe's BlazePose GHUM Heavy TFLite to ONNX with tf2onnx, replace its channel Pads with
surgery.py, and check the export against the TFLite and the rewritten graph against the export."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath

from model_registry.dependencies import onnx_opset_version
from model_registry.model import conversion_outputs
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import validate_export
from surgery import INPUT, INPUT_SHAPE, OUTPUT_SHAPES, prepare_model
from utils.convert_helpers import compare_with_export, compare_with_tflite, name_constants

MODEL_DIR = Path(__file__).resolve().parents[1]

TFLITE = "pose_landmark_heavy.tflite"
SEEDS = range(123, 133)
# Largest ONNX-against-TFLite difference per output, at least three times what these seeds measured at the
# manifest's opset: 0.012 px, 7.2e-8, 0.018, 0.0024 and 2.7e-5 m.
TOLERANCES = {"Identity": 0.04, "Identity_1": 1e-5, "Identity_2": 0.07, "Identity_3": 0.01, "Identity_4": 1e-4}
# The channel Pad rewrite computes the same tensor, so it may move an output only by rounding.
REWRITE_TOLERANCE = 1e-5


def convert(source, output_dir):
    output_dir.mkdir(parents=True, exist_ok=False)
    (filename,) = conversion_outputs(MODEL_DIR)
    output = output_dir / filename
    with tempfile.TemporaryDirectory(prefix="blazepose_ghum_heavy-") as temporary:
        export = Path(temporary) / "export.onnx"
        export_model(source, export)
        prepared = prepare_model(export, Path(temporary) / "graphs")
        errors, rewrite_error = compare_outputs(source, export, prepared)
        shutil.move(prepared, output)
    print(
        f"TFLite/ONNX check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, largest errors {errors}, "
        f"and the rewritten graph matched the export, largest error {rewrite_error:.2g}: {output}"
    )
    return output


def validate_source(source):
    declared = (source.get("type"), PurePosixPath(str(source.get("uri", ""))).name)
    if declared != ("file", TFLITE):
        raise ValueError(f"Expected the TFLite file {TFLITE}, model.yaml declares {declared}")


def export_model(source, export):
    """Export the TFLite to ONNX with tf2onnx at the manifest's opset, and check its interface."""
    converter = [sys.executable, "-m", "tf2onnx.convert", "--opset", str(onnx_opset_version())]
    subprocess.run([*converter, "--tflite", str(source), "--output", str(export)], check=True)
    name_constants(export)
    validate_export(export, {INPUT: INPUT_SHAPE}, OUTPUT_SHAPES)


def compare_outputs(source, export, prepared):
    """Require the export to match the TFLite and the rewritten graph to match the export, and return the largest
    differences."""
    errors = compare_with_tflite(source, export, seeds=SEEDS, tolerances=TOLERANCES)
    rewrite_error = compare_with_export(export, prepared, seeds=SEEDS, tolerance=REWRITE_TOLERANCE)
    return errors, rewrite_error


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()

"""Convert MediaPipe's BlazePose GHUM Heavy TFLite to ONNX with tf2onnx, check it against TFLite, and cut it to its
landmark outputs with surgery.py."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
import onnx
from model_registry.dependencies import onnx_opset_version, require_onnx_opset_version
from model_registry.fetch import Fetcher
from model_registry.model import conversion_outputs, load_and_validate_model
from surgery import INPUT, INPUT_SHAPE, SOURCE_OUTPUT_SHAPES, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]

TFLITE = "pose_landmark_heavy.tflite"
# The tf2onnx export's interface, before surgery.py keeps three of its five outputs.
INTERFACE = {INPUT: INPUT_SHAPE, **SOURCE_OUTPUT_SHAPES}
EXPORT_OUTPUTS = list(SOURCE_OUTPUT_SHAPES)
# Largest ONNX-against-TFLite difference per output, at least three times what seeds 123-132 measured at the
# manifest's opset: 0.012 px, 3e-8, 0.015, 0.002 and 2.7e-5 m.
TOLERANCE = {"Identity": 0.04, "Identity_1": 1e-5, "Identity_2": 0.07, "Identity_3": 0.01, "Identity_4": 1e-4}
SEEDS = range(123, 133)


def validate_source(source):
    declared = (source.get("type"), PurePosixPath(str(source.get("uri", ""))).name)
    if declared != ("file", TFLITE):
        raise ValueError(f"Expected the TFLite file {TFLITE}, model.yaml declares {declared}")


def validate_export(path):
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)
    values = [*model.graph.input, *model.graph.output]
    if [value.name for value in values] != list(INTERFACE):
        raise ValueError(f"Expected input {INPUT} and outputs {', '.join(EXPORT_OUTPUTS)}")
    for value in values:
        tensor = value.type.tensor_type
        shape = [d.dim_value for d in tensor.shape.dim]
        if tensor.elem_type != onnx.TensorProto.FLOAT or shape != INTERFACE[value.name]:
            raise ValueError(f"Unexpected dtype or shape for {value.name}")
    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("This conversion workflow requires one self-contained ONNX file")


def name_constants(path):
    """Name the initializers in order of first use and clear the doc strings, which hold the source's path, so a
    repeated conversion writes the same bytes; tf2onnx numbers its folded constants differently on each run."""
    model = onnx.load(path)
    model.doc_string = model.graph.doc_string = ""
    initializers = {value.name: value for value in model.graph.initializer}
    names = {}
    for node in model.graph.node:
        for index, name in enumerate(node.input):
            if name in initializers:
                node.input[index] = names.setdefault(name, f"constant_{len(names)}")
    if len(names) != len(initializers):
        raise ValueError(f"{len(initializers) - len(names)} initializers are not node inputs")
    for name, value in initializers.items():
        value.name = names[name]
    model.graph.initializer.sort(key=lambda value: int(value.name.removeprefix("constant_")))
    onnx.save(model, path)


def compare_outputs(expected, actual):
    """Return each output's largest ONNX-against-TFLite difference, raising beyond its tolerance."""
    errors = {}
    for name in EXPORT_OUTPUTS:
        if name not in expected or name not in actual:
            raise ValueError(f"Missing output {name}")
        np.testing.assert_allclose(actual[name], expected[name], rtol=0, atol=TOLERANCE[name], err_msg=name)
        errors[name] = float(np.max(np.abs(actual[name] - expected[name])))
    return errors


def export_tflite(source, export):
    """Export the TFLite to ONNX with tf2onnx at the manifest's opset, name its constants, and check its interface."""
    converter = [sys.executable, "-m", "tf2onnx.convert", "--opset", str(onnx_opset_version())]
    subprocess.run([*converter, "--tflite", str(source), "--output", str(export)], check=True)
    name_constants(export)
    validate_export(export)


def compare_with_tflite(source, export):
    """Run the TFLite and the export on seeded random crops, and return each output's largest difference."""
    import onnxruntime as ort
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(source))
    interpreter.allocate_tensors()
    (image,) = interpreter.get_input_details()
    session = ort.InferenceSession(str(export), providers=["CPUExecutionProvider"])
    errors = dict.fromkeys(EXPORT_OUTPUTS, 0.0)
    for seed in SEEDS:
        sample = np.random.RandomState(seed).uniform(0, 1, INTERFACE[INPUT]).astype(np.float32)
        interpreter.set_tensor(image["index"], sample)
        interpreter.invoke()
        expected = {item["name"]: interpreter.get_tensor(item["index"]) for item in interpreter.get_output_details()}
        actual = dict(zip(EXPORT_OUTPUTS, session.run(EXPORT_OUTPUTS, {INPUT: sample}), strict=True))
        for name, error in compare_outputs(expected, actual).items():
            errors[name] = max(errors[name], error)
    return errors


def convert(source, output_dir):
    output_dir.mkdir(parents=True, exist_ok=False)
    (filename,) = conversion_outputs(MODEL_DIR)
    output = output_dir / filename
    with tempfile.TemporaryDirectory(prefix="blazepose_ghum_heavy-") as temporary:
        export = Path(temporary) / "export.onnx"
        export_tflite(source, export)
        errors = compare_with_tflite(source, export)
        # prepare_model checks the cut graph against this export, which matched the TFLite above.
        cut_graph = prepare_model(export, Path(temporary) / "graphs")
        shutil.move(cut_graph, output)
    print(
        f"TFLite/ONNX check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, largest errors {errors}, "
        f"and the cut graph with the CPU sigmoid matched the export: {output}"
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

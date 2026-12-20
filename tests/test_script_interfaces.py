"""Public entry points shared by ONNX recipes. Review decides which operations each model needs."""

import ast
from pathlib import Path

from model_registry.model import load_model

MODELS = Path(__file__).resolve().parents[1] / "models"
REQUIRED = {
    "convert.py": {"validate_source", "convert", "main"},
    "surgery.py": {"prepare_model"},
    "compile.py": {"compile_model", "main"},
    "accuracy.py": {"main"},
    "performance.py": {"main"},
    "baseline_accuracy.py": {"main"},
}
ALTERNATIVES = {
    "calibration.py": {"prepare_calibration_data", "preprocess_image", "fidelity_samples"},
    "quantize.py": {"quantization_config", "apply_mixed_precision"},
}


def test_onnx_script_entry_points() -> None:
    for manifest in sorted(MODELS.glob("*/model.yaml")):
        model = load_model(manifest.parent)
        if model["components"][0]["interface"]["format"] != "onnx":
            continue
        if "accuracy" in model:
            baseline = manifest.parent / "scripts" / "baseline_accuracy.py"
            assert baseline.is_file(), f"{manifest.parent.name} declares accuracy and needs {baseline}"
        for script in sorted((manifest.parent / "scripts").glob("*.py")):
            if script.name not in REQUIRED and script.name not in ALTERNATIVES:
                continue
            tree = ast.parse(script.read_bytes(), filename=str(script))
            names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
            if script.name in ALTERNATIVES:
                options = ALTERNATIVES[script.name]
                assert names & options, f"{script} needs one of {sorted(options)}"
            else:
                missing = REQUIRED[script.name] - names
                assert not missing, f"{script} is missing {sorted(missing)}"

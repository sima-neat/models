"""Compile the ACT ALOHA transfer-cube policy, camera image and joint state to action chunk, as one MLA component."""

from __future__ import annotations

import math
import os
import shutil
import tempfile
from pathlib import Path

from afe.apis.defines import QuantizationParams, SkipCalibration, bfloat16_scheme, gen2_target
from afe.apis.loaded_net import load_model
from afe.ir.tensor_type import ScalarType
from afe.load.importers.general_importer import onnx_source
from model_registry.compile_script import (
    compiler_log_level,
    component_parameters,
    parse_arguments,
    read_mpk_manifest,
)
from surgery import INPUTS, OUTPUTS, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = MODEL_DIR.name
COMPONENT_ID = "model"
FLOAT32_BYTES = 4


def quantization(parameters: dict) -> QuantizationParams:
    """BF16 weights and activations need no calibrated ranges."""
    precision = parameters["precision"]
    if precision == "w16a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
        )
    raise ValueError(f"Unsupported precision {precision!r}; expected w16a16")


def audit_mpk(archive: Path) -> None:
    """Require one MLA stage between input and output transforms, and the declared float32 interface."""
    names, manifest = read_mpk_manifest(archive)
    plugins = sorted(manifest["plugins"], key=lambda plugin: plugin["sequence"])
    processors = [str(plugin.get("processor", "")).upper() for plugin in plugins]
    if processors.count("MLA") != 1 or set(processors) - {"MLA", "EV74"}:
        raise RuntimeError(f"expected one MLA stage and EV74 transforms, found {processors}")
    if len([name for name in names if name.endswith(".elf")]) != 1 or any(".so" in name for name in names):
        raise RuntimeError(f"expected one ELF and no host library, found {names}")
    inputs = [(value["name"], value["size"]) for value in manifest["input_nodes"]]
    expected_inputs = [(name, math.prod(shape) * FLOAT32_BYTES) for name, shape in INPUTS.items()]
    if inputs != expected_inputs:
        raise RuntimeError(f"expected inputs {expected_inputs}, found {inputs}")
    outputs = [value["size"] for value in plugins[-1]["output_nodes"]]
    expected_outputs = [math.prod(shape) * FLOAT32_BYTES for shape in OUTPUTS.values()]
    if outputs != expected_outputs:
        raise RuntimeError(f"expected output bytes {expected_outputs}, found {outputs}")


def compile_model(source: Path, output_dir: Path, profile_id: str) -> Path:
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    name = f"{MODEL_ID}_{profile_id}"
    with tempfile.TemporaryDirectory(prefix=f"{MODEL_ID}-", dir=os.environ.get("RUNNER_TEMP")) as work:
        prepared = prepare_model(source, Path(work) / "prepared")
        importer = onnx_source(
            str(prepared),
            {key: tuple(shape) for key, shape in INPUTS.items()},
            {key: ScalarType.float32 for key in INPUTS},
            layout="NHWC",
        )
        compiled_dir = Path(work) / "compiled"
        try:
            quantized = load_model(importer, target=gen2_target).quantize(
                calibration_data=None, quantization_config=quantization(parameters), model_name=name,
                log_level=compiler_log_level(),
            )
            quantized.compile(output_path=str(compiled_dir), batch_size=1, log_level=compiler_log_level())
        except SystemExit as error:
            # The compiler can report a fatal error through SystemExit(0).
            raise RuntimeError(f"Model Compiler failed for {name}") from error
        built = compiled_dir / f"{name}_mpk.tar.gz"
        if sorted(compiled_dir.glob("*_mpk.tar.gz")) != [built]:
            raise RuntimeError(f"expected exactly {built}, found {sorted(compiled_dir.glob('*_mpk.tar.gz'))}")
        audit_mpk(built)
        component_dir = output_dir / COMPONENT_ID
        component_dir.mkdir(parents=True, exist_ok=False)
        return Path(shutil.copy2(built, component_dir / built.name))


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    archive = compile_model(arguments.model, arguments.output_dir, arguments.build_profile)
    print(f"Compiled {archive}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

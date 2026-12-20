#!/usr/bin/env python3
r"""Compile the converted DA3-Small single-view ONNX into one Modalix MPK with BF16 activations, per-channel INT8
weights and per-token dynamic quantization.

Run it from the repository root in a Model Compiler environment with this checkout's tools installed (step 5 of
docs/getting-started.md), on the ONNX the conversion wrote (step 4). The w8a16 build reads no calibration images.

    python models/depth_anything_3_small_1view_280x504/scripts/compile.py \
        --model build/depth_anything_3_small_1view_280x504/onnx/model.onnx \
        --build-profile w8a16 \
        --output-dir build/depth_anything_3_small_1view_280x504/w8a16

It writes

    build/depth_anything_3_small_1view_280x504/w8a16/model/depth_anything_3_small_1view_280x504_w8a16_mpk.tar.gz

inference.py reads the model folder as the package, and the benchmarks take the MPK as --mpk.
"""

from __future__ import annotations

import logging
import math
import shutil
from pathlib import Path

from afe.apis.defines import gen2_target
from afe.apis.loaded_net import load_model
from afe.ir.tensor_type import ScalarType
from afe.load.importers.general_importer import onnx_source
from model_registry.model import load_model as load_metadata
from model_utils.compile import (
    compiler_log_level,
    component_parameters,
    parse_arguments,
    read_mpk_manifest,
    temporary_build_dir,
)
from quantize import quantization_config
from surgery import INPUT_SHAPES

MODEL_DIR = Path(__file__).resolve().parents[1]
COMPONENT_ID = "model"


def compile_model(source: Path, output_dir: Path, profile_id: str) -> Path:
    """Quantize and compile the converted graph for one build profile and return its audited MPK."""
    metadata = load_metadata(MODEL_DIR)
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    if parameters["precision"] != "w8a16" or parameters["input_shape"] != INPUT_SHAPES["image"]:
        raise ValueError("expected W8A16 at the model's single-view input shape")

    component_dir = output_dir / COMPONENT_ID
    component_dir.mkdir(parents=True, exist_ok=False)
    importer = onnx_source(str(source), {"image": tuple(INPUT_SHAPES["image"])}, {"image": ScalarType.float32})
    name = f"{metadata['id']}_{profile_id}"
    with temporary_build_dir() as build_dir:
        try:
            quantized = load_model(importer, target=gen2_target).quantize(
                calibration_data=None,
                quantization_config=quantization_config(parameters),
                model_name=name,
                log_level=compiler_log_level(),
            )
            quantized.compile(
                output_path=str(build_dir),
                layer_norm_use_fp32_intermediates=True,
                log_level=compiler_log_level(),
            )
        except SystemExit as error:
            # The compiler can report a fatal error through SystemExit(0).
            raise RuntimeError(f"Model Compiler failed for {name}") from error

        # Only the expected name is accepted, and only an audited archive reaches the component directory.
        archives = sorted(build_dir.glob("*_mpk.tar.gz"))
        compiled = build_dir / f"{name}_mpk.tar.gz"
        if archives != [compiled]:
            raise RuntimeError(f"expected exactly {compiled.name}, found {[archive.name for archive in archives]}")
        audit_mpk(compiled)
        archive = component_dir / compiled.name
        shutil.copyfile(compiled, archive)

    return archive


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)

    (model,) = arguments.models
    archive = compile_model(model, arguments.output_dir, arguments.build_profile)
    print(f"Compiled MPK: {archive}", flush=True)

    return 0


def audit_mpk(archive: Path) -> None:
    """Require one MLA segment, no host-compute library, and both full-resolution output maps."""
    names, manifest = read_mpk_manifest(archive)
    plugins = sorted(manifest["plugins"], key=lambda plugin: plugin["sequence"])
    processors = [str(plugin.get("processor", "")).upper() for plugin in plugins]
    if processors.count("MLA") != 1 or set(processors) - {"MLA", "EV74"}:
        raise RuntimeError(f"expected one MLA segment and I/O transforms, found {processors}")
    if len([name for name in names if name.endswith(".elf")]) != 1 or any(".so" in name for name in names):
        raise RuntimeError("expected one ELF without host-compute libraries")
    expected_input = math.prod(INPUT_SHAPES["image"]) * 4
    if [(value["name"], value["size"]) for value in manifest["input_nodes"]] != [("image", expected_input)]:
        raise RuntimeError("unexpected MPK image input")
    output_size = expected_input // 3
    if [value["size"] for value in plugins[-1]["output_nodes"]] != [output_size, output_size]:
        raise RuntimeError("expected two float32 output maps")


if __name__ == "__main__":
    raise SystemExit(main())

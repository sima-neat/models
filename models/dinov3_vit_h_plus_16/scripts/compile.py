#!/usr/bin/env python3
r"""Compile the converted DINOv3 ViT-H+/16 graph, which surgery.py rebuilt from timm's weights, into a Modalix MPK and
measure its numerical fidelity.

The graph takes one 224x224 image and returns the class embedding and the patch embeddings. Run it from the repository
root in a Model Compiler environment with this checkout installed (step 5 of docs/getting-started.md), on the ONNX that
step 4 converts. Every build keeps BF16 activations, which need no calibration, so no build takes --dataset. $fidelity
is the imagenet-2012 cal archive (dataset-registry resolve imagenet-2012 --variant cal, as in step 3), or a directory
with at least 55 .jpeg images under cal2012/. Fidelity compares the quantized graph with the converted ONNX, run in ONNX
Runtime, on images 51 to 55 of a seed-42 shuffle of cal2012/.

    python models/dinov3_vit_h_plus_16/scripts/compile.py \
        --model build/dinov3_vit_h_plus_16/onnx/model.onnx \
        --build-profile w16a16 \
        --fidelity-dataset "$fidelity" \
        --output-dir build/dinov3_vit_h_plus_16/w16a16

It writes these files under build/dinov3_vit_h_plus_16/w16a16:

    fidelity.json                                  the fidelity report, written before the compile
    model/dinov3_vit_h_plus_16_w16a16_mpk.tar.gz   the audited MPK

Pass the model folder to inference.py as the model package, and its MPK to the benchmarks as --mpk. w8a16 takes the same
datasets. A failed compile leaves fidelity.json without model/. The script stops when the output directory already
exists, so give each build its own --output-dir.
"""

from __future__ import annotations

import math
import os
import shutil
from pathlib import Path

from afe.apis.defines import gen2_target
from afe.apis.loaded_net import load_model
from afe.load.importers.general_importer import onnx_source
from calibration import fidelity_samples
from model_utils.compile import (
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    read_mpk_manifest,
    temporary_build_dir,
)
from model_utils.fidelity import compare_with_onnx, write_fidelity_report
from quantize import quantization_config
from surgery import INPUTS, OUTPUTS

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = MODEL_DIR.name
COMPONENT_ID = "model"
# What numerical fidelity compares the quantized graph with.
REFERENCE = "the converted graph, surgery.py's rebuilt DINOv3 (ONNX Runtime)"
(INPUT_NAME,) = INPUTS


def compile_model(source: Path, output_dir: Path, profile_id: str, fidelity_dataset: Path) -> Path:
    """Quantize the converted graph for one build profile, measure its fidelity, compile it and return the audited
    MPK."""
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    config = quantization_config(parameters)

    shapes = {name: tuple(shape) for name, shape in INPUTS.items()}
    importer = onnx_source(str(source), shape_dict=shapes, layout="NCHW", flexible_batch_size=True)
    loaded = load_model(importer, target=gen2_target)
    try:
        # BF16 activations take no calibration data.
        quantized = loaded.quantize(
            calibration_data=None,
            quantization_config=config,
            model_name=f"{MODEL_ID}_{profile_id}",
            log_level=compiler_log_level(),
        )
    except SystemExit as error:
        # AFE reports a failed quantization or compile by raising SystemExit, which would exit with status 0.
        raise RuntimeError(f"Model Compiler failed to quantize {MODEL_ID} {profile_id}") from error

    # Before the MLA compile, so a broken quantization shows early.
    compared = compare_with_onnx(source, quantized, fidelity_samples(fidelity_dataset), INPUT_NAME, list(OUTPUTS))
    output_dir.mkdir(parents=True, exist_ok=False)
    write_fidelity_report(MODEL_DIR, profile_id, compared, output_dir, reference=REFERENCE)

    # The compiler verifies the compiled model in its MLA simulator. With several threads the simulator ended in a
    # segmentation fault on the w16a16 build, which failed the compile; with one thread it completed.
    os.environ["SIMA_MLA_SIM_PARALLEL"] = "1"
    with temporary_build_dir() as build_dir:
        try:
            quantized.compile(
                output_path=str(build_dir),
                log_level=compiler_log_level(),
                # Not the compiler's default (False); no build of this recipe was measured without it.
                layer_norm_use_fp32_intermediates=True,
            )
        except SystemExit as error:
            raise RuntimeError(f"Model Compiler failed to compile {MODEL_ID}") from error

        # Only an audited archive reaches the component directory.
        compiled = find_one_mpk(build_dir)
        audit_mpk(compiled)
        component_dir = output_dir / COMPONENT_ID
        component_dir.mkdir()
        archive = component_dir / compiled.name
        shutil.copyfile(compiled, archive)

    return archive


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    (model,) = arguments.models
    archive = compile_model(model, arguments.output_dir, arguments.build_profile, arguments.fidelity_dataset)
    print(f"Compiled MPK: {archive}", flush=True)
    return 0


def audit_mpk(archive: Path) -> None:
    """Require one MLA plugin, no CPU plugins and the image input."""
    names, manifest = read_mpk_manifest(archive)
    elfs = [name for name in names if name.endswith(".elf")]
    shared_objects = [name for name in names if name.endswith(".so") or ".so." in name]
    plugins = manifest.get("plugins", [])
    mla_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() == "MLA"]
    host_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() in {"A65", "APU", "CPU"}]
    if len(elfs) != 1 or len(mla_plugins) != 1 or shared_objects or host_plugins:
        raise RuntimeError(
            f"invalid MPK: MLA={len(mla_plugins)}, ELF={len(elfs)}, host={len(host_plugins)}, "
            f"shared_objects={shared_objects}"
        )
    public_inputs = {node.get("name"): node.get("size") for node in manifest.get("input_nodes", [])}
    expected = {name: math.prod(shape) * 4 for name, shape in INPUTS.items()}
    if public_inputs != expected:
        raise RuntimeError(f"MPK input interface mismatch: {public_inputs}")


if __name__ == "__main__":
    raise SystemExit(main())

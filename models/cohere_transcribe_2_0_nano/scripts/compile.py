"""Compile the converted Cohere Transcribe 2.0 Nano encoder with BF16 activations and INT8 weights, and
quantize the decoder step to INT8 for the CPU.

Pass one --model per conversion output. The package ships the tokenizer, processor configuration, frontend
arrays and runtime configuration unchanged alongside the encoder and decoder.
"""

from __future__ import annotations

import gc
import json
import logging
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from afe.apis.defines import QuantizationParams, SkipCalibration, bfloat16_scheme, gen2_target, quantization_scheme
from afe.apis.loaded_net import load_model
from afe.load.importers.general_importer import onnx_source
from model_registry.compile_script import (
    compiler_log_level,
    component_parameters,
    parse_arguments,
    read_mpk_manifest,
)
from model_registry.fetch import sha256_file
from model_registry.model import conversion_outputs
from surgery import COMPONENT_ID, GRAPHS, INPUTS, RUNTIME_CONFIG_FILE
from surgery import RUNTIME_FILES as SURGERY_RUNTIME_FILES

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "cohere_transcribe_2_0_nano"
DECODER_FILE = "decoder_cpu_int8.onnx"
NOTICE_FILE = "NOTICE.txt"
# The attribution the package carries. The license text itself ships as the pinned `license` resource.
NOTICE = """Cohere Transcribe 2.0 Nano
Original model: Cohere Labs
License: Apache-2.0 (https://www.apache.org/licenses/LICENSE-2.0)

This package rewrites the encoder graph to end with the decoder's cross-attention keys and values, and quantizes
the encoder and decoder weights.
"""
RUNTIME_FILES = (DECODER_FILE, *SURGERY_RUNTIME_FILES, NOTICE_FILE)
# The stages the compiler adds around the MLA segment of a BF16 build: one cast from FP32 to BF16 for each
# input, one cast back for the output, and a pass-through that publishes an output.
HOST_KERNELS = {"cast_transform", "pass_through"}


def _quantization(precision: str) -> QuantizationParams:
    """The compiler's activation and weight formats. BF16 activations need no measured ranges, so the build
    takes no calibration data."""
    if precision == "w8a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            # Each token's activations get their own INT8 scale before an INT8-weight operation.
            per_token_quant=True,
        )
    raise ValueError(f"unsupported precision: {precision}")


def quantize_cpu_graph(source: Path, destination: Path) -> None:
    """Quantize one CPU graph's weights to INT8, with activations quantized as it runs."""
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        # Dynamic quantization needs each MatMul weight as an initializer. ONNX Runtime's basic optimizations
        # fold the Transpose and Reshape the export leaves in front of them.
        folded = Path(directory) / "folded.onnx"
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.optimized_model_filepath = str(folded)
        ort.InferenceSession(str(source), options, providers=["CPUExecutionProvider"])
        quantize_dynamic(
            folded,
            destination,
            per_channel=True,
            weight_type=QuantType.QInt8,
            # The token embedding is also the output projection, so both its Gather and its MatMul quantize.
            op_types_to_quantize=["Gather", "MatMul"],
        )
    onnx.checker.check_model(str(destination))


def _compile_encoder(graph: Path, build_dir: Path, name: str, quantization: QuantizationParams) -> Path:
    try:
        loaded = load_model(onnx_source(str(graph), layout="NCHW", flexible_batch_size=False), target=gen2_target)
        quantized = loaded.quantize(
            calibration_data=None, quantization_config=quantization, model_name=name, log_level=compiler_log_level()
        )
        # The compile reads only the quantized model, so the imported FP32 model is freed before it starts.
        del loaded
        gc.collect()
        quantized.compile(output_path=str(build_dir), batch_size=1, log_level=compiler_log_level(), preserve=False)
    except SystemExit as error:
        # AFE reports a failed quantization or compilation by raising SystemExit(), which exits with code 0.
        raise RuntimeError("the encoder build stopped in AFE; the AFE log above names the cause") from error
    archives = sorted(build_dir.rglob("*_mpk.tar.gz"))
    if len(archives) != 1:
        raise RuntimeError(f"expected one encoder MPK, found {len(archives)}")
    return archives[0]


def audit_mpk(archive: Path, runtime_config: dict[str, Any]) -> None:
    """Require the whole encoder on one MLA segment, the host stages of a BF16 build and no other, and the FP32
    interface runtime_config.json declares."""
    names, manifest = read_mpk_manifest(archive)
    elfs = [name for name in names if name.endswith(".elf")]
    shared_objects = [name for name in names if name.endswith(".so") or ".so." in name]
    plugins = sorted(manifest.get("plugins", []), key=lambda item: item.get("sequence", 0))
    processors = [str(plugin.get("processor", "")).upper() for plugin in plugins]
    if len(elfs) != 1 or processors.count("MLA") != 1 or shared_objects or {"A65", "APU"} & set(processors):
        raise RuntimeError(
            f"invalid MPK: {len(elfs)} ELF(s), plugins run on {processors}, shared_objects={shared_objects}"
        )

    host = [plugin.get("config_params", {}) for plugin in plugins if str(plugin.get("processor", "")).upper() != "MLA"]
    kernels = [str(stage.get("kernel", "")) for stage in host]
    casts = [stage.get("params", {}) for stage in host if stage.get("kernel") == "cast_transform"]
    to_bf16 = sum(cast.get("out_dtype") == "bfloat16" for cast in casts)
    from_bf16 = sum(cast.get("in_dtype") == "bfloat16" for cast in casts)
    if set(kernels) - HOST_KERNELS or (to_bf16, from_bf16) != (len(INPUTS), 1):
        raise RuntimeError(
            f"unexpected host stages {kernels}: {to_bf16} cast(s) to BF16 and {from_bf16} from BF16, "
            f"expected {len(INPUTS)} and 1"
        )

    inputs = {node.get("name"): node.get("size") for node in manifest.get("input_nodes", [])}
    expected = {item["name"]: math.prod(item["shape"]) * 4 for item in runtime_config["inputs"]}
    if inputs != expected:
        raise RuntimeError(f"MPK input interface {inputs}, expected {expected}")
    terminal = plugins[-1] if plugins else {}
    outputs = [node.get("size") for node in terminal.get("output_nodes", [])]
    expected_outputs = [math.prod(item["shape"]) * 4 for item in runtime_config["outputs"]]
    if outputs != expected_outputs:
        raise RuntimeError(f"MPK output interface {outputs}, expected {expected_outputs}")


def write_compile_outputs(output_dir: Path, archive: Path, profile_id: str) -> None:
    """Write compile-outputs.json, which records the MPK and each runtime file the package ships beside it."""
    manifest = {
        "model_id": MODEL_ID,
        "build_profile_id": profile_id,
        "compile_invocation_id": profile_id,
        "outputs": [
            {
                "component_id": COMPONENT_ID,
                "mpk_path": f"{COMPONENT_ID}/{archive.name}",
                "mpk_sha256": sha256_file(archive)[0],
            }
        ],
        "runtime_files": [
            {"path": f"{COMPONENT_ID}/{filename}", "sha256": sha256_file(archive.parent / filename)[0]}
            for filename in RUNTIME_FILES
        ],
    }
    (output_dir / "compile-outputs.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def compile_model(converted: dict[str, Path], output_dir: Path, profile_id: str) -> Path:
    """Compile the encoder and quantize the decoder from conversion outputs keyed by declared file name."""
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    quantization = _quantization(str(parameters["precision"]))
    name = f"{MODEL_ID}_{profile_id}"
    # Limit simulator memory on the compile runner.
    simulator_threads = os.environ.setdefault("SIMA_MLA_SIM_PARALLEL", "1")
    logging.info("MLA simulator threads: %s", simulator_threads)

    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    runtime_config = json.loads(converted[RUNTIME_CONFIG_FILE].read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix=f"{MODEL_ID}-", dir=os.environ.get("RUNNER_TEMP")) as temporary:
        decoder = Path(temporary) / DECODER_FILE
        quantize_cpu_graph(converted[GRAPHS["decoder"]], decoder)
        built = _compile_encoder(converted[GRAPHS[COMPONENT_ID]], Path(temporary) / "compiled", name, quantization)
        audit_mpk(built, runtime_config)

        component_dir = output_dir / COMPONENT_ID
        component_dir.mkdir(parents=True)
        archive = component_dir / built.name
        shutil.copyfile(built, archive)
        shutil.copyfile(decoder, component_dir / DECODER_FILE)
    for filename in SURGERY_RUNTIME_FILES:
        shutil.copyfile(converted[filename], component_dir / filename)
    (component_dir / NOTICE_FILE).write_text(NOTICE, encoding="utf-8")
    write_compile_outputs(output_dir, archive, profile_id)
    return archive


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)

    # A resolved path can point to a content-addressed file without its declared name.
    converted = dict(zip(conversion_outputs(MODEL_DIR), arguments.models, strict=True))
    archive = compile_model(converted, arguments.output_dir, arguments.build_profile)
    logging.info("Compiled MPK: %s", archive)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Compile the converted EfficientSAM ViT-T image encoder and prompt decoder into Modalix MPKs and measure fidelity.

See docs/getting-started.md for environment setup and compile commands, and "Prepare a local build for inference" in
docs/local-development.md to assemble the package.
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path
from typing import Any

import numpy as np
from afe.apis.defines import InputName, gen2_target
from afe.apis.loaded_net import load_model
from afe.core.utils import convert_data_generator_to_iterable
from afe.load.importers.general_importer import onnx_source
from calibration import calibration_names, fidelity_names, load_samples, prepare_calibration_data, to_afe_layout
from model_registry.model import load_model as load_metadata
from model_utils.compile import (
    audit_float32_single_mla_mpk,
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    run_in_subprocess,
    temporary_build_dir,
)
from model_utils.fidelity import write_fidelity_report
from quantize import quantization_config
from sima_utils.data.data_generator import DataGenerator
from surgery import COMPONENT_GRAPHS, COMPONENT_IDS
from utils.compile_helpers import (
    CALIBRATION_DATA,
    QUANTIZED_EMBEDDINGS,
    component_name,
    load_reference,
    save_outputs,
    save_reference,
    select_output,
)

MODEL_DIR = Path(__file__).resolve().parents[1]
(INPUT,) = COMPONENT_GRAPHS["image_encoder"]["inputs"]
(EMBEDDINGS,) = COMPONENT_GRAPHS["image_encoder"]["outputs"]
OUTPUTS = tuple(COMPONENT_GRAPHS["prompt_decoder"]["outputs"])
# The last kernel of each MPK, which hands the application float32 outputs: the encoder's converts its INT8 or BF16
# embeddings, and the decoder's passes on the outputs its earlier kernels converted.
OUTPUT_KERNELS = {
    "image_encoder": {"w8a8": "dequantization_transform", "w16a16": "cast_transform"},
    "prompt_decoder": {"w8a8": "pass_through", "w16a16": "pass_through"},
}


def compile_model(
    encoder_graph: Path,
    decoder_graph: Path,
    profile_id: str,
    calibration_dataset: Path | None,
    fidelity_dataset: Path,
    output_dir: Path,
) -> dict[str, Path]:
    """Compile the encoder, then the decoder, and return their audited MPKs."""
    parameters = {
        component_id: component_parameters(MODEL_DIR, profile_id, component_id) for component_id in COMPONENT_IDS
    }
    selection = load_metadata(MODEL_DIR)["numerical_fidelity"]["selection"]
    calibration = calibration_names(parameters, calibration_dataset, selection)
    evaluation = fidelity_names(fidelity_dataset, selection)

    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    with temporary_build_dir() as build_dir:
        run_in_subprocess(
            prepare_graphs,
            encoder_graph=encoder_graph,
            decoder_graph=decoder_graph,
            calibration_dataset=calibration_dataset,
            calibration_names=calibration,
            fidelity_dataset=fidelity_dataset,
            evaluation_names=evaluation,
            build_dir=build_dir,
        )
        run_in_subprocess(
            compile_encoder,
            graph=encoder_graph,
            build_dir=build_dir,
            profile_id=profile_id,
            parameters=parameters["image_encoder"],
        )
        run_in_subprocess(
            compile_decoder,
            graph=decoder_graph,
            build_dir=build_dir,
            profile_id=profile_id,
            parameters=parameters["prompt_decoder"],
            candidate=(
                f"AFE {parameters['image_encoder']['precision'].upper()} image encoder feeding the AFE "
                f"{parameters['prompt_decoder']['precision'].upper()} prompt decoder (JAX execute)"
            ),
        )

        return save_outputs(
            build_dir, output_dir, profile_id, {"image_encoder": encoder_graph, "prompt_decoder": decoder_graph}
        )


def prepare_graphs(
    encoder_graph: Path,
    decoder_graph: Path,
    calibration_dataset: Path,
    calibration_names: list[tuple[str, list[float]]],
    fidelity_dataset: Path,
    evaluation_names: list[tuple[str, list[float]]],
    build_dir: Path,
) -> None:
    """Save both components' calibration data and the converted graphs' fidelity reference before any quantization."""
    np.savez(
        build_dir / CALIBRATION_DATA, **prepare_calibration_data(calibration_dataset, calibration_names, encoder_graph)
    )
    save_reference(encoder_graph, decoder_graph, load_samples(fidelity_dataset, evaluation_names), build_dir)


def compile_encoder(graph: Path, build_dir: Path, profile_id: str, parameters: dict[str, Any]) -> None:
    """Compile the encoder, and save its quantized embeddings of the fidelity images for compile_decoder."""
    with np.load(build_dir / CALIBRATION_DATA) as saved:
        images = saved[INPUT]
    name = component_name(profile_id, "image_encoder")
    encoder = quantize_component(graph, name, "image_encoder", parameters, {INPUT: images})
    skip_simulator_check()
    compile_component(encoder, build_dir / name, "image_encoder", parameters["precision"])

    embeddings = []
    for image in load_reference(build_dir)[INPUT]:
        executed = encoder.execute(inputs={InputName(INPUT): to_afe_layout(image[None])}, use_jax=True)
        # Copied, because the compiler may reuse an output's storage on the next execute.
        embeddings.append(select_output([np.array(output) for output in executed], "image_encoder", EMBEDDINGS))
    np.savez(build_dir / QUANTIZED_EMBEDDINGS, embeddings=np.concatenate(embeddings))


def compile_decoder(graph: Path, build_dir: Path, profile_id: str, parameters: dict[str, Any], candidate: str) -> None:
    """Compile the decoder on the float32 encoder's embeddings, then run it on the quantized encoder's embeddings of
    the fidelity images and compare every output with the converted float32 graphs."""
    with np.load(build_dir / CALIBRATION_DATA) as saved:
        calibration = {name: saved[name] for name in COMPONENT_GRAPHS["prompt_decoder"]["inputs"]}
    name = component_name(profile_id, "prompt_decoder")
    decoder = quantize_component(graph, name, "prompt_decoder", parameters, calibration)
    compile_component(decoder, build_dir / name, "prompt_decoder", parameters["precision"])

    reference = load_reference(build_dir)
    with np.load(build_dir / QUANTIZED_EMBEDDINGS) as saved:
        quantized_embeddings = saved["embeddings"]
    compared = []
    for index, embeddings in enumerate(quantized_embeddings):
        inputs = {EMBEDDINGS: to_afe_layout(embeddings[None]), "points": reference["points"][index : index + 1]}
        executed = decoder.execute(inputs={InputName(tensor): value for tensor, value in inputs.items()}, use_jax=True)
        # Copied, because the compiler may reuse an output's storage on the next execute.
        decoded = [np.array(output) for output in executed]
        compared.append(
            {
                EMBEDDINGS: (reference[EMBEDDINGS][index : index + 1], embeddings[None]),
                **{
                    output: (reference[output][index : index + 1], select_output(decoded, "prompt_decoder", output))
                    for output in OUTPUTS
                },
            }
        )

    write_fidelity_report(
        MODEL_DIR,
        profile_id,
        compared,
        build_dir,
        reference="Converted float32 ONNX encoder and decoder (ONNX Runtime)",
        candidate=candidate,
    )


def quantize_component(
    graph: Path, name: str, component_id: str, parameters: dict[str, Any], calibration_inputs: dict[str, np.ndarray]
) -> Any:
    """Quantize one component on its calibration batches by input name."""
    shapes = COMPONENT_GRAPHS[component_id]["inputs"]
    importer = onnx_source(str(graph), shape_dict=shapes, layout="NCHW", flexible_batch_size=True)
    loaded = load_model(importer, target=gen2_target)
    batches = {InputName(tensor): calibration_inputs[tensor] for tensor in shapes}

    return loaded.quantize(
        calibration_data=convert_data_generator_to_iterable(DataGenerator(batches)),
        quantization_config=quantization_config(parameters),
        model_name=name,
        log_level=compiler_log_level(),
    )


def skip_simulator_check() -> None:
    """Compile without AFE's check that replays the generated MLA code in the MLA simulator.

    At 1024x1024 the encoder attends over 4096 tokens, and the simulator runs out of memory on the 32 GiB compile
    runner. The check only verifies the generated code and does not change it. performance.py checks the compiled
    encoder on a DevKit instead, through the mask the compiled models segment.
    """
    from afe.backends.mla.afe_to_n2a_compiler.n2a_compiler_operations import MLACompilerConfig
    from afe.core import compile_networks

    if getattr(compile_networks, "MLACompilerConfig", None) is not MLACompilerConfig:
        raise RuntimeError("this Model Compiler configures the MLA compile differently; revisit the simulator check")
    compile_networks.MLACompilerConfig = functools.partial(MLACompilerConfig, verify_mlc_files=False)


def compile_component(quantized: Any, build_dir: Path, component_id: str, precision: str) -> Path:
    build_dir.mkdir(parents=True, exist_ok=False)
    quantized.compile(
        output_path=str(build_dir),
        log_level=compiler_log_level(),
        # The option applies to every layer norm, and INT8 ones reject it.
        layer_norm_use_fp32_intermediates=precision == "w16a16",
    )

    archive = find_one_mpk(build_dir)
    graph = COMPONENT_GRAPHS[component_id]
    audit_float32_single_mla_mpk(
        archive, graph["inputs"], list(graph["outputs"].values()), output_kernel=OUTPUT_KERNELS[component_id][precision]
    )

    return archive


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    encoder_graph, decoder_graph = arguments.models
    archives = compile_model(
        encoder_graph,
        decoder_graph,
        arguments.build_profile,
        arguments.dataset,
        arguments.fidelity_dataset,
        arguments.output_dir,
    )

    for component_id, archive in archives.items():
        print(f"Compiled {component_id} MPK: {archive}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

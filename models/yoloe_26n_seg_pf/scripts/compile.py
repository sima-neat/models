#!/usr/bin/env python3
"""Compile YOLOE-26-seg-pf's converted graph into a Modalix MPK and measure its numerical fidelity.

See docs/getting-started.md for environment setup and compile commands, and "Prepare a local build for inference" in
docs/local-development.md to assemble the package.
"""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from afe.apis.defines import InputName, gen2_target
from afe.apis.loaded_net import load_model
from afe.load.importers.general_importer import onnx_source
from calibration import fidelity_samples, prepare_calibration_data
from model_registry.model import conversion_outputs
from model_utils.compile import (
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    temporary_build_dir,
)
from model_utils.fidelity import write_fidelity_report
from model_utils.onnx_graph import open_session
from quantize import COMPONENT_ID, apply_mixed_precision, quantization_config, require_mixed_precision
from utils.compile_helpers import annotated_precisions, audit_mpk, graph_shapes, paired_outputs, save_outputs

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = MODEL_DIR.name
# Its own level, because the Model Compiler can configure logging before main() does and hide INFO messages.
LOGGER = logging.getLogger(MODEL_ID)
LOGGER.setLevel(logging.INFO)


def compile_model(
    converted: dict[str, Path], output: Path, profile_id: str, dataset: Path | None, fidelity_dataset: Path
) -> Path:
    """Compile the converted graph, compare the quantized graph with it, and return compile-outputs.json.

    converted holds the conversion outputs keyed by declared name: the graph, then the vocabulary the package ships.
    """
    graph, vocabulary = converted.values()
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    if "calibration_samples" in parameters and dataset is None:
        raise ValueError(f"{profile_id} requires --dataset: a dataset-registry archive or an equivalent directory")

    # Checks the profile's bf16_regions. The converted graph stays unmarked.
    source = onnx.load(graph)
    marked = apply_mixed_precision(source, profile_id)
    marks = annotated_precisions(marked)
    inputs, outputs = graph_shapes(source)

    output.mkdir(parents=True, exist_ok=False)

    with temporary_build_dir() as build:
        compiled_graph = graph
        if marks:
            # The model compiles from a marked copy under its declared name, whatever the converted file is called.
            compiled_graph = build / "model.onnx"
            onnx.save(marked, compiled_graph)

        calibration_data = None
        if "calibration_samples" in parameters:
            feeds = prepare_calibration_data(dataset, int(parameters["calibration_samples"]))
            calibration_data = [{InputName(name): value for name, value in feed.items()} for feed in feeds]

        quantized = load_graph(compiled_graph).quantize(
            calibration_data=calibration_data,
            quantization_config=quantization_config(parameters),
            model_name=f"{MODEL_ID}_{profile_id}",
            log_level=compiler_log_level(),
        )
        if marks:
            require_mixed_precision(quantized, marks)

        precision = parameters["precision"].upper() + (" with BF16 heads" if marks else "")
        compared = compare_with_converted(graph, quantized, outputs, fidelity_samples(fidelity_dataset))
        write_fidelity_report(
            MODEL_DIR,
            profile_id,
            compared,
            output,
            reference="Converted FP32 ONNX (ONNX Runtime)",
            candidate=f"AFE {precision} graph (JAX execute)",
        )

        quantized.compile(output_path=str(build / "model"), log_level=compiler_log_level())
        archive = find_one_mpk(build / "model")
        audit_mpk(archive, inputs, outputs)

        return save_outputs(output, MODEL_ID, profile_id, archive, vocabulary)


def load_graph(graph: Path) -> Any:
    return load_model(onnx_source(str(graph), layout="NCHW", flexible_batch_size=False), target=gen2_target)


def compare_with_converted(
    graph: Path, quantized: Any, outputs: dict[str, list[int]], samples: list[np.ndarray]
) -> list[dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Run each HWC fidelity image through the converted graph and the quantized one and pair every output by name."""
    session = open_session(graph)
    compared = []
    for sample in samples:
        expected = session.run(list(outputs), {"images": sample.transpose(2, 0, 1)[None]})
        # The Model Compiler executes channels-last.
        executed = quantized.execute(inputs={InputName("images"): sample[None]}, use_jax=True)
        compared.append(paired_outputs(outputs, expected, executed))
        LOGGER.info("Compared %d of %d fidelity images", len(compared), len(samples))

    return compared


def main():
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO)

    # Keyed by declared name: a resolved path may be a content-addressed file without it.
    converted = dict(zip(conversion_outputs(MODEL_DIR), arguments.models, strict=True))
    manifest = compile_model(
        converted, arguments.output_dir, arguments.build_profile, arguments.dataset, arguments.fidelity_dataset
    )
    print(f"Compile outputs: {manifest}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

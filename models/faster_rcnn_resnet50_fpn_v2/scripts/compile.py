#!/usr/bin/env python3
"""Compile Faster R-CNN's backbone and box head into Modalix MPKs.

See docs/getting-started.md for environment setup and compile commands, and "Prepare a local build for inference" in
docs/local-development.md to assemble the package.
"""

from __future__ import annotations

import logging
from pathlib import Path

from afe.apis.defines import InputName
from afe.apis.loaded_net import load_model
from afe.core.utils import convert_data_generator_to_iterable
from afe.load.importers.general_importer import onnx_source
from calibration import check_calibration, prepare_calibration_data, region_grids
from model_utils.compile import (
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    run_in_subprocess,
    temporary_build_dir,
)
from model_utils.onnx_graph import open_session
from quantize import quantization_config
from sima_utils.data.data_generator import DataGenerator
from surgery import IMAGE, REGION_GRID
from utils.compile_helpers import COMPONENTS, audit_mpk, save_outputs

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "faster_rcnn_resnet50_fpn_v2"


def compile_model(backbone_graph, box_head_graph, profile, dataset, output_dir):
    """Compile each component in a separate process to release its memory before the next one starts."""
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    parameters = {name: component_parameters(MODEL_DIR, profile, name) for name in COMPONENTS}
    if dataset is None and any("calibration_samples" in values for values in parameters.values()):
        raise ValueError(f"{profile} requires --dataset")

    with temporary_build_dir() as work:
        run_in_subprocess(
            compile_backbone,
            graph=backbone_graph,
            name=f"{MODEL_ID}_{profile}_backbone",
            parameters=parameters["backbone"],
            dataset=dataset,
            build_dir=work / "backbone",
        )
        run_in_subprocess(
            compile_box_head,
            graph=box_head_graph,
            backbone_graph=backbone_graph,
            name=f"{MODEL_ID}_{profile}_box_head",
            parameters=parameters["box_head"],
            dataset=dataset,
            build_dir=work / "box_head",
        )

        graphs = {"backbone": backbone_graph, "box_head": box_head_graph}
        return save_outputs(work, output_dir, MODEL_ID, profile, graphs)


def compile_backbone(graph, name, parameters, dataset, build_dir):
    samples = None
    if "calibration_samples" in parameters:
        samples = {IMAGE: prepare_calibration_data(dataset, parameters["calibration_samples"])}

    compile_component(graph, name, parameters, samples, build_dir)
    audit_mpk(find_one_mpk(build_dir), "backbone")


def compile_box_head(graph, backbone_graph, name, parameters, dataset, build_dir):
    """Calibrate the box head on the regions that the FP32 backbone proposes in the calibration images."""
    samples = None
    if "calibration_samples" in parameters:
        session = open_session(backbone_graph)
        grids = region_grids(
            dataset, parameters["calibration_samples"], lambda image: session.run(None, {IMAGE: image})[0]
        )
        samples = {REGION_GRID: grids}

    compile_component(graph, name, parameters, samples, build_dir)
    audit_mpk(find_one_mpk(build_dir), "box_head")


def compile_component(graph, name, parameters, samples, build_dir):
    data = None
    if samples is not None:
        check_calibration(list(samples.values()))
        generator = DataGenerator({InputName(key): value for key, value in samples.items()})
        data = convert_data_generator_to_iterable(generator)

    loaded = load_model(onnx_source(str(graph), layout="NCHW"))
    quantized = loaded.quantize(
        calibration_data=data,
        quantization_config=quantization_config(parameters),
        model_name=name,
        log_level=compiler_log_level(),
    )

    build_dir.mkdir()
    quantized.compile(output_path=str(build_dir), log_level=compiler_log_level())


def main():
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    backbone_graph, box_head_graph = arguments.models
    archives = compile_model(
        backbone_graph, box_head_graph, arguments.build_profile, arguments.dataset, arguments.output_dir
    )

    for component, archive in archives.items():
        print(f"Compiled {component} MPK: {archive}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

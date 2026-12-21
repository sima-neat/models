"""RF-DETR Seg Medium's compile support: ONNX precision-hint insertion for quantize.py, subprocess lifecycle,
graph selection, backbone-to-decoder handoff, converted-ONNX fidelity reference, MPK auditing, and output packaging.

Only compile.py and quantize.py import this module. It handles graphs, arrays and files, and never imports the Model
Compiler: compile.py wraps the inputs, runs the quantized models and checks their precisions.
"""

from __future__ import annotations

import json
import logging
import math
import multiprocessing
import shutil
from collections import defaultdict
from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from calibration import select_top_proposals, to_afe_layout
from model_registry.fetch import sha256_file
from model_utils.compile import audit_single_mla_mpk, find_one_mpk
from onnx import helper
from surgery import (
    BOUNDARY_SHAPES,
    BOXES,
    FEATURES,
    INPUT,
    INPUT_SHAPE,
    MODEL_ID,
    OUTPUT_SHAPES,
    OUTPUTS,
    PROPOSALS,
    SCORES,
)

from utils.surgery_helpers import index_graph, require

# Files the compilation steps pass to each other in the temporary directory.
REFERENCE_OUTPUTS = "reference_outputs.npz"
BACKBONE_OUTPUTS = "backbone_outputs.npz"


def float32_bytes(shape: list[int]) -> int:
    return math.prod(shape) * 4


# The one-MLA audit's contract for each component. MPK manifests record each public tensor's size in bytes.
COMPONENT_INTERFACES = {
    "backbone": {
        "input_bytes": {INPUT: float32_bytes(INPUT_SHAPE)},
        "output_bytes": [float32_bytes(BOUNDARY_SHAPES[name]) for name in (FEATURES, SCORES, BOXES)],
        "output_kernel": "pass_through",
    },
    "decoder": {
        "input_bytes": {name: float32_bytes(BOUNDARY_SHAPES[name]) for name in (FEATURES, PROPOSALS)},
        "output_bytes": [float32_bytes(OUTPUT_SHAPES[name]) for name in OUTPUTS],
        "output_kernel": "pass_through",
    },
}


def audit_mpk(archive: Path, component_id: str) -> None:
    """Require one MLA segment with no host code and the component's declared float32 interface."""
    audit_single_mla_mpk(archive, **COMPONENT_INTERFACES[component_id])


def run_in_subprocess(target: Callable[..., None], **arguments: Any) -> None:
    """Run one compilation step in a fresh process, so the compiler frees its memory before the next step."""
    name = target.__name__
    logging.info("Starting %s", name)
    process = multiprocessing.get_context("spawn").Process(name=name, target=run_worker, args=(target, arguments))
    process.start()
    process.join()

    if process.exitcode != 0:
        raise RuntimeError(f"{name} failed with exit code {process.exitcode}")
    logging.info("Completed %s", name)


def run_worker(target: Callable[..., None], arguments: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    try:
        target(**arguments)
    except SystemExit as error:
        # AFE reports a failed quantization or compilation by raising SystemExit(), which exits with code 0.
        raise RuntimeError(f"{target.__name__} stopped in AFE; the AFE log above names the cause") from error


def component_name(profile_id: str, component_id: str) -> str:
    """Name a component's quantized model and its build directory."""
    return f"{MODEL_ID}_{profile_id}_{component_id}"


def marked_graph_paths(build_dir: Path, bf16_regions: dict[str, list[str]]) -> dict[str, Path]:
    """Temporary paths for the marked copies of components that declare BF16 regions."""
    return {
        component_id: build_dir / "graphs" / f"{component_id}.onnx"
        for component_id, regions in bf16_regions.items()
        if regions
    }


def save_marked_graph(graph: onnx.ModelProto, destination: Path) -> None:
    destination.parent.mkdir(exist_ok=True)
    onnx.save(graph, destination)


def select_graphs(
    sources: dict[str, Path], marked_graphs: dict[str, Path], bf16_regions: dict[str, list[str]]
) -> tuple[dict[str, Path], dict[str, str]]:
    """Return the graph each component compiles, its marked copy when it has one, and that graph's SHA-256.

    compile_model calls it before compiling, so a missing marked copy stops the build instead of compiling unmarked.
    """
    for component_id, graph in marked_graphs.items():
        if not graph.is_file():
            raise RuntimeError(
                f"graph preparation wrote no marked {component_id} for {bf16_regions[component_id]}: {graph}"
            )

    graphs = {component_id: marked_graphs.get(component_id, source) for component_id, source in sources.items()}
    hashes = {component_id: sha256_file(graph)[0] for component_id, graph in graphs.items()}

    return graphs, hashes


@dataclass
class BackboneOutputs:
    """What compile_backbone hands compile_decoder, saved to a file between their processes."""

    evaluation_features: np.ndarray
    evaluation_scores: np.ndarray
    evaluation_boxes: np.ndarray
    # Only when the decoder calibrates: the features and top proposals of each calibration image.
    calibration_features: np.ndarray | None = None
    calibration_proposals: np.ndarray | None = None

    def save(self, path: Path) -> None:
        np.savez(path, **{name: value for name, value in vars(self).items() if value is not None})

    @classmethod
    def load(cls, path: Path) -> BackboneOutputs:
        with np.load(path) as saved:
            return cls(**saved)


def features_to_nchw(features: np.ndarray) -> np.ndarray:
    """Return backbone features in the NCHW layout of the ONNX boundary, whichever layout AFE returns."""
    batch, channels, height, width = BOUNDARY_SHAPES[FEATURES]
    if features.shape == (batch, height, width, channels):
        return features.transpose(0, 3, 1, 2)

    if features.shape != (batch, channels, height, width):
        raise RuntimeError(f"unexpected backbone feature shape: {features.shape}")

    return features


def masks_to_nchw(masks: np.ndarray) -> np.ndarray:
    """Return the decoder's mask logits in the NCHW layout of the ONNX output, whichever layout AFE returns."""
    batch, queries, height, width = OUTPUT_SHAPES["masks"]
    if masks.shape == (batch, height, width, queries):
        return masks.transpose(0, 3, 1, 2)

    if masks.shape != (batch, queries, height, width):
        raise RuntimeError(f"unexpected mask logit shape: {masks.shape}")

    return masks


def reference_outputs(backbone: Path, decoder: Path, images: np.ndarray) -> dict[str, np.ndarray]:
    """Run the converted backbone and decoder ONNX on the fidelity images, selecting the top proposals between them."""
    import onnxruntime as ort

    backbone_session = ort.InferenceSession(str(backbone), providers=["CPUExecutionProvider"])
    decoder_session = ort.InferenceSession(str(decoder), providers=["CPUExecutionProvider"])

    outputs = {name: [] for name in OUTPUTS}
    for image in images:
        features, scores, boxes = backbone_session.run(None, {INPUT: image[None]})
        inputs = {FEATURES: features, PROPOSALS: select_top_proposals(scores, boxes)}
        for name, value in zip(OUTPUTS, decoder_session.run(None, inputs), strict=True):
            outputs[name].append(value[0])

    return {name: np.stack(values) for name, values in outputs.items()}


def save_reference(build_dir: Path, backbone: Path, decoder: Path, images: np.ndarray) -> None:
    np.savez(build_dir / REFERENCE_OUTPUTS, **reference_outputs(backbone, decoder, images))


def load_reference(build_dir: Path) -> dict[str, np.ndarray]:
    with np.load(build_dir / REFERENCE_OUTPUTS) as saved:
        return dict(saved)


def fidelity_samples(
    backbone_outputs: BackboneOutputs, reference: dict[str, np.ndarray]
) -> Iterator[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]]:
    """Pair each fidelity image's decoder inputs from the quantized backbone with the converted ONNX's outputs."""
    for index, (features, scores, boxes) in enumerate(
        zip(
            backbone_outputs.evaluation_features,
            backbone_outputs.evaluation_scores,
            backbone_outputs.evaluation_boxes,
            strict=True,
        )
    ):
        inputs = {
            FEATURES: to_afe_layout(features[None]),
            PROPOSALS: select_top_proposals(scores[None], boxes[None]),
        }
        expected = {name: reference[name][index][None] for name in OUTPUTS}
        yield inputs, expected


def pipeline_description(component_parameters: dict[str, dict[str, Any]]) -> str:
    """Name the compiled pipeline that fidelity compares with the converted ONNX."""
    backbone = precision_label(component_parameters["backbone"])
    decoder = precision_label(component_parameters["decoder"])

    return f"AFE {backbone} backbone → CPU TopK/Gather → AFE {decoder} decoder (JAX execute)"


def precision_label(parameters: dict[str, Any]) -> str:
    """Name a component's precision, such as W8A16 per-token or W8A8 mixed (BF16 residual)."""
    label = parameters["precision"].upper() + (" per-token" if parameters.get("per_token") else "")
    regions = parameters.get("bf16_regions")

    return label + (f" mixed (BF16 {', '.join(regions)})" if regions else "")


def readers(
    users: defaultdict[str, list[onnx.NodeProto | None]], value: str, layout_ops: set[str]
) -> list[onnx.NodeProto | None]:
    """Return the operations that read value, looking through layout operations; None is a graph output."""
    found = []
    for user in users[value]:
        if user is not None and user.op_type in layout_ops:
            for output in user.output:
                found.extend(readers(users, output, layout_ops))
        else:
            found.append(user)

    return found


def upstream_nodes(
    producers: dict[str, onnx.NodeProto], values: list[str], stops: Collection[str] = ()
) -> list[onnx.NodeProto]:
    """Return the operations that compute values from the graph inputs, constants and stops."""
    upstream, pending = {}, list(values)
    while pending:
        value = pending.pop()
        node = producers.get(value)
        if value in stops or node is None or node.name in upstream:
            continue
        upstream[node.name] = node
        pending.extend(node.input)

    return list(upstream.values())


def backbone_blocks(model: onnx.ModelProto, expected_blocks: int, layout_ops: set[str]) -> list[dict[str, Any]]:
    """Find each encoder block's attention, normalizations, LayerScales and residual Adds by structure."""
    graph = index_graph(onnx.shape_inference.infer_shapes(model))
    blocks = []
    for softmax in model.graph.node:
        if softmax.op_type != "Softmax" or "/backbone/" not in softmax.name:
            continue

        qk = graph.producer(softmax.input[0], "MatMul")
        pv = graph.sole_reader(softmax, "MatMul")

        # Q = Transpose(Reshape(Add(bias, MatMul(norm1(x), weight)))).
        q_heads = graph.producer(graph.producer(qk.input[0], "Transpose").input[0], "Reshape")
        q_bias = graph.producer(q_heads.input[0], "Add")
        q_projection = graph.producer(next(name for name in q_bias.input if name not in graph.constants), "MatMul")
        norm1 = graph.producer(q_projection.input[0], "LayerNormalization")

        (dense,) = readers(graph.users, pv.output[0], layout_ops)
        require(dense is not None and dense.op_type == "MatMul", f"attention output projection after {pv.name}")
        (scale1,) = readers(graph.users, graph.sole_reader(dense, "Add").output[0], layout_ops)
        require(scale1 is not None and scale1.op_type == "Mul", f"LayerScale after {dense.name}")
        residual1 = graph.sole_reader(scale1, "Add")

        # The attention residual feeds the MLP's normalization and its residual Add.
        following = {node.op_type: node for node in graph.users[residual1.output[0]] if node is not None}
        require(
            len(graph.users[residual1.output[0]]) == 2 and sorted(following) == ["Add", "LayerNormalization"],
            f"MLP normalization and residual after {residual1.name}",
        )
        residual2 = following["Add"]
        scale2 = graph.producer(next(name for name in residual2.input if name != residual1.output[0]), "Mul")

        blocks.append(
            {
                "windows": graph.shapes[qk.input[0]][0],
                "attention": [qk, softmax, pv],
                "residual": [norm1, scale1, residual1, following["LayerNormalization"], scale2, residual2],
            }
        )

    require(len(blocks) == expected_blocks, f"expected {expected_blocks} backbone blocks, found {len(blocks)}")

    return blocks


def precision_marks(model: onnx.ModelProto, promoted: set[str], layout_ops: set[str]) -> dict[str, str]:
    """Mark the promoted operations bfloat16 and the operations that first read their results int8.

    AFE gives an AnnotatePrecision's precision to the operation producing its input, and each later
    operation takes the precision its inputs share, so an INT8 mark on each first reader ends a region.
    """
    users = index_graph(model).users
    marks = dict.fromkeys(promoted, "bfloat16")
    for node in model.graph.node:
        if node.name in promoted:
            for reader in readers(users, node.output[0], layout_ops):
                if reader is not None and reader.name not in promoted:
                    marks[reader.name] = "int8"

    return marks


def insert_precision_hints(model: onnx.ModelProto, marks: dict[str, str]) -> None:
    """Follow each marked operation with an AnnotatePrecision of its mark; readers keep the value names."""
    nodes = []
    for node in model.graph.node:
        nodes.append(node)
        if node.name in marks:
            require(len(node.output) == 1, f"one output to annotate at {node.name}")
            value = node.output[0]
            node.output[0] = f"{value}/unannotated"
            nodes.append(
                helper.make_node(
                    "AnnotatePrecision",
                    [node.output[0]],
                    [value],
                    name=f"{node.name}/AnnotatePrecision",
                    domain="ai.sima",
                    precision=marks[node.name],
                )
            )

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.opset_import.append(helper.make_opsetid("ai.sima", 1))


def save_outputs(build_dir: Path, output_dir: Path, profile_id: str, graph_hashes: dict[str, str]) -> dict[str, Path]:
    """Publish the audited MPKs and the fidelity report, and return the published MPKs in graph_hashes' order.

    compile-outputs.json records each MPK and the graph it was compiled from in the same order.
    """
    compiled = {
        component_id: find_one_mpk(build_dir / component_name(profile_id, component_id))
        for component_id in graph_hashes
    }

    output_dir.mkdir(parents=True)
    archives = {}
    for component_id, archive in compiled.items():
        archives[component_id] = output_dir / component_id / archive.name
        archives[component_id].parent.mkdir()
        shutil.copyfile(archive, archives[component_id])

    shutil.copyfile(build_dir / "fidelity.json", output_dir / "fidelity.json")

    manifest = {
        "model_id": MODEL_ID,
        "build_profile_id": profile_id,
        "compile_invocation_id": profile_id,
        "outputs": [
            {
                "component_id": component_id,
                "mpk_path": f"{component_id}/{archive.name}",
                "mpk_sha256": sha256_file(archive)[0],
            }
            for component_id, archive in archives.items()
        ],
        "derived_graphs": [
            {"component_id": component_id, "sha256": graph_hash} for component_id, graph_hash in graph_hashes.items()
        ],
    }
    (output_dir / "compile-outputs.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return archives

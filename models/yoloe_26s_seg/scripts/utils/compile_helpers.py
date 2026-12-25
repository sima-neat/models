"""Provide compile.py and quantize.py with profile checks, ONNX precision annotation, MPK auditing, prompt caching and
package output.

Copied from models/yolo_world_s/scripts/utils/compile_helpers.py, with YOLOE-26's interfaces and its checks of the
profile parameters against the converted graphs.
"""

from __future__ import annotations

import fcntl
import hashlib
import importlib.metadata
import json
import logging
import os
import shutil
import tempfile
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from math import prod
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from model_registry.fetch import sha256_file
from model_utils.compile import audit_single_mla_mpk, component_parameters
from model_utils.onnx_graph import index_graph, shapes
from onnx import helper
from surgery import (
    DETECTOR_INPUTS,
    DETECTOR_OUTPUTS,
    EMBEDDING,
    TEXT_INPUTS,
    TEXT_OUTPUTS,
    VISUAL_INPUTS,
    VISUAL_OUTPUTS,
)

LOGGER = logging.getLogger(__name__)
LOGGER.setLevel(logging.INFO)
COMPONENTS = ("text_encoder", "visual_prompt_encoder", "detector")
# The encoders compile BF16 in every profile.
ENCODERS = ("text_encoder", "visual_prompt_encoder")
# Each MPK keeps the float32 interface of its converted graph. Each encoder ends by casting its BF16 MLA result to one
# 512-value vector. The detector returns the box distances, the class logits and the mask coefficients, each at
# strides 8, 16 and 32, then the mask prototypes.
FLOAT32_BYTES = 4
INTERFACES = {
    "text_encoder": {
        "input_bytes": {name: FLOAT32_BYTES * prod(shape) for name, shape in TEXT_INPUTS.items()},
        "output_bytes": [FLOAT32_BYTES * prod(shape) for shape in TEXT_OUTPUTS.values()],
        "output_kernel": "cast_transform",
    },
    "visual_prompt_encoder": {
        "input_bytes": {name: FLOAT32_BYTES * prod(shape) for name, shape in VISUAL_INPUTS.items()},
        "output_bytes": [FLOAT32_BYTES * prod(shape) for shape in VISUAL_OUTPUTS.values()],
        "output_kernel": "cast_transform",
    },
    "detector": {
        "input_bytes": {name: FLOAT32_BYTES * prod(shape) for name, shape in DETECTOR_INPUTS.items()},
        "output_bytes": [FLOAT32_BYTES * prod(shape) for shape in DETECTOR_OUTPUTS.values()],
        "output_kernel": "pass_through",
    },
}
# Operations that move values without computing: a region ends at the first other operation that reads it.
LAYOUT_OPS = frozenset({"Reshape", "Transpose", "Slice", "Split", "Concat", "Tile", "Identity", "Expand"})


def profile_parameters(model_dir: Path, profile_id: str, graphs: dict[str, Path]) -> dict[str, dict[str, Any]]:
    """Read every component's build parameters, and require that the converted graphs have the shapes they declare.

    context_tokens and prompt_slots repeat the graphs' fixed shapes in model.yaml, so a conversion with another context
    or slot count fails here instead of compiling under parameters that describe a different graph.
    """
    parameters = {component: component_parameters(model_dir, profile_id, component) for component in COMPONENTS}
    text, detector = parameters["text_encoder"], parameters["detector"]
    for encoder in ENCODERS:
        if parameters[encoder]["precision"] != "w16a16":
            raise ValueError(f"the {encoder} compiles BF16 (w16a16), not {parameters[encoder]['precision']}")

    text_inputs = shapes(onnx.load(graphs["text_encoder"], load_external_data=False).graph.input)
    detector_inputs = shapes(onnx.load(graphs["detector"], load_external_data=False).graph.input)
    declared = {
        "text_encoder context_tokens": (text["context_tokens"], text_inputs.get("token_embeddings", [None])[-1]),
        "detector prompt_slots": (detector["prompt_slots"], detector_inputs.get("text_embeddings", [None, None])[1]),
    }
    mismatches = [f"{name} {value}, graph {graph}" for name, (value, graph) in declared.items() if value != graph]
    if mismatches:
        raise ValueError(f"model.yaml parameters do not match the converted graphs: {'; '.join(mismatches)}")

    return parameters


def graph_ancestors(model: onnx.ModelProto, outputs: Sequence[str], stops: Collection[str]) -> set[str]:
    """Return the names of the operations that compute outputs, stopping at the values in stops."""
    producers = index_graph(model).producers
    pending, found = list(outputs), set()

    while pending:
        value = pending.pop()
        if value in stops or value not in producers:
            continue

        node = producers[value]
        if node.name in found:
            continue

        found.add(node.name)
        pending.extend(node.input)

    return found


def annotate_precision(
    model: onnx.ModelProto,
    selected: set[str],
    *,
    bf16_inputs: Sequence[str] = (),
    layout_ops: Collection[str] = LAYOUT_OPS,
) -> None:
    """Mark the selected operations and bf16_inputs BF16 and their first non-layout readers INT8, in place."""
    users = index_graph(model).users

    def readers(value: str) -> list[onnx.NodeProto | None]:
        result: list[onnx.NodeProto | None] = []
        for user in users[value]:
            if user is not None and user.op_type in layout_ops and user.name not in selected:
                for output in user.output:
                    result.extend(readers(output))
            else:
                result.append(user)

        return result

    marks = dict.fromkeys(selected, "bfloat16")
    for node in model.graph.node:
        if node.name in selected:
            for output in node.output:
                for reader in readers(output):
                    if reader is not None and reader.name not in selected:
                        marks[reader.name] = "int8"

    for input_name in bf16_inputs:
        for reader in readers(input_name):
            if reader is not None and reader.name not in selected:
                marks[reader.name] = "int8"

    bf16_input_set = set(bf16_inputs)
    for node in model.graph.node:
        for i, value in enumerate(node.input):
            if value in bf16_input_set:
                node.input[i] = f"{value}/bf16"

    rewritten = [
        helper.make_node(
            "AnnotatePrecision",
            [input_name],
            [f"{input_name}/bf16"],
            name=f"{input_name}/AnnotatePrecision",
            domain="ai.sima",
            precision="bfloat16",
        )
        for input_name in bf16_inputs
    ]

    for node in model.graph.node:
        rewritten.append(node)
        if node.name in marks:
            for i, value in enumerate(list(node.output)):
                node.output[i] = value + "/unannotated"
                rewritten.append(
                    helper.make_node(
                        "AnnotatePrecision",
                        [node.output[i]],
                        [value],
                        name=node.name + f"/AnnotatePrecision_{i}",
                        domain="ai.sima",
                        precision=marks[node.name],
                    )
                )

    del model.graph.node[:]
    model.graph.node.extend(rewritten)
    model.opset_import.append(helper.make_opsetid("ai.sima", 1))


def annotated_precisions(graph: onnx.ModelProto) -> dict[str, str]:
    """The precision each AnnotatePrecision node gives the operation that produces its input, by operation name.

    The BF16 annotations of graph inputs name no operation, so they are left out. require_mixed_precision matches AFE
    operations to source operations only.
    """
    producers = {value: node.name for node in graph.graph.node for value in node.output}

    return {
        producers[node.input[0]]: helper.get_attribute_value(attribute).decode()
        for node in graph.graph.node
        if node.op_type == "AnnotatePrecision" and node.input[0] in producers
        for attribute in node.attribute
        if attribute.name == "precision"
    }


def audit_mpk(archive: Path, component: str) -> None:
    """Require the whole component on one MLA segment and its converted graph's float32 interface."""
    audit_single_mla_mpk(archive, **INTERFACES[component])


@contextmanager
def prompt_cache(prompts: Sequence[str], graph: Path, tokenizer_json: Path, table: np.ndarray) -> Iterator[Path]:
    """Hold the lock on the prompt vectors' cache file and yield its path, which exists once a build has saved it.

    The cache key covers the text encoder graph, so a rebuild of one model reuses its vectors and no other model's.
    """
    key = prompt_cache_key(prompts, graph, tokenizer_json, table)
    root = Path(os.environ.get("YOLOE_PROMPT_CACHE", Path.home() / ".cache/yoloe/prompts"))
    root.mkdir(parents=True, exist_ok=True)
    path = root / (key + ".npy")
    LOGGER.info("Calibration prompt cache: %s", path)

    with (root / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield path


def prompt_cache_key(prompts: Sequence[str], graph: Path, tokenizer_json: Path, table: np.ndarray) -> str:
    """Hash everything that decides the prompt vectors: the inputs, their precision and the compiler versions."""
    versions = {}
    for package in ("sima-frontend", "sima-mlc", "sima-kernels", "jax", "jaxlib"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None

    identity = {
        "version": 1,
        "precision": "bf16-sima",
        "matmul_precision": "highest",
        "graph": sha256_file(graph)[0],
        "tokenizer": sha256_file(tokenizer_json)[0],
        "versions": versions,
        "table": hashlib.sha256(memoryview(np.ascontiguousarray(table)).cast("B")).hexdigest(),
        "prompts": list(prompts),
    }

    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def load_prompt_vectors(path: Path, count: int) -> np.ndarray:
    """Read the cached vectors, rejecting a file that does not hold count unit vectors."""
    vectors = np.load(path, allow_pickle=False)
    if (
        vectors.shape != (count, EMBEDDING)
        or vectors.dtype != np.float32
        or not np.isfinite(vectors).all()
        or np.any(abs(np.linalg.norm(vectors, axis=1) - 1) > 1e-5)
    ):
        raise ValueError(f"invalid calibration prompt cache: {path}")

    LOGGER.info("Reusing %d cached BF16 prompt embeddings", count)

    return vectors


def save_prompt_vectors(path: Path, vectors: np.ndarray) -> None:
    """Write the vectors beside the cache file and rename them into place, so a reader never sees a partial file."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.stem + ".", delete=False) as stream:
        np.save(stream, vectors, allow_pickle=False)
        temporary = Path(stream.name)
    temporary.replace(path)


def save_outputs(
    output: Path,
    model_id: str,
    profile_id: str,
    graphs: dict[str, Path],
    archives: dict[str, Path],
    runtime_files: dict[str, Path],
) -> Path:
    """Copy the audited MPKs and the prompt assets the application reads into output, and write compile-outputs.json.

    graphs and archives are keyed by component ID, in component order. runtime_files are keyed by the name each file
    ships under in prompt_assets/: its conversion output name, whatever the file on disk is called.
    """
    outputs = []
    for component, archive in archives.items():
        destination = output / component / archive.name
        destination.parent.mkdir()
        shutil.copyfile(archive, destination)
        outputs.append(
            {
                "component_id": component,
                "mpk_path": destination.relative_to(output).as_posix(),
                "mpk_sha256": sha256_file(destination)[0],
            }
        )

    assets = output / "prompt_assets"
    assets.mkdir()
    shipped = []
    for name, source in runtime_files.items():
        destination = assets / name
        shutil.copyfile(source, destination)
        shipped.append({"path": destination.relative_to(output).as_posix(), "sha256": sha256_file(destination)[0]})

    manifest = {
        "model_id": model_id,
        "build_profile_id": profile_id,
        "compile_invocation_id": profile_id,
        "outputs": outputs,
        "derived_graphs": [
            {"component_id": component, "sha256": sha256_file(graph)[0]} for component, graph in graphs.items()
        ],
        "runtime_files": shipped,
    }
    manifest_path = output / "compile-outputs.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return manifest_path

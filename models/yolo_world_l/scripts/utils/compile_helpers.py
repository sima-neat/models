"""Provide compile.py and quantize.py with profile checks, ONNX precision annotation, MPK auditing, prompt caching and
package output."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.metadata
import json
import logging
import os
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from math import prod
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from model_registry.fetch import sha256_file
from model_utils.compile import audit_single_mla_mpk, component_parameters
from onnx import helper
from surgery import (
    CALIBRATION_PROMPT_ROWS,
    COMPONENTS,
    DETECTOR_INPUTS,
    SLOTS,
    TEXT_INPUTS,
    TOKEN_TABLE_FILE,
    TOKENIZER_FILE,
)

LOGGER = logging.getLogger(__name__)
LOGGER.setLevel(logging.INFO)
# Each MPK keeps the float32 interface of its converted graph. The text encoder ends by casting its BF16 MLA result to
# one 512-value vector. The detector returns the raw DFL heads (4 sides x 16 bins) and then the class probabilities at
# strides 8, 16 and 32, in the order inference.py's GroupedByRoleProbability decoder reads them.
FLOAT32_BYTES = 4
HEAD_GRIDS = [DETECTOR_INPUTS["images"][-1] // stride for stride in (8, 16, 32)]
INTERFACES = {
    "text_encoder": {
        "input_bytes": {name: FLOAT32_BYTES * prod(shape) for name, shape in TEXT_INPUTS.items()},
        "output_bytes": [FLOAT32_BYTES * 512],
        "output_kernel": "cast_transform",
    },
    "detector": {
        "input_bytes": {name: FLOAT32_BYTES * prod(shape) for name, shape in DETECTOR_INPUTS.items()},
        "output_bytes": [FLOAT32_BYTES * grid * grid * channels for channels in (64, SLOTS) for grid in HEAD_GRIDS],
        "output_kernel": "pass_through",
    },
}
# Operations that move values without computing: a region ends at the first other operation that reads it.
LAYOUT_OPS = frozenset({"Reshape", "Transpose", "Slice", "Split", "Concat", "Tile", "Identity", "Expand"})


def profile_parameters(model_dir: Path, profile_id: str) -> dict[str, dict[str, Any]]:
    """Read and validate every component's build parameters for this recipe."""
    parameters = {component: component_parameters(model_dir, profile_id, component) for component in COMPONENTS}
    text, detector = parameters["text_encoder"], parameters["detector"]
    if text.get("precision", "w16a16") != "w16a16" or text.get("context_tokens", 77) != 77:
        raise ValueError("the text encoder uses BF16 and a 77-token context")

    if (detector["precision"], detector["prompt_slots"]) != ("w8a8", 80):
        raise ValueError("this recipe requires a W8A8 detector with 80 prompt slots")

    return parameters


def index_graph(
    model: onnx.ModelProto,
) -> tuple[dict[str, onnx.NodeProto], dict[str, list[onnx.NodeProto | None]]]:
    """Map each tensor value to its producing operation and to every consumer (None for a graph output)."""
    producers = {value: node for node in model.graph.node for value in node.output}
    users: dict[str, list[onnx.NodeProto | None]] = defaultdict(list)
    for node in model.graph.node:
        for value in node.input:
            users[value].append(node)
    for output in model.graph.output:
        users[output.name].append(None)

    return producers, users


def graph_ancestors(model: onnx.ModelProto, outputs: Sequence[str], stops: Collection[str]) -> set[str]:
    """Return the names of the operations that compute outputs, stopping at the values in stops."""
    producers, _ = index_graph(model)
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
    _, users = index_graph(model)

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

    The BF16 annotation of the text_embeddings input names no operation, so it is left out.
    require_mixed_precision matches AFE operations to source operations only.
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
def prompt_cache(
    prompts: Sequence[str], graph: Path, tokenizer_json: Path, table: np.ndarray, cache_dir: Path | None = None
) -> Iterator[Path]:
    """Hold the lock on the prompt vectors' cache file and yield its path, which exists once a build has saved it.

    YOLO-World S, M and L share the text tower, so one process creates each entry and the others wait and read it.
    """
    key = prompt_cache_key(prompts, graph, tokenizer_json, table)
    root = Path(cache_dir or os.environ.get("YOLO_WORLD_PROMPT_CACHE", Path.home() / ".cache/yolo-world/prompts"))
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
        "rows": CALIBRATION_PROMPT_ROWS,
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
        vectors.shape != (count, 512)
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
    converted: dict[str, Path],
) -> Path:
    """Copy the audited MPKs and the prompt assets inference.py reads into output, and write compile-outputs.json.

    graphs and archives are keyed by component ID, in component order, and converted by conversion output name.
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
    runtime_files = []
    for name in (TOKEN_TABLE_FILE, TOKENIZER_FILE):
        destination = assets / name
        shutil.copyfile(converted[name], destination)
        runtime_files.append(
            {"path": destination.relative_to(output).as_posix(), "sha256": sha256_file(destination)[0]}
        )

    manifest = {
        "model_id": model_id,
        "build_profile_id": profile_id,
        "compile_invocation_id": profile_id,
        "outputs": outputs,
        "derived_graphs": [
            {"component_id": component, "sha256": sha256_file(graph)[0]} for component, graph in graphs.items()
        ],
        "runtime_files": runtime_files,
    }
    manifest_path = output / "compile-outputs.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return manifest_path

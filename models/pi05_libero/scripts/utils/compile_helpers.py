"""Lay out π0.5's compiled MPKs and policy files for compile.py."""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import onnx
from model_registry.fetch import sha256_file

# The files inference.py reads beside the MPKs. The conversion writes them, and the package holds them unchanged.
POLICY_FILES = ("tokenizer.json", "token_embeddings.npy", "normalization.npz", "time_modulation.npy")
NOTICE_FILE = "NOTICE.txt"
# Gemma's terms ask every copy to carry the first line. The terms themselves ship as the pinned `license` resource.
NOTICE = """Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms

pi0.5 LIBERO
Original model: lerobot/pi05_libero_finetuned_v044, derived from google/paligemma-3b-pt-224

This package holds modified files: the networks are rewritten as convolutions, their weights are quantized to INT8, and
the token embeddings, normalization statistics and time modulation are stored in new formats.
"""


def channels_last(shapes: Mapping[str, Sequence[int]]) -> dict[str, list[int]]:
    """The shapes Neat reads and returns for a graph's [batch, channels, height, width] tensors."""
    return {name: [batch, height, width, channels] for name, (batch, channels, height, width) in shapes.items()}


def restore_fp32_weights(graph: Path, restored: Path) -> Path:
    """Write the graph as it was before surgery.py stored its weights in BF16 for the registry's 5 GiB limit.

    The compiler does not import BF16 weights.
    """
    model = onnx.load(graph)
    stored = [tensor for tensor in model.graph.initializer if tensor.data_type == onnx.TensorProto.BFLOAT16]
    # The graph starts with one cast per stored weight, in the same order.
    for tensor, cast in zip(stored, model.graph.node):
        tensor.name = cast.output[0]
        tensor.data_type = onnx.TensorProto.FLOAT
        tensor.raw_data = (np.frombuffer(tensor.raw_data, np.uint16).astype(np.uint32) << 16).tobytes()
    del model.graph.node[: len(stored)]
    onnx.save(model, restored)
    return restored


def save_outputs(
    output_dir: Path, mpks: Mapping[str, Path], converted: Mapping[str, Path], model_id: str, profile_id: str
) -> Path:
    """Copy the MPKs and policy files and record their hashes in compile-outputs.json."""
    outputs = []
    for component, mpk in mpks.items():
        archive = output_dir / component / mpk.name
        archive.parent.mkdir(parents=True)
        shutil.copyfile(mpk, archive)
        path = archive.relative_to(output_dir).as_posix()
        outputs.append({"component_id": component, "mpk_path": path, "mpk_sha256": sha256_file(archive)[0]})

    policy_dir = output_dir / "policy"
    policy_dir.mkdir()
    for name in POLICY_FILES:
        shutil.copyfile(converted[name], policy_dir / name)
    (policy_dir / NOTICE_FILE).write_text(NOTICE, encoding="utf-8")

    manifest = {
        "model_id": model_id,
        "build_profile_id": profile_id,
        "compile_invocation_id": profile_id,
        "outputs": outputs,
        "runtime_files": [
            {"path": f"policy/{name}", "sha256": sha256_file(policy_dir / name)[0]}
            for name in (*POLICY_FILES, NOTICE_FILE)
        ],
    }
    (output_dir / "compile-outputs.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return output_dir

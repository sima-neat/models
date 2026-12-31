"""Lay out GR00T N1.7's compiled MPKs and policy files for compile.py."""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

from model_registry.fetch import sha256_file


def channels_last(shapes: Mapping[str, Sequence[int]]) -> dict[str, list[int]]:
    """The shapes the compiled MPK states, which moves the channels of a 4D tensor from its second axis to its last."""
    return {
        name: [shape[i] for i in (0, 2, 3, 1)] if len(shape) == 4 else list(shape) for name, shape in shapes.items()
    }


def save_outputs(
    output_dir: Path, mpks: Mapping[str, Path], converted: Mapping[str, Path], model_id: str, profile_id: str
) -> None:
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
    # What the conversion writes beside the graphs, inference.py reads as it is.
    policy_files = {name: path for name, path in converted.items() if not name.endswith(".onnx")}
    for name, path in policy_files.items():
        shutil.copyfile(path, policy_dir / name)

    manifest = {
        "model_id": model_id,
        "build_profile_id": profile_id,
        "compile_invocation_id": profile_id,
        "outputs": outputs,
        "runtime_files": [
            {"path": f"policy/{name}", "sha256": sha256_file(policy_dir / name)[0]} for name in policy_files
        ],
    }
    (output_dir / "compile-outputs.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

"""Pack the original ONNX, local recipe and public helper packages; never compile a model."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

RECIPE = Path(__file__).resolve().parents[1]
ROOT = RECIPE.parents[1]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pack(
    model: Path,
    kernels: Path,
    output: Path,
    runner: Path | None = None,
    evidence: Path | None = None,
    accuracy_deps: Path | None = None,
) -> dict:
    expected = json.loads((RECIPE / "recipe.json").read_text())["source"]
    if digest(model) != expected["sha256"] or model.stat().st_size != expected["size_bytes"]:
        raise ValueError("The bundle must start from the original ONNX pinned by recipe.json")
    if not (kernels / "usr/include/simaai/kernels/ops/grid_sample_2d.h").is_file():
        raise ValueError("The Kernels SDK lacks GridSample2D")
    members = {"model/model.onnx": model}
    folders = [
        (RECIPE, ""),
        (ROOT / "tools/model_registry", "tools/model_registry/"),
        (ROOT / "tools/model_report", "tools/model_report/"),
        (ROOT / "tools/model_inputs", "tools/model_inputs/"),
        (kernels, "deps/grid-sample-kernels/"),
    ]
    if accuracy_deps:
        folders.append((accuracy_deps, "deps/accuracy-python313-aarch64/"))
    for folder, prefix in folders:
        for path in folder.rglob("*"):
            if path.is_file() and not any(p in {"__pycache__", ".pytest_cache", ".ruff_cache"} for p in path.parts):
                members[prefix + path.relative_to(folder).as_posix()] = path
    if runner:
        members["bin/detr3d_replay"] = runner
    if evidence:
        members["validation/equivalence.json"] = evidence
    manifest = {
        "files": {
            name: {"sha256": digest(path), "size_bytes": path.stat().st_size} for name, path in sorted(members.items())
        },
        "model_compilation_performed_by_packer": False,
    }
    root = "detr3d-native-models-local/"
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, path in sorted(members.items()):
            archive.write(path, root + name)
        archive.writestr(root + "bundle-manifest.json", json.dumps(manifest, indent=2) + "\n")
        archive.writestr(root + "SHA256SUMS", "".join(f"{v['sha256']}  {k}\n" for k, v in manifest["files"].items()))
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP integrity check failed")
    result = {
        "file": str(output),
        "sha256": digest(output),
        "size_bytes": output.stat().st_size,
        "members": len(members) + 2,
        "original_model_included": True,
    }
    output.with_suffix(output.suffix + ".sha256").write_text(f"{result['sha256']}  {output.name}\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--kernel-sdk", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--equivalence-report", type=Path)
    parser.add_argument("--accuracy-deps", type=Path, help="optional isolated Python 3.13 ARM64 scorer dependencies")
    args = parser.parse_args()
    print(
        json.dumps(
            pack(args.model, args.kernel_sdk, args.output, args.runner, args.equivalence_report, args.accuracy_deps),
            indent=2,
        )
    )

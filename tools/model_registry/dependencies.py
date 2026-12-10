from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from .errors import ValidationError

SEMANTIC_VERSION = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")
MODEL_COMPILER_VERSION = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(?:\.[0-9]+)?$")
MODEL_COMPILER_CHANNEL = re.compile(r"^[a-z][a-z0-9-]*$")
MODEL_COMPILER_REVISION = re.compile(r"^[0-9a-f]{12}$")
CORE_RELEASE = re.compile(r"^core@v([0-9]+\.[0-9]+\.[0-9]+)$")
GIT_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def _load_manifest(repository: str | Path) -> dict[str, Any]:
    root = Path(repository).expanduser().resolve()
    manifest_path = root / "deps" / "manifest.json"
    try:
        manifest: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValidationError(f"could not read dependency manifest {manifest_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValidationError(f"dependency manifest is not valid JSON: {exc}") from exc

    if not isinstance(manifest, dict):
        raise ValidationError("dependency manifest must be a JSON object")
    return manifest


def resolve_model_compiler(repository: str | Path) -> dict[str, str]:
    manifest = _load_manifest(repository)
    dependency = manifest.get("model-compiler")
    if not isinstance(dependency, dict):
        raise ValidationError("dependency manifest must define model-compiler as an object")
    version = dependency.get("version")
    if not isinstance(version, str) or MODEL_COMPILER_VERSION.fullmatch(version) is None:
        raise ValidationError(
            "model-compiler.version must use MAJOR.MINOR.PATCH or "
            "MAJOR.MINOR.PATCH.SERVICE format"
        )
    channel = dependency.get("channel")
    revision = dependency.get("revision")
    if channel is None and revision is None:
        return {"identity": version, "label": f"model-compiler-{version}", "version": version}
    if not isinstance(channel, str) or MODEL_COMPILER_CHANNEL.fullmatch(channel) is None:
        raise ValidationError("model-compiler.channel must use lowercase letters, digits, and hyphens")
    if not isinstance(revision, str) or MODEL_COMPILER_REVISION.fullmatch(revision) is None:
        raise ValidationError("model-compiler.revision must be a 12-character lowercase Git hash")
    return {
        "identity": f"{version}+{channel}.{revision}",
        "label": f"model-compiler-{channel}-{revision}",
        "version": version,
    }


def _repository_root() -> Path:
    """The clone that holds deps/manifest.json: MODEL_REGISTRY_ROOT, the working directory, or this package's."""
    configured_root = os.environ.get("MODEL_REGISTRY_ROOT", "").strip()
    here = Path(__file__).resolve()
    candidates = [Path(configured_root).expanduser()] if configured_root else []
    for candidate in (*candidates, Path.cwd(), *Path.cwd().parents, *here.parents):
        if (candidate / "deps" / "manifest.json").is_file():
            return candidate
    raise ValidationError("could not locate deps/manifest.json; run inside the repository or set MODEL_REGISTRY_ROOT")


def onnx_opset_version(repository: str | Path | None = None) -> int:
    """The ONNX opset every model exports at, from deps/manifest.json."""
    onnx = _load_manifest(repository or _repository_root()).get("onnx")
    opset = onnx.get("opset") if isinstance(onnx, dict) else None
    if not isinstance(opset, int) or isinstance(opset, bool) or opset < 1:
        raise ValidationError("onnx.opset must be a whole number such as 17")
    return opset


def require_onnx_opset_version(model: Any) -> None:
    """Raise unless the ONNX model uses the opset deps/manifest.json sets."""
    opset = onnx_opset_version()
    versions = [item.version for item in model.opset_import if not item.domain]
    if versions != [opset]:
        raise ValueError(f"The export requires opset {opset}, found {versions}")


def resolve_benchmark_runtime(repository: str | Path) -> dict[str, Any]:
    manifest = _load_manifest(repository)
    devkit = manifest.get("devkit")
    core = manifest.get("neat-core")
    if not isinstance(devkit, dict):
        raise ValidationError("dependency manifest must define devkit as an object")
    if not isinstance(core, dict):
        raise ValidationError("dependency manifest must define neat-core as an object")

    platform_version = manifest.get("platform-version")
    if not isinstance(platform_version, str) or SEMANTIC_VERSION.fullmatch(platform_version) is None:
        raise ValidationError("platform-version must use MAJOR.MINOR.PATCH format")

    board = devkit.get("board")
    os_type = devkit.get("os_type")
    install_target = core.get("install_target")
    if not isinstance(board, str) or not board:
        raise ValidationError("devkit.board must be a non-empty string")
    if not isinstance(os_type, str) or not os_type:
        raise ValidationError("devkit.os_type must be a non-empty string")
    if not isinstance(install_target, str) or re.fullmatch(
        r"core@[A-Za-z0-9][A-Za-z0-9._/-]*(?::[a-f0-9]{12,40})?", install_target
    ) is None:
        raise ValidationError("neat-core.install_target must name a Core release or branch package")

    runtime = {
        "devkit": {
            "board": board,
            "os_type": os_type,
            "platform_version": platform_version,
        },
        "neat_core": {"install_target": install_target},
    }
    if "llima" in manifest:
        llima = manifest["llima"]
        release = re.fullmatch(r"llima@v(\d+\.\d+\.\d+)", str(llima.get("install_target", ""))) if isinstance(
            llima, dict) else None
        if release is None:
            raise ValidationError("llima.install_target must name a LLiMa release, such as llima@v0.6.2")
        # Core installs the LLiMa runtime of its own version, and the MoLE this pin installs talks to it.
        core_release = re.fullmatch(r"core@v(\d+\.\d+\.\d+)", install_target)
        if core_release is not None and core_release.group(1) != release.group(1):
            raise ValidationError(
                f"llima.install_target must name the LLiMa release of Core's version, llima@v{core_release.group(1)}"
            )
        runtime["llima"] = llima
    return runtime


def catalog_inputs(repository: str | Path) -> dict[str, str] | None:
    """The platform and Neat Core release this checkout benchmarks on, as the registry records a catalog's inputs.

    None when Core is pinned to a branch package, which has no release version to name.
    """
    runtime = resolve_benchmark_runtime(repository)
    release = CORE_RELEASE.fullmatch(runtime["neat_core"]["install_target"])
    if release is None:
        return None
    revision = _load_manifest(repository)["neat-core"].get("revision")
    if not isinstance(revision, str) or GIT_COMMIT.fullmatch(revision) is None:
        raise ValidationError(
            f"neat-core.revision must be the full lowercase commit of Core {release.group(0)}, found {revision!r}"
        )
    return {
        "platform_version": runtime["devkit"]["platform_version"],
        "neat_core_version": release.group(1),
        "neat_core_revision": revision,
    }

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from model_registry.dependencies import (
    catalog_inputs,
    onnx_opset_version,
    require_onnx_opset_version,
    resolve_benchmark_runtime,
    resolve_model_compiler,
)
from model_registry.errors import ValidationError

ROOT = Path(__file__).resolve().parents[1]


def test_repository_model_compiler_dependency_is_pinned() -> None:
    manifest = json.loads((ROOT / "deps" / "manifest.json").read_text(encoding="utf-8"))
    dependency = manifest["model-compiler"]
    version, channel, revision = dependency["version"], dependency["channel"], dependency["revision"]
    assert resolve_model_compiler(ROOT) == {
        "identity": f"{version}+{channel}.{revision}",
        "label": f"model-compiler-{channel}-{revision}",
        "version": version,
    }


def test_repository_benchmark_runtime_uses_source_revision_package() -> None:
    manifest = json.loads((ROOT / "deps" / "manifest.json").read_text(encoding="utf-8"))
    assert "platform_version" not in manifest["devkit"]

    runtime = resolve_benchmark_runtime(ROOT)
    assert runtime["devkit"] == {**manifest["devkit"], "platform_version": manifest["platform-version"]}
    # The Core commit is not a benchmark fingerprint input, so pinning it reruns no benchmark.
    assert runtime["neat_core"] == {"install_target": manifest["neat-core"]["install_target"]}
    assert runtime["llima"] == manifest["llima"]
    # Core installs LLiMa's runtime packages of its own version, so the LLiMa pin names the same release.
    assert manifest["llima"]["install_target"].removeprefix("llima@") == (
        manifest["neat-core"]["install_target"].removeprefix("core@"))
    assert "benchmarker" not in runtime


def repository_with_core(directory: Path, **neat_core: object) -> Path:
    manifest = json.loads((ROOT / "deps" / "manifest.json").read_text(encoding="utf-8"))
    manifest["neat-core"] = neat_core
    path = directory / "deps" / "manifest.json"
    path.parent.mkdir()
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return directory


def repository_with_llima(directory: Path, install_target: str) -> Path:
    manifest = json.loads((ROOT / "deps" / "manifest.json").read_text(encoding="utf-8"))
    manifest["llima"] = {"install_target": install_target}
    path = directory / "deps" / "manifest.json"
    path.parent.mkdir()
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return directory


@pytest.mark.parametrize("install_target", ["llima@develop:abcfe372a575", "llima@v0.6.2:a5aa79a33322", "llima@develop"])
def test_benchmark_runtime_requires_a_llima_release(tmp_path: Path, install_target: str) -> None:
    with pytest.raises(ValidationError, match="must name a LLiMa release"):
        resolve_benchmark_runtime(repository_with_llima(tmp_path, install_target))


def test_benchmark_runtime_requires_the_llima_release_of_cores_version(tmp_path: Path) -> None:
    core = json.loads((ROOT / "deps" / "manifest.json").read_text(encoding="utf-8"))["neat-core"]["install_target"]
    with pytest.raises(ValidationError, match=f"llima@{core.removeprefix('core@')}"):
        resolve_benchmark_runtime(repository_with_llima(tmp_path, "llima@v0.0.1"))


def test_catalog_inputs_name_the_pinned_platform_and_core_release() -> None:
    manifest = json.loads((ROOT / "deps" / "manifest.json").read_text(encoding="utf-8"))

    assert catalog_inputs(ROOT) == {
        "platform_version": manifest["platform-version"],
        "neat_core_version": manifest["neat-core"]["install_target"].removeprefix("core@v"),
        "neat_core_revision": manifest["neat-core"]["revision"],
    }


def test_catalog_inputs_are_left_out_for_a_core_branch_package(tmp_path: Path) -> None:
    assert catalog_inputs(repository_with_core(tmp_path, install_target="core@develop:abcdef123456")) is None


@pytest.mark.parametrize("revision", [None, "b1f9556caec1", "B" * 40])
def test_catalog_inputs_require_the_full_core_commit(tmp_path: Path, revision: object) -> None:
    repository = repository_with_core(tmp_path, install_target="core@v0.6.2", revision=revision)

    with pytest.raises(ValidationError, match="neat-core.revision"):
        catalog_inputs(repository)


def test_benchmark_runtime_requires_a_package_name(tmp_path: Path) -> None:
    manifest = json.loads((ROOT / "deps" / "manifest.json").read_text(encoding="utf-8"))
    manifest["neat-core"].pop("install_target")
    path = tmp_path / "deps" / "manifest.json"
    path.parent.mkdir()
    path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValidationError, match="neat-core.install_target"):
        resolve_benchmark_runtime(tmp_path)


@pytest.mark.parametrize("version", ["2.1", "2.1.3.1.5", "main", "2.1.3-develop", 213, None])
def test_model_compiler_dependency_requires_supported_version(tmp_path: Path, version: object) -> None:
    manifest = tmp_path / "deps" / "manifest.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps({"model-compiler": {"version": version}}), encoding="utf-8")

    with pytest.raises(ValidationError, match="MAJOR.MINOR.PATCH"):
        resolve_model_compiler(tmp_path)


def test_model_compiler_dependency_accepts_commit_qualified_develop_build(tmp_path: Path) -> None:
    manifest = tmp_path / "deps" / "manifest.json"
    manifest.parent.mkdir()
    manifest.write_text(
        json.dumps(
            {
                "model-compiler": {
                    "channel": "develop",
                    "revision": "e94f03a8f59c",
                    "version": "3.0.0",
                }
            }
        ),
        encoding="utf-8",
    )

    assert resolve_model_compiler(tmp_path) == {
        "identity": "3.0.0+develop.e94f03a8f59c",
        "label": "model-compiler-develop-e94f03a8f59c",
        "version": "3.0.0",
    }


def test_model_compiler_dependency_accepts_service_release(tmp_path: Path) -> None:
    manifest = tmp_path / "deps" / "manifest.json"
    manifest.parent.mkdir()
    manifest.write_text(
        json.dumps({"model-compiler": {"version": "2.1.3.1"}}),
        encoding="utf-8",
    )

    assert resolve_model_compiler(tmp_path) == {
        "identity": "2.1.3.1",
        "label": "model-compiler-2.1.3.1",
        "version": "2.1.3.1",
    }


@pytest.mark.parametrize(
    "dependency",
    [
        {"channel": "develop", "revision": "e94f03a8f59", "version": "3.0.0"},
        {"channel": "Develop", "revision": "e94f03a8f59c", "version": "3.0.0"},
        {"channel": "develop", "version": "3.0.0"},
    ],
)
def test_model_compiler_dependency_rejects_incomplete_develop_identity(
    tmp_path: Path, dependency: dict[str, str]
) -> None:
    manifest = tmp_path / "deps" / "manifest.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps({"model-compiler": dependency}), encoding="utf-8")

    with pytest.raises(ValidationError):
        resolve_model_compiler(tmp_path)


def test_missing_model_compiler_dependency_fails(tmp_path: Path) -> None:
    manifest = tmp_path / "deps" / "manifest.json"
    manifest.parent.mkdir()
    manifest.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValidationError, match="must define model-compiler"):
        resolve_model_compiler(tmp_path)


def _opset_manifest(root: Path, onnx: object) -> None:
    path = root / "deps" / "manifest.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"onnx": onnx}), encoding="utf-8")


def test_onnx_opset_version_reads_the_manifest_of_the_working_directory(tmp_path, monkeypatch) -> None:
    _opset_manifest(tmp_path, {"opset": 15})
    monkeypatch.delenv("MODEL_REGISTRY_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)

    assert onnx_opset_version() == 15
    assert onnx_opset_version(ROOT) == json.loads((ROOT / "deps" / "manifest.json").read_text())["onnx"]["opset"]


def test_onnx_opset_version_prefers_the_configured_repository(tmp_path, monkeypatch) -> None:
    _opset_manifest(tmp_path, {"opset": 15})
    monkeypatch.setenv("MODEL_REGISTRY_ROOT", str(tmp_path))

    assert onnx_opset_version() == 15


@pytest.mark.parametrize("onnx", [None, {}, {"opset": "17"}, {"opset": 17.0}, {"opset": True}, {"opset": 0}])
def test_onnx_opset_version_requires_a_whole_number(tmp_path: Path, onnx: object) -> None:
    _opset_manifest(tmp_path, onnx)

    with pytest.raises(ValidationError, match="onnx.opset"):
        onnx_opset_version(tmp_path)


def test_require_onnx_opset_version_rejects_another_opset(tmp_path, monkeypatch) -> None:
    _opset_manifest(tmp_path, {"opset": 15})
    monkeypatch.setenv("MODEL_REGISTRY_ROOT", str(tmp_path))

    def model(*opsets: tuple[str, int]) -> SimpleNamespace:
        imports = [SimpleNamespace(domain=domain, version=version) for domain, version in opsets]
        return SimpleNamespace(opset_import=imports)

    require_onnx_opset_version(model(("", 15), ("ai.sima", 1)))
    with pytest.raises(ValueError, match="requires opset 15, found \\[17\\]"):
        require_onnx_opset_version(model(("", 17)))

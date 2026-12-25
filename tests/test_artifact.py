from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest
from model_registry.artifact import record_compile_outputs, validate_compile_outputs, verify_mpk
from model_registry.cli import main
from model_registry.errors import ValidationError
from model_registry.fetch import sha256_file


def _archive(path: Path, names: list[str]) -> None:
    with tarfile.open(path, "w:gz") as stream:
        for name in names:
            content = b"fixture"
            info = tarfile.TarInfo(name)
            info.size = len(content)
            stream.addfile(info, io.BytesIO(content))


def _output(component: str, archive: Path, path: str | None = None) -> dict[str, str]:
    digest, _ = sha256_file(archive)
    return {
        "component_id": component,
        "mpk_path": path or f"{component}/{archive.name}",
        "mpk_sha256": digest,
    }


def _grouped_manifest(outputs: list[dict[str, str]]) -> dict[str, object]:
    return {
        "model_id": "rf_detr_small",
        "build_profile_id": "w8a8_w16a16",
        "compile_invocation_id": "w8a8_w16a16",
        "outputs": outputs,
        "derived_graphs": [{"component_id": component, "sha256": "a" * 64} for component in ("backbone", "decoder")],
    }


def test_verify_mpk_writes_checksums_and_result(tmp_path: Path) -> None:
    archive = tmp_path / "resnet_50_mpk.tar.gz"
    _archive(archive, ["resnet_50/model.elf", "resnet_50/resnet_50_mpk.json"])
    result = verify_mpk(tmp_path, write_manifest=True, provenance={"model_id": "resnet_50"})
    assert result["archive"] == archive.name
    assert len(result["sha256"]) == 64
    assert archive.name in (tmp_path / "SHA256SUMS").read_text(encoding="utf-8")
    written = json.loads((tmp_path / "compile-result.json").read_text(encoding="utf-8"))
    assert written["archive"] == archive.name
    assert written["built_at"].endswith("+00:00")
    assert written["provenance"]["model_id"] == "resnet_50"
    assert written["status"] == "success"


@pytest.mark.parametrize(
    "names, message",
    [
        (["model/model_mpk.json"], "ELF payload"),
        (["model/model.elf"], "_mpk.json"),
        (["../model.elf", "model_mpk.json"], "unsafe archive member"),
    ],
)
def test_verify_mpk_rejects_incomplete_or_unsafe_archives(tmp_path: Path, names: list[str], message: str) -> None:
    _archive(tmp_path / "broken_mpk.tar.gz", names)
    with pytest.raises(ValidationError, match=message):
        verify_mpk(tmp_path)


def test_verify_mpk_requires_exactly_one_archive(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="exactly one"):
        verify_mpk(tmp_path)


def test_validate_compile_outputs_accepts_exact_component_set(tmp_path: Path) -> None:
    for component in ("backbone", "decoder"):
        directory = tmp_path / component
        directory.mkdir()
        _archive(directory / f"{component}_mpk.tar.gz", [f"{component}/model.elf", f"{component}/model_mpk.json"])
    manifest = tmp_path / "compile-outputs.json"
    manifest.write_text(
        json.dumps(
            _grouped_manifest(
                [
                    _output("backbone", tmp_path / "backbone" / "backbone_mpk.tar.gz"),
                    _output("decoder", tmp_path / "decoder" / "decoder_mpk.tar.gz"),
                ],
            )
        ),
        encoding="utf-8",
    )

    result = validate_compile_outputs(
        manifest,
        tmp_path,
        model_id="rf_detr_small",
        build_profile_id="w8a8_w16a16",
        compile_invocation_id="w8a8_w16a16",
        component_ids=["backbone", "decoder"],
    )

    assert [item["component_id"] for item in result["outputs"]] == ["backbone", "decoder"]
    assert all(Path(item["mpk_path"]).is_file() for item in result["outputs"])


@pytest.mark.parametrize(
    "path, message",
    [
        ("../backbone_mpk.tar.gz", "unsafe MPK path"),
        ("backbone/backbone_mpk.tar.gz", "missing component"),
    ],
)
def test_validate_compile_outputs_rejects_incomplete_or_unsafe_manifest(
    tmp_path: Path, path: str, message: str
) -> None:
    directory = tmp_path / "backbone"
    directory.mkdir()
    _archive(directory / "backbone_mpk.tar.gz", ["backbone/model.elf", "backbone/model_mpk.json"])
    manifest = tmp_path / "compile-outputs.json"
    manifest.write_text(
        json.dumps(
            _grouped_manifest(
                [_output("backbone", directory / "backbone_mpk.tar.gz", path)],
            )
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError, match=message):
        validate_compile_outputs(
            manifest,
            tmp_path,
            model_id="rf_detr_small",
            build_profile_id="w8a8_w16a16",
            compile_invocation_id="w8a8_w16a16",
            component_ids=["backbone", "decoder"],
        )


def test_validate_compile_outputs_rejects_mpk_hash_mismatch(tmp_path: Path) -> None:
    directory = tmp_path / "backbone"
    directory.mkdir()
    archive = directory / "backbone_mpk.tar.gz"
    _archive(archive, ["backbone/model.elf", "backbone/model_mpk.json"])
    manifest = tmp_path / "compile-outputs.json"
    manifest.write_text(
        json.dumps(
            {
                "model_id": "rf_detr_small",
                "build_profile_id": "w8a8_w16a16",
                "compile_invocation_id": "w8a8_w16a16",
                "outputs": [
                    {
                        "component_id": "backbone",
                        "mpk_path": "backbone/backbone_mpk.tar.gz",
                        "mpk_sha256": "0" * 64,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError, match="SHA-256 does not match"):
        validate_compile_outputs(
            manifest,
            tmp_path,
            model_id="rf_detr_small",
            build_profile_id="w8a8_w16a16",
            compile_invocation_id="w8a8_w16a16",
            component_ids=["backbone"],
        )


def test_validate_compile_outputs_rejects_undeclared_mpk(tmp_path: Path) -> None:
    directory = tmp_path / "backbone"
    directory.mkdir()
    archive = directory / "backbone_mpk.tar.gz"
    _archive(archive, ["backbone/model.elf", "backbone/model_mpk.json"])
    extra = tmp_path / "compiler-state" / "extra_mpk.tar.gz"
    extra.parent.mkdir()
    _archive(extra, ["extra/model.elf", "extra/model_mpk.json"])
    manifest = tmp_path / "compile-outputs.json"
    manifest.write_text(
        json.dumps(
            {
                "model_id": "rf_detr_small",
                "build_profile_id": "w8a8_w16a16",
                "compile_invocation_id": "w8a8_w16a16",
                "outputs": [_output("backbone", archive)],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError, match="undeclared MPK"):
        validate_compile_outputs(
            manifest,
            tmp_path,
            model_id="rf_detr_small",
            build_profile_id="w8a8_w16a16",
            compile_invocation_id="w8a8_w16a16",
            component_ids=["backbone"],
        )


def test_validate_compile_outputs_rejects_a_correctness_result(tmp_path: Path) -> None:
    # Numerical fidelity is published with the package, so compile outputs no longer name it.
    for component in ("backbone", "decoder"):
        directory = tmp_path / component
        directory.mkdir()
        _archive(directory / f"{component}_mpk.tar.gz", [f"{component}/model.elf", f"{component}/model_mpk.json"])
    document = _grouped_manifest(
        [_output(component, tmp_path / component / f"{component}_mpk.tar.gz") for component in ("backbone", "decoder")]
    )
    document["correctness"] = {"component_id": "decoder", "path": "decoder/fidelity.json", "sha256": "a" * 64}
    manifest = tmp_path / "compile-outputs.json"
    manifest.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValidationError, match="compile outputs must contain"):
        validate_compile_outputs(
            manifest,
            tmp_path,
            model_id="rf_detr_small",
            build_profile_id="w8a8_w16a16",
            compile_invocation_id="w8a8_w16a16",
            component_ids=["backbone", "decoder"],
        )


@pytest.mark.parametrize("grouped", [True, False])
def test_validate_compile_outputs_requires_derived_graphs_exactly_for_grouped_invocations(
    tmp_path: Path, grouped: bool
) -> None:
    components = ["backbone", "decoder"] if grouped else ["backbone"]
    for component in components:
        directory = tmp_path / component
        directory.mkdir()
        _archive(directory / f"{component}_mpk.tar.gz", [f"{component}/model.elf", f"{component}/model_mpk.json"])
    document = _grouped_manifest(
        [_output(component, tmp_path / component / f"{component}_mpk.tar.gz") for component in components]
    )
    if grouped:
        del document["derived_graphs"]
    manifest = tmp_path / "compile-outputs.json"
    manifest.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValidationError, match="compile outputs must contain"):
        validate_compile_outputs(
            manifest,
            tmp_path,
            model_id="rf_detr_small",
            build_profile_id="w8a8_w16a16",
            compile_invocation_id="w8a8_w16a16",
            component_ids=components,
        )


def test_compile_outputs_support_verified_runtime_files(tmp_path):
    component = tmp_path / "model"
    component.mkdir()
    archive = component / "test_mpk.tar.gz"
    _archive(archive, ["model.elf", "model_mpk.json"])
    tokenizer = component / "tokenizer.json"
    tokenizer.write_text("{}")
    files = [{"path": "model/tokenizer.json", "sha256": sha256_file(tokenizer)[0]}]
    manifest = tmp_path / "compile-outputs.json"
    manifest.write_text(
        json.dumps(
            {
                "model_id": "test",
                "build_profile_id": "w16a16",
                "compile_invocation_id": "w16a16",
                "outputs": [_output("model", archive)],
                "runtime_files": files,
            }
        )
    )
    result = validate_compile_outputs(
        manifest,
        tmp_path,
        model_id="test",
        build_profile_id="w16a16",
        compile_invocation_id="w16a16",
        component_ids=["model"],
    )
    assert result["runtime_files"] == files


def _grouped_outputs_with_runtime_file(tmp_path: Path, runtime_files: list[dict[str, str]]) -> Path:
    for component in ("backbone", "decoder"):
        directory = tmp_path / component
        directory.mkdir()
        _archive(directory / f"{component}_mpk.tar.gz", [f"{component}/model.elf", f"{component}/model_mpk.json"])
    (tmp_path / "tables.npz").write_bytes(b"tables")
    manifest = tmp_path / "compile-outputs.json"
    manifest.write_text(
        json.dumps(
            {
                **_grouped_manifest(
                    [
                        _output("backbone", tmp_path / "backbone" / "backbone_mpk.tar.gz"),
                        _output("decoder", tmp_path / "decoder" / "decoder_mpk.tar.gz"),
                    ]
                ),
                "runtime_files": runtime_files,
            }
        ),
        encoding="utf-8",
    )
    return manifest


def _validate_grouped(manifest: Path) -> dict[str, object]:
    return validate_compile_outputs(
        manifest,
        manifest.parent,
        model_id="rf_detr_small",
        build_profile_id="w8a8_w16a16",
        compile_invocation_id="w8a8_w16a16",
        component_ids=["backbone", "decoder"],
    )


def test_validate_compile_outputs_keeps_verified_runtime_files(tmp_path: Path) -> None:
    runtime_files = [{"path": "tables.npz", "sha256": hashlib.sha256(b"tables").hexdigest()}]
    manifest = _grouped_outputs_with_runtime_file(tmp_path, runtime_files)

    assert _validate_grouped(manifest)["runtime_files"] == runtime_files


@pytest.mark.parametrize(
    "runtime_files, message",
    [
        ([{"path": "tables.npz", "sha256": "0" * 64}], "SHA-256 does not match"),
        ([{"path": "../tables.npz", "sha256": "0" * 64}], "unsafe runtime file path"),
        ([{"path": "extra_mpk.tar.gz", "sha256": "0" * 64}], "unsafe runtime file path"),
        ([{"path": "tables.npz"}], "must contain path and sha256"),
        ([], "non-empty list"),
    ],
)
def test_validate_compile_outputs_rejects_unverified_runtime_files(
    tmp_path: Path, runtime_files: list[dict[str, str]], message: str
) -> None:
    manifest = _grouped_outputs_with_runtime_file(tmp_path, runtime_files)

    with pytest.raises(ValidationError, match=message):
        _validate_grouped(manifest)


IDENTITY = {"model_id": "rf_detr_small", "build_profile_id": "w8a8_w16a16", "compile_invocation_id": "w8a8_w16a16"}
CLI_IDENTITY = [
    "--model-id",
    "rf_detr_small",
    "--build-profile-id",
    "w8a8_w16a16",
    "--compile-invocation-id",
    "w8a8_w16a16",
    "--components",
    "backbone,decoder",
]


@pytest.mark.parametrize("field", ["runtime_files", "derived_graphs"])
def test_recording_again_keeps_a_recipe_manifest_it_cannot_reproduce(tmp_path: Path, field: str, capsys) -> None:
    """A recipe that lists runtime files or derived graphs wrote fields record-compile-outputs cannot rebuild, so
    recording over its manifest fails, leaves the file byte for byte, and points to validation."""
    runtime_files = [{"path": "tables.npz", "sha256": hashlib.sha256(b"tables").hexdigest()}]
    manifest = _grouped_outputs_with_runtime_file(tmp_path, runtime_files)
    document = json.loads(manifest.read_text(encoding="utf-8"))
    document.pop("derived_graphs" if field == "runtime_files" else "runtime_files")
    document["sentinel"] = "kept"  # Any other field the recipe wrote survives too.
    manifest.write_text(json.dumps(document), encoding="utf-8")
    written = manifest.read_bytes()

    with pytest.raises(ValidationError, match=f"{field}.*validate-compile-outputs"):
        record_compile_outputs(tmp_path, **IDENTITY, component_ids=["backbone", "decoder"])
    assert main(["record-compile-outputs", str(tmp_path), *CLI_IDENTITY]) == 2
    assert "validate-compile-outputs" in capsys.readouterr().err
    assert manifest.read_bytes() == written


def test_a_recorded_manifest_is_recorded_again_after_a_recompile(tmp_path: Path) -> None:
    """A manifest record-compile-outputs wrote holds nothing else, so recording again replaces it with the new
    MPK digests, and a missing manifest is written."""
    for component in ("backbone", "decoder"):
        (tmp_path / component).mkdir()
        _archive(tmp_path / component / f"{component}_mpk.tar.gz", [f"{component}/model.elf"])
    manifest = tmp_path / "compile-outputs.json"
    assert not manifest.exists()
    assert main(["record-compile-outputs", str(tmp_path), *CLI_IDENTITY]) == 0
    first = json.loads(manifest.read_text(encoding="utf-8"))

    _archive(tmp_path / "decoder" / "decoder_mpk.tar.gz", ["decoder/model.elf", "decoder/model_mpk.json"])
    record_compile_outputs(tmp_path, **IDENTITY, component_ids=["backbone", "decoder"])
    second = json.loads(manifest.read_text(encoding="utf-8"))

    assert set(first) == {"model_id", "build_profile_id", "compile_invocation_id", "outputs"}
    assert first["outputs"][0] == second["outputs"][0]
    assert second["outputs"][1] == _output("decoder", tmp_path / "decoder" / "decoder_mpk.tar.gz")
    assert first["outputs"][1] != second["outputs"][1]


@pytest.mark.parametrize("content", [b"{", b"[]", b"\xff"], ids=["truncated", "not-an-object", "not-utf8"])
def test_recording_keeps_a_manifest_it_cannot_read(tmp_path: Path, content: bytes) -> None:
    """A manifest that is not a readable JSON object may hold what a recipe wrote, so recording fails and leaves it."""
    for component in ("backbone", "decoder"):
        (tmp_path / component).mkdir()
        _archive(tmp_path / component / f"{component}_mpk.tar.gz", [f"{component}/model.elf"])
    manifest = tmp_path / "compile-outputs.json"
    manifest.write_bytes(content)

    with pytest.raises(ValidationError, match="would overwrite it"):
        record_compile_outputs(tmp_path, **IDENTITY, component_ids=["backbone", "decoder"])
    assert manifest.read_bytes() == content

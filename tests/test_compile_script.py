"""The registry formats every ONNX compile.py shares: tools/model_registry/compile_script.py."""

from __future__ import annotations

import io
import json
import logging
import tarfile
from pathlib import Path
from typing import Any

import pytest
import yaml
from model_registry.compile_script import (
    CompileArguments,
    compiler_log_level,
    component_parameters,
    parse_arguments,
    read_mpk_manifest,
)
from model_registry.errors import ValidationError

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "fixture_model" / "model.yaml"
FIDELITY = {
    "status": "diagnostic",
    "dataset": {"id": "imagenet-2012", "variant": "cal", "sha256": "e" * 64, "size_bytes": 1},
    "selection": {"method": "seeded_random_without_replacement", "seed": 42, "offset": 20, "samples": 2},
    "outputs": ["logits", "boxes"],
}


def _model_dir(
    tmp_path: Path,
    fidelity: dict[str, Any] | None = None,
    conversion: dict[str, Any] | None = None,
    *,
    compile_from_conversion: bool = True,
) -> Path:
    """The fixture model, whose one profile sets parameters, with numerical_fidelity and conversion when given."""
    model = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    model["build_profiles"]["fixture"]["components"]["model"]["parameters"] = {
        "precision": "w8a8",
        "calibration_samples": 20,
    }
    if fidelity is not None:
        model["numerical_fidelity"] = fidelity
    if conversion is not None:
        model["conversion"] = {"source": model["compilation"]["source"], **conversion}
        if compile_from_conversion:
            model["compilation"]["source"] = "conversion"
    model_dir = tmp_path / "models" / "fixture"
    model_dir.mkdir(parents=True)
    (model_dir / "model.yaml").write_text(yaml.safe_dump(model, sort_keys=False), encoding="utf-8")
    return model_dir


def _write_mpk(path: Path, members: list[tarfile.TarInfo], files: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as stream:
        for member in members:
            stream.addfile(member)
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            stream.addfile(info, io.BytesIO(content))
    return path


def test_parse_arguments_resolves_each_path_the_runner_passes(tmp_path: Path) -> None:
    model_dir = _model_dir(tmp_path, FIDELITY)
    (tmp_path / "model.onnx").touch()
    (tmp_path / "cal.tar.gz").touch()
    (tmp_path / "fidelity").mkdir()
    argv = [
        "--model", str(tmp_path / "work" / ".." / "model.onnx"),
        "--output-dir", str(tmp_path / "out"),
        "--build-profile", "fixture",
        "--compile-invocation", "fixture",
        "--dataset", str(tmp_path / "cal.tar.gz"),
        "--fidelity-dataset", str(tmp_path / "fidelity"),
    ]

    arguments = parse_arguments("Compile the fixture.", model_dir, argv)

    root = tmp_path.resolve()
    assert arguments == CompileArguments(
        models=[root / "model.onnx"],
        output_dir=root / "out",
        build_profile="fixture",
        dataset=root / "cal.tar.gz",
        fidelity_dataset=root / "fidelity",
    )


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("valid", None),
        ("other_invocation", "a build profile compiles in one invocation named after it"),
        ("not_onnx", "pass one --model, the verified ONNX source, not "),
        ("two_models", "pass one --model, the verified ONNX source, not "),
        ("missing_model", "model does not exist: "),
        ("missing_dataset", "dataset does not exist: "),
        ("fidelity_not_passed", "model.yaml declares numerical_fidelity; pass --fidelity-dataset"),
        ("missing_fidelity_dataset", "fidelity dataset does not exist: "),
        ("fidelity_undeclared", None),
    ],
)
def test_parse_arguments_rejects_an_invocation_the_runner_would_not_make(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], case: str, message: str | None
) -> None:
    model_dir = _model_dir(tmp_path, None if case == "fidelity_undeclared" else FIDELITY)
    for name in ("model.onnx", "model.npz", "cal.tar.gz", "fidelity.tar.gz"):
        (tmp_path / name).touch()
    if case == "missing_model":
        (tmp_path / "model.onnx").unlink()
    options = {
        "--model": tmp_path / ("model.npz" if case == "not_onnx" else "model.onnx"),
        "--output-dir": tmp_path / "out",
        "--build-profile": "fixture",
        "--compile-invocation": "other" if case == "other_invocation" else "fixture",
        "--dataset": tmp_path / ("absent.tar.gz" if case == "missing_dataset" else "cal.tar.gz"),
        "--fidelity-dataset": tmp_path / ("absent.tar.gz" if case == "missing_fidelity_dataset" else "fidelity.tar.gz"),
    }
    if case in {"fidelity_not_passed", "fidelity_undeclared"}:
        del options["--fidelity-dataset"]
    argv = [str(item) for option in options.items() for item in option]
    if case == "two_models":
        argv += ["--model", str(tmp_path / "model.onnx")]

    if message is None:
        parsed = parse_arguments("Compile the fixture.", model_dir, argv)
        expected = None if case == "fidelity_undeclared" else (tmp_path / "fidelity.tar.gz").resolve()
        assert parsed.fidelity_dataset == expected
    else:
        with pytest.raises(SystemExit) as stopped:
            parse_arguments("Compile the fixture.", model_dir, argv)
        assert stopped.value.code == 2
        assert message in capsys.readouterr().err


def test_parse_arguments_accepts_a_model_onnx_link_to_a_file_without_the_suffix(tmp_path: Path) -> None:
    model_dir = _model_dir(tmp_path)
    blob = tmp_path / "blobs" / ("e" * 64)
    blob.parent.mkdir()
    blob.touch()
    (tmp_path / "model.onnx").symlink_to(blob)
    argv = ["--model", str(tmp_path / "model.onnx"), "--output-dir", str(tmp_path / "out"),
            "--build-profile", "fixture", "--compile-invocation", "fixture"]  # fmt: skip

    arguments = parse_arguments("Compile the fixture.", model_dir, argv)

    assert arguments.models == [blob.resolve()]


def _conversion_argv(tmp_path: Path, names: list[str]) -> list[str]:
    models = [item for name in names for item in ("--model", str(tmp_path / "converted" / name))]
    return [*models, "--output-dir", str(tmp_path / "out"), "--build-profile", "fixture",
            "--compile-invocation", "fixture"]  # fmt: skip


def test_parse_arguments_returns_every_conversion_output_in_declared_order(tmp_path: Path) -> None:
    model_dir = _model_dir(tmp_path, conversion={"outputs": ["backbone.onnx", "decoder.onnx", "prompts.npz"]})
    (tmp_path / "converted").mkdir()
    for name in ("backbone.onnx", "decoder.onnx", "prompts.npz"):
        (tmp_path / "converted" / name).touch()

    arguments = parse_arguments(
        "Compile the fixture.", model_dir, _conversion_argv(tmp_path, ["prompts.npz", "backbone.onnx", "decoder.onnx"])
    )

    converted = (tmp_path / "converted").resolve()
    assert arguments.models == [converted / "backbone.onnx", converted / "decoder.onnx", converted / "prompts.npz"]


@pytest.mark.parametrize(
    ("conversion", "names"),
    [
        ({"outputs": ["backbone.onnx", "decoder.onnx"]}, ["backbone.onnx"]),
        ({"outputs": ["backbone.onnx", "decoder.onnx"]}, ["backbone.onnx", "decoder.onnx", "extra.onnx"]),
        ({"outputs": ["backbone.onnx", "decoder.onnx"]}, ["backbone.onnx", "head.onnx"]),
        ({"outputs": ["backbone.onnx", "decoder.onnx"]}, ["backbone.onnx", "decoder.onnx", "decoder.onnx"]),
        ({}, ["weights.onnx"]),
    ],
)
def test_parse_arguments_requires_exactly_the_declared_conversion_outputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], conversion: dict[str, Any], names: list[str]
) -> None:
    model_dir = _model_dir(tmp_path, conversion=conversion)
    (tmp_path / "converted").mkdir()
    for name in names:
        (tmp_path / "converted" / name).touch()
    expected = ", ".join(conversion.get("outputs", ["model.onnx"]))

    with pytest.raises(SystemExit) as stopped:
        parse_arguments("Compile the fixture.", model_dir, _conversion_argv(tmp_path, names))

    assert stopped.value.code == 2
    assert f"pass one --model per conversion output: {expected}" in capsys.readouterr().err


def test_parse_arguments_requires_each_declared_conversion_output_to_exist(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model_dir = _model_dir(tmp_path, conversion={"outputs": ["backbone.onnx", "decoder.onnx"]})
    (tmp_path / "converted").mkdir()
    (tmp_path / "converted" / "backbone.onnx").touch()

    argv = _conversion_argv(tmp_path, ["backbone.onnx", "decoder.onnx"])

    with pytest.raises(SystemExit):
        parse_arguments("Compile the fixture.", model_dir, argv)

    assert "model does not exist: " in capsys.readouterr().err


def test_parse_arguments_accepts_a_pinned_source_while_conversion_is_declared(tmp_path: Path) -> None:
    model_dir = _model_dir(
        tmp_path, conversion={"outputs": ["backbone.onnx", "decoder.onnx"]}, compile_from_conversion=False
    )
    pinned = tmp_path / "upstream.onnx"
    pinned.touch()
    argv = ["--model", str(pinned), "--output-dir", str(tmp_path / "out"),
            "--build-profile", "fixture", "--compile-invocation", "fixture"]  # fmt: skip

    arguments = parse_arguments("Compile the fixture.", model_dir, argv)

    assert arguments.models == [pinned.resolve()]


def test_component_parameters_reads_one_component_of_a_declared_profile(tmp_path: Path) -> None:
    model_dir = _model_dir(tmp_path)

    parameters = component_parameters(model_dir, "fixture", "model")

    assert parameters == {"precision": "w8a8", "calibration_samples": 20}
    with pytest.raises(ValidationError, match="unknown build profile: w32a32"):
        component_parameters(model_dir, "w32a32", "model")
    with pytest.raises(ValidationError, match="build profile 'fixture' does not include component 'decoder'"):
        component_parameters(model_dir, "fixture", "decoder")


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("valid", None),
        ("absolute", "unsafe MPK member: /etc/model.elf"),
        ("parent", "unsafe MPK member: ../model.elf"),
        ("symlink", "unsafe MPK member: link.elf"),
        ("hardlink", "unsafe MPK member: copy.elf"),
        ("no_manifest", "expected one MPK manifest, found []"),
        ("two_manifests", "expected one MPK manifest, found ['model_mpk.json', 'second_mpk.json']"),
    ],
)
def test_read_mpk_manifest_returns_the_members_and_the_one_manifest(
    tmp_path: Path, case: str, message: str | None
) -> None:
    manifest = {"plugins": [{"processor": "MLA", "sequence": 0}]}
    files = {"model.elf": b"elf", "model_mpk.json": json.dumps(manifest).encode()}
    members = []
    if case in {"absolute", "parent"}:
        files[{"absolute": "/etc/model.elf", "parent": "../model.elf"}[case]] = b"elf"
    if case in {"symlink", "hardlink"}:
        link = tarfile.TarInfo({"symlink": "link.elf", "hardlink": "copy.elf"}[case])
        link.type = tarfile.SYMTYPE if case == "symlink" else tarfile.LNKTYPE
        link.linkname = "model.elf"
        members.append(link)
    if case == "no_manifest":
        del files["model_mpk.json"]
    if case == "two_manifests":
        files["second_mpk.json"] = b"{}"
    archive = _write_mpk(tmp_path / "model_mpk.tar.gz", members, files)

    if message is None:
        assert read_mpk_manifest(archive) == (["model.elf", "model_mpk.json"], manifest)
    else:
        with pytest.raises(RuntimeError) as raised:
            read_mpk_manifest(archive)
        assert str(raised.value) == message


@pytest.mark.parametrize(
    ("github_actions", "level"),
    [("true", logging.DEBUG), ("false", logging.INFO), (None, logging.INFO)],
)
def test_the_compiler_logs_at_debug_only_in_a_github_actions_job(
    monkeypatch: pytest.MonkeyPatch, github_actions: str | None, level: int
) -> None:
    if github_actions is None:
        monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    else:
        monkeypatch.setenv("GITHUB_ACTIONS", github_actions)

    assert compiler_log_level() == level

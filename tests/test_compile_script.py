"""The helpers every ONNX compile.py shares: tools/model_utils/compile.py."""

from __future__ import annotations

import io
import json
import logging
import tarfile
from pathlib import Path
from typing import Any

import pytest
import yaml
from model_registry.errors import ValidationError
from model_utils.compile import (
    CompileArguments,
    audit_float32_single_mla_mpk,
    audit_single_mla_mpk,
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    read_mpk_manifest,
    run_in_subprocess,
    temporary_build_dir,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "fixture_model" / "model.yaml"
# A docstring's example command, whose backslash continuations --help must print line for line.
EXAMPLE = """Compile the fixture.

    python -m pip install --no-deps -e .  # once per Model Compiler environment
    python models/fixture/scripts/compile.py \\
        --model build/fixture/onnx/model.onnx \\
        --build-profile w8a8 \\
        --output-dir build/fixture/w8a8
"""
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
        "--model",
        str(tmp_path / "work" / ".." / "model.onnx"),
        "--output-dir",
        str(tmp_path / "out"),
        "--build-profile",
        "fixture",
        "--compile-invocation",
        "fixture",
        "--dataset",
        str(tmp_path / "cal.tar.gz"),
        "--fidelity-dataset",
        str(tmp_path / "fidelity"),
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
        ("omitted_invocation", None),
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
    if case == "omitted_invocation":
        del options["--compile-invocation"]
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


def test_help_keeps_the_example_command_line_for_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        parse_arguments(EXAMPLE, _model_dir(tmp_path), ["--help"])

    assert stopped.value.code == 0
    assert EXAMPLE.strip() in capsys.readouterr().out


def _two_profile_model_dir(tmp_path: Path) -> Path:
    """The fixture model with a w8a8 profile that names a calibration dataset, a w16a16 one that names none, and a
    commented-out w8a16 profile."""
    model_dir = _model_dir(tmp_path, FIDELITY)
    model = yaml.safe_load((model_dir / "model.yaml").read_text(encoding="utf-8"))
    model["calibrations"] = [{"id": "imagenet-2012-cal", "dataset": FIDELITY["dataset"]}]
    model["build_profiles"] = {
        "w8a8": {
            "calibration_dataset": "imagenet-2012-cal",
            "components": {"model": {"parameters": {"precision": "w8a8", "calibration_samples": 20}}},
        },
        "w16a16": {"components": {"model": {"parameters": {"precision": "w16a16"}}}},
    }
    text = yaml.safe_dump(model, sort_keys=False)
    commented = "  # w8a16:\n  #   components:\n  #     model:\n  #       parameters: {precision: w8a16}\n"
    (model_dir / "model.yaml").write_text(text.replace("build_profiles:\n", "build_profiles:\n" + commented))
    return model_dir


def test_help_names_the_declared_profiles_and_their_datasets(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        parse_arguments("Compile the fixture.", _two_profile_model_dir(tmp_path), ["--help"])

    assert stopped.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "w8a8" in text and "w16a16" in text
    assert "imagenet-2012-cal" in text and "--fidelity-dataset" in text
    assert "w8a16" not in text
    assert "--compile-invocation" not in text


def test_help_says_when_no_profile_names_a_dataset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        parse_arguments("Compile the fixture.", _model_dir(tmp_path), ["--help"])

    text = " ".join(capsys.readouterr().out.split())
    assert "--dataset" not in text and "--fidelity-dataset" not in text


def test_parse_arguments_rejects_an_undeclared_profile_naming_the_declared_ones(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "model.onnx").touch()
    argv = ["--model", str(tmp_path / "model.onnx"), "--output-dir", str(tmp_path / "out"), "--build-profile", "w8a16"]

    with pytest.raises(SystemExit) as stopped:
        parse_arguments("Compile the fixture.", _two_profile_model_dir(tmp_path), argv)

    assert stopped.value.code == 2
    assert "invalid choice: 'w8a16' (choose from w8a8, w16a16)" in capsys.readouterr().err


@pytest.mark.parametrize("option", ["--model", "--output-dir", "--dataset", "--fidelity-dataset"])
def test_parse_arguments_refuses_an_empty_path_as_the_current_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], option: str
) -> None:
    model_dir = _model_dir(tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "model.onnx").touch()
    options = {"--model": "model.onnx", "--output-dir": "out", "--build-profile": "fixture", option: ""}
    argv = [item for pair in options.items() for item in pair]

    with pytest.raises(SystemExit) as stopped:
        parse_arguments("Compile the fixture.", model_dir, argv)

    assert stopped.value.code == 2
    assert f"argument {option}: needs a nonempty path; pass . for the current directory" in capsys.readouterr().err


def test_parse_arguments_accepts_dot_for_the_current_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir = _model_dir(tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "model.onnx").touch()
    argv = ["--model", "model.onnx", "--output-dir", ".", "--build-profile", "fixture", "--dataset", "."]

    arguments = parse_arguments("Compile the fixture.", model_dir, argv)

    assert arguments.output_dir == arguments.dataset == tmp_path.resolve()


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


def test_temporary_build_dir_lives_under_runner_temp_and_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))

    with temporary_build_dir() as build_dir:
        assert isinstance(build_dir, Path)
        assert build_dir.is_dir() and build_dir.parent == tmp_path
        (build_dir / "mpk").mkdir()

    assert not build_dir.exists()


@pytest.mark.parametrize("code", [None, 0])
def test_early_compiler_exit_cannot_report_success(code: int | None) -> None:
    with pytest.raises(RuntimeError, match="exited before") as stopped:
        with temporary_build_dir() as build_dir:
            raise SystemExit(code)

    assert isinstance(stopped.value.__cause__, SystemExit)
    assert not build_dir.exists()


@pytest.mark.parametrize(
    ("archives", "message"),
    [
        (["model_mpk.tar.gz"], None),
        ([], "expected one MPK in {directory}, found []"),
        (["a_mpk.tar.gz", "b_mpk.tar.gz"], "expected one MPK in {directory}, found ['a_mpk.tar.gz', 'b_mpk.tar.gz']"),
    ],
)
def test_find_one_mpk_returns_the_one_compiled_archive(
    tmp_path: Path, archives: list[str], message: str | None
) -> None:
    (tmp_path / "model.elf").touch()
    for name in archives:
        (tmp_path / name).touch()

    if message is None:
        assert find_one_mpk(tmp_path) == tmp_path / "model_mpk.tar.gz"
    else:
        with pytest.raises(RuntimeError) as raised:
            find_one_mpk(tmp_path)
        assert str(raised.value) == message.format(directory=tmp_path)


INPUT_BYTES = {"images": 1 * 3 * 4 * 4 * 4}
OUTPUT_BYTES = [8 * 4, 2 * 4]


def _single_mla_manifest(kernel: str) -> dict[str, Any]:
    """A one-segment manifest whose plugins the compiler listed out of sequence order."""
    return {
        "input_nodes": [{"name": "images", "size": INPUT_BYTES["images"]}],
        "plugins": [
            {
                "sequence": 2,
                "processor": "EV74",
                "config_params": {"kernel": kernel},
                "output_nodes": [{"size": size} for size in OUTPUT_BYTES],
            },
            {"sequence": 0, "processor": "EV74", "config_params": {"kernel": "quantization_transform"}},
            {"sequence": 1, "processor": "MLA", "config_params": {}},
        ],
    }


@pytest.mark.parametrize("kernel", ["pass_through", "cast_transform", "dequantization_transform"])
def test_audit_single_mla_mpk_accepts_the_declared_interface_and_output_kernel(tmp_path: Path, kernel: str) -> None:
    files = {"model.elf": b"elf", "model_mpk.json": json.dumps(_single_mla_manifest(kernel)).encode()}
    archive = _write_mpk(tmp_path / "model_mpk.tar.gz", [], files)

    audit_single_mla_mpk(archive, input_bytes=INPUT_BYTES, output_bytes=OUTPUT_BYTES, output_kernel=kernel)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("unsafe", "unsafe MPK member: ../model.elf"),
        ("two_mla", "invalid MPK: MLA=2, ELF=1, host=0, shared_objects=[]"),
        ("a65", "invalid MPK: MLA=1, ELF=1, host=1, shared_objects=[]"),
        ("apu", "invalid MPK: MLA=1, ELF=1, host=1, shared_objects=[]"),
        ("cpu", "invalid MPK: MLA=1, ELF=1, host=1, shared_objects=[]"),
        ("no_elf", "invalid MPK: MLA=1, ELF=0, host=0, shared_objects=[]"),
        ("two_elfs", "invalid MPK: MLA=1, ELF=2, host=0, shared_objects=[]"),
        ("shared_object", "invalid MPK: MLA=1, ELF=1, host=0, shared_objects=['libpost.so.1']"),
        ("input_size", "MPK input interface mismatch: {'images': 1}"),
        ("extra_input", "MPK input interface mismatch: {'images': 192, 'mask': 192}"),
        ("repeated_input", "MPK input interface repeats an input: ['images', 'images']"),
        ("kernel", "MPK output kernel mismatch: 'cast_transform', expected 'pass_through'"),
        ("reordered_outputs", "MPK output interface mismatch: [8, 32]"),
        ("missing_output", "MPK output interface mismatch: [32]"),
    ],
)
def test_audit_single_mla_mpk_rejects_another_layout_or_interface(tmp_path: Path, case: str, message: str) -> None:
    manifest = _single_mla_manifest("cast_transform" if case == "kernel" else "pass_through")
    plugins, inputs = manifest["plugins"], manifest["input_nodes"]
    outputs = plugins[0]["output_nodes"]
    files = {"model.elf": b"elf"}
    if case == "unsafe":
        files["../model.elf"] = b"elf"
    elif case in {"two_mla", "a65", "apu", "cpu"}:
        processor = "MLA" if case == "two_mla" else case
        plugins.append({"sequence": 1, "processor": processor, "config_params": {}})
    elif case == "no_elf":
        del files["model.elf"]
    elif case == "two_elfs":
        files["second.elf"] = b"elf"
    elif case == "shared_object":
        files["libpost.so.1"] = b"so"
    elif case == "input_size":
        inputs[0]["size"] = 1
    elif case == "extra_input":
        inputs.append({"name": "mask", "size": INPUT_BYTES["images"]})
    elif case == "repeated_input":
        inputs.append(dict(inputs[0]))
    elif case == "reordered_outputs":
        outputs.reverse()
    elif case == "missing_output":
        outputs.pop()
    files["model_mpk.json"] = json.dumps(manifest).encode()
    archive = _write_mpk(tmp_path / "model_mpk.tar.gz", [], files)

    with pytest.raises(RuntimeError) as raised:
        audit_single_mla_mpk(archive, input_bytes=INPUT_BYTES, output_bytes=OUTPUT_BYTES, output_kernel="pass_through")
    assert str(raised.value) == message


def _subprocess_ok(marker: Path, value: str) -> None:
    marker.write_text(value, encoding="utf-8")


def _subprocess_fail() -> None:
    raise ValueError("boom")


def _subprocess_system_exit(code: int | None) -> None:
    raise SystemExit(code)


def test_audit_float32_single_mla_mpk_derives_float32_byte_sizes(tmp_path: Path) -> None:
    files = {"model.elf": b"elf", "model_mpk.json": json.dumps(_single_mla_manifest("pass_through")).encode()}
    archive = _write_mpk(tmp_path / "model_mpk.tar.gz", [], files)

    audit_float32_single_mla_mpk(archive, {"images": [1, 3, 4, 4]}, [[1, 8], [1, 2]])
    with pytest.raises(RuntimeError, match="MPK output interface mismatch"):
        audit_float32_single_mla_mpk(archive, {"images": [1, 3, 4, 4]}, [[1, 9], [1, 2]])


def test_run_in_subprocess_succeeds_and_turns_errors_or_zero_exit_into_runtime_error(tmp_path: Path) -> None:
    marker = tmp_path / "done.txt"
    run_in_subprocess(_subprocess_ok, marker=marker, value="ok")
    assert marker.read_text(encoding="utf-8") == "ok"

    with pytest.raises(RuntimeError, match="_subprocess_fail failed with exit code"):
        run_in_subprocess(_subprocess_fail)

    for code in (0, None):
        with pytest.raises(RuntimeError, match="_subprocess_system_exit failed with exit code"):
            run_in_subprocess(_subprocess_system_exit, code=code)

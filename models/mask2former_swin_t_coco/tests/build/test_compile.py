"""Checks of Mask2Former's preprocessing, its compile recipe, and the MPKs a build publishes."""

from __future__ import annotations

import io
import json
import os
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest


@pytest.fixture
def compiler(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("compile")


def test_preprocessing_stretches_and_normalizes(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    image = np.full((300, 400, 3), 128, np.uint8)

    result = calibration.preprocess_image(image)

    size = load_script("surgery").IMAGE_SIZE
    assert (result.shape, result.dtype) == ((size, size, 3), np.float32)
    np.testing.assert_allclose(
        result, np.broadcast_to((128 - calibration.MEAN) / calibration.STD, result.shape), atol=1e-5
    )


def test_build_profile_binds_every_component_in_order(compiler: ModuleType) -> None:
    parameters = compiler._component_parameters("w16a16")

    assert list(parameters) == compiler.COMPONENTS
    assert {item["precision"] for item in parameters.values()} == {"w16a16"}
    with pytest.raises(ValueError, match="no build profile 'w8a8'"):
        compiler._component_parameters("w8a8")


def test_w16a16_is_bf16_weights_and_activations_without_calibration(compiler: ModuleType) -> None:
    compiler.quantization({"precision": "w16a16"})

    arguments = compiler.QuantizationParams.call_args.kwargs
    assert arguments == {
        "calibration_method": compiler.SkipCalibration.return_value,
        "activation_quantization_scheme": compiler.bfloat16_scheme.return_value,
        "weight_quantization_scheme": compiler.bfloat16_scheme.return_value,
    }


def test_quantization_rejects_another_precision(compiler: ModuleType) -> None:
    with pytest.raises(ValueError, match="unsupported precision: w8a8"):
        compiler.quantization({"precision": "w8a8"})


def _mpk_manifest(compiler: ModuleType, component: str) -> dict:
    interface = compiler.INTERFACES[component]
    return {
        "input_nodes": [{"name": name, "size": int(np.prod(shape)) * 4} for name, shape in interface["inputs"].items()],
        "plugins": [
            {"sequence": 0, "processor": "EV74", "config_params": {"kernel": "quantize"}},
            {"sequence": 1, "processor": "MLA", "config_params": {}},
            {
                "sequence": 2,
                "processor": "EV74",
                "config_params": {"kernel": "pass_through"},
                "output_nodes": [{"size": int(np.prod(shape)) * 4} for shape in interface["outputs"].values()],
            },
        ],
    }


def _write_mpk(path: Path, manifest: dict, files: tuple[str, ...] = ("model.elf",)) -> None:
    contents = {name: b"binary" for name in files} | {"model_mpk.json": json.dumps(manifest).encode()}
    with tarfile.open(path, "w:gz") as stream:
        for name, content in contents.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            stream.addfile(info, io.BytesIO(content))


def _drop_an_input(manifest: dict) -> None:
    manifest["input_nodes"].pop()


def _shrink_an_output(manifest: dict) -> None:
    manifest["plugins"][-1]["output_nodes"][0]["size"] = 4


def _add_an_mla_segment(manifest: dict) -> None:
    manifest["plugins"].insert(2, {"sequence": 1, "processor": "MLA", "config_params": {}})


def _add_host_code(manifest: dict) -> None:
    manifest["plugins"].insert(2, {"sequence": 1, "processor": "A65", "config_params": {}})


# The backbone's first component, a deformable layer's two halves, and the last component.
AUDITED = ["backbone_0", "pixel_decoder_2", "pixel_decoder_3", "transformer_decoder"]


@pytest.mark.parametrize("component", AUDITED)
def test_mpk_audit_accepts_one_mla_segment_with_the_declared_interface(
    tmp_path: Path, compiler: ModuleType, component: str
) -> None:
    archive = tmp_path / "model_mpk.tar.gz"
    _write_mpk(archive, _mpk_manifest(compiler, component))

    compiler.audit_mpk(archive, component)


@pytest.mark.parametrize("break_manifest", [_drop_an_input, _shrink_an_output, _add_an_mla_segment, _add_host_code])
@pytest.mark.parametrize("component", AUDITED)
def test_mpk_audit_rejects_another_interface_or_placement(
    tmp_path: Path, compiler: ModuleType, component: str, break_manifest: Callable[[dict], None]
) -> None:
    manifest = _mpk_manifest(compiler, component)
    break_manifest(manifest)
    archive = tmp_path / "model_mpk.tar.gz"
    _write_mpk(archive, manifest)

    with pytest.raises(RuntimeError):
        compiler.audit_mpk(archive, component)


@pytest.mark.parametrize("files", [(), ("model.elf", "other.elf"), ("model.elf", "libhost.so")])
def test_mpk_audit_requires_one_elf_and_no_shared_object(
    tmp_path: Path, compiler: ModuleType, files: tuple[str, ...]
) -> None:
    archive = tmp_path / "model_mpk.tar.gz"
    _write_mpk(archive, _mpk_manifest(compiler, "backbone_0"), files)

    with pytest.raises(RuntimeError, match="invalid backbone_0 MPK"):
        compiler.audit_mpk(archive, "backbone_0")


def test_compiled_build_holds_one_audited_mpk_per_component_in_run_order(compiled: Path, compiler: ModuleType) -> None:
    manifest = json.loads((compiled / "compile-outputs.json").read_text(encoding="utf-8"))
    assert [output["component_id"] for output in manifest["outputs"]] == compiler.COMPONENTS
    assert [graph["component_id"] for graph in manifest["derived_graphs"]] == compiler.COMPONENTS
    for output in manifest["outputs"]:
        compiler.audit_mpk(compiled / output["mpk_path"], output["component_id"])


def test_peak_memory_grows_with_what_the_process_holds(compiler: ModuleType) -> None:
    before = compiler.peak_memory_gib()
    held = np.ones(2**28, np.uint8)

    assert compiler.peak_memory_gib() - before == pytest.approx(held.nbytes / 2**30, abs=0.1)


def test_a_killed_build_process_fails_the_build(compiler: ModuleType) -> None:
    with pytest.raises(RuntimeError, match="exit code 9"):
        compiler.run_in_process(os._exit, 9)


def test_compile_main_rejects_an_unknown_invocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], compiler: ModuleType
) -> None:
    source = tmp_path / "backbone_0.onnx"
    source.touch()
    arguments = ["--model", str(source), "--output-dir", str(tmp_path / "out"), "--build-profile", "w16a16"]
    monkeypatch.setattr(sys, "argv", ["compile.py", *arguments, "--compile-invocation", "model"])

    with pytest.raises(SystemExit) as stopped:
        compiler.main()

    assert stopped.value.code == 2
    assert "a build profile compiles in one invocation named after it" in capsys.readouterr().err

from __future__ import annotations

import io
import json
import sys
import tarfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.conversion import conversion_fingerprint, conversion_outputs
from model_registry.fetch import Fetcher
from model_registry.model import load_model, mpk_filename
from model_registry.package import assemble_package

PROFILE_ID = "w8a16_w16a16"
COMPONENT_IDS = ("vector_estimator", "vocoder")


def _fixture_mpk(directory: Path, name: str, manifest: dict[str, Any]) -> Path:
    archive = directory / name
    with tarfile.open(archive, "w:gz") as stream:
        for member_name, data in (("model.elf", b"elf"), ("fixture_mpk.json", json.dumps(manifest).encode())):
            member = tarfile.TarInfo(member_name)
            member.size = len(data)
            stream.addfile(member, io.BytesIO(data))
    return archive


def test_vector_estimator_runs_both_guidance_branches_in_one_call(load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")
    parameters = recipe._component_parameters(load_model(recipe.MODEL_DIR), PROFILE_ID)
    assert list(parameters) == list(COMPONENT_IDS)
    assert recipe._batch_size(parameters["vector_estimator"]) == 2
    assert recipe._batch_size(parameters["vocoder"]) == 1
    with pytest.raises(ValueError, match="positive"):
        recipe._batch_size({"batch_size": 0})


@pytest.mark.parametrize("component_id", COMPONENT_IDS)
@pytest.mark.parametrize("wrong_output_size", [False, True])
def test_recipe_quantizes_with_the_declared_name_and_audits_the_mpk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_script: Callable[[str], ModuleType],
    component_id: str,
    wrong_output_size: bool,
) -> None:
    recipe = load_script("compile")
    contract = recipe.COMPONENTS[component_id]
    graph = tmp_path / "model.onnx"
    importer, target, quantization = object(), object(), object()
    model = load_model(recipe.MODEL_DIR)
    parameters = recipe._component_parameters(model, PROFILE_ID)[component_id]
    model_name = mpk_filename(model, PROFILE_ID, component_id).removesuffix("_mpk.tar.gz")
    batch_size = recipe._batch_size(parameters)
    output_sizes = [int(np.prod(shape)) * 4 * batch_size for shape in contract["outputs"].values()]

    def onnx_source(path: str, shape_dict: Any = None, *, layout: str | None = None) -> object:
        assert (path, shape_dict, layout) == (str(graph), contract["inputs"], "NCHW")
        return importer

    class Quantized:
        def compile(
            self, output_path: str, *, batch_size: int, compress: bool, preserve: bool, log_level: int,
            layer_norm_use_fp32_intermediates: bool,
        ) -> None:
            assert batch_size == expected_batch
            assert layer_norm_use_fp32_intermediates is True
            manifest = {
                "model_sdk_version": recipe.COMPILER_VERSION,
                "input_nodes": [
                    {"name": name, "size": int(np.prod(shape)) * 4 * batch_size}
                    for name, shape in contract["inputs"].items()
                ],
                "plugins": [{
                    "processor": "MLA",
                    "sequence": 0,
                    "output_nodes": [{"size": size + int(wrong_output_size)} for size in output_sizes],
                }],
            }
            _fixture_mpk(Path(output_path), f"{model_name}_mpk.tar.gz", manifest)

    expected_batch = batch_size
    quantized = Quantized()

    class Loaded:
        def quantize(self, *, calibration_data: Any, quantization_config: Any, model_name: str, log_level: int) -> Any:
            assert quantization_config is quantization
            assert model_name == mpk_filename(model, PROFILE_ID, component_id).removesuffix("_mpk.tar.gz")
            assert calibration_data is None
            return quantized

    loaded = Loaded()

    def load_model_stub(params: object, *, target: object) -> Loaded:
        assert params is importer
        return loaded

    modules = {
        "afe.apis.defines": {"InputName": str, "gen2_target": target},
        "afe.apis.loaded_net": {"load_model": load_model_stub},
        "afe.load.importers.general_importer": {"onnx_source": onnx_source},
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(recipe, "_quantization", lambda _parameters: quantization)

    assert recipe._load_and_quantize(graph, component_id, model_name, parameters) is quantized
    archive = recipe._compile(quantized, tmp_path, component_id, batch_size)
    if wrong_output_size:
        with pytest.raises(RuntimeError, match="public output contract mismatch"):
            recipe.audit_mpk(archive, component_id, batch_size)
    else:
        assert archive.name == mpk_filename(model, PROFILE_ID, component_id)
        assert recipe.audit_mpk(archive, component_id, batch_size)["output_sizes"] == output_sizes


@pytest.mark.parametrize("precision", ["w8a16", "w16a16"])
def test_neither_precision_calibrates(
    monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType], precision: str
) -> None:
    recipe = load_script("compile")
    defines = ModuleType("afe.apis.defines")
    for name in ("QuantizationParams", "SkipCalibration", "bfloat16_scheme", "quantization_scheme"):
        setattr(defines, name, MagicMock(name=name))
    defines.RequantizationMode = SimpleNamespace(sima="sima")
    monkeypatch.setitem(sys.modules, "afe.apis.defines", defines)
    recipe._quantization({"precision": precision})
    options = defines.QuantizationParams.call_args.kwargs
    # BF16 activations for both; INT8 per-channel weights only for w8a16.
    assert options["activation_quantization_scheme"] is defines.bfloat16_scheme.return_value
    if precision == "w8a16":
        defines.quantization_scheme.assert_called_once_with(asymmetric=False, per_channel=True, bits=8)
        assert options["weight_quantization_scheme"] is defines.quantization_scheme.return_value
    else:
        defines.quantization_scheme.assert_not_called()
        assert options["weight_quantization_scheme"] is defines.bfloat16_scheme.return_value
    defines.SkipCalibration.assert_called_once_with()
    assert options["calibration_method"] is defines.SkipCalibration.return_value
    assert (options["requantization_mode"], options["per_token_quant"]) == ("sima", False)
    with pytest.raises(ValueError, match="unsupported precision"):
        recipe._quantization({"precision": "w4a8"})


def test_build_outputs(compiled: Path, model_dir: Path, build_profile: str, load_script) -> None:
    recipe = load_script("compile")
    model = load_model(model_dir)
    report = json.loads((compiled / "compile-report.json").read_text())["components"]
    for component, batch in (("vector_estimator", 2), ("vocoder", 1)):
        mpk = compiled / component / mpk_filename(model, build_profile, component)
        assert recipe.audit_mpk(mpk, component, batch)["mla_plugins"] == 1
        assert report[component]["batch_size"] == batch
        scores = report[component]["quantized_verification"]
        assert len(scores) == len(recipe.PROMPTS)
        if component == "vector_estimator":
            assert all(item["latent_snr_db"] > 0 for item in scores)
        else:
            assert all(np.isfinite(item["waveform_snr_db"]) for item in scores)
    outputs = json.loads((compiled / "compile-outputs.json").read_text())
    actual = {item["path"]: item["sha256"] for item in outputs["runtime_files"]}
    expected = {f"blue_v3/{name}" for name in conversion_outputs(model_dir)[2:] if name != "english.npz"}
    expected.update(f"blue_v3/polyg2p_data/{name}" for name in ("en.lex", "en.g2p", "en-large.g2p"))
    expected.update({"licenses/NOTICE", "blue_v3/guidance.npz"})
    with np.load(compiled / "blue_v3/guidance.npz") as reference:
        assert reference["ids"].size == len(recipe.PROMPTS[0])
        assert reference["seed"].item() == 11
        velocities = reference["velocities"]
        assert velocities.shape == (8, 2, velocities.shape[2], 144)
        assert np.isfinite(velocities).all()
        assert not np.array_equal(velocities[:, 0], velocities[:, 1])
    assert actual == {name: recipe.sha256(compiled / name) for name in expected}


def test_package_ships_the_vocoder_modification_notice(tmp_path, model_dir, load_script, monkeypatch):
    recipe = load_script("compile")
    model = load_model(model_dir)
    repository = model_dir.parents[1]
    profile = tmp_path / "compiled" / model_dir.name / PROFILE_ID
    selection = {"sha256": "a" * 64, "conversion_fingerprint": conversion_fingerprint(repository, model)}
    monkeypatch.setenv("MODEL_REGISTRY_CONVERSIONS", json.dumps({model_dir.name: selection}))
    for component in COMPONENT_IDS:
        directory = profile / component
        directory.mkdir(parents=True)
        archive = _fixture_mpk(directory, mpk_filename(model, PROFILE_ID, component), {})
        result = {
            "archive": archive.name, "sha256": recipe.sha256(archive), "size_bytes": archive.stat().st_size,
            "provenance": {
                "model_id": model_dir.name, "build_profile_id": PROFILE_ID, "component_id": component,
                "target": "modalix", "source_sha256": selection["sha256"],
            },
        }
        (directory / "compile-result.json").write_text(json.dumps(result))

    assets = tmp_path / "assets"
    assets.mkdir()
    tables = assets / "blue_v3_runtime_data.npz"
    tables.write_bytes(b"runtime tables")
    vocoder = profile / "vocoder" / mpk_filename(model, PROFILE_ID, "vocoder")
    outputs = {"runtime_files": recipe._ship_supporting_files(assets, profile, vocoder)}
    (profile / "compile-outputs.json").write_text(json.dumps(outputs))
    # Keep upstream licenses offline while exercising their actual install paths.
    license_file = tmp_path / "LICENSE"
    license_file.write_text("upstream license")
    monkeypatch.setattr(Fetcher, "fetch", lambda self, source: (license_file, True))

    package = assemble_package(
        repository=repository, model_id=model_dir.name, build_profile_id=PROFILE_ID, package_id="default",
        compiled_dir=tmp_path / "compiled", output_dir=tmp_path,
    )

    package_dir = tmp_path / model_dir.name / PROFILE_ID / "packages" / "default"
    with zipfile.ZipFile(package_dir / package["archive"]) as bundle:
        assert bundle.read("blue_v3/blue_v3_runtime_data.npz") == tables.read_bytes()
        assert "licenses/LICENSE.OpenRAIL-M" in bundle.namelist()
        notice = bundle.read("licenses/NOTICE").decode()
        assert vocoder.name in notice
        assert "SiMa.ai rewrote, quantized and compiled the vocoder" in notice


def test_signal_check_rejects_bad_audio(load_script):
    recipe = load_script("compile")
    signal = np.ones(10)
    assert recipe._snr(signal, signal / 2) == pytest.approx(6.0206, abs=1e-4)
    for invalid in (np.zeros(10), np.full(10, np.nan), np.full(10, np.inf), np.ones(11)):
        with pytest.raises(ValueError):
            recipe._snr(signal, invalid)


def test_compile_checks_both_trajectories(tmp_path, load_script, monkeypatch):
    recipe = load_script("compile")
    reference = MagicMock()
    monkeypatch.setattr(recipe, "_session", lambda _: reference)
    expected = np.ones((1, 144, 1, 192), np.float32)
    actual = expected.copy()
    actual[..., :2] *= 0.9
    monkeypatch.setattr(recipe, "_denoise", lambda *_: (expected, actual, 2))
    results = recipe._verify(None, "vector_estimator", None, tmp_path, tmp_path)
    assert results[0]["latent_snr_db"] == pytest.approx(20.0)
    reference.run.side_effect = lambda _, feed: [np.repeat(feed["latent"], 6, axis=-1)]
    monkeypatch.setattr(recipe, "_execute", lambda _, component, feed: np.repeat(feed["latent"], 6, axis=-1))
    results = recipe._verify(None, "vocoder", None, tmp_path, tmp_path)
    assert results[0]["waveform_snr_db"] == pytest.approx(20.0)

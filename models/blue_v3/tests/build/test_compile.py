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
from model_registry.conversion import conversion_fingerprint
from model_registry.errors import ValidationError
from model_registry.fetch import Fetcher, sha256_file
from model_registry.model import conversion_outputs, load_model, mpk_filename
from model_registry.package import assemble_package
from model_utils.compile import audit_float32_single_mla_mpk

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
    parameters = {
        component_id: recipe.component_parameters(recipe.MODEL_DIR, PROFILE_ID, component_id)
        for component_id in COMPONENT_IDS
    }
    assert recipe._batch_size(parameters["vector_estimator"]) == 2
    assert recipe._batch_size(parameters["vocoder"]) == 1
    with pytest.raises(ValueError, match="positive"):
        recipe._batch_size({"batch_size": 0})


@pytest.mark.parametrize("component_id", COMPONENT_IDS)
@pytest.mark.parametrize(
    ("fault", "message"),
    [
        (None, None),
        ("repeated_input", "MPK input interface repeats an input"),
        ("output_kernel", "MPK output kernel mismatch"),
        ("batch_size", "MPK input interface mismatch"),
    ],
)
def test_recipe_quantizes_with_the_declared_name_and_audits_the_mpk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_script: Callable[[str], ModuleType],
    component_id: str,
    fault: str | None,
    message: str | None,
) -> None:
    recipe = load_script("compile")
    contract = recipe.COMPONENTS[component_id]
    graph = tmp_path / "model.onnx"
    graph.write_bytes(component_id.encode())
    importer, target, quantization = object(), object(), object()
    model = load_model(recipe.MODEL_DIR)
    parameters = recipe.component_parameters(recipe.MODEL_DIR, PROFILE_ID, component_id)
    model_name = mpk_filename(model, PROFILE_ID, component_id).removesuffix("_mpk.tar.gz")
    expected_batch = recipe._batch_size(parameters)

    def onnx_source(path: str, shape_dict: Any = None, *, layout: str | None = None) -> object:
        assert (path, shape_dict, layout) == (str(graph), contract["inputs"], "NCHW")
        return importer

    class Quantized:
        def compile(
            self, output_path: str, *, batch_size: int, log_level: int, layer_norm_use_fp32_intermediates: bool
        ) -> None:
            assert batch_size == expected_batch
            assert layer_norm_use_fp32_intermediates is True
            built_batch = batch_size + int(fault == "batch_size")
            inputs = [
                {"name": name, "size": int(np.prod(shape)) * 4 * built_batch}
                for name, shape in contract["inputs"].items()
            ]
            if fault == "repeated_input":
                inputs.append(inputs[0])
            kernel = "pass_through" if fault == "output_kernel" else "cast_transform"
            manifest = {
                "model_sdk_version": recipe.COMPILER_VERSION,
                "input_nodes": inputs,
                "plugins": [
                    {"processor": "MLA", "sequence": 0, "output_nodes": []},
                    {
                        "processor": "EV74",
                        "sequence": 1,
                        "config_params": {"kernel": kernel},
                        "output_nodes": [
                            {"size": int(np.prod(shape)) * 4 * built_batch} for shape in contract["outputs"].values()
                        ],
                    },
                ],
            }
            _fixture_mpk(Path(output_path), f"{model_name}_mpk.tar.gz", manifest)

    class Loaded:
        def quantize(self, *, calibration_data: Any, quantization_config: Any, model_name: str, log_level: int) -> Any:
            assert quantization_config is quantization
            assert model_name == mpk_filename(model, PROFILE_ID, component_id).removesuffix("_mpk.tar.gz")
            assert calibration_data is None
            return Quantized()

    def load_model_stub(params: object, *, target: object) -> Loaded:
        assert params is importer
        return Loaded()

    modules = {
        "afe.apis.defines": {"InputName": str, "gen2_target": target},
        "afe.apis.loaded_net": {"load_model": load_model_stub},
        "afe.load.importers.general_importer": {"onnx_source": onnx_source},
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(recipe, "quantization_config", lambda _parameters: quantization)
    verification = [{"snr_db": 20.0}]
    monkeypatch.setattr(recipe, "verify_estimator", lambda *_: verification)
    monkeypatch.setattr(recipe, "verify_vocoder", lambda *_: verification)
    work_dir = tmp_path / "work"
    arguments = (component_id, graph, tmp_path, tmp_path, work_dir, PROFILE_ID, parameters)

    if fault:
        with pytest.raises(RuntimeError, match=message):
            recipe.compile_component(*arguments)
        return

    recipe.compile_component(*arguments)

    report = json.loads((work_dir / recipe.COMPILE_REPORT).read_text(encoding="utf-8"))
    assert report["mpk"] == mpk_filename(model, PROFILE_ID, component_id)
    assert report["derived_graph_sha256"] == sha256_file(graph)[0]
    assert report["batch_size"] == expected_batch
    assert report["quantized_verification"] == verification


def test_an_undeclared_profile_stops_before_any_output(tmp_path: Path, load_script) -> None:
    recipe = load_script("compile")
    with pytest.raises(ValidationError):
        recipe.compile_model([tmp_path] * 3, "w4a8", tmp_path / "output")
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("precision", ["w8a16", "w16a16"])
def test_neither_precision_calibrates(
    monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType], precision: str
) -> None:
    quantize = load_script("quantize")
    defines = ModuleType("afe.apis.defines")
    for name in ("QuantizationParams", "SkipCalibration", "bfloat16_scheme", "quantization_scheme"):
        setattr(defines, name, MagicMock(name=name))
    defines.RequantizationMode = SimpleNamespace(sima="sima")
    monkeypatch.setitem(sys.modules, "afe.apis.defines", defines)
    quantize.quantization_config({"precision": precision})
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
        quantize.quantization_config({"precision": "w4a8"})


def test_build_outputs(compiled: Path, model_dir: Path, build_profile: str, load_script) -> None:
    recipe = load_script("compile")
    model = load_model(model_dir)
    report = json.loads((compiled / "compile-report.json").read_text())["components"]
    for component, batch in (("vector_estimator", 2), ("vocoder", 1)):
        contract = recipe.COMPONENTS[component]
        audit_float32_single_mla_mpk(
            compiled / component / mpk_filename(model, build_profile, component),
            {name: (batch, *shape[1:]) for name, shape in contract["inputs"].items()},
            [(batch, *shape[1:]) for shape in contract["outputs"].values()],
            output_kernel="cast_transform",
        )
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
    assert actual == {name: sha256_file(compiled / name)[0] for name in expected}


def test_one_invocation_packages_both_mpks_the_runtime_files_and_the_change_notice(
    tmp_path: Path, model_dir: Path, load_script, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = load_script("compile")
    model = load_model(model_dir)
    repository = model_dir.parents[1]
    selection = {"sha256": "a" * 64, "conversion_fingerprint": conversion_fingerprint(repository, model)}
    monkeypatch.setenv("MODEL_REGISTRY_CONVERSIONS", json.dumps({model_dir.name: selection}))
    names = conversion_outputs(model_dir)
    # A verified file can arrive under its content address, so only its position names it.
    models = [tmp_path / f"sha256_{index}" for index in range(len(names))]
    for path, name in zip(models, names, strict=True):
        if name == "english.npz":
            np.savez(tmp_path / "english.npz", **{"en.lex": np.frombuffer(b"lexicon", np.uint8)})
            (tmp_path / "english.npz").rename(path)
        else:
            path.write_bytes(name.encode())
    compiled_components = []

    def run_in_subprocess(target, *, component_id, graph, runtime_dir, latents_dir, work_dir, profile_id, parameters):
        assert target is recipe.compile_component
        compiled_components.append((component_id, graph))
        assert (runtime_dir / "text_encoder.onnx").read_bytes() == b"text_encoder.onnx"
        # The first component's check adds the reference that accuracy.py reads.
        if component_id == "vector_estimator":
            (runtime_dir / "guidance.npz").write_bytes(b"guidance")
        (work_dir / "compiled").mkdir(parents=True)
        name = mpk_filename(model, profile_id, component_id)
        _fixture_mpk(work_dir / "compiled", name, {})
        report = {"mpk": name, "derived_graph_sha256": component_id * 2}
        (work_dir / recipe.COMPILE_REPORT).write_text(json.dumps(report), encoding="utf-8")

    monkeypatch.setattr(recipe, "run_in_subprocess", run_in_subprocess)
    output = tmp_path / "compiled" / model_dir.name / PROFILE_ID

    archives = recipe.compile_model(models, PROFILE_ID, output)

    assert compiled_components == list(zip(COMPONENT_IDS, models[:2], strict=True))
    outputs = json.loads((output / "compile-outputs.json").read_text(encoding="utf-8"))
    assert [item["mpk_path"] for item in outputs["outputs"]] == [
        f"{component_id}/{archives[component_id].name}" for component_id in COMPONENT_IDS
    ]
    listed = {item["path"]: item["sha256"] for item in outputs["runtime_files"]}
    expected = {f"blue_v3/{name}" for name in names[2:] if name != "english.npz"}
    assert set(listed) == expected | {"blue_v3/polyg2p_data/en.lex", "blue_v3/guidance.npz", "licenses/NOTICE"}
    assert listed == {name: sha256_file(output / name)[0] for name in listed}
    report = json.loads((output / recipe.COMPILE_REPORT).read_text(encoding="utf-8"))
    assert report["source_sha256"] == {
        name: sha256_file(path)[0] for name, path in zip(names[:2], models[:2], strict=True)
    }
    with pytest.raises(FileExistsError):
        recipe.compile_model(models, PROFILE_ID, output)

    # Assemble the package a customer downloads. Keep upstream licenses offline and use their install paths.
    for component_id, archive in archives.items():
        result = {
            "archive": archive.name,
            "sha256": sha256_file(archive)[0],
            "size_bytes": archive.stat().st_size,
            "provenance": {
                "model_id": model_dir.name,
                "build_profile_id": PROFILE_ID,
                "component_id": component_id,
                "target": "modalix",
                "source_sha256": selection["sha256"],
            },
        }
        (archive.parent / "compile-result.json").write_text(json.dumps(result))
    license_file = tmp_path / "LICENSE"
    license_file.write_text("upstream license")
    monkeypatch.setattr(Fetcher, "fetch", lambda self, source: (license_file, True))

    package = assemble_package(
        repository=repository,
        model_id=model_dir.name,
        build_profile_id=PROFILE_ID,
        package_id="default",
        compiled_dir=tmp_path / "compiled",
        output_dir=tmp_path,
    )

    package_dir = tmp_path / model_dir.name / PROFILE_ID / "packages" / "default"
    with zipfile.ZipFile(package_dir / package["archive"]) as bundle:
        assert bundle.read("blue_v3/polyg2p_data/en.lex") == b"lexicon"
        assert "licenses/LICENSE.OpenRAIL-M" in bundle.namelist()
        notice = bundle.read("licenses/NOTICE").decode()
        assert archives["vocoder"].name in notice
        assert "SiMa.ai rewrote, quantized and compiled the vocoder" in notice


def test_signal_check_rejects_bad_audio(load_script) -> None:
    signal_to_noise_db = load_script("utils.compile_helpers").signal_to_noise_db
    signal = np.ones(10)
    assert signal_to_noise_db(signal, signal / 2) == pytest.approx(6.0206, abs=1e-4)
    for invalid in (np.zeros(10), np.full(10, np.nan), np.full(10, np.inf), np.ones(11)):
        with pytest.raises(ValueError):
            signal_to_noise_db(signal, invalid)


def test_the_vocoder_check_decodes_both_estimator_trajectories(tmp_path: Path, load_script, monkeypatch) -> None:
    recipe = load_script("compile")
    helpers = load_script("utils.compile_helpers")
    latent_mask = np.zeros((1, 1, 1, 192), np.float32)
    latent_mask[..., :2] = 1
    branches = ({"text_emb": np.float32(2)}, {"text_emb": np.float32(1)})
    conditioning = helpers.Conditioning(
        [1, 2], 2, np.zeros((1, 144, 1, 192), np.float32), np.zeros(8), {"latent_mask": latent_mask}, branches
    )
    monkeypatch.setattr(recipe, "estimator_conditioning", lambda *_: conditioning)

    def predict(feeds):
        if "latent" in feeds:
            return np.repeat(feeds["latent"], 6, axis=-1)
        return np.ones((1, 144, 1, 192), np.float32) * feeds["text_emb"]

    monkeypatch.setattr(recipe, "open_session", lambda _: SimpleNamespace(run=lambda _, feeds: [predict(feeds)]))
    # The quantized estimator is 10% low in both branches, and the quantized vocoder adds no error.
    monkeypatch.setattr(
        recipe, "execute", lambda _, component, feeds: predict(feeds) * (0.9 if component == "vector_estimator" else 1)
    )

    estimator = recipe.verify_estimator(tmp_path, None, tmp_path, tmp_path)
    vocoder = recipe.verify_vocoder(tmp_path, None, tmp_path)

    assert [item["latent_snr_db"] for item in estimator] == [pytest.approx(20, abs=1e-3)] * len(recipe.PROMPTS)
    assert [item["waveform_snr_db"] for item in vocoder] == [pytest.approx(20, abs=1e-3)] * len(recipe.PROMPTS)
    with np.load(tmp_path / "guidance.npz") as reference:
        assert reference["velocities"].shape == (8, 2, 2, 144)
        assert [reference["velocities"][:, slot].mean() for slot in (0, 1)] == [2, 1]
        assert (reference["seed"], reference["ids"].tolist()) == (11, [1, 2])

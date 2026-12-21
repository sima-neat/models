from __future__ import annotations

import builtins
import hashlib
import io
import json
import os
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml
from model_registry.conversion import conversion_outputs
from model_registry.model import load_model, mpk_filename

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


def test_vector_surgery_import_does_not_require_onnxruntime(
    monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    original_import = builtins.__import__

    def without_runtime(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "onnxruntime":
            raise ModuleNotFoundError(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_runtime)
    assert callable(load_script("vector_transforms").optimize)


def test_vector_estimator_runs_both_guidance_branches_in_one_call(load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")
    parameters = {
        component_id: recipe.component_parameters(recipe.MODEL_DIR, PROFILE_ID, component_id)
        for component_id in COMPONENT_IDS
    }
    assert [component["id"] for component in load_model(recipe.MODEL_DIR)["components"]] == list(COMPONENT_IDS)
    assert recipe._batch_size(parameters["vector_estimator"]) == 2
    assert recipe._batch_size(parameters["vocoder"]) == 1
    with pytest.raises(ValueError, match="positive"):
        recipe._batch_size({"batch_size": 0})


def test_the_cpu_files_come_from_the_revision_the_graphs_compile_from(model_dir: Path) -> None:
    # The text encoder feeds the vector estimator, so both come from one Supertone revision.
    authored = yaml.safe_load((model_dir / "model.yaml").read_text(encoding="utf-8"))
    compiled_from = authored["conversion"]["source"]
    for resource in authored["resources"].values():
        pin = resource["source"]
        assert (pin["repository"], pin["revision"]) == (compiled_from["repository"], compiled_from["revision"])


def _runtime_data(path: Path, runtime: ModuleType) -> Path:
    """Write stand-ins for the two tables the vector estimator's verification sample reads."""
    np.savez(
        path,
        conditional_style_key=np.zeros((1, 50, 256), np.float32),
        **{runtime.ROPE_TABLE_KEY: np.zeros(runtime.ROPE_BANK_SHAPE, np.float32)},
    )
    return path


@pytest.mark.parametrize("component_id", COMPONENT_IDS)
@pytest.mark.parametrize("wrong_output_size", [False, True])
def test_recipe_quantizes_verifies_and_audits_each_component(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_script: Callable[[str], ModuleType],
    component_id: str,
    wrong_output_size: bool,
) -> None:
    recipe = load_script("compile")
    contract = recipe.COMPONENTS[component_id]
    graph = tmp_path / "model.onnx"
    graph.write_bytes(component_id.encode())
    runtime_data = _runtime_data(tmp_path / "runtime.npz", load_script("runtime_inputs"))
    reference = [np.ones(shape, np.float32) for shape in contract["outputs"].values()]
    importer, target, quantization = object(), object(), object()
    model = load_model(recipe.MODEL_DIR)
    parameters = recipe.component_parameters(recipe.MODEL_DIR, PROFILE_ID, component_id)
    model_name = mpk_filename(model, PROFILE_ID, component_id).removesuffix("_mpk.tar.gz")
    batch_size = recipe._batch_size(parameters)
    output_sizes = [int(np.prod(shape)) * 4 * batch_size for shape in contract["outputs"].values()]

    def onnx_source(path: str, shape_dict: Any = None, *, layout: str | None = None) -> object:
        assert (path, shape_dict, layout) == (str(graph), contract["inputs"], "NCHW")
        return importer

    class Quantized:
        def execute(self, *, inputs: dict[str, np.ndarray], use_jax: bool) -> list[np.ndarray]:
            assert use_jax is True
            assert {name: value.shape for name, value in inputs.items()} == {
                name: (batch, height, width, channels)
                for name, (batch, channels, height, width) in contract["inputs"].items()
            }
            # The compiler returns channels last.
            return [value.transpose(0, 2, 3, 1) + np.float32(0.25) for value in reference]

        def compile(
            self, output_path: str, *, batch_size: int, log_level: int, layer_norm_use_fp32_intermediates: bool
        ) -> None:
            assert batch_size == expected_batch
            assert layer_norm_use_fp32_intermediates is True
            manifest = {
                "model_sdk_version": recipe.COMPILER_VERSION,
                "input_nodes": [
                    {"name": name, "size": int(np.prod(shape)) * 4 * batch_size}
                    for name, shape in contract["inputs"].items()
                ],
                "plugins": [
                    {
                        "processor": "MLA",
                        "sequence": 0,
                        "output_nodes": [{"size": size + int(wrong_output_size)} for size in output_sizes],
                    }
                ],
            }
            _fixture_mpk(Path(output_path), f"{model_name}_mpk.tar.gz", manifest)

    expected_batch = batch_size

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

    monkeypatch.setattr(recipe, "reference_outputs", lambda path, inputs: reference)
    work_dir = tmp_path / "work"
    arguments = (component_id, graph, runtime_data, work_dir, PROFILE_ID, parameters)

    if wrong_output_size:
        with pytest.raises(RuntimeError, match="public output contract mismatch"):
            recipe.compile_component(*arguments)
        return

    recipe.compile_component(*arguments)

    archive = work_dir / "compiled" / mpk_filename(model, PROFILE_ID, component_id)
    report = json.loads((work_dir / recipe.COMPILE_REPORT).read_text(encoding="utf-8"))
    assert report["mpk"] == archive.name and report["batch_size"] == batch_size
    assert report["derived_graph_sha256"] == hashlib.sha256(component_id.encode()).hexdigest()
    assert report["mpk_audit"] == recipe.audit_mpk(archive, component_id, batch_size)
    assert report["mpk_audit"]["output_sizes"] == output_sizes
    assert [item["max_absolute_error"] for item in report["quantized_verification"]] == [0.25] * len(reference)


@pytest.mark.parametrize("content_addressed", [False, True], ids=["declared-names", "content-addressed"])
def test_one_invocation_writes_both_mpks_and_compile_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType], content_addressed: bool
) -> None:
    recipe = load_script("compile")
    model = load_model(recipe.MODEL_DIR)
    estimator_name, vocoder_name, runtime_data_name = conversion_outputs(recipe.MODEL_DIR)
    compiled_components: list[tuple[str, Path, Path]] = []

    def run_in_subprocess(
        target: Any,
        *,
        component_id: str,
        graph: Path,
        runtime_data: Path,
        work_dir: Path,
        profile_id: str,
        parameters: dict[str, Any],
    ) -> None:
        assert target is recipe.compile_component
        compiled_components.append((component_id, graph, runtime_data))
        (work_dir / "compiled").mkdir(parents=True)
        name = mpk_filename(model, profile_id, component_id)
        _fixture_mpk(work_dir / "compiled", name, {})
        report = {"mpk": name, "derived_graph_sha256": component_id * 2, "batch_size": recipe._batch_size(parameters)}
        (work_dir / recipe.COMPILE_REPORT).write_text(json.dumps(report), encoding="utf-8")

    monkeypatch.setattr(recipe, "run_in_subprocess", run_in_subprocess)
    converted = tmp_path / "converted"
    converted.mkdir()
    input_names = (
        ("sha256_a", "sha256_b", "sha256_c") if content_addressed else (estimator_name, vocoder_name, runtime_data_name)
    )
    estimator, vocoder, runtime_data = (converted / name for name in input_names)
    estimator.write_bytes(b"vector")
    vocoder.write_bytes(b"vocoder")
    runtime_data.write_bytes(b"tables")
    output = tmp_path / "out"

    archives = recipe.compile_model(estimator, vocoder, runtime_data, PROFILE_ID, output)

    assert compiled_components == [("vector_estimator", estimator, runtime_data), ("vocoder", vocoder, runtime_data)]
    for component_id in COMPONENT_IDS:
        assert archives[component_id] == output / component_id / mpk_filename(model, PROFILE_ID, component_id)
        assert archives[component_id].is_file()
    outputs = json.loads((output / "compile-outputs.json").read_text(encoding="utf-8"))
    assert (outputs["model_id"], outputs["build_profile_id"], outputs["compile_invocation_id"]) == (
        "supertonic_3",
        PROFILE_ID,
        PROFILE_ID,
    )
    assert [item["component_id"] for item in outputs["outputs"]] == list(COMPONENT_IDS)
    assert [item["mpk_path"] for item in outputs["outputs"]] == [
        f"{component_id}/{mpk_filename(model, PROFILE_ID, component_id)}" for component_id in COMPONENT_IDS
    ]
    assert outputs["derived_graphs"] == [
        {"component_id": component_id, "sha256": component_id * 2} for component_id in COMPONENT_IDS
    ]
    assert (output / runtime_data_name).read_bytes() == b"tables"
    # The package carries the runtime tables, so the compile declares them with their checksum.
    assert outputs["runtime_files"] == [{"path": runtime_data_name, "sha256": hashlib.sha256(b"tables").hexdigest()}]
    report = json.loads((output / "compile-report.json").read_text(encoding="utf-8"))
    assert report["components"]["vector_estimator"]["batch_size"] == 2
    assert report["source_sha256"] == {
        estimator_name: hashlib.sha256(b"vector").hexdigest(),
        vocoder_name: hashlib.sha256(b"vocoder").hexdigest(),
    }
    with pytest.raises(FileExistsError):
        recipe.compile_model(estimator, vocoder, runtime_data, PROFILE_ID, output)


def test_a_compile_process_that_stops_early_is_a_failure(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")

    recipe.run_in_subprocess(os.mkdir, path=tmp_path / "build")
    assert (tmp_path / "build").is_dir()

    with pytest.raises(RuntimeError, match="mkdir failed with exit code 1"):
        recipe.run_in_subprocess(os.mkdir, path=tmp_path / "build")
    # The compiler stops with a bare SystemExit, as sys.exit() does, which alone ends a process with code 0.
    with pytest.raises(RuntimeError, match="exit failed with exit code 1"):
        recipe.run_in_subprocess(sys.exit)


def test_runtime_inputs_are_deterministic_and_length_selected(load_script: Callable[[str], ModuleType]) -> None:
    runtime = load_script("runtime_inputs")

    first = runtime.build_time_table(8)
    np.testing.assert_array_equal(first, runtime.build_time_table(8))
    assert first.shape == (8, 1, 64, 1, 1)
    with pytest.raises(ValueError, match="positive"):
        runtime.build_time_table(0)

    rope_bank = np.zeros(runtime.ROPE_BANK_SHAPE, dtype=np.float32)
    for index in range(runtime.MAX_SEQUENCE_LENGTH):
        rope_bank[index].fill(index + 1)
    latent_mask = np.zeros((1, 1, 1, runtime.MAX_SEQUENCE_LENGTH), dtype=np.float32)
    text_mask = np.zeros((1, runtime.MAX_SEQUENCE_LENGTH, 1, 1), dtype=np.float32)
    latent_mask[..., :3] = 1
    text_mask[:, :5, ...] = 1

    packed = runtime.pack_rope_input(rope_bank, latent_mask, text_mask)
    assert packed.shape == runtime.ROPE_INPUT_SHAPE
    np.testing.assert_array_equal(packed[:, :64], rope_bank[2])
    np.testing.assert_array_equal(packed[:, 64:], rope_bank[4])


def test_performance_takes_both_components_in_run_order(load_script: Callable[[str], ModuleType]) -> None:
    performance = load_script("performance")
    components = ("vector_estimator", "vocoder")
    mpks = performance.parse_mpks(["vector_estimator=/a.tar.gz", "vocoder=/b.tar.gz"], components)
    assert mpks == {"vector_estimator": Path("/a.tar.gz"), "vocoder": Path("/b.tar.gz")}
    assert list(performance.parse_mpks(["vocoder=/b.tar.gz", "vector_estimator=/a.tar.gz"], components)) == list(
        components
    )
    for wrong in (["vector_estimator=/a"], ["vector_estimator", "vocoder=/b"]):
        with pytest.raises(SystemExit):
            performance.parse_mpks(wrong, components)


def test_build_holds_both_mpks_at_their_batch_sizes_and_the_runtime_data(
    compiled: Path, build_profile: str, model_dir: Path, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    runtime = load_script("runtime_inputs")
    model = load_model(model_dir)
    _, _, runtime_data_name = conversion_outputs(model_dir)
    for component_id in COMPONENT_IDS:
        archive = compiled / component_id / mpk_filename(model, build_profile, component_id)
        parameters = recipe.component_parameters(model_dir, build_profile, component_id)
        recipe.audit_mpk(archive, component_id, recipe._batch_size(parameters))
    with np.load(compiled / runtime_data_name) as archive:
        rope_bank = runtime.validate_rope_bank(archive[runtime.ROPE_TABLE_KEY])
        assert rope_bank.shape == runtime.ROPE_BANK_SHAPE
        for name in (
            "conditional_style_key",
            "unconditional_text",
            "unconditional_style_key",
            "unconditional_style_value",
        ):
            assert np.isfinite(archive[name]).all(), name
    outputs = json.loads((compiled / "compile-outputs.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256((compiled / runtime_data_name).read_bytes()).hexdigest()
    assert outputs["runtime_files"] == [{"path": runtime_data_name, "sha256": digest}]


def test_quantized_components_agree_with_the_float_graphs(compiled: Path) -> None:
    report = json.loads((compiled / "compile-report.json").read_text(encoding="utf-8"))
    for component_id in COMPONENT_IDS:
        for output in report["components"][component_id]["quantized_verification"]:
            assert output["cosine_similarity"] > 0.9, (component_id, output)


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

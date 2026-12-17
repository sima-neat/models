from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from model_registry.conversion import conversion_fingerprint, conversion_outputs
from model_registry.fingerprints import COMPILE_TOOLING, compile_fingerprint
from model_registry.model import load_model


@pytest.mark.parametrize("case", ["valid", "single file", "other entrypoint", "missing asset", "extra file"])
def test_validate_source_requires_the_checkpoint_and_its_processor_files(
    load_script: Callable[[str], ModuleType], case: str, hugging_face_file_set: Callable[[ModuleType], dict]
) -> None:
    convert = load_script("convert")
    source = hugging_face_file_set(convert)
    if case == "single file":
        source["type"] = "file"
    elif case == "other entrypoint":
        source["entrypoint"] = "config.json"
    elif case == "missing asset":
        source["files"] = source["files"][:-1]
    elif case == "extra file":
        source["files"].append({"path": "preprocessor_config.json"})

    if case == "valid":
        convert.validate_source(source)
    else:
        with pytest.raises(ValueError, match="Expected the Hugging Face file set"):
            convert.validate_source(source)


def test_declared_outputs_are_the_file_names_surgery_defines(
    model_dir: Path, load_script: Callable[[str], ModuleType]
) -> None:
    pytest.importorskip("onnx")
    surgery = load_script("surgery")

    defined = [
        surgery.ENCODER_GRAPH,
        surgery.PREDICTOR_GRAPH,
        surgery.JOINER_GRAPH,
        surgery.TOKENIZER_FILE,
        surgery.PROCESSOR_CONFIG_FILE,
        surgery.FRONTEND_FILE,
        surgery.RUNTIME_CONFIG_FILE,
    ]

    assert conversion_outputs(model_dir) == defined


FRONTEND = {"mel_filters": np.ones((16, 257), np.float32), "window": np.hanning(400).astype(np.float32)}


def _small_checkpoint(
    directory: Path,
    model: Any,
    nemotron_checkpoint_config: Callable[[Path], tuple[Any, dict[str, Any]]],
    model_dir: Path,
) -> Path:
    """Write the small model as the fetched file set holds a checkpoint: weights, configuration and processor files."""
    _, processor_config = nemotron_checkpoint_config(model_dir)
    processor_config["feature_extractor"]["feature_size"] = model.config.encoder_config.num_mel_bins
    model.save_pretrained(directory)
    (directory / "processor_config.json").write_text(json.dumps(processor_config), encoding="utf-8")
    # Windows line ends must survive: the tokenizer is published as upstream wrote it.
    (directory / "tokenizer.json").write_bytes(b'{"model": "small"}\r\n')
    return directory


def _fail(*_: Any) -> None:
    raise RuntimeError("the step failed")


def test_convert_publishes_exactly_the_declared_outputs_of_a_small_checkpoint(
    tmp_path: Path,
    model_dir: Path,
    load_script: Callable[[str], ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    small_nemotron_asr: Callable[[], Any],
    nemotron_checkpoint_config: Callable[[Path], tuple[SimpleNamespace, dict[str, Any]]],
) -> None:
    pytest.importorskip("onnxsim")
    pytest.importorskip("onnxruntime")
    convert = load_script("convert")
    checkpoint_dir = _small_checkpoint(
        tmp_path / "checkpoint", small_nemotron_asr(), nemotron_checkpoint_config, model_dir
    )
    output_dir = tmp_path / "converted"
    # The real arrays need the upstream processor files and librosa.
    monkeypatch.setattr(convert, "frontend_arrays", lambda directory: FRONTEND)
    encoder_graph, *_ = output_names = conversion_outputs(model_dir)

    convert.convert(checkpoint_dir / convert.CHECKPOINT, output_dir)

    assert sorted(path.name for path in tmp_path.iterdir()) == ["checkpoint", "converted"]
    assert sorted(path.name for path in output_dir.iterdir()) == sorted([*output_names, f"{encoder_graph}.ext"])
    for name in ("tokenizer.json", "processor_config.json"):
        assert (output_dir / name).read_bytes() == (checkpoint_dir / name).read_bytes()
    with np.load(output_dir / "frontend.npz") as published:
        assert published.files == list(FRONTEND)
        for name, value in FRONTEND.items():
            np.testing.assert_array_equal(published[name], value)
    config = json.loads((output_dir / "runtime_config.json").read_text(encoding="utf-8"))
    assert (config["chunk_ms"], config["lookahead"]) == (320, 3)


@pytest.mark.parametrize("failed_step", ["parity check", "frontend"])
def test_convert_publishes_nothing_when_a_step_fails(
    tmp_path: Path,
    model_dir: Path,
    load_script: Callable[[str], ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    small_nemotron_asr: Callable[[], Any],
    nemotron_checkpoint_config: Callable[[Path], tuple[SimpleNamespace, dict[str, Any]]],
    failed_step: str,
) -> None:
    pytest.importorskip("onnxsim")
    pytest.importorskip("onnxruntime")
    convert = load_script("convert")
    checkpoint_dir = _small_checkpoint(
        tmp_path / "checkpoint", small_nemotron_asr(), nemotron_checkpoint_config, model_dir
    )
    monkeypatch.setattr(convert, "frontend_arrays", _fail if failed_step == "frontend" else lambda directory: FRONTEND)
    if failed_step == "parity check":
        monkeypatch.setattr(convert, "upstream_parity_errors", _fail)

    with pytest.raises(RuntimeError, match="the step failed"):
        convert.convert(checkpoint_dir / convert.CHECKPOINT, tmp_path / "converted")

    # Neither the output directory nor the temporary directory beside it is left.
    assert [path.name for path in tmp_path.iterdir()] == ["checkpoint"]


def test_converted_files_are_the_graphs_and_files_the_package_ships(
    converted: Path,
    model_dir: Path,
    load_script: Callable[[str], ModuleType],
    nemotron_checkpoint_config: Callable[[Path], tuple[SimpleNamespace, dict[str, Any]]],
) -> None:
    pytest.importorskip("onnx")
    surgery = load_script("surgery")
    config, processor_config = nemotron_checkpoint_config(model_dir)
    sizes = surgery.chunk_sizes(surgery.CHUNK_PROFILE, config, processor_config)
    source = load_model(model_dir)["conversion"]["default"]["source"]
    pins = {item["path"]: item for item in source["files"]}
    encoder_graph, *others = conversion_outputs(model_dir)

    assert converted.name == encoder_graph
    assert all(converted.with_name(name).is_file() for name in (*others, f"{encoder_graph}.ext"))
    # validate_graph also runs the ONNX checker and requires the shared opset.
    for graph, inputs, outputs in (
        (surgery.ENCODER_GRAPH, sizes.encoder_inputs(), sizes.encoder_outputs()),
        (surgery.PREDICTOR_GRAPH, sizes.predictor_inputs(), sizes.predictor_outputs()),
        (surgery.JOINER_GRAPH, sizes.joiner_inputs(), sizes.joiner_outputs()),
    ):
        surgery.validate_graph(converted.with_name(graph), inputs, outputs)
    for name in (surgery.TOKENIZER_FILE, surgery.PROCESSOR_CONFIG_FILE):
        data = converted.with_name(name).read_bytes()
        assert (hashlib.sha256(data).hexdigest(), len(data)) == (pins[name]["sha256"], pins[name]["size_bytes"])
    runtime_config = json.loads(converted.with_name(surgery.RUNTIME_CONFIG_FILE).read_text(encoding="utf-8"))
    assert runtime_config == surgery.runtime_config(sizes, config, processor_config)
    extractor = processor_config["feature_extractor"]
    with np.load(converted.with_name(surgery.FRONTEND_FILE)) as frontend:
        filters, window = frontend["mel_filters"], frontend["window"]
    assert filters.shape == (extractor["feature_size"], extractor["n_fft"] // 2 + 1)
    assert window.shape == (extractor["win_length"],)
    assert filters.dtype == window.dtype == np.float32
    assert np.isfinite(filters).all() and filters.min() >= 0 and filters.max() > 0


@pytest.mark.parametrize(("changed_file", "reconverts"), [("surgery.py", True), ("compile.py", False)])
def test_a_script_change_recompiles_and_only_a_surgery_change_reconverts(
    tmp_path: Path, model_dir: Path, changed_file: str, reconverts: bool
) -> None:
    root = model_dir.parents[1]
    for name in ("schemas", "taxonomies", "datasets", "deps"):
        shutil.copytree(root / name, tmp_path / name)
    target = tmp_path / "models" / model_dir.name
    shutil.copytree(model_dir, target)
    for name in COMPILE_TOOLING:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, tmp_path / name)
    model = load_model(target)
    conversion = conversion_fingerprint(tmp_path, model)

    def compiled() -> str:
        conversion_source = {"conversion_fingerprint": conversion_fingerprint(tmp_path, model), "sha256": "a" * 64}
        selected = {model["id"]: conversion_source}
        return compile_fingerprint(tmp_path, model["id"], "w8a16", "w8a16", "test", conversion_sources=selected)

    before = compiled()

    with (target / "scripts" / changed_file).open("a", encoding="utf-8") as script:
        script.write("\n# a changed compile input\n")

    assert (conversion_fingerprint(tmp_path, model) != conversion) == reconverts
    assert compiled() != before

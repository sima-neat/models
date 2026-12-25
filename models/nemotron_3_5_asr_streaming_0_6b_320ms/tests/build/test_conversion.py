from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from model_registry.conversion import conversion_outputs
from model_registry.model import load_model


@pytest.mark.parametrize("case", ["valid", "single file", "other entrypoint", "missing asset", "extra file"])
def test_validate_source_requires_the_checkpoint_and_its_processor_files(
    load_script: Callable[[str], ModuleType], case: str
) -> None:
    convert = load_script("convert")
    files = [{"path": name} for name in (convert.CHECKPOINT, *convert.ASSETS)]
    source: dict[str, Any] = {"type": "file_set", "entrypoint": convert.CHECKPOINT, "files": files}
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


def _checkpoint_config(model_dir: Path) -> tuple[SimpleNamespace, dict[str, Any]]:
    """Read the pinned checkpoint and processor configurations from tests/fixtures/checkpoint_config.json."""
    document = json.loads((model_dir / "tests/fixtures/checkpoint_config.json").read_text(encoding="utf-8"))
    encoder = SimpleNamespace(**document["config"]["encoder_config"])
    return SimpleNamespace(**{**document["config"], "encoder_config": encoder}), document["processor_config"]


def _small_model() -> Any:
    """Build a randomly initialized two-block upstream model small enough to convert in seconds."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.Nemotron3_5AsrConfig(
        encoder_config={
            "model_type": "nemotron_asr_streaming_encoder",
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "intermediate_size": 32,
            "num_mel_bins": 16,
            "subsampling_conv_channels": 4,
            "sliding_window": 5,
            "attention_bias": False,
            "convolution_bias": True,
            "scale_input": True,
        },
        decoder_hidden_size=8,
        num_decoder_layers=2,
        vocab_size=11,
        blank_token_id=10,
        num_prompts=4,
        prompt_intermediate_size=12,
        default_prompt_id=1,
    )
    model = transformers.Nemotron3_5AsrForRNNT(config).eval()
    # The default initialization leaves biases at zero, which would hide a bias a rewrite drops.
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.3)
    return model


def _small_checkpoint(directory: Path, model: Any, model_dir: Path) -> Path:
    """Write the small model as the fetched file set holds a checkpoint: weights, configuration and processor files."""
    _, processor_config = _checkpoint_config(model_dir)
    processor_config["feature_extractor"]["feature_size"] = model.config.encoder_config.num_mel_bins
    model.save_pretrained(directory)
    (directory / "processor_config.json").write_text(json.dumps(processor_config), encoding="utf-8")
    # Windows line ends must survive: the tokenizer is published as upstream wrote it.
    (directory / "tokenizer.json").write_bytes(b'{"model": "small"}\r\n')
    return directory


def _fail(*_: Any) -> None:
    raise RuntimeError("the step failed")


@pytest.mark.parametrize("failed_step", ["parity check", "frontend"])
def test_convert_publishes_nothing_when_a_step_fails(
    tmp_path: Path,
    model_dir: Path,
    load_script: Callable[[str], ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    failed_step: str,
) -> None:
    pytest.importorskip("onnxsim")
    pytest.importorskip("onnxruntime")
    convert = load_script("convert")
    helpers = load_script("utils.convert_helpers")
    checkpoint_dir = _small_checkpoint(tmp_path / "checkpoint", _small_model(), model_dir)
    monkeypatch.setattr(helpers, "frontend_arrays", _fail if failed_step == "frontend" else lambda directory: FRONTEND)
    if failed_step == "parity check":
        monkeypatch.setattr(convert, "compare_outputs", _fail)

    with pytest.raises(RuntimeError, match="the step failed"):
        convert.convert(checkpoint_dir / convert.CHECKPOINT, tmp_path / "converted")

    # Neither the output directory nor the temporary directory beside it is left.
    assert [path.name for path in tmp_path.iterdir()] == ["checkpoint"]


def test_parity_check_rejects_a_chunk_above_the_tolerance(load_script: Callable[[str], ModuleType]) -> None:
    convert = load_script("convert")
    first, second = np.zeros((1, 1, 4), np.float32), np.ones((1, 1, 4), np.float32)

    errors = convert.compare_with_upstream([first, second], [first, second + 8e-4], convert.PARITY_TOLERANCE)
    np.testing.assert_allclose(errors, [0, 8e-4], atol=1e-6)

    with pytest.raises(AssertionError, match="encoded of chunk 2"):
        convert.compare_with_upstream([first, second], [first, second + 1.2e-3], convert.PARITY_TOLERANCE)


def test_converted_files_are_the_graphs_and_files_the_package_ships(
    converted: Path, model_dir: Path, load_script: Callable[[str], ModuleType]
) -> None:
    pytest.importorskip("onnx")
    surgery = load_script("surgery")
    graph_helpers = load_script("utils.surgery_helpers")
    config, processor_config = _checkpoint_config(model_dir)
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
        graph_helpers.validate_graph(converted.with_name(graph), inputs, outputs)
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

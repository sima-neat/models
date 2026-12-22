"""convert.py exports the graphs with surgery.py, checks them, and publishes them with the files the application
reads, among them the upstream log-mel frontend arrays."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from model_registry.conversion import conversion_outputs

# The pinned processor_config.json's feature extractor, which a local feature extractor is built from.
FEATURE_EXTRACTOR = {
    "feature_extractor_type": "ParakeetFeatureExtractor",
    "feature_size": 128,
    "hop_length": 160,
    "n_fft": 512,
    "preemphasis": 0.97,
    "sampling_rate": 16000,
    "win_length": 400,
}


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (None, None),
        ("entrypoint", "Expected the checkpoint and files"),
        ("missing file", "Expected the checkpoint and files"),
    ],
)
def test_validate_source_accepts_only_the_pinned_checkpoint_files(load_script, declared_source, change, error):
    convert = load_script("convert")
    source = declared_source
    if change == "entrypoint":
        source = {**source, "entrypoint": "tokenizer.json"}
    if change == "missing file":
        source = {**source, "files": [item for item in source["files"] if item["path"] != "tokenizer.json"]}

    if error is None:
        convert.validate_source(source)
    else:
        with pytest.raises(ValueError, match=error):
            convert.validate_source(source)


def test_declared_outputs_are_the_file_names_surgery_defines(model_dir, load_script):
    surgery = load_script("surgery")

    defined = [*surgery.GRAPHS.values(), *surgery.RUNTIME_FILES]

    assert conversion_outputs(model_dir) == defined


# Stand-ins for the frontend arrays, which the upstream feature extractor builds with librosa.
FRONTEND = {"mel_filters": np.ones((128, 257), np.float32), "window": np.hanning(400).astype(np.float32)}


def small_checkpoint(directory, transformers):
    """A random two-block Parakeet TDT checkpoint as the fetched file set holds it, with the sizes the rewrites
    require: 128 mel bins and a 640-value decoder."""
    encoder = transformers.ParakeetEncoderConfig(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_hidden_layers=2,
        num_mel_bins=128,
        subsampling_conv_channels=8,
    )
    config = transformers.ParakeetTDTConfig(
        encoder_config=encoder, decoder_hidden_size=640, num_decoder_layers=2, vocab_size=11, blank_token_id=10
    )
    transformers.ParakeetForTDT(config).save_pretrained(directory)
    processor = {"feature_extractor": FEATURE_EXTRACTOR, "processor_class": "ParakeetProcessor"}
    (directory / "processor_config.json").write_text(json.dumps(processor), encoding="utf-8")
    # Windows line ends must survive: the tokenizer is published as upstream wrote it.
    (directory / "tokenizer.json").write_bytes(b'{"model": "small"}\r\n')
    return directory


def fake_frontend(convert, helpers, monkeypatch, compared):
    """Stand in for the feature extractor, and record each frontend compare_frontend receives."""
    torch = pytest.importorskip("torch")
    frontend = {name: torch.from_numpy(value) for name, value in FRONTEND.items()}
    monkeypatch.setattr(convert, "feature_extractor", lambda directory: "extractor")
    monkeypatch.setattr(helpers, "feature_extractor", lambda directory: "extractor")
    monkeypatch.setattr(helpers, "frontend_arrays", lambda extractor: frontend)
    monkeypatch.setattr(convert, "compare_frontend", lambda frontend, extractor: compared.append(frontend))


def _fail(*_):
    raise RuntimeError("the step failed")


@pytest.mark.parametrize("failed_step", ["upstream check", "log-mel check"])
def test_convert_publishes_nothing_when_a_check_fails(tmp_path, load_script, monkeypatch, failed_step):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("onnxsim")
    pytest.importorskip("onnxruntime")
    convert = load_script("convert")
    helpers = load_script("utils.convert_helpers")
    checkpoint_dir = small_checkpoint(tmp_path / "checkpoint", transformers)
    fake_frontend(convert, helpers, monkeypatch, [])
    if failed_step == "upstream check":
        monkeypatch.setattr(convert, "compare_outputs", _fail)
    else:
        monkeypatch.setattr(convert, "compare_frontend", _fail)

    with pytest.raises(RuntimeError, match="the step failed"):
        convert.convert(checkpoint_dir / convert.CHECKPOINT, tmp_path / "converted")

    # Neither the output directory nor the temporary directory beside it is left.
    assert [path.name for path in tmp_path.iterdir()] == ["checkpoint"]


def test_compare_outputs_rejects_graphs_that_differ_from_upstream(tmp_path, load_script):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("onnxsim")
    pytest.importorskip("onnxruntime")
    safetensors = pytest.importorskip("safetensors.torch")
    convert = load_script("convert")
    torch.manual_seed(0)
    checkpoint_dir = small_checkpoint(tmp_path / "checkpoint", transformers)
    (tmp_path / "graphs").mkdir()
    graphs = convert.prepare_model(checkpoint_dir, tmp_path / "graphs")

    assert convert.compare_outputs(checkpoint_dir, graphs) < convert.ENCODER_ATOL

    # The graphs keep the exported weights, so a changed checkpoint moves upstream's output away from theirs.
    checkpoint = checkpoint_dir / convert.CHECKPOINT
    weights = safetensors.load_file(checkpoint)
    for changed in ("encoder_projector.bias", "joint.head.bias"):
        safetensors.save_file({**weights, changed: weights[changed] + 0.01}, checkpoint, metadata={"format": "pt"})
        with pytest.raises(AssertionError, match="Not equal to tolerance"):
            convert.compare_outputs(checkpoint_dir, graphs)


@pytest.mark.parametrize("window", ["upstream", "periodic"])
def test_frontend_arrays_reproduce_the_upstream_feature_extractor(load_script, window):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("librosa")
    torch = pytest.importorskip("torch")
    convert = load_script("convert")
    helpers = load_script("utils.convert_helpers")
    extractor = transformers.ParakeetFeatureExtractor(
        **{key: value for key, value in FEATURE_EXTRACTOR.items() if key != "feature_extractor_type"}
    )
    frontend = helpers.frontend_arrays(extractor)
    if window == "periodic":
        frontend["window"] = torch.hann_window(extractor.win_length, periodic=True)

    if window == "upstream":
        convert.compare_frontend(frontend, extractor)
    else:
        with pytest.raises(AssertionError):
            convert.compare_frontend(frontend, extractor)


# The pinned config.json's decoder values, which the published graphs and runtime_config.json follow.
CHECKPOINT_CONFIG = SimpleNamespace(
    decoder_hidden_size=640,
    num_decoder_layers=2,
    vocab_size=8193,
    durations=[0, 1, 2, 3, 4],
    blank_token_id=8192,
    max_symbols_per_step=10,
)


def test_converted_files_are_the_graphs_and_files_the_package_ships(converted, model_dir, load_script, declared_source):
    pytest.importorskip("onnx")
    surgery = load_script("surgery")
    graph_helpers = load_script("utils.surgery_helpers")
    model = SimpleNamespace(config=CHECKPOINT_CONFIG)
    pinned = {item["path"]: item for item in declared_source["files"]}
    encoder_graph, *others = conversion_outputs(model_dir)

    assert converted.name == encoder_graph
    assert all(converted.with_name(name).is_file() for name in (*others, surgery.ENCODER_WEIGHTS_FILE))
    # validate_graph also runs the ONNX checker and requires the shared opset.
    window = surgery.WINDOW
    graph_helpers.validate_graph(converted, window.input_shapes, {surgery.OUTPUT: window.output_shape})
    for name, shapes in surgery.decoder_shapes(model).items():
        inputs = surgery.PREDICTOR_INPUTS if name == "predictor" else surgery.JOINER_INPUTS
        graph_helpers.validate_graph(
            converted.with_name(surgery.GRAPHS[name]),
            {key: shape for key, shape in shapes.items() if key in inputs},
            {key: shape for key, shape in shapes.items() if key not in inputs},
        )
    for name in (surgery.TOKENIZER_FILE, surgery.PROCESSOR_FILE):
        data = converted.with_name(name).read_bytes()
        assert (hashlib.sha256(data).hexdigest(), len(data)) == (pinned[name]["sha256"], pinned[name]["size_bytes"])
    runtime_config = json.loads(converted.with_name(surgery.RUNTIME_CONFIG_FILE).read_text(encoding="utf-8"))
    assert runtime_config == surgery.runtime_config(model, window)
    extractor = json.loads(converted.with_name(surgery.PROCESSOR_FILE).read_text())["feature_extractor"]
    with np.load(converted.with_name(surgery.FRONTEND_FILE)) as frontend:
        filters, analysis_window = frontend["mel_filters"], frontend["window"]
    assert filters.shape == (extractor["feature_size"], extractor["n_fft"] // 2 + 1)
    assert analysis_window.shape == (extractor["win_length"],)
    assert filters.dtype == analysis_window.dtype == np.float32
    assert np.isfinite(filters).all() and filters.min() >= 0 and filters.max() > 0

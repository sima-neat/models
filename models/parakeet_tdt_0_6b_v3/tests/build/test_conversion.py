"""convert.py exports the graphs with surgery.py, checks them, and publishes them with the files the application
reads, among them the upstream log-mel frontend arrays."""

import hashlib
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
from model_registry.conversion import conversion_fingerprint, conversion_outputs
from model_registry.fingerprints import COMPILE_TOOLING, compile_fingerprint
from model_registry.model import load_model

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


def fake_frontend(convert, monkeypatch, compared):
    """Stand in for the feature extractor, and record each frontend compare_frontend receives."""
    torch = pytest.importorskip("torch")
    frontend = {name: torch.from_numpy(value) for name, value in FRONTEND.items()}
    monkeypatch.setattr(convert, "feature_extractor", lambda directory: "extractor")
    monkeypatch.setattr(convert, "frontend_arrays", lambda extractor: frontend)
    monkeypatch.setattr(convert, "compare_frontend", lambda frontend, extractor: compared.append(frontend))


def test_convert_publishes_exactly_the_declared_outputs_of_a_small_checkpoint(
    tmp_path, model_dir, load_script, monkeypatch
):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("onnxsim")
    pytest.importorskip("onnxruntime")
    convert = load_script("convert")
    checkpoint_dir = small_checkpoint(tmp_path / "checkpoint", transformers)
    output_dir = tmp_path / "converted"
    compared = []
    fake_frontend(convert, monkeypatch, compared)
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
    # The log-mel check reads the arrays back from the written frontend.npz.
    (checked,) = compared
    assert checked.keys() == FRONTEND.keys()
    for name, value in FRONTEND.items():
        np.testing.assert_array_equal(checked[name].numpy(), value)
    config = json.loads((output_dir / "runtime_config.json").read_text(encoding="utf-8"))
    assert (config["left_seconds"], config["chunk_seconds"], config["right_seconds"]) == (10, 2, 2)
    assert config["blank_token_id"] == 10


def _fail(*_):
    raise RuntimeError("the step failed")


@pytest.mark.parametrize("failed_step", ["upstream check", "log-mel check"])
def test_convert_publishes_nothing_when_a_check_fails(tmp_path, load_script, monkeypatch, failed_step):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("onnxsim")
    pytest.importorskip("onnxruntime")
    convert = load_script("convert")
    checkpoint_dir = small_checkpoint(tmp_path / "checkpoint", transformers)
    fake_frontend(convert, monkeypatch, [])
    if failed_step == "upstream check":
        monkeypatch.setattr(convert, "upstream_encoder_difference", _fail)
    else:
        monkeypatch.setattr(convert, "compare_frontend", _fail)

    with pytest.raises(RuntimeError, match="the step failed"):
        convert.convert(checkpoint_dir / convert.CHECKPOINT, tmp_path / "converted")

    # Neither the output directory nor the temporary directory beside it is left.
    assert [path.name for path in tmp_path.iterdir()] == ["checkpoint"]


@pytest.mark.parametrize("window", ["upstream", "periodic"])
def test_frontend_arrays_reproduce_the_upstream_feature_extractor(load_script, parakeet_feature_extractor, window):
    torch = pytest.importorskip("torch")
    convert = load_script("convert")
    extractor = parakeet_feature_extractor(FEATURE_EXTRACTOR)
    frontend = convert.frontend_arrays(extractor)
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
    model = SimpleNamespace(config=CHECKPOINT_CONFIG)
    pinned = {item["path"]: item for item in declared_source["files"]}
    encoder_graph, *others = conversion_outputs(model_dir)

    assert converted.name == encoder_graph
    assert all(converted.with_name(name).is_file() for name in (*others, surgery.ENCODER_WEIGHTS_FILE))
    # validate_graph also runs the ONNX checker and requires the shared opset.
    window = surgery.WINDOW
    surgery.validate_graph(converted, window.input_shapes, {surgery.OUTPUT: window.output_shape})
    for name, shapes in surgery.decoder_shapes(model).items():
        inputs = surgery.PREDICTOR_INPUTS if name == "predictor" else surgery.JOINER_INPUTS
        surgery.validate_graph(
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


@pytest.mark.parametrize(("changed_file", "reconverts"), [("surgery.py", True), ("compile.py", False)])
def test_a_script_change_recompiles_and_only_a_surgery_change_reconverts(tmp_path, model_dir, changed_file, reconverts):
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

    def compiled():
        conversion_source = {"conversion_fingerprint": conversion_fingerprint(tmp_path, model), "sha256": "a" * 64}
        return compile_fingerprint(
            tmp_path, model["id"], "w8a16", "w8a16", "test", conversion_sources={model["id"]: conversion_source}
        )

    before = compiled()

    with (target / "scripts" / changed_file).open("a", encoding="utf-8") as script:
        script.write("\n# changed\n")

    assert (conversion_fingerprint(tmp_path, model) != conversion) == reconverts
    assert compiled() != before

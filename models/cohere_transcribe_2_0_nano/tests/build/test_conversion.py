"""Check the conversion's graph and frontend comparisons and the files it publishes."""

import hashlib
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
from model_registry.conversion import CONVERT_TOOLING, ONNX_GRAPH_TOOLING, conversion_fingerprint
from model_registry.fingerprints import COMPILE_TOOLING, compile_fingerprint
from model_registry.model import conversion_outputs, load_model
from model_utils.onnx_graph import validate_export

# The pinned processor_config.json's feature extractor, which a local feature extractor is built from.
FEATURE_EXTRACTOR = {
    "feature_size": 128,
    "sampling_rate": 16000,
    "n_fft": 512,
    "win_length": 400,
    "hop_length": 160,
    "preemphasis": 0.97,
    "dither": 1e-05,
    "max_audio_clip_s": 35,
    "overlap_chunk_second": 5,
}
# The pinned processor_config.json's prompt_template.
PROMPT_TEMPLATE = [
    "▁",
    "<|startofcontext|>",
    "<|startoftranscript|>",
    "<|pnc|>",
    "<|{transcript_mode}|>",
    "<|{language}|>",
]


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


def test_declared_outputs_match_the_export_and_runtime_files(model_dir, load_script):
    surgery = load_script("surgery")

    names = conversion_outputs(model_dir)

    assert names == [*surgery.GRAPHS.values(), *surgery.RUNTIME_FILES]


@pytest.mark.parametrize("failure", [None, "upstream", "frontend", "missing decoder"])
def test_conversion_publishes_only_complete_checked_outputs(tmp_path, model_dir, load_script, monkeypatch, failure):
    convert = load_script("convert")
    source = tmp_path / convert.CHECKPOINT
    output = tmp_path / "output"
    names = conversion_outputs(model_dir)
    checked = []

    def export(checkpoint, directory):
        assert checkpoint == source
        paths = {"model": directory / "model.onnx", "decoder": directory / "decoder.onnx"}
        for name in ("model.onnx", "decoder.onnx", "runtime_config.json"):
            if name != "decoder.onnx" or failure != "missing decoder":
                (directory / name).write_bytes(b"graph or config")
        (directory / "scratch").touch()
        return paths

    def upstream(directory, graphs):
        assert directory == source.parent
        assert graphs["model"].is_file()
        checked.append("upstream")
        if failure == "upstream":
            raise AssertionError("upstream mismatch")
        return 0.001, 0.0001

    def application_files(checkpoint_dir, directory):
        assert checkpoint_dir == source.parent
        checked.append("frontend")
        for name in ("tokenizer.json", "processor_config.json", "frontend.npz"):
            (directory / name).write_bytes(b"asset")
        if failure == "frontend":
            raise AssertionError("frontend mismatch")

    monkeypatch.setattr(convert, "prepare_model", export)
    monkeypatch.setattr(convert, "compare_outputs", upstream)
    monkeypatch.setattr(convert, "write_application_files", application_files)

    if failure:
        error = FileNotFoundError if failure == "missing decoder" else AssertionError
        with pytest.raises(error, match="decoder.onnx" if failure == "missing decoder" else f"{failure} mismatch"):
            convert.convert(source, output)
        assert not list(tmp_path.iterdir())
    else:
        convert.convert(source, output)

        assert checked == ["upstream", "frontend"]
        assert [path.name for path in tmp_path.iterdir()] == ["output"]
        assert sorted(path.name for path in output.iterdir()) == sorted(names)
        with pytest.raises(FileExistsError):
            convert.convert(source, output)


@pytest.mark.parametrize("mismatch", [None, "encoder", "second logit"])
def test_reference_check_ignores_padding_and_advances_the_decoder_cache(load_script, monkeypatch, mismatch):
    surgery = load_script("surgery")
    clip = surgery.Clip(mel_frames=16, state_size=2)
    steps = surgery.Decoder(layers=1, heads=1, key_value_heads=1, head_size=1, max_tokens=2, vocabulary=2)
    # Eight valid frames give one audio row. The second row differs only in padding.
    states = np.array([[[1, 2], [9, 9]]], np.float32)
    reference = {
        "features": SimpleNamespace(numpy=lambda: np.zeros((1, 16, 128), np.float32)),
        "valid_frames": [8],
        "cross_states": SimpleNamespace(numpy=lambda: np.array([[[1, 2], [0, 0]]], np.float32)),
        "decoder_clip": 0,
        "tokens": np.array([0, 1]),
        "logits": SimpleNamespace(numpy=lambda: np.array([[0, 1], [1, 0]], np.float32)),
    }
    if mismatch == "encoder":
        states[0, 0, 0] += 1
    decoded = []

    def decode(_, feeds):
        position = int(feeds["position"][0])
        decoded.append(feeds["token"].item())
        np.testing.assert_array_equal(feeds["cross_bias"], [[[0, -10000]]])
        if position == 1:
            assert feeds["past_keys"][0, 0, 0, 0] == 3
            assert feeds["past_values"][0, 0, 0, 0] == 4
            np.testing.assert_array_equal(feeds["self_bias"], [[[0, -10000]]])
        logits = [[1, 0]] if position and mismatch != "second logit" else [[0, 1]]
        return np.array(logits, np.float32), np.full((1, 1, 1, 1), 3), np.full((1, 1, 1, 1), 4)

    sessions = {"model": SimpleNamespace(run=lambda *_: [states]), "decoder": SimpleNamespace(run=decode)}
    convert = load_script("convert")
    helper = load_script("utils.convert_helpers")
    monkeypatch.setattr(helper, "_session", sessions.__getitem__)
    paths = {"model": "model", "decoder": "decoder"}

    if mismatch:
        with pytest.raises(AssertionError, match="Not equal to tolerance"):
            convert.compare_with_reference(paths, reference, clip, steps, atol=convert.ATOL, rtol=convert.RTOL)
    else:
        errors = convert.compare_with_reference(paths, reference, clip, steps, atol=convert.ATOL, rtol=convert.RTOL)

        assert errors == (0.0, 0.0)
        assert decoded == [0, 1]


@pytest.mark.parametrize("window", ["upstream", "periodic"])
def test_frontend_arrays_reproduce_the_upstream_feature_extractor(load_script, window):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "CohereAsrFeatureExtractor"):
        pytest.skip("this transformers has no Cohere ASR feature extractor")
    convert = load_script("convert")
    extractor = transformers.CohereAsrFeatureExtractor(**FEATURE_EXTRACTOR)
    frontend = convert.frontend_arrays(extractor)
    if window == "periodic":
        frontend["window"] = torch.hann_window(extractor.win_length, periodic=True)

    if window == "upstream":
        convert.compare_frontend(frontend, extractor)
    else:
        with pytest.raises(AssertionError):
            convert.compare_frontend(frontend, extractor)


def test_prompt_fills_the_processors_template_with_english_and_verbatim(load_script):
    convert = load_script("convert")
    vocabulary = {token: index for index, token in enumerate(["▁", "<|startofcontext|>", "<|startoftranscript|>"])}
    vocabulary.update({"<|pnc|>": 5, "<|verbatim|>": 7, "<|en|>": 9, "<|clean|>": 11})
    tokenizer = SimpleNamespace(convert_tokens_to_ids=vocabulary.__getitem__)

    tokens = convert.prompt_tokens(tokenizer, {"prompt_template": PROMPT_TEMPLATE})

    assert tokens == [0, 1, 2, 5, 7, 9]


def test_converted_graphs_and_runtime_files_match_the_pinned_checkpoint(
    converted, model_dir, load_script, declared_source
):
    surgery = load_script("surgery")
    pinned = {item["path"]: item for item in declared_source["files"]}
    encoder_graph, decoder_graph, *runtime_files = conversion_outputs(model_dir)
    clip = surgery.Clip(mel_frames=3500, state_size=8192)
    steps = surgery.Decoder(layers=4, heads=8, key_value_heads=4, head_size=128, max_tokens=512, vocabulary=16384)
    shapes = steps.shapes(clip)

    assert converted.name == encoder_graph
    assert all(converted.with_name(name).is_file() for name in runtime_files)
    validate_export(converted, clip.input_shapes, {surgery.OUTPUT: clip.output_shape})
    surgery.validate_decoder(
        converted.with_name(decoder_graph),
        {name: shapes[name] for name in surgery.DECODER_INPUTS},
        {name: shapes[name] for name in surgery.DECODER_OUTPUTS},
    )
    for name in (surgery.TOKENIZER_FILE, surgery.PROCESSOR_FILE):
        data = converted.with_name(name).read_bytes()
        assert (hashlib.sha256(data).hexdigest(), len(data)) == (pinned[name]["sha256"], pinned[name]["size_bytes"])
    config = json.loads(converted.with_name(surgery.RUNTIME_CONFIG_FILE).read_text(encoding="utf-8"))
    assert config == surgery.runtime_config(clip, steps, {"decoder_start_token_id": 13764, "eos_token_id": 3})
    processor = json.loads(converted.with_name(surgery.PROCESSOR_FILE).read_text(encoding="utf-8"))
    extractor = processor["feature_extractor"]
    with np.load(converted.with_name(surgery.FRONTEND_FILE)) as frontend:
        filters, window = frontend["mel_filters"], frontend["window"]
    assert filters.shape == (extractor["feature_size"], extractor["n_fft"] // 2 + 1)
    assert window.shape == (extractor["win_length"],)
    assert filters.dtype == window.dtype == np.float32
    assert np.isfinite(filters).all() and filters.min() >= 0 and filters.max() > 0
    np.testing.assert_allclose(window, np.hanning(extractor["win_length"]), atol=1e-6)


@pytest.mark.parametrize(
    ("changed_file", "reconverts", "recompiles"),
    [
        ("surgery.py", True, True),
        ("compile.py", False, True),
        ("quantize.py", False, True),
        ("utils/compile_helpers.py", False, True),
        ("utils/convert_helpers.py", True, False),
        ("inference.py", False, False),
        ("performance.py", False, False),
        ("accuracy.py", False, False),
    ],
)
def test_only_surgery_changes_both_graphs_and_the_build(tmp_path, model_dir, changed_file, reconverts, recompiles):
    root = model_dir.parents[1]
    for name in ("schemas", "taxonomies", "datasets", "deps"):
        shutil.copytree(root / name, tmp_path / name)
    target = tmp_path / "models" / model_dir.name
    shutil.copytree(model_dir, target)
    for name in (*COMPILE_TOOLING, CONVERT_TOOLING, ONNX_GRAPH_TOOLING):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, tmp_path / name)
    model = load_model(target)
    conversion = conversion_fingerprint(tmp_path, model)

    def compiled():
        selected = {
            model["id"]: {"conversion_fingerprint": conversion_fingerprint(tmp_path, model), "sha256": "a" * 64}
        }
        return compile_fingerprint(tmp_path, model["id"], "w8a16", "w8a16", "test", conversion_sources=selected)

    before = compiled()

    with (target / "scripts" / changed_file).open("a", encoding="utf-8") as script:
        script.write("\n# changed\n")

    assert (conversion_fingerprint(tmp_path, model) != conversion) == reconverts
    assert (compiled() != before) == recompiles

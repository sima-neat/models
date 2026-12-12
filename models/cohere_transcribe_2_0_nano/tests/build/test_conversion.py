"""convert.py bundles the pinned checkpoint unchanged with the upstream log-mel frontend arrays and the upstream
model's outputs on seeded inputs."""

import hashlib
import json
import shutil
from types import SimpleNamespace

import pytest
from model_registry.conversion import conversion_fingerprint
from model_registry.fingerprints import COMPILE_TOOLING, compile_fingerprint
from model_registry.model import load_model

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


def declared_source(model_dir):
    return load_model(model_dir)["conversion"]["default"]["source"]


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (None, None),
        ("entrypoint", "Expected the checkpoint and files"),
        ("missing file", "Expected the checkpoint and files"),
    ],
)
def test_validate_source_accepts_only_the_pinned_checkpoint_files(load_script, model_dir, change, error):
    convert = load_script("convert")
    source = declared_source(model_dir)
    if change == "entrypoint":
        source = {**source, "entrypoint": "tokenizer.json"}
    if change == "missing file":
        source = {**source, "files": [item for item in source["files"] if item["path"] != "tokenizer.json"]}

    if error is None:
        convert.validate_source(source)
    else:
        with pytest.raises(ValueError, match=error):
            convert.validate_source(source)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (None, None),
        ("tensor", "changed the tensor weight"),
        ("dtype", "changed the tensor weight"),
        ("file", "changed a processor or configuration file"),
        ("entry", "Unexpected bundle entries"),
    ],
)
def test_validate_bundle_rejects_a_changed_tensor_file_or_entry(tmp_path, load_script, change, error):
    torch = pytest.importorskip("torch")
    convert = load_script("convert")
    tensors = {"weight": torch.ones(2, 2, dtype=torch.bfloat16)}
    assets = {"config.json": "{}"}
    saved = {"state_dict": dict(tensors), "assets": dict(assets), "frontend": {}, "reference": {}}
    if change == "tensor":
        saved["state_dict"]["weight"] = torch.zeros(2, 2, dtype=torch.bfloat16)
    if change == "dtype":
        saved["state_dict"]["weight"] = torch.ones(2, 2)
    if change == "file":
        saved["assets"]["config.json"] = "{ }"
    if change == "entry":
        saved["code"] = "print()"
    path = tmp_path / "weights.pth"
    torch.save(saved, path)

    if error is None:
        convert.validate_bundle(path, tensors, assets)
    else:
        with pytest.raises(ValueError, match=error):
            convert.validate_bundle(path, tensors, assets)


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


def test_converted_bundle_holds_the_pinned_files_frontend_and_reference(converted, model_dir):
    import torch

    bundle = torch.load(converted, map_location="cpu", weights_only=True)

    assert set(bundle) == {"state_dict", "assets", "frontend", "reference"}
    pinned = {item["path"]: item for item in declared_source(model_dir)["files"] if item["path"].endswith(".json")}
    assert set(bundle["assets"]) == set(pinned)
    for name, content in bundle["assets"].items():
        data = content.encode("utf-8")
        assert (hashlib.sha256(data).hexdigest(), len(data)) == (pinned[name]["sha256"], pinned[name]["size_bytes"])
    assert {name.partition(".")[0] for name in bundle["state_dict"]} >= {"encoder", "transf_decoder"}
    extractor = json.loads(bundle["assets"]["processor_config.json"])["feature_extractor"]
    filters, window = bundle["frontend"]["mel_filters"], bundle["frontend"]["window"]
    assert filters.shape == (extractor["feature_size"], extractor["n_fft"] // 2 + 1)
    assert window.shape == (extractor["win_length"],)
    assert filters.dtype == window.dtype == torch.float32
    reference = bundle["reference"]
    assert reference["features"].shape == (3, 3500, 128)
    assert reference["cross_states"].shape == (3, 438, 8192)
    assert reference["tokens"][:6].tolist() == [13764, 7, 4, 5, 221, 62]
    assert reference["logits"].shape == (len(reference["tokens"]), 16384)


@pytest.mark.parametrize("changed_file", ["surgery.py", "compile.py"])
def test_compile_changes_do_not_invalidate_conversion(tmp_path, model_dir, changed_file):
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
    selected = {model["id"]: {"conversion_fingerprint": conversion, "sha256": "a" * 64}}

    def compiled():
        return compile_fingerprint(tmp_path, model["id"], "w8a16", "w8a16", "test", conversion_sources=selected)

    before = compiled()

    with (target / "scripts" / changed_file).open("a", encoding="utf-8") as script:
        script.write("\n# changed\n")

    assert conversion_fingerprint(tmp_path, model) == conversion
    assert compiled() != before

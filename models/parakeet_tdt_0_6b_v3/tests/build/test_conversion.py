"""convert.py bundles the pinned checkpoint unchanged and adds the upstream log-mel frontend arrays."""

import hashlib
import json
import shutil

import pytest
from model_registry.conversion import conversion_fingerprint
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


def declared_source(model_dir):
    return load_model(model_dir)["conversion"]["default"]["source"]


def write_checkpoint(directory, convert):
    """A two-tensor checkpoint with the pinned file names, and the tensors it holds."""
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    tensors = {"weight": torch.arange(12, dtype=torch.float32).reshape(3, 4), "count": torch.tensor([3])}
    safetensors.save_file(tensors, directory / convert.CHECKPOINT)
    for name in convert.ASSETS:
        (directory / name).write_text(json.dumps({"file": name}) + "\r\n", encoding="utf-8")
    processor = {"feature_extractor": FEATURE_EXTRACTOR, "processor_class": "ParakeetProcessor"}
    (directory / "processor_config.json").write_text(json.dumps(processor), encoding="utf-8")
    return tensors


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


def test_convert_bundles_every_tensor_and_file_unchanged(tmp_path, load_script):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("librosa")
    convert = load_script("convert")
    source = tmp_path / "source"
    source.mkdir()
    tensors = write_checkpoint(source, convert)

    output = convert.convert(source / convert.CHECKPOINT, tmp_path / "converted")

    bundle = torch.load(output, map_location="cpu", weights_only=True)
    assert output.name == "weights.pth"
    assert set(bundle) == {"state_dict", "assets", "frontend"}
    assert all(torch.equal(bundle["state_dict"][name], tensor) for name, tensor in tensors.items())
    assert bundle["assets"]["config.json"] == '{"file": "config.json"}\r\n'
    assert bundle["frontend"]["mel_filters"].shape == (128, 257)
    assert bundle["frontend"]["window"].shape == (400,)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (None, None),
        ("tensor", "changed the tensor weight"),
        ("file", "changed a processor or configuration file"),
        ("entry", "Unexpected bundle entries"),
    ],
)
def test_validate_bundle_rejects_a_changed_tensor_file_or_entry(tmp_path, load_script, change, error):
    torch = pytest.importorskip("torch")
    convert = load_script("convert")
    tensors = {"weight": torch.ones(2, 2)}
    assets = {"config.json": "{}"}
    saved = {"state_dict": dict(tensors), "assets": dict(assets), "frontend": {}}
    if change == "tensor":
        saved["state_dict"]["weight"] = torch.zeros(2, 2)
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
    pytest.importorskip("librosa")
    convert = load_script("convert")
    settings = {key: value for key, value in FEATURE_EXTRACTOR.items() if key != "feature_extractor_type"}
    extractor = transformers.ParakeetFeatureExtractor(**settings)
    frontend = convert.frontend_arrays(extractor)
    if window == "periodic":
        frontend["window"] = torch.hann_window(extractor.win_length, periodic=True)

    if window == "upstream":
        convert.compare_frontend(frontend, extractor)
    else:
        with pytest.raises(AssertionError):
            convert.compare_frontend(frontend, extractor)


def test_converted_bundle_holds_the_pinned_files_and_frontend(converted, model_dir):
    import torch

    bundle = torch.load(converted, map_location="cpu", weights_only=True)

    assert set(bundle) == {"state_dict", "assets", "frontend"}
    pinned = {item["path"]: item for item in declared_source(model_dir)["files"] if item["path"].endswith(".json")}
    assert set(bundle["assets"]) == set(pinned)
    for name, content in bundle["assets"].items():
        data = content.encode("utf-8")
        assert (hashlib.sha256(data).hexdigest(), len(data)) == (pinned[name]["sha256"], pinned[name]["size_bytes"])
    assert {name.partition(".")[0] for name in bundle["state_dict"]} == {
        "encoder",
        "encoder_projector",
        "decoder",
        "joint",
    }
    extractor = json.loads(bundle["assets"]["processor_config.json"])["feature_extractor"]
    filters, window = bundle["frontend"]["mel_filters"], bundle["frontend"]["window"]
    assert filters.shape == (extractor["feature_size"], extractor["n_fft"] // 2 + 1)
    assert window.shape == (extractor["win_length"],)
    assert filters.dtype == window.dtype == torch.float32


@pytest.mark.parametrize("changed_file", ["surgery.py", "onnx_export.py", "compile.py"])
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

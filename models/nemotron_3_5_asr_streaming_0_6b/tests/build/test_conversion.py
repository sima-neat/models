from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest
from model_registry.conversion import conversion_fingerprint
from model_registry.fingerprints import COMPILE_TOOLING, compile_fingerprint
from model_registry.model import load_model


def _declared_source(convert: ModuleType) -> dict:
    files = [{"path": name} for name in (convert.CHECKPOINT, *convert.ASSETS)]
    return {"type": "file_set", "entrypoint": convert.CHECKPOINT, "files": files}


@pytest.mark.parametrize("case", ["valid", "single file", "other entrypoint", "missing asset", "extra file"])
def test_validate_source_requires_the_checkpoint_and_its_processor_files(
    load_script: Callable[[str], ModuleType], case: str
) -> None:
    convert = load_script("convert")
    source = _declared_source(convert)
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


def _write_source(directory: Path, convert: ModuleType) -> tuple[Path, dict, dict]:
    """A two-tensor checkpoint with one asset per name convert.py bundles, and stand-in frontend arrays."""
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    tensors = {"weight": torch.arange(12, dtype=torch.float32).reshape(3, 4), "count": torch.tensor([3])}
    source = directory / convert.CHECKPOINT
    safetensors.save_file(tensors, source)
    for name in convert.ASSETS:
        # Windows line ends must survive: the processor files are bundled as they are.
        (directory / name).write_bytes(f'{{"file": "{name}"}}\r\n'.encode())
    frontend = {"mel_filters": torch.rand(4, 9), "window": torch.hann_window(8, periodic=False)}
    return source, tensors, frontend


def test_convert_bundles_tensors_processor_files_and_frontend_unchanged(
    tmp_path: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    convert, surgery = load_script("convert"), load_script("surgery")
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    (tmp_path / "source").mkdir()
    source, tensors, frontend = _write_source(tmp_path / "source", convert)
    # The real arrays need transformers and librosa; the bundle only has to carry them.
    monkeypatch.setattr(convert, "frontend_arrays", lambda directory: frontend)

    bundle = convert.convert(source, tmp_path / "converted")
    restored_frontend = surgery.restore_checkpoint(bundle, tmp_path / "restored")

    assert bundle.name == "weights.pth"
    restored = safetensors.load_file(tmp_path / "restored" / surgery.CHECKPOINT_FILE)
    assert restored.keys() == tensors.keys()
    for name, value in tensors.items():
        assert restored[name].dtype == value.dtype and torch.equal(restored[name], value)
    for name in convert.ASSETS:
        assert (tmp_path / "restored" / name).read_bytes() == (tmp_path / "source" / name).read_bytes()
    assert restored_frontend.keys() == frontend.keys()
    for name, value in frontend.items():
        np.testing.assert_array_equal(restored_frontend[name], value.numpy())


@pytest.mark.parametrize("case", ["valid", "changed tensor", "missing tensor", "changed asset", "changed frontend"])
def test_validate_bundle_requires_every_source_value_unchanged(
    tmp_path: Path, load_script: Callable[[str], ModuleType], case: str
) -> None:
    convert = load_script("convert")
    torch = pytest.importorskip("torch")
    source, tensors, frontend = _write_source(tmp_path, convert)
    assets = {name: (tmp_path / name).read_bytes().decode("utf-8") for name in convert.ASSETS}
    saved_frontend = dict(frontend)
    if case == "changed tensor":
        tensors["weight"] = tensors["weight"] + 1
    elif case == "missing tensor":
        del tensors["count"]
    elif case == "changed asset":
        assets["config.json"] = "{}"
    elif case == "changed frontend":
        saved_frontend["window"] = saved_frontend["window"] * 2
    bundle = tmp_path / "weights.pth"
    torch.save({"state_dict": tensors, "assets": assets, "frontend": saved_frontend}, bundle)

    if case == "valid":
        assert convert.validate_bundle(bundle, source, frontend) == 2
    else:
        with pytest.raises(ValueError, match="weights.pth"):
            convert.validate_bundle(bundle, source, frontend)


def test_converted_bundle_holds_the_pinned_processor_files_and_the_frontend(converted: Path, model_dir: Path) -> None:
    torch = pytest.importorskip("torch")
    source = load_model(model_dir)["conversion"]["default"]["source"]
    pins = {item["path"]: item for item in source["files"] if item["path"] != source["entrypoint"]}

    bundle = torch.load(converted, map_location="cpu", weights_only=True)

    assert bundle["state_dict"] and all(torch.is_tensor(value) for value in bundle["state_dict"].values())
    assert set(bundle["assets"]) == set(pins)
    for name, content in bundle["assets"].items():
        data = content.encode("utf-8")
        assert (hashlib.sha256(data).hexdigest(), len(data)) == (pins[name]["sha256"], pins[name]["size_bytes"])
    extractor = json.loads(bundle["assets"]["processor_config.json"])["feature_extractor"]
    filters, window = bundle["frontend"]["mel_filters"], bundle["frontend"]["window"]
    assert tuple(filters.shape) == (extractor["feature_size"], extractor["n_fft"] // 2 + 1)
    assert tuple(window.shape) == (extractor["win_length"],)
    assert filters.dtype == window.dtype == torch.float32
    assert torch.isfinite(filters).all() and filters.min() >= 0 and filters.max() > 0


@pytest.mark.parametrize("changed_file", ["surgery.py", "streaming_steps.py", "onnx_export.py", "compile.py"])
def test_a_compile_script_change_recompiles_without_a_new_conversion(
    tmp_path: Path, model_dir: Path, changed_file: str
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
    selected = {model["id"]: {"conversion_fingerprint": conversion, "sha256": "a" * 64}}

    def compiled() -> str:
        return compile_fingerprint(tmp_path, model["id"], "w8a16", "w8a16", "test", conversion_sources=selected)

    before = compiled()

    with (target / "scripts" / changed_file).open("a", encoding="utf-8") as script:
        script.write("\n# a changed compile input\n")

    assert conversion_fingerprint(tmp_path, model) == conversion
    assert compiled() != before

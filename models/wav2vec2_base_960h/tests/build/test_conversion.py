"""Check that conversion retains the complete upstream CTC forward pass."""

import sys

import numpy as np
import pytest
from model_registry.fetch import Fetcher
from model_registry.model import load_model


@pytest.mark.parametrize(
    "case", ["valid", "wrong type", "wrong entrypoint", "missing file", "extra file", "wrong repo"]
)
def test_validate_source_requires_wav2vec2_checkpoint_files(load_script, model_dir, case):
    convert = load_script("convert")
    source = load_model(model_dir)["conversion"]["default"]["source"]
    if case == "wrong type":
        source["type"] = "file"
    elif case == "wrong entrypoint":
        source["entrypoint"] = "config.json"
    elif case == "missing file":
        source["files"].pop()
    elif case == "extra file":
        source["files"].append({"path": "other.json"})
    elif case == "wrong repo":
        source["files"][0]["uri"] = source["files"][0]["uri"].replace("facebook/wav2vec2-base-960h", "other/model")
    if case == "valid":
        convert.validate_source(source)
    else:
        with pytest.raises(ValueError, match="Expected the Wav2Vec2 file set"):
            convert.validate_source(source)


def test_conversion_rejects_source_before_fetch(load_script, model_dir, monkeypatch, tmp_path):
    convert = load_script("convert")
    metadata = load_model(model_dir)
    metadata["conversion"]["default"]["source"]["entrypoint"] = "config.json"
    monkeypatch.setattr(convert, "load_metadata", lambda _: metadata)
    monkeypatch.setattr(convert, "Fetcher", lambda: pytest.fail("Invalid source reached the fetcher"))
    monkeypatch.setattr(sys, "argv", ["convert.py", "--output-dir", str(tmp_path / "output")])
    with pytest.raises(ValueError, match="Expected the Wav2Vec2 file set"):
        convert.main()


def test_complete_export_matches_checkpoint(converted, model_dir):
    import onnx
    import onnxruntime as ort
    import torch
    from transformers import Wav2Vec2ForCTC

    onnx.checker.check_model(str(converted))
    source, *_ = Fetcher().fetch_source(load_model(model_dir)["conversion"]["default"]["source"])
    torch.set_num_threads(4)
    model = Wav2Vec2ForCTC.from_pretrained(source.parent, local_files_only=True).eval()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(converted), options, providers=["CPUExecutionProvider"])
    for seed in (10, 11):
        audio = np.random.default_rng(seed).normal(size=(1, 80000)).astype(np.float32)
        with torch.no_grad():
            reference = model(torch.from_numpy(audio)).logits.numpy()
        actual = session.run(None, {"input_values": audio})[0]
        np.testing.assert_allclose(actual, reference, atol=2e-3, rtol=1e-3)
        assert np.array_equal(actual.argmax(-1), reference.argmax(-1))


def test_graph_split_preserves_ctc_logits(converted, tmp_path, load_script):
    import onnxruntime as ort

    frontend, encoder = load_script("surgery").split(converted, tmp_path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    sessions = [
        ort.InferenceSession(str(p), options, providers=["CPUExecutionProvider"])
        for p in (converted, frontend, encoder)
    ]
    audio = np.random.default_rng(12).normal(size=(1, 80000)).astype(np.float32)
    original = sessions[0].run(None, {"input_values": audio})[0]
    boundary = sessions[1].run(None, {"input_values": audio})[0]
    reconstructed = sessions[2].run(None, {sessions[2].get_inputs()[0].name: boundary})[0]
    np.testing.assert_allclose(reconstructed, original, atol=3e-3, rtol=1e-3)
    assert np.array_equal(original.argmax(-1), reconstructed.argmax(-1))

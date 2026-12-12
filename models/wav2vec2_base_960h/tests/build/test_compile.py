"""Validate runtime assets and the graph cut without requiring device hardware."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from model_registry.runtime_files import read_runtime_files


def test_compile_publishes_frontend_and_vocabulary(compiled, load_script):
    files = {entry["path"] for entry in read_runtime_files(compiled)}
    assert files == {"model/frontend.onnx", "model/vocab.json"}
    vocab = json.loads((compiled / "model/vocab.json").read_text())
    assert len(vocab) == 32 and vocab["<pad>"] == 0
    (archive,) = (compiled / "model").glob("*_mpk.tar.gz")
    load_script("compile").audit_mpk(archive)


def test_the_frontend_fixes_the_window_the_benchmark_scripts_read(compiled):
    onnx = pytest.importorskip("onnx")
    graph = onnx.load(compiled / "model/frontend.onnx").graph

    shapes = [[dim.dim_value for dim in port.type.tensor_type.shape.dim] for port in (graph.input[0], graph.output[0])]

    assert shapes == [[1, 80000], [1, 249, 768]]


def test_window_stitch_deduplicates_repeated_token_at_boundary(load_script):
    """Runs here while tests.yaml skips the benchmark tests, which hold the other tests of this code."""
    accuracy = load_script("accuracy")
    outputs = []
    for positions in ({224: 5, 225: 6}, {24: 6, 25: 5, 27: 5}):
        ids = np.zeros(249, dtype=np.int64)
        for index, value in positions.items():
            ids[index] = value
        logits = np.full((249, 32), -1.0, dtype=np.float32)
        logits[np.arange(249), ids] = 1.0
        outputs.append(logits)
    transcriber = accuracy.Transcriber.__new__(accuracy.Transcriber)
    transcriber.vocab = {"<pad>": 0, "A": 5, "B": 6}
    transcriber.window_samples = 80000
    transcriber.frontend = SimpleNamespace(run=lambda *_: [np.zeros((1, 249, 768), np.float32)])
    transcriber.encode = lambda features: outputs.pop(0)

    texts = [step.text for step in transcriber.transcribe(np.zeros(96000, np.float32))]

    assert texts == ["A", "AA"]
    assert not outputs

"""Generic ONNX graph and export utilities: tools/model_utils/onnx_graph.py."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_utils.onnx_graph import (
    GraphIndex,
    finalize_graph,
    fold_constants,
    index_graph,
    open_session,
    prune,
    rename_value,
    shapes,
    synthetic_input,
    validate_export,
)
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]


def _add_model(*, opset: int | None = None, external: bool = False, extra_dead: bool = False) -> onnx.ModelProto:
    version = onnx_opset_version() if opset is None else opset
    weights = numpy_helper.from_array(np.ones((1, 3, 2, 2), dtype=np.float32), name="w")
    nodes = [
        helper.make_node("Add", ["x", "w"], ["mid"], name="add_0"),
        helper.make_node("Relu", ["mid"], ["y"], name="relu_0"),
    ]
    initializers = [weights]
    if extra_dead:
        dead_w = numpy_helper.from_array(np.zeros((1, 3, 2, 2), dtype=np.float32), name="dead_w")
        initializers.append(dead_w)
        nodes.append(helper.make_node("Add", ["x", "dead_w"], ["dead_out"], name="dead_add"))
    graph = helper.make_graph(
        nodes,
        "test_graph",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 2, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 2, 2])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", version)])
    if external:
        model.graph.initializer[0].data_location = TensorProto.EXTERNAL
    return model


def test_onnx_graph_imports_without_compiler_or_optional_packages() -> None:
    source = (ROOT / "tools" / "model_utils" / "onnx_graph.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.partition(".")[0] not in {"afe", "sima_utils"}
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.partition(".")[0] not in {"afe", "sima_utils"}

    # Prove importing model_utils.onnx_graph never touches afe, sima_utils, onnxsim, or onnxruntime.
    code = """
import builtins, sys
blocked = {"afe", "sima_utils", "onnxsim", "onnxruntime"}
real_import = builtins.__import__
def guard(name, *args, **kwargs):
    if name.partition(".")[0] in blocked:
        raise ImportError(f"blocked optional import: {name}")
    return real_import(name, *args, **kwargs)
builtins.__import__ = guard
import model_utils.onnx_graph as og
assert hasattr(og, "GraphIndex") and hasattr(og, "validate_export")
"""
    env = {**os.environ, "PYTHONPATH": str(ROOT / "tools")}
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_shapes_rename_value_and_prune() -> None:
    model = _add_model(extra_dead=True)
    assert shapes(model.graph.input) == {"x": [1, 3, 2, 2]}
    assert shapes(model.graph.output) == {"y": [1, 3, 2, 2]}

    rename_value(model, "mid", "mid_renamed")
    assert list(model.graph.node[0].output) == ["mid_renamed"]
    assert list(model.graph.node[1].input) == ["mid_renamed"]

    prune(model)
    assert [node.name for node in model.graph.node] == ["add_0", "relu_0"]
    assert [init.name for init in model.graph.initializer] == ["w"]


def test_finalize_graph_infers_shapes_and_rejects_unfolded_ops() -> None:
    model = _add_model()
    inferred = finalize_graph(model)
    assert shapes(inferred.graph.value_info)["mid"] == [1, 3, 2, 2]

    with_constant = _add_model()
    const_tensor = numpy_helper.from_array(np.ones((1,), dtype=np.float32), name="c_val")
    with_constant.graph.node.insert(0, helper.make_node("Constant", [], ["c"], value=const_tensor))
    with pytest.raises(ValueError, match="Constant"):
        finalize_graph(with_constant)


def test_fold_constants_invokes_onnxsim_and_saves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "model.onnx"
    onnx.save(_add_model(), path)
    calls: list[dict[str, Any]] = []

    def fake_simplify(model: onnx.ModelProto, **kwargs: Any) -> tuple[onnx.ModelProto, bool]:
        calls.append(kwargs)
        return model, True

    monkeypatch.setitem(sys.modules, "onnxsim", SimpleNamespace(simplify=fake_simplify))
    fold_constants(path, {"x": (1, 3, 2, 2)}, skipped_optimizers=["fuse_matmul_add_bias_into_gemm_batched"])

    assert calls == [
        {
            "perform_optimization": False,
            "overwrite_input_shapes": {"x": [1, 3, 2, 2]},
            "dynamic_input_shape": False,
            "skipped_optimizers": ["fuse_matmul_add_bias_into_gemm_batched"],
        }
    ]

    monkeypatch.setitem(sys.modules, "onnxsim", SimpleNamespace(simplify=lambda model, **kw: (model, False)))
    with pytest.raises(RuntimeError, match="onnxsim could not validate"):
        fold_constants(path)


def test_validate_export_checks_opset_interface_external_data_and_forbidden_ops(tmp_path: Path) -> None:
    good = tmp_path / "good.onnx"
    onnx.save(_add_model(), good)
    loaded = validate_export(good, {"x": [1, 3, 2, 2]}, {"y": [1, 3, 2, 2]})
    assert isinstance(loaded, onnx.ModelProto)

    with pytest.raises(ValueError, match="Expected inputs"):
        validate_export(good, {"image": [1, 3, 2, 2]}, {"y": [1, 3, 2, 2]})

    with pytest.raises(ValueError, match="Expected FLOAT \\[1, 3, 4, 4\\]"):
        validate_export(good, {"x": [1, 3, 4, 4]}, {"y": [1, 3, 2, 2]})

    with pytest.raises(ValueError, match="forbidden operators: \\['Relu'\\]"):
        validate_export(good, {"x": [1, 3, 2, 2]}, {"y": [1, 3, 2, 2]}, forbidden_ops={"Relu"})

    old_opset = tmp_path / "old.onnx"
    onnx.save(_add_model(opset=16), old_opset)
    with pytest.raises(Exception, match="opset"):
        validate_export(old_opset, {"x": [1, 3, 2, 2]}, {"y": [1, 3, 2, 2]})
    validate_export(old_opset, {"x": [1, 3, 2, 2]}, {"y": [1, 3, 2, 2]}, check_opset=False)

    ext = tmp_path / "ext.onnx"
    onnx.save_model(
        _add_model(), ext, save_as_external_data=True, all_tensors_to_one_file=True, location="w.bin", size_threshold=0
    )
    with pytest.raises(ValueError, match="self-contained ONNX"):
        validate_export(ext, {"x": [1, 3, 2, 2]}, {"y": [1, 3, 2, 2]})


def test_open_session_and_synthetic_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: dict[str, Any] = {}

    class SessionOptions:
        intra_op_num_threads: int = 0
        inter_op_num_threads: int = 0

    class FakeSession:
        def __init__(self, path: str, *, sess_options: SessionOptions, providers: list[str]) -> None:
            recorded["path"] = path
            recorded["intra"] = sess_options.intra_op_num_threads
            recorded["inter"] = sess_options.inter_op_num_threads
            recorded["providers"] = providers

    monkeypatch.setitem(
        sys.modules, "onnxruntime", SimpleNamespace(SessionOptions=SessionOptions, InferenceSession=FakeSession)
    )
    open_session(tmp_path / "m.onnx", intra_op_num_threads=2, inter_op_num_threads=1)
    assert recorded == {
        "path": str(tmp_path / "m.onnx"),
        "intra": 2,
        "inter": 1,
        "providers": ["CPUExecutionProvider"],
    }

    first = synthetic_input(7, (1, 3, 4, 4))
    second = synthetic_input(7, (1, 3, 4, 4))
    assert first.dtype == np.float32 and first.shape == (1, 3, 4, 4)
    np.testing.assert_array_equal(first, second)


def test_graph_index_indexes_shapes_constants_producers_and_readers() -> None:
    model = finalize_graph(_add_model())
    const_tensor = numpy_helper.from_array(np.array([2.0], dtype=np.float32), name="bias_val")
    model.graph.node.insert(0, helper.make_node("Constant", [], ["bias"], value=const_tensor))

    graph = index_graph(model)
    assert isinstance(graph, GraphIndex)
    assert graph.shapes["x"] == [1, 3, 2, 2]
    assert graph.shapes["mid"] == [1, 3, 2, 2]
    assert graph.types["y"] == TensorProto.FLOAT
    assert "w" in graph.constants and "bias" in graph.constants
    add = graph.producer("mid", "Add")
    relu = graph.sole_reader(add, "Relu")
    assert relu.name == "relu_0"
    assert graph.users["y"] == [None]

    with pytest.raises(ValueError, match="Expected Conv producing mid"):
        graph.producer("mid", "Conv")
    with pytest.raises(ValueError, match="Expected y to feed one Conv"):
        graph.sole_reader(relu, "Conv")

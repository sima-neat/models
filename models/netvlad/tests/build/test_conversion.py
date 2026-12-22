"""Checks of the conversion's source pin, its checkpoint guard, its reference check, and the model.onnx it publishes."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.model import load_model as load_metadata


@pytest.fixture
def converter(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("convert")


def test_checkpoint_must_hold_the_vladv1_pooling_and_4096_wpca(converter: ModuleType) -> None:
    # validate_state reads only shapes, so stand-ins avoid allocating the 4096x32768 WPCA.
    state = {name: SimpleNamespace(shape=shape) for name, shape in converter.STATE_SHAPES.items()}
    state["encoder.0.weight"] = SimpleNamespace(shape=(64, 3, 3, 3))
    converter.validate_state(state, converter.STATE_SHAPES)

    state["pool.conv.bias"] = SimpleNamespace(shape=(64,))
    with pytest.raises(ValueError, match="pool.conv.bias"):
        converter.validate_state(state, converter.STATE_SHAPES)
    del state["pool.conv.bias"]
    state["WPCA.0.weight"] = SimpleNamespace(shape=(512, 32768, 1, 1))
    with pytest.raises(ValueError, match="Unexpected NetVLAD checkpoint tensors"):
        converter.validate_state(state, converter.STATE_SHAPES)


def test_source_must_be_the_pinned_checkpoint(converter: ModuleType, model_dir: Path) -> None:
    converter.validate_source(load_metadata(model_dir)["conversion"]["default"]["source"])
    with pytest.raises(ValueError, match="pitts_WPCA4096.pth.tar"):
        converter.validate_source(
            {"type": "file", "uri": "hf://models/TobiasRobotics/Patch-NetVLAD@main/mapillary_WPCA4096.pth.tar"}
        )


def test_reference_aggregates_soft_assigned_residuals_per_cluster(converter: ModuleType) -> None:
    # Two clusters over three-channel features with an identity WPCA, so the descriptor is the normalized VLAD.
    centroids = np.asarray([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assignment = np.zeros((2, 3, 1, 1))
    identity, no_bias = np.eye(6), np.zeros(6)
    # One cell holding 3 * e_0 normalizes to e_0; equal logits split it evenly, leaving residual e_0 - c_k per cluster.
    one_cell = np.asarray([3.0, 0.0, 0.0]).reshape(3, 1, 1)
    expected = np.asarray([[1.0, -1.0, 0.0], [1.0, 0.0, -1.0]]) / np.sqrt(2) / np.sqrt(2)

    descriptor = converter.reference_descriptor(one_cell, centroids, assignment, identity, no_bias)

    np.testing.assert_allclose(descriptor, expected.ravel())
    # A strong assignment to cluster 0 moves the cell's weight there; cluster 1's residual shrinks to zero.
    assignment[0, 0] = 100.0
    descriptor = converter.reference_descriptor(one_cell, centroids, assignment, identity, no_bias)
    np.testing.assert_allclose(descriptor, np.asarray([1.0, -1.0, 0.0, 0.0, 0.0, 0.0]) / np.sqrt(2), atol=1e-12)


def test_descriptor_comparison_rejects_shape_nan_and_drift(
    converter: ModuleType, load_script: Callable[[str], ModuleType]
) -> None:
    helpers = load_script("utils.convert_helpers")
    expected = helpers.l2_normalize(np.random.RandomState(1).normal(0, 1, converter.DESCRIPTOR_DIM), 0)
    actual = expected[None].astype(np.float32)

    assert converter.compare_descriptors(expected, actual, min_cosine=converter.MIN_COSINE, atol=converter.ATOL) == (
        pytest.approx(1.0)
    )
    with pytest.raises(ValueError, match="Unexpected or non-finite"):
        converter.compare_descriptors(expected, actual[:, :512], min_cosine=converter.MIN_COSINE, atol=converter.ATOL)
    with pytest.raises(ValueError, match="Unexpected or non-finite"):
        converter.compare_descriptors(
            expected,
            np.where(np.arange(actual.size) == 7, np.nan, actual),
            min_cosine=converter.MIN_COSINE,
            atol=converter.ATOL,
        )
    drifted = actual.copy()
    drifted[0, 0] += 1e-3
    with pytest.raises(AssertionError, match="descriptor"):
        converter.compare_descriptors(expected, drifted, min_cosine=converter.MIN_COSINE, atol=converter.ATOL)


def test_converted_graph_is_the_self_contained_descriptor_network(
    converted: Path, load_script: Callable[[str], ModuleType]
) -> None:
    surgery = load_script("surgery")
    model = onnx.load(converted)
    onnx.checker.check_model(model, full_check=True)

    def shapes(values):
        return {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in values}

    assert [(opset.domain, opset.version) for opset in model.opset_import] == [("", onnx_opset_version())]
    assert {**shapes(model.graph.input), **shapes(model.graph.output)} == surgery.INTERFACE
    load_script("convert").validate_export(
        converted,
        {"image": surgery.INTERFACE["image"]},
        {"descriptor": surgery.INTERFACE["descriptor"]},
        forbidden_ops=("Constant", "Shape"),
    )

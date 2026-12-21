"""Checks of the conversion's source pin, the architecture it accepts, the rebuilt matcher and the ONNX it
publishes."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.model import load_model as load_metadata

MODEL_DIR = Path(__file__).resolve().parents[2]


@pytest.fixture
def converter(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("convert")


def test_source_must_be_the_pinned_file_set(converter: ModuleType) -> None:
    converter.validate_source(load_metadata(MODEL_DIR)["conversion"]["default"]["source"])
    with pytest.raises(ValueError, match="file set"):
        converter.validate_source(
            {"type": "file_set", "entrypoint": "model.safetensors", "files": [{"path": "model.safetensors"}]}
        )


def test_config_must_declare_the_architecture_surgery_builds(
    tmp_path: Path, converter: ModuleType, load_script: Callable[[str], ModuleType]
) -> None:
    surgery = load_script("surgery")
    (tmp_path / "config.json").write_text(json.dumps({**converter.ARCHITECTURE, "depth_confidence": 0.95}))

    converter.validate_config(tmp_path, converter.ARCHITECTURE)
    # surgery.py writes the same architecture out, so it needs only the weights.
    assert {key: surgery.CONFIG[key] for key in converter.ARCHITECTURE if key != "model_type"} == {
        key: value for key, value in converter.ARCHITECTURE.items() if key != "model_type"
    }
    (tmp_path / "config.json").write_text(json.dumps({**converter.ARCHITECTURE, "num_attention_heads": 8}))
    with pytest.raises(ValueError, match="config.json declares"):
        converter.validate_config(tmp_path, converter.ARCHITECTURE)


def test_the_onnx_takes_the_inputs_channels_first_and_returns_the_assignment_transposed(
    load_script: Callable[[str], ModuleType],
) -> None:
    converter, surgery, calibration = load_script("convert"), load_script("surgery"), load_script("calibration")
    pair = converter.sample_pair(123)

    inputs = converter.onnx_inputs(pair, surgery.INPUTS)

    assert {name: list(value.shape) for name, value in inputs.items()} == surgery.INPUTS
    # The compiler and the MPK take the same values channels-last.
    channels_last = calibration.matcher_inputs(*pair)
    for name, value in inputs.items():
        np.testing.assert_array_equal(value.transpose(0, 2, 3, 1), channels_last[name])
    assignment = np.arange(512 * 512, dtype=np.float32).reshape(512, 512)
    # The ONNX writes entry (i, j) at assignment[0, j, 0, i].
    np.testing.assert_array_equal(surgery.assignment_matrix(assignment.T[None, :, None]), assignment)


def test_the_rebuilt_matcher_equals_transformers_lightglue(load_script: Callable[[str], ModuleType]) -> None:
    """On transformers' LightGlue with its initial weights, as the checkpoint's weights are not in the repository."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    converter, surgery = load_script("convert"), load_script("surgery")
    torch.manual_seed(0)
    config = transformers.LightGlueConfig(**surgery.CONFIG)
    config._attn_implementation = "eager"
    lightglue = transformers.LightGlueForKeypointMatching(config).eval()
    # The rebuilt matcher takes encodings made with the checkpoint's projection; the reference must use it too.
    lightglue.positional_encoder.projector.weight.data = torch.from_numpy(surgery.KEYPOINT_PROJECTION)
    captured = {}
    lightglue.match_assignment_layers[-1].register_forward_hook(
        lambda module, inputs, scores: captured.update(scores=scores)
    )
    pair = converter.sample_pair(123)
    (pixels0, descriptors0), (pixels1, descriptors1) = pair

    with torch.inference_mode():
        lightglue._match_image_pair(
            torch.from_numpy(np.stack([pixels0, pixels1]))[None],
            torch.from_numpy(np.stack([descriptors0, descriptors1]))[None],
            converter.IMAGE_HEIGHT,
            converter.IMAGE_WIDTH,
            mask=torch.ones((1, 2, 512)),
        )
        inputs = [torch.from_numpy(value) for value in converter.onnx_inputs(pair, surgery.INPUTS).values()]
        rebuilt = surgery.build_matcher(lightglue)(*inputs).numpy()

    expected = captured["scores"][0, :-1, :-1].exp().numpy()
    # Initial weights give an assignment of tiny values, so the tolerance scales with them.
    np.testing.assert_allclose(surgery.assignment_matrix(rebuilt), expected, rtol=0, atol=1e-5 * expected.max())


def test_converted_graph_is_the_static_matcher_surgery_exports(
    converted: Path, load_script: Callable[[str], ModuleType]
) -> None:
    surgery = load_script("surgery")
    model = onnx.load(converted)
    onnx.checker.check_model(model, full_check=True)

    def shapes(values):
        return {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in values}

    assert converted.name == "model.onnx"
    assert [(opset.domain, opset.version) for opset in model.opset_import] == [("", onnx_opset_version())]
    assert list(shapes(model.graph.input).items()) == list(surgery.INPUTS.items())
    assert list(shapes(model.graph.output).items()) == list(surgery.OUTPUT.items())
    # validate_export also requires float32 values, every weight inside the file, and no shape computation.
    converter = load_script("convert")
    converter.validate_export(converted, converter.INPUTS, converter.OUTPUT, forbidden_ops=converter.FORBIDDEN_OPS)

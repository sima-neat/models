"""The conversion joins two checkpoints, checks the rewritten network against upstream and publishes its graphs."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from model_registry.conversion import conversion_outputs
from model_registry.model import load_model

MODEL_DIR = Path(__file__).resolve().parents[2]
# Operators that need calibration in a BF16 build, as a Div by a tensor does.
CALIBRATED = {"Sin", "Cos", "Tan", "Log", "Sqrt", "Reciprocal", "Pow"}
TRUNK = "backbone.vision_backbone.trunk.model.backbone.model."


@pytest.fixture
def helpers(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("utils.convert_helpers")


def test_source_must_be_the_pinned_file_set(load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("convert")
    source = load_model(MODEL_DIR)["conversion"]["default"]["source"]
    recipe.validate_source(source)

    for changed in ({**source, "files": source["files"][:2]}, {**source, "entrypoint": recipe.STUDENT}):
        with pytest.raises(ValueError, match="the source must be"):
            recipe.validate_source(changed)


def test_declared_outputs_are_the_file_names_surgery_defines(load_script: Callable[[str], ModuleType]) -> None:
    surgery = load_script("surgery")

    assert conversion_outputs(MODEL_DIR) == [*surgery.GRAPHS.values(), surgery.TOKENIZER_FILE]


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("features.0.0.c.weight", "stem.conv1.c.weight"),
        ("features.0.2.bn.bias", "stem.conv2.bn.bias"),
        ("features.1.token_mixer.0.conv.c.weight", "stages.0.blocks.0.token_mixer.conv.c.weight"),
        ("features.2.channel_mixer.m.2.bn.weight", "stages.0.blocks.1.channel_mixer.conv2.bn.weight"),
        ("features.3.token_mixer.1.fc1.weight", "stages.1.downsample.pre_block.se.fc1.weight"),
        ("features.4.token_mixer.0.c.weight", "stages.1.downsample.spatial_downsample.c.weight"),
        ("features.4.channel_mixer.m.0.c.weight", "stages.1.downsample.ffn.conv1.c.weight"),
        ("features.20.channel_mixer.m.0.c.weight", "stages.2.blocks.11.channel_mixer.conv1.c.weight"),
        ("features.21.channel_mixer.m.0.c.weight", "stages.3.downsample.pre_block.channel_mixer.conv1.c.weight"),
        ("features.24.token_mixer.0.conv.c.weight", "stages.3.blocks.1.token_mixer.conv.c.weight"),
    ],
)
def test_trunk_keys_map_onto_timm_repvit(key: str, expected: str, helpers: ModuleType) -> None:
    assert helpers.trunk_key(TRUNK + key) == TRUNK + expected


def test_trunk_key_rejects_unknown_layers(helpers: ModuleType) -> None:
    with pytest.raises(KeyError, match="unmapped"):
        helpers.trunk_key("trunk.features.1.unknown.weight")


def _checkpoints(torch: ModuleType) -> tuple[dict, dict]:
    stage1 = {
        f"detector.{TRUNK}features.0.0.c.weight": torch.zeros(1),
        "detector.backbone.vision_backbone.convs.0.conv_1x1.weight": torch.zeros(2),
        "detector.backbone.vision_backbone.sam2_convs.0.conv_1x1.weight": torch.zeros(2),
        "detector.backbone.language_backbone.resizer.weight": torch.zeros(3),
        "detector.transformer.encoder.layers.0.linear1.weight": torch.zeros(4),
        "tracker.maskmem_tpos_enc": torch.zeros(5),
    }
    student = {
        f"{TRUNK}features.0.0.c.weight": torch.ones(1),
        "backbone.vision_backbone.convs.0.conv_1x1.weight": torch.ones(2),
        "backbone.language_backbone.projector.weight": torch.ones(3),
        "transformer.encoder.layers.0.linear1.weight": torch.zeros(4),
    }
    return stage1, student


def test_the_student_supplies_only_the_image_encoder(helpers: ModuleType) -> None:
    torch = pytest.importorskip("torch")

    weights = helpers.detector_weights(*_checkpoints(torch))

    assert {name: value.tolist() for name, value in weights.items()} == {
        f"{TRUNK}stem.conv1.c.weight": [1],
        "backbone.vision_backbone.convs.0.conv_1x1.weight": [1, 1],
        "backbone.language_backbone.resizer.weight": [0, 0, 0],
        "transformer.encoder.layers.0.linear1.weight": [0, 0, 0, 0],
    }


def test_the_checkpoints_must_share_their_detector_weights(helpers: ModuleType) -> None:
    torch = pytest.importorskip("torch")
    stage1, student = _checkpoints(torch)
    student["transformer.encoder.layers.0.linear1.weight"][0] = 1

    with pytest.raises(ValueError, match="different weights for transformer.encoder"):
        helpers.detector_weights(stage1, student)


@pytest.mark.parametrize("case", ["valid", "padding", "confident_box", "score", "mask", "shape", "nan", "unconfident"])
def test_a_wrong_rewrite_exceeds_a_tolerance(case: str, load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("convert")
    rng = np.random.default_rng(0)
    detections = np.zeros((1, 200, 6), np.float32)
    detections[..., :4] = rng.uniform(0, 1008, (1, 200, 4))
    detections[0, 0, 4] = 0.9
    expected = (rng.standard_normal((1, 16, 256)), detections, rng.standard_normal((1, 200, 8, 8)))
    actual = tuple(value.copy() for value in expected)
    if case == "valid":
        actual[1][0, 0, 0] += 0.05
    elif case == "padding":
        actual[0][0, 3:] += 1
    elif case == "confident_box":
        actual[1][0, 0, 0] += 0.5
    elif case == "score":
        actual[1][0, 3, 4] += 0.01
    elif case == "mask":
        actual[2][0, 7] += 0.1
    elif case == "unconfident":
        expected[1][0, 0, 4] = actual[1][0, 0, 4] = 0.04
    elif case == "shape":
        actual = (*actual[:2], actual[2][:, :-1])
    else:
        actual[2][0, 0, 0, 0] = np.nan
    recipe.CASES = ((0, "person"),)
    recipe.case_pixels = lambda image: None
    recipe.tokenize = lambda prompt, tokenizer: [49406, 2533, 49407]

    def compare() -> dict[str, float]:
        return recipe.compare_outputs(lambda *_: expected, lambda *_: actual, tokenizer=None)

    if case in {"valid", "padding"}:
        assert compare()["scores"] == 0
    else:
        with pytest.raises(ValueError):
            compare()


def test_converted_graphs_hold_only_operators_a_bf16_build_accepts(
    converted: Path, load_script: Callable[[str], ModuleType]
) -> None:
    surgery = load_script("surgery")

    for component, name in surgery.GRAPHS.items():
        graph = onnx.load(converted.with_name(name)).graph
        shapes = {value.name: tuple(d.dim_value for d in value.type.tensor_type.shape.dim) for value in graph.input}
        assert shapes == surgery.INPUTS[component]
        assert [value.name for value in graph.output] == list(surgery.OUTPUTS[component])
        assert not {node.op_type for node in graph.node} & CALIBRATED
        constants = {value.name for value in graph.initializer}
        constants |= {node.output[0] for node in graph.node if node.op_type == "Constant"}
        assert not [node.name for node in graph.node if node.op_type == "Div" and node.input[1] not in constants]
        # An absent bound is a missing input or an empty name. Either passes quantization and fails in the compile.
        assert not [
            node.name for node in graph.node if node.op_type == "Clip" and len(list(filter(None, node.input))) < 3
        ]

    source = load_model(MODEL_DIR)["conversion"]["default"]["source"]
    (pin,) = [item["sha256"] for item in source["files"] if item["path"] == surgery.TOKENIZER_FILE]
    assert hashlib.sha256(converted.with_name(surgery.TOKENIZER_FILE).read_bytes()).hexdigest() == pin

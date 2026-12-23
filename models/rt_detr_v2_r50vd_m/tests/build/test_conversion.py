"""Host checks of RT-DETRv2 R50vd-m's weight names and PyTorch comparison and of the converted graphs' interfaces."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
from model_registry.conversion import conversion_outputs
from model_registry.dependencies import onnx_opset_version


@pytest.fixture
def helpers(load_script):
    return load_script("utils.convert_helpers")


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("backbone.conv1.conv1_2.conv.weight", "model.backbone.model.embedder.embedder.1.convolution.weight"),
        (
            "backbone.res_layers.0.blocks.0.short.conv.weight",
            "model.backbone.model.encoder.stages.0.layers.0.shortcut.convolution.weight",
        ),
        (
            "backbone.res_layers.1.blocks.0.short.conv.norm.bias",
            "model.backbone.model.encoder.stages.1.layers.0.shortcut.1.normalization.bias",
        ),
        ("encoder.encoder.0.layers.0.norm2.weight", "model.encoder.aifi.0.layers.0.final_layer_norm.weight"),
        ("decoder.decoder.layers.2.norm2.bias", "model.decoder.layers.2.encoder_attn_layer_norm.bias"),
        ("decoder.dec_score_head.2.weight", "model.decoder.class_embed.2.weight"),
    ],
)
def test_the_authors_weights_get_the_models_names(helpers, name, expected) -> None:
    assert list(helpers.renamed_weights({name: None})) == [expected]


def test_attention_projections_are_split_and_unused_weights_dropped(helpers) -> None:
    class Projections:
        def chunk(self, count):
            return [f"part {index}" for index in range(count)]

    renamed = helpers.renamed_weights(
        {
            "decoder.decoder.layers.0.self_attn.in_proj_weight": Projections(),
            "decoder.decoder.layers.3.linear1.weight": None,
            "decoder.dec_bbox_head.5.layers.0.weight": None,
            "decoder.anchors": None,
        }
    )

    prefix = "model.decoder.layers.0.self_attn"
    assert renamed == {f"{prefix}.{name}_proj.weight": f"part {index}" for index, name in enumerate("qkv")}


def test_queries_are_compared_by_proposal_and_border_cells_stand_for_each_other(helpers) -> None:
    _, inside = helpers.anchors()
    border, inner = np.flatnonzero(~inside), np.flatnonzero(inside)
    expected = np.concatenate([inner[:299], border[:1]])
    # Two near-equal proposals trade places, and another border cell ties with the first.
    order = expected.copy()
    order[[3, 4]] = order[[4, 3]]
    order[299] = border[7]

    expected_rows, rows = helpers.matching_queries(expected, order)

    np.testing.assert_array_equal(expected_rows, np.arange(300))
    np.testing.assert_array_equal(rows[[3, 4, 299]], [4, 3, 299])


def test_graphs_that_select_other_proposals_fail_the_comparison(helpers) -> None:
    inner = np.flatnonzero(helpers.anchors()[1])

    with pytest.raises(ValueError, match="share only 290 of 300"):
        helpers.matching_queries(inner[:300], inner[10:310])


@pytest.mark.parametrize(("name", "allowed"), [("scores", 0), ("boxes", 3), ("logits", 3)])
def test_only_a_few_boxes_and_logits_may_differ_from_pytorch(helpers, load_script, name, allowed) -> None:
    share, tolerance = load_script("convert").TOLERANCES[name]
    expected, actual = np.zeros(400), np.zeros(400)

    actual[:allowed] = 0.5
    largest = helpers.largest_difference(name, expected, actual, share, tolerance)
    assert largest == (0.5 if allowed else 0)

    actual[: allowed + 5] = 0.5
    with pytest.raises(ValueError, match=f"of the {name} are within"):
        helpers.largest_difference(name, expected, actual, share, tolerance)


def test_box_table_follows_sigmoid_with_weights_bf16_can_hold(load_script) -> None:
    torch = pytest.importorskip("torch")
    table = load_script("components").BoxTable()
    logits = torch.linspace(-12, 12, 48_001)[:, None].repeat(1, 4)

    with torch.inference_mode():
        boxes = table(logits)

    shares = logits.sigmoid()
    # 5e-4 of GridSample's [-1, 1] range is 0.16 of 640 pixels.
    torch.testing.assert_close(boxes[:, :2], 2 * shares[:, :2] - 1, rtol=0, atol=5e-4)
    torch.testing.assert_close(boxes[:, 2:], shares[:, 2:], rtol=0, atol=2.5e-4)
    for weight in table.parameters():
        assert torch.equal(weight.to(torch.bfloat16).float(), weight)


def interface(values) -> dict[str, tuple[int, ...]]:
    return {value.name: tuple(d.dim_value for d in value.type.tensor_type.shape.dim) for value in values}


def test_converted_graphs_are_the_backbone_and_decoder(converted: Path, model_dir: Path, load_script) -> None:
    surgery = load_script("surgery")
    backbone_name, decoder_name = conversion_outputs(model_dir)
    assert converted.name == backbone_name
    backbone, decoder = onnx.load(converted), onnx.load(converted.with_name(decoder_name))

    for graph in (backbone, decoder):
        onnx.checker.check_model(graph)
        assert {opset.domain: opset.version for opset in graph.opset_import} == {"": onnx_opset_version()}
    assert interface(backbone.graph.input) == {"input": surgery.INPUT_SHAPE}
    assert interface(backbone.graph.output) == surgery.BACKBONE_OUTPUTS
    assert interface(decoder.graph.input) == surgery.DECODER_INPUTS
    assert interface(decoder.graph.output) == surgery.DECODER_OUTPUTS


def test_decoder_samples_all_heads_of_a_map_together(converted: Path, helpers) -> None:
    """A MatMul between activations would make the compiler run the batched GridSamples on the CPU."""
    graph = onnx.load(converted.with_name("decoder.onnx")).graph
    constants = {value.name for value in graph.initializer}
    # Layers called several times read their weights through an Identity.
    constants |= {node.output[0] for node in graph.node if node.op_type in ("Constant", "Identity")}

    samplers = [node for node in graph.node if node.op_type == "GridSample"]
    products = [node.name for node in graph.node if node.op_type == "MatMul" and not constants & set(node.input)]

    # One per layer and feature map.
    assert len(samplers) == helpers.CONFIG["decoder_layers"] * 3
    assert products == []

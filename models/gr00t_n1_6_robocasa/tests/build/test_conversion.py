"""Check GR00T N1.6's source, the cuts between its parts, its rewritten operations and its converted files."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from model_registry.model import load_and_validate_model


def test_source_must_hold_the_checkpoint_the_statistics_and_upstreams_networks(load_script, model_dir):
    convert = load_script("convert")
    source = load_and_validate_model(model_dir)["conversion"]["default"]["source"]
    convert.validate_source(source)

    incomplete = copy.deepcopy(source)
    incomplete["files"] = [item for item in source["files"] if item["path"] != "dit.py"]

    with pytest.raises(ValueError, match="dit.py"):
        convert.validate_source(incomplete)


@pytest.mark.parametrize("component", ["vision", "llm", "action_expert"])
def test_parts_read_only_what_earlier_parts_return_and_all_layers_run_once(load_script, component):
    surgery = load_script("surgery")
    first, *later = surgery.PARTS[component]
    inputs, outputs = surgery.part_interface(component, first)
    assert inputs == surgery.INPUTS[component]

    returned, unread = dict(outputs), set(outputs)
    for layers in later:
        inputs, outputs = surgery.part_interface(component, layers)
        assert inputs.items() <= returned.items()
        # Neat needs a multiple of 16 on the last axis of every tensor between two parts.
        assert all(shape[-1] % 16 == 0 for shape in inputs.values())
        unread = (unread - set(inputs)) | set(outputs)
        returned |= outputs

    assert outputs == surgery.OUTPUTS[component]
    assert unread == set(outputs)
    count = {"vision": surgery.VISION_LAYERS, "llm": surgery.LLM_LAYERS, "action_expert": surgery.EXPERT_LAYERS}
    assert [layer for layers in surgery.PARTS[component] for layer in layers] == list(range(count[component]))


def test_later_llm_parts_find_the_text_mask_in_the_rows_of_the_first(load_script):
    torch = pytest.importorskip("torch")
    surgery = load_script("surgery")
    hidden, newer = (surgery.channels_first(torch.randn(surgery.HIDDEN_SHAPES["llm"])) for _ in range(2))
    text_mask = surgery.channels_first(torch.randn(surgery.TEXT_MASK["text_mask"]))

    joined = surgery.join_rows(hidden, text_mask)

    assert list(joined.shape) == surgery.JOINED_ROWS["joined_rows"]
    assert all(map(torch.equal, surgery.split_rows(joined), (hidden, text_mask)))
    assert all(map(torch.equal, surgery.split_rows(joined, surgery.channels_last(newer)), (newer, text_mask)))


def test_every_cross_attention_layer_reads_the_text_or_the_images_in_turn(load_script):
    pairs = load_script("surgery").KEY_VALUE_LAYERS

    # Upstream's even layers read the text, then the images.
    assert sorted(layer for pair in pairs.values() for layer in pair) == list(range(0, 32, 2))
    for name, pair in pairs.items():
        assert {layer % 4 for layer in pair} == ({0} if name.startswith("text") else {2})


def test_keys_and_values_hold_each_layers_heads_in_the_order_the_action_expert_splits_them(load_script):
    torch = pytest.importorskip("torch")
    surgery = load_script("surgery")
    width, head_dim, heads = surgery.EXPERT_WIDTH, surgery.EXPERT_HEAD_DIM, surgery.EXPERT_HEADS
    context = torch.randn(1, 5, 7)
    projections = {(layer, name): torch.nn.Linear(7, width) for layer in (2, 6) for name in "kv"}
    weights = {
        f"{surgery.EXPERT}transformer_blocks.{layer}.attn1.to_{name}.{kind}": tensor
        for (layer, name), projection in projections.items()
        for kind, tensor in projection.state_dict().items()
    }

    joined = surgery.keys_values(weights, (2, 6), surgery.channels_first(context))

    for actual, projection in zip(joined.split(heads, dim=2), projections.values(), strict=True):
        with torch.no_grad():
            expected = projection(context).reshape(1, 5, heads, head_dim).permute(0, 3, 2, 1)
        np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_a_saved_export_holds_its_constants_as_weights_in_one_file(load_script, tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx.reference import ReferenceEvaluator

    helper, shape = onnx.helper, [1, 1024]
    image, velocity = (
        helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name in ("image", "velocity")
    )
    weights = [onnx.numpy_helper.from_array(np.full(shape, value, np.float32)) for value in (3, 10)]
    nodes = [
        helper.make_node("Constant", [], ["scale"], value=weights[0]),
        helper.make_node("Mul", ["image", "scale"], ["scaled"]),
        helper.make_node("Constant", [], ["bias"], value=weights[1]),
        helper.make_node("Add", ["scaled", "bias"], ["velocity"]),
    ]
    model = helper.make_model(
        helper.make_graph(nodes, "export", [image], [velocity]),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
    )
    (tmp_path / "export").mkdir()
    exported, path = tmp_path / "export/graph.onnx", tmp_path / "graph.onnx"
    # As torch does above 2 GB: one file per tensor, also for the tensors in Constant nodes.
    onnx.save(model, exported, save_as_external_data=True, all_tensors_to_one_file=False, convert_attribute=True)

    load_script("utils.surgery_helpers").save_export(exported, path, "graph.onnx.ext")

    saved = onnx.load(path)
    assert [node.op_type for node in saved.graph.node] == ["Mul", "Add"]
    assert (tmp_path / "graph.onnx.ext").stat().st_size >= 2 * 4 * 1024
    feed = {"image": np.full(shape, 2, np.float32)}
    np.testing.assert_array_equal(ReferenceEvaluator(saved).run(None, feed)[0], np.full(shape, 16))


def test_grouped_masked_attention_and_its_output_layer_match_pytorch(load_script):
    torch = pytest.importorskip("torch")
    surgery = load_script("surgery")
    generator = torch.Generator().manual_seed(0)
    # Four query heads share two key and value heads of 8 values, over 5 queries and 6 keys.
    query = torch.randn(1, 4, 5, 8, generator=generator)
    key, value = (torch.randn(1, 2, 6, 8, generator=generator) for _ in range(2))
    allowed = torch.tensor([False, True, True, True, False, True])
    output = torch.nn.Linear(32, 3)

    attended = torch.nn.functional.scaled_dot_product_attention(
        query, *(heads.repeat_interleave(2, dim=1) for heads in (key, value)), attn_mask=allowed.expand(5, 6)
    )
    heads = surgery.attention(
        query.permute(0, 3, 1, 2) * 8**-0.5,
        *(heads.permute(0, 3, 1, 2) for heads in (key, value)),
        torch.where(allowed, 0.0, surgery.MASK_VALUE).reshape(1, 6, 1, 1),
    )

    with torch.no_grad():
        expected = output(attended[0].transpose(0, 1).flatten(1))
        layer = surgery.Layer({f"output.{name}": tensor for name, tensor in output.state_dict().items()}, "")
        actual = layer.linear_over_heads("output", heads)[0, :, 0].T
    np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_tanh_gelu_matches_pytorch(load_script):
    torch = pytest.importorskip("torch")
    surgery = load_script("surgery")
    values = torch.linspace(-8, 8, 1001)

    expected = torch.nn.functional.gelu(values, approximate="tanh")

    np.testing.assert_allclose(surgery.tanh_gelu(values), expected, atol=1e-5)


def test_converted_files_hold_what_the_policy_reads(converted, load_script):
    tokenizers = pytest.importorskip("tokenizers")
    surgery = load_script("surgery")
    directory = converted.parent
    tokenizer = tokenizers.Tokenizer.from_file(str(directory / "tokenizer.json"))

    markers = [tokenizer.encode(marker, add_special_tokens=False).ids for marker in surgery.MARKERS]
    embeddings = np.load(directory / "token_embeddings.npy", mmap_mode="r")
    modulation = np.load(directory / "step_modulation.npy")
    ranges = np.load(directory / "normalization.npz")

    assert sum(map(len, markers)) == surgery.MARKER_TOKENS
    assert embeddings.shape[1] == surgery.LLM_WIDTH and max(map(max, markers)) < len(embeddings)
    assert modulation.shape == (surgery.DENOISING_STEPS, *surgery.INPUTS["action_expert"]["step_modulation"])
    assert {name: values.shape for name, values in ranges.items()} == {
        "state_low": (16,),
        "state_high": (16,),
        "action_low": (12,),
        "action_high": (12,),
    }

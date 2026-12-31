"""Check GR00T N1.7's exported parts, what they hand to each other, and the files the CPU reads."""

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.model import conversion_outputs
from model_utils.onnx_graph import shapes
from onnx import helper, numpy_helper


def test_source_requires_every_file(load_script, declared_source):
    convert = load_script("convert")
    convert.validate_source(declared_source)
    declared_source["files"].pop()
    with pytest.raises(ValueError, match="model.yaml declares"):
        convert.validate_source(declared_source)


def test_only_a_first_part_reads_package_inputs(load_script):
    """Neat hands them to no later part, so each part returns all that the next one reads."""
    surgery = load_script("surgery")
    for component, parts in surgery.component_parts().items():
        assert parts[0].inputs == surgery.INPUTS[component]
        assert parts[-1].outputs == surgery.OUTPUTS[component]
        for part, following in zip(parts, parts[1:], strict=False):
            assert following.inputs == part.outputs


def test_joined_rows_split_into_the_same_tensors(load_script):
    torch = pytest.importorskip("torch")
    surgery = load_script("surgery")
    tensors = [torch.rand(1, channels, 1, rows) for rows, channels in surgery.LLM_ROWS.values()]
    joined = surgery.join_rows(*tensors)
    assert joined.shape == (1, surgery.ROWS + 1, surgery.LLM_WIDTH)
    for tensor, part in zip(tensors, surgery.split_rows(joined, surgery.LLM_ROWS), strict=True):
        assert torch.equal(tensor, part)


def test_llm_returns_the_keys_and_values_of_every_cross_attention_block(load_script):
    surgery = load_script("surgery")
    blocks = [block for pair in surgery.KEY_VALUE_BLOCKS.values() for block in pair]
    assert sorted(blocks) == list(range(0, surgery.BLOCKS, 2))
    # The two blocks of a tensor read the same rows.
    assert all((second - first) % 4 == 0 for first, second in surgery.KEY_VALUE_BLOCKS.values())


def test_large_export_keeps_its_weights_in_one_file(load_script, tmp_path):
    (tmp_path / "export").mkdir()
    weight = numpy_helper.from_array(np.arange(1024, dtype=np.float32))
    nodes = [
        helper.make_node("Constant", [], ["weight"], value=weight),
        helper.make_node("Add", ["x", "weight"], ["y"]),
    ]
    interface = [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1024]) for name in "xy"]
    model = helper.make_model(
        helper.make_graph(nodes, "expert", interface[:1], interface[1:]),
        opset_imports=[helper.make_opsetid("", onnx_opset_version())],
    )
    # torch writes each weight of a large graph to its own file.
    onnx.save(model, tmp_path / "export/m.onnx", save_as_external_data=True, convert_attribute=True)

    load_script("utils.surgery_helpers").save_export(tmp_path / "export/m.onnx", tmp_path / "m.onnx", "m.onnx.ext")

    assert sorted(path.name for path in tmp_path.iterdir()) == ["export", "m.onnx", "m.onnx.ext"]
    saved = onnx.load(tmp_path / "m.onnx")
    assert [node.op_type for node in saved.graph.node] == ["Add"]
    (initializer,) = saved.graph.initializer
    assert initializer.name == "weight" and np.array_equal(numpy_helper.to_array(initializer), np.arange(1024))


def test_rows_keep_the_order_of_the_prompt(load_script):
    pytest.importorskip("torch")
    surgery = load_script("surgery")
    order = surgery.row_positions()["order"].tolist()
    # Four prompt tokens, the scene image, two markers, the wrist image, then the rest of the text.
    text = 2 * surgery.IMAGE_TOKENS
    assert sorted(order) == list(range(surgery.ROWS))
    assert order[text : text + 4] == [0, 1, 2, 3]
    assert (order[0], order[surgery.IMAGE_TOKENS]) == (4, 70)
    assert order[text + 4 : text + 7] == [68, 69, 134]


def test_converted_graphs_and_policy_files(converted, load_script, model_dir):
    surgery = load_script("surgery")
    files = {*conversion_outputs(model_dir), surgery.EXPERT_WEIGHTS_FILE}
    assert {path.name for path in converted.parent.iterdir()} >= files
    for parts in surgery.component_parts().values():
        for part in parts:
            graph = onnx.load(converted.with_name(f"{part.name}.onnx"), load_external_data=False)
            assert {opset.domain: opset.version for opset in graph.opset_import} == {"": onnx_opset_version()}
            assert shapes(graph.graph.input) == part.inputs
            assert shapes(graph.graph.output) == part.outputs

    embeddings = np.load(converted.with_name("token_embeddings.npy"), mmap_mode="r")
    assert (embeddings.dtype, embeddings.shape[1]) == (np.uint16, surgery.LLM_WIDTH)
    modulation = np.load(converted.with_name("step_modulation.npy"))
    assert modulation.shape == (surgery.DENOISING_STEPS, surgery.MODULATION_ROWS, surgery.EXPERT_WIDTH)
    assert np.isfinite(modulation).all()
    with np.load(converted.with_name("normalization.npz")) as ranges:
        for name, size in (("state", 8), ("action", 7)):
            assert ranges[f"{name}_low"].shape == (size,)
            assert (ranges[f"{name}_low"] < ranges[f"{name}_high"]).all()

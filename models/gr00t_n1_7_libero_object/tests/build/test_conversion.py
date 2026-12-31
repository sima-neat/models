"""Check GR00T N1.7's exported parts, what they hand to each other, and the files the CPU reads."""

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.model import conversion_outputs
from model_utils.onnx_graph import shapes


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
    for layout in (surgery.LLM_ROWS, surgery.EXPERT_ROWS):
        tensors = [torch.rand(1, channels, 1, rows) for rows, channels in layout.values()]
        joined = surgery.join_rows(*tensors)
        assert joined.shape == (1, sum(rows for rows, _ in layout.values()), surgery.LLM_WIDTH)
        for tensor, part in zip(tensors, surgery.split_rows(joined, layout), strict=True):
            assert torch.equal(tensor, part)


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
    assert {path.name for path in converted.parent.iterdir()} >= set(conversion_outputs(model_dir))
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

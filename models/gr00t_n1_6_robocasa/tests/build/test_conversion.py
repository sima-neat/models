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
    inputs, returned = surgery.part_interface(component, first)
    assert inputs == surgery.INPUTS[component]

    unread = set(returned)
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


def test_later_parts_find_the_package_inputs_in_the_rows_of_the_first(load_script):
    torch = pytest.importorskip("torch")
    surgery = load_script("surgery")
    shapes = surgery.joined_shapes("action_expert")
    tensors = [torch.randn(1, channels, 1, rows) for _, rows, channels in shapes]
    newer = torch.randn(shapes[0])

    joined = surgery.join_rows(*tensors)

    (shape,) = surgery.part_interface("action_expert", surgery.PARTS["action_expert"][0])[1].values()
    assert list(joined.shape) == shape
    assert all(map(torch.equal, surgery.split_rows("action_expert", joined), tensors))
    assert torch.equal(surgery.split_rows("action_expert", joined, newer)[0], surgery.channels_first(newer))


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

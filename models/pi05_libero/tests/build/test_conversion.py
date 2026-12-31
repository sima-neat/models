"""Check π0.5's source, the cuts between the LLM's parts, its rewritten operations and its converted files."""

from __future__ import annotations

import copy

import numpy as np
import pytest


def test_source_must_hold_the_checkpoint_the_statistics_and_the_tokenizer(load_script, declared_source):
    convert = load_script("convert")
    convert.validate_source(declared_source)

    incomplete = copy.deepcopy(declared_source)
    incomplete["files"] = [item for item in declared_source["files"] if item["path"] != "tokenizer.json"]

    with pytest.raises(ValueError, match="tokenizer.json"):
        convert.validate_source(incomplete)


def test_only_the_first_part_reads_the_package_and_all_layers_run_once(load_script):
    surgery = load_script("surgery")
    first, *later = surgery.parts("llm").values()
    assert first[0] == surgery.INPUTS["llm"]

    known, unread = dict(first[1]), set(first[1])
    for inputs, outputs in later:
        assert all(known[name] == shape for name, shape in inputs.items())
        unread -= set(inputs)
        known |= outputs
        unread |= set(outputs)

    assert unread == set(outputs) == set(surgery.OUTPUTS["llm"])
    assert [layer for layers in surgery.LLM_PARTS for layer in layers] == list(range(surgery.LAYERS))


@pytest.mark.parametrize("heads_at_once", [1, 2, 4])
def test_one_key_and_value_head_serves_every_query_head(load_script, heads_at_once):
    torch = pytest.importorskip("torch")
    surgery = load_script("surgery")
    generator = torch.Generator().manual_seed(0)
    # Four query heads share one key and value head of 8 values, over 5 queries and 6 keys.
    query = torch.randn(1, 4, 5, 8, generator=generator)
    key, value = (torch.randn(1, 1, 6, 8, generator=generator) for _ in range(2))
    used = torch.tensor([True, True, True, True, False, False])

    expected = torch.nn.functional.scaled_dot_product_attention(
        query, key.expand(1, 4, 6, 8), value.expand(1, 4, 6, 8), attn_mask=used.expand(5, 6)
    )
    actual = surgery.shared_head_attention(
        query.permute(0, 3, 1, 2) * 8**-0.5,
        *(heads.permute(0, 3, 1, 2) for heads in (key, value)),
        torch.where(used, 0.0, -10_000.0).reshape(1, 6, 1, 1),
        heads_at_once,
    )

    np.testing.assert_allclose(actual[0, :, 0].T, expected[0].transpose(0, 1).flatten(1), atol=1e-5)


def test_padded_vision_heads_attend_like_the_original_ones(load_script):
    torch = pytest.importorskip("torch")
    surgery = load_script("surgery")
    generator = torch.Generator().manual_seed(0)
    heads, tokens = 2, 5
    width = heads * surgery.VISION_HEAD_DIM
    weights = {}
    for name in ("q", "k", "v", "out"):
        weights[f"self_attn.{name}_proj.weight"] = torch.randn(width, width, generator=generator) / width**0.5
        weights[f"self_attn.{name}_proj.bias"] = torch.randn(width, generator=generator)
    hidden = torch.randn(tokens, width, generator=generator)

    def linear(name, values):
        return values @ weights[f"self_attn.{name}_proj.weight"].T + weights[f"self_attn.{name}_proj.bias"]

    split = (linear(name, hidden).reshape(tokens, heads, -1).transpose(0, 1) for name in "qkv")
    attended = torch.nn.functional.scaled_dot_product_attention(*split)
    expected = linear("out", attended.transpose(0, 1).flatten(1))

    layer = surgery.Layer(weights, "")
    projected = layer.query_key_value(hidden.T[None, :, None], surgery.VISION_HEAD_DIM, bias=True)
    actual = layer.project_vision_heads("self_attn.out_proj", surgery.attention(*projected))

    np.testing.assert_allclose(actual[0, :, 0].T, expected, atol=1e-5)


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
    embeddings = np.load(directory / "token_embeddings.npy", mmap_mode="r")
    modulation = np.load(directory / "time_modulation.npy")
    normalization = np.load(directory / "normalization.npz")

    assert tokenizer.token_to_id("<bos>") == 2
    # Every token has a row except <image>, which no prompt holds.
    assert embeddings.dtype == np.uint16
    assert embeddings.shape == (tokenizer.token_to_id("<image>"), surgery.LLM_WIDTH)
    assert modulation.shape == (10, surgery.MODULATIONS, surgery.MODULATION_WIDTH)
    assert {name: values.shape for name, values in normalization.items()} == {
        "state_mean": (8,),
        "state_std": (8,),
        "action_mean": (7,),
        "action_std": (7,),
    }

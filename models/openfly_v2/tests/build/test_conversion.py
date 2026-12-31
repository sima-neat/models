"""Check OpenFlyV2's source, the cuts between the LLM's parts, its rewritten operations and its converted files."""

from __future__ import annotations

import copy

import numpy as np
import pytest


def test_source_must_hold_the_checkpoint_the_value_ranges_and_the_original_code(load_script, declared_source):
    convert = load_script("convert")
    convert.validate_source(declared_source)

    incomplete = copy.deepcopy(declared_source)
    incomplete["files"] = [item for item in declared_source["files"] if item["path"] != "inference/preprocessing.py"]

    with pytest.raises(ValueError, match="inference/preprocessing.py"):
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


def test_gated_delta_matches_a_loop_over_the_tokens(load_script):
    torch = pytest.importorskip("torch")
    surgery = load_script("surgery")
    generator = torch.Generator().manual_seed(0)
    heads, size, tokens = surgery.DELTA_HEADS, 8, 3 * surgery.CHUNK
    query, key, value = (torch.randn(1, size, heads, tokens, generator=generator) / size**0.5 for _ in range(3))
    write = torch.rand(1, 1, heads, tokens, generator=generator)
    keep = -torch.rand(1, 1, heads, tokens, generator=generator) * 0.1

    state, expected = torch.zeros(heads, size, size), []
    for token in range(tokens):
        q, k, v = (rows[0, :, :, token].T for rows in (query, key, value))
        state = state * keep[0, 0, :, token, None, None].exp()
        correction = write[0, 0, :, token, None] * (v - torch.einsum("hk,hkv->hv", k, state))
        state = state + torch.einsum("hk,hv->hkv", k, correction)
        expected.append(torch.einsum("hk,hkv->hv", q, state).T)
    actual = surgery.gated_delta(query, key, value, write, keep)

    np.testing.assert_allclose(actual[0], torch.stack(expected, dim=2), atol=1e-4)


def test_one_key_and_value_head_serves_every_query_head(load_script):
    torch = pytest.importorskip("torch")
    surgery = load_script("surgery")
    generator = torch.Generator().manual_seed(0)
    width, tokens, prefix = 32, 5, 6
    queries = surgery.LLM_QUERIES_PER_KEY * surgery.KEY_VALUE_HEADS
    inner = queries * surgery.HEAD_DIM
    weights = {
        "self_attn.q_proj.weight": torch.randn(2 * inner, width, generator=generator),
        "self_attn.o_proj.weight": torch.randn(width, inner, generator=generator),
        "self_attn.q_norm.weight": torch.randn(surgery.HEAD_DIM, generator=generator),
    }
    hidden = torch.randn(1, width, 1, tokens, generator=generator)
    key, value = (
        torch.randn(1, surgery.HEAD_DIM, surgery.KEY_VALUE_HEADS, prefix, generator=generator) for _ in range(2)
    )
    angles = torch.rand(surgery.ROTARY_DIM // 2, tokens, generator=generator)
    rotary = surgery.rotary_embedding(angles)
    used = torch.tensor([True, True, True, True, False, False])

    rows = (hidden[0, :, 0].T @ weights["self_attn.q_proj.weight"].T).reshape(tokens, queries, 2, surgery.HEAD_DIM)
    query, gate = rows.unbind(2)
    query = query / (query.square().mean(-1, keepdim=True) + surgery.NORM_EPSILON).sqrt()
    query = surgery.rotate((query * (1 + weights["self_attn.q_norm.weight"])).permute(2, 1, 0)[None], rotary)
    key_heads, value_heads = (
        heads[0].permute(1, 2, 0).repeat_interleave(surgery.LLM_QUERIES_PER_KEY, 0) for heads in (key, value)
    )
    attended = torch.nn.functional.scaled_dot_product_attention(
        query[0].permute(1, 2, 0), key_heads, value_heads, attn_mask=used.expand(tokens, prefix)
    )
    expected = (attended.transpose(0, 1) * gate.sigmoid()).flatten(1) @ weights["self_attn.o_proj.weight"].T
    actual = surgery.Layer(weights, "").gated_attention(
        hidden,
        torch.cat([rotary] * surgery.LLM_QUERIES_PER_KEY, dim=3),
        key,
        value,
        torch.where(used, 0.0, surgery.MASK_VALUE).reshape(1, prefix, 1, 1),
    )

    np.testing.assert_allclose(actual[0, :, 0].T, expected, rtol=1e-3, atol=1e-2)


def test_tanh_gelu_matches_pytorch(load_script):
    torch = pytest.importorskip("torch")
    surgery = load_script("surgery")
    values = torch.linspace(-8, 8, 1001)

    expected = torch.nn.functional.gelu(values, approximate="tanh")

    np.testing.assert_allclose(surgery.tanh_gelu(values), expected, atol=1e-5)


def test_the_policy_and_the_graphs_share_their_sizes(load_script):
    policy, surgery = load_script("inference").OpenflyV2, load_script("surgery")

    names = ("MEMORY_TOKENS", "HEADING_TOKENS", "EVENT_TOKENS", "EVENT_STEPS", "IMAGE_TOKENS", "PREFIX_TOKENS")
    names += ("STATE_VALUES", "PADDED_STATE_VALUES", "ACTION_VALUES", "ACTION_HORIZON")
    names += ("ROTARY_DIM", "ROTARY_BASE", "MASK_VALUE")
    assert {name: getattr(policy, name) for name in names} == {name: getattr(surgery, name) for name in names}
    assert policy.INSTRUCTION_TOKENS == surgery.PREFIX_TOKENS - surgery.FIRST_INSTRUCTION_TOKEN


def test_converted_files_hold_what_the_policy_reads(converted, load_script):
    tokenizers = pytest.importorskip("tokenizers")
    policy, surgery = load_script("inference").OpenflyV2, load_script("surgery")
    directory = converted.parent

    tokenizer = tokenizers.Tokenizer.from_file(str(directory / "tokenizer.json"))
    heading, system_text, prompt = (
        tokenizer.encode(text, add_special_tokens=False).ids
        for text in (policy.MEMORY_HEADING, policy.SYSTEM_TEXT, policy.PROMPT)
    )
    embeddings = np.load(directory / "token_embeddings.npy", mmap_mode="r")
    with np.load(directory / "normalization.npz") as file:
        normalization = dict(file)
    with np.load(directory / "motion_prior.npz") as file:
        prior = dict(file)

    assert heading == surgery.CONFIG["mam_prompt_token_ids"]
    assert len(system_text) == surgery.SYSTEM_TOKENS
    assert prompt[-1 - surgery.TOKENS_AFTER_HISTORY] == tokenizer.token_to_id("<|history_token|>")
    assert embeddings.dtype == np.uint16
    assert embeddings.shape[0] > tokenizer.token_to_id("<|history_token|>")
    assert embeddings.shape[1] == surgery.LLM_WIDTH
    environments = normalization["environments"].tolist()
    assert "env_airsim_18" in environments
    assert normalization["state_range"].shape == normalization["action_range"].shape == (len(environments), 2, 4)
    assert prior["length_scale"].shape == (len(environments),)
    assert prior["template_yaw"].shape == (surgery.MOTIONS, surgery.ACTION_HORIZON)

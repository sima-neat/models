"""Run one request through upstream's own networks and through the exported graphs."""

from __future__ import annotations

import sys
from importlib import util
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from model_utils.onnx_graph import open_session
from surgery import (
    ACTION_HEAD,
    ACTION_HORIZON,
    CAMERAS,
    DENOISING_STEPS,
    EMBODIMENT,
    EXPERT,
    EXPERT_HEAD_DIM,
    EXPERT_HEADS,
    EXPERT_LAYERS,
    EXPERT_WIDTH,
    HEAD_DIM,
    IMAGE_SIZE,
    IMAGE_TOKENS,
    KEY_VALUE_HEADS,
    KEY_VALUE_LAYERS,
    LLM,
    LLM_HEADS,
    LLM_LAYERS,
    LLM_WIDTH,
    MASK_VALUE,
    MERGE,
    PADDED_PROMPT_TOKENS,
    PADDED_TEXT_TOKENS,
    PADDED_VALUES,
    PARTS,
    PATCH_SIZE,
    PATCHES,
    PATCHES_PER_SIDE,
    PROJECTOR,
    ROTARY_BASE,
    VISION,
    VISION_HEADS,
    VISION_LAYERS,
    VISION_WIDTH,
    graph_name,
)

if TYPE_CHECKING:
    from torch import Tensor

# NVIDIA's action expert and the networks around it.
UPSTREAM_MODULES = ("dit.py", "embodiment_conditioned_mlp.py")


def synthetic_request(seed: int, prompt_tokens: int, vocabulary: int) -> dict[str, np.ndarray]:
    """Normalized images and state, prompt tokens and noise."""
    rng = np.random.default_rng(seed)
    return {
        "images": rng.uniform(-1, 1, (CAMERAS, 3, IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32),
        "prompt": rng.integers(0, vocabulary, prompt_tokens),
        "state": rng.uniform(-1, 1, (1, 1, PADDED_VALUES)).astype(np.float32),
        "noise": rng.standard_normal((1, ACTION_HORIZON, PADDED_VALUES), np.float32),
    }


def run_graphs(directory: Path, request: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The keys and values without the prompt's padding, and the actions."""
    embeddings = np.load(directory / "token_embeddings.npy", mmap_mode="r")
    padding = PADDED_PROMPT_TOKENS - len(request["prompt"])
    tensors = {
        "text_embeddings": np.zeros((1, PADDED_PROMPT_TOKENS, LLM_WIDTH), np.float32),
        "text_mask": np.zeros((1, 1, PADDED_TEXT_TOKENS), np.float32),
        "state": request["state"],
        "noisy_actions": request["noise"],
    }
    tensors["text_embeddings"][0, padding:] = embeddings[request["prompt"]]
    tensors["text_mask"][..., :padding] = MASK_VALUE

    images = [{"image": image[None]} for image in request["images"]]
    run_component(directory, "vision", images)
    tensors |= {f"image_tokens_{camera}": image["image_tokens"] for camera, image in enumerate(images)}
    run_component(directory, "llm", [tensors])
    for modulation in np.load(directory / "step_modulation.npy"):
        tensors["step_modulation"] = modulation
        run_component(directory, "action_expert", [tensors])
        tensors["noisy_actions"] = tensors["noisy_actions"] + tensors["velocity"] / DENOISING_STEPS
    keys_values = {name: tensors[name][..., padding if "text" in name else 0 :] for name in KEY_VALUE_LAYERS}
    return keys_values | {"actions": tensors["noisy_actions"]}


def run_component(directory: Path, component: str, feeds: list[dict[str, np.ndarray]]) -> None:
    """Run a component's graphs in order, adding each output to the feed the next graph reads."""
    for layers in PARTS[component]:
        session = open_session(directory / graph_name(component, layers))
        inputs, outputs = ([value.name for value in values] for values in (session.get_inputs(), session.get_outputs()))
        for feed in feeds:
            feed.update(zip(outputs, session.run(None, {name: feed[name] for name in inputs}), strict=True))


def run_upstream(
    weights: dict[str, Tensor],
    marker_tokens: list[list[int]],
    source_dir: Path,
    requests: list[dict[str, np.ndarray]],
) -> list[dict[str, np.ndarray]]:
    """The same outputs from transformers' SigLIP 2 and Qwen3 and from NVIDIA's own action expert."""
    import torch

    with torch.inference_mode():
        contexts = [upstream_context(weights, marker_tokens, request) for request in requests]
        actions = upstream_actions(weights, source_dir, requests, contexts)
        return [
            upstream_keys_values(weights, *context) | {"actions": action.numpy()}
            for context, action in zip(contexts, actions, strict=True)
        ]


def upstream_context(
    weights: dict[str, Tensor], marker_tokens: list[list[int]], request: dict[str, np.ndarray]
) -> tuple[Tensor, Tensor]:
    """The normalized output of the LLM, and which of its tokens come from the images."""
    import torch
    from torch.nn import functional as F
    from transformers import Qwen3Config, Qwen3Model, Siglip2VisionConfig, Siglip2VisionModel

    config = Siglip2VisionConfig(
        hidden_size=VISION_WIDTH,
        intermediate_size=4304,
        num_hidden_layers=VISION_LAYERS,
        num_attention_heads=VISION_HEADS,
        num_patches=256,
        patch_size=PATCH_SIZE,
    )
    encoder = with_weights(Siglip2VisionModel(config), weights, VISION)
    images = torch.from_numpy(request["images"])
    patches = images.unfold(2, PATCH_SIZE, PATCH_SIZE).unfold(3, PATCH_SIZE, PATCH_SIZE)
    features = encoder(
        pixel_values=patches.permute(0, 2, 3, 4, 5, 1).reshape(CAMERAS, PATCHES, 3 * PATCH_SIZE**2),
        pixel_attention_mask=torch.ones(CAMERAS, PATCHES, dtype=torch.long),
        spatial_shapes=torch.full((CAMERAS, 2), PATCHES_PER_SIDE),
    ).last_hidden_state

    grid = features.transpose(1, 2).reshape(CAMERAS, VISION_WIDTH, PATCHES_PER_SIDE, PATCHES_PER_SIDE)
    merged = F.pixel_unshuffle(grid, MERGE).flatten(2).transpose(1, 2)
    projector = torch.nn.Sequential(
        torch.nn.LayerNorm(MERGE**2 * VISION_WIDTH),
        torch.nn.Linear(MERGE**2 * VISION_WIDTH, LLM_WIDTH),
        torch.nn.GELU(),
        torch.nn.Linear(LLM_WIDTH, LLM_WIDTH),
    )
    projector.load_state_dict(chosen_weights(weights, PROJECTOR))
    image_tokens = projector(merged)

    embeddings = weights[f"{LLM}embed_tokens.weight"]
    first, *others = marker_tokens
    rows, is_image = [embeddings[torch.from_numpy(request["prompt"])], embeddings[first]], []
    for tokens, marker in zip(image_tokens, others, strict=True):
        rows += [tokens, embeddings[marker]]
        is_image += [True] * IMAGE_TOKENS + [False] * len(marker)
    is_image = torch.tensor([False] * (len(request["prompt"]) + len(first)) + is_image)

    config = Qwen3Config(
        vocab_size=len(embeddings),
        hidden_size=LLM_WIDTH,
        intermediate_size=6144,
        num_hidden_layers=LLM_LAYERS,
        num_attention_heads=LLM_HEADS,
        num_key_value_heads=KEY_VALUE_HEADS,
        head_dim=HEAD_DIM,
        rope_parameters={"rope_type": "default", "rope_theta": ROTARY_BASE},
        use_cache=False,
    )
    llm = with_weights(Qwen3Model(config), weights, LLM)
    context = llm(inputs_embeds=torch.cat(rows)[None]).last_hidden_state
    norm = chosen_weights(weights, f"{ACTION_HEAD}vlln.")
    return F.layer_norm(context, (LLM_WIDTH,), norm["weight"], norm["bias"]), is_image


def upstream_keys_values(weights: dict[str, Tensor], context: Tensor, is_image: Tensor) -> dict[str, np.ndarray]:
    """What the action expert's cross-attention computes from the context, laid out as the LLM's graph returns it."""
    import torch
    from torch.nn import functional as F

    keys_values = {}
    for name, layers in KEY_VALUE_LAYERS.items():
        tokens = context[:, ~is_image if "text" in name else is_image]
        projections = [f"{EXPERT}transformer_blocks.{index}.attn1.to_{kind}" for index in layers for kind in "kv"]
        rows = [F.linear(tokens, weights[f"{path}.weight"], weights[f"{path}.bias"]) for path in projections]
        heads = torch.cat(rows, dim=2).unflatten(2, (-1, EXPERT_HEAD_DIM))
        keys_values[name] = heads.permute(0, 3, 2, 1).numpy()
    return keys_values


def upstream_actions(
    weights: dict[str, Tensor],
    source_dir: Path,
    requests: list[dict[str, np.ndarray]],
    contexts: list[tuple[Tensor, Tensor]],
) -> list[Tensor]:
    """Denoise as Gr00tN1d6ActionHead.get_action_with_features does."""
    import torch

    dit, networks = (load_module(source_dir / name) for name in UPSTREAM_MODULES)
    hidden, embodiments = 1024, len(weights[f"{ACTION_HEAD}state_encoder.layer1.W"])
    expert = with_weights(
        dit.AlternateVLDiT(
            num_attention_heads=EXPERT_HEADS,
            attention_head_dim=EXPERT_HEAD_DIM,
            output_dim=hidden,
            num_layers=EXPERT_LAYERS,
            positional_embeddings=None,
            interleave_self_attention=True,
            cross_attention_dim=LLM_WIDTH,
        ),
        weights,
        EXPERT,
    )
    encode_state, encode_actions, decode_actions = (
        with_weights(network, weights, f"{ACTION_HEAD}{name}.")
        for name, network in (
            ("state_encoder", networks.CategorySpecificMLP(embodiments, PADDED_VALUES, hidden, EXPERT_WIDTH)),
            ("action_encoder", networks.MultiEmbodimentActionEncoder(PADDED_VALUES, EXPERT_WIDTH, embodiments)),
            ("action_decoder", networks.CategorySpecificMLP(embodiments, hidden, hidden, PADDED_VALUES)),
        )
    )

    robot = torch.tensor([EMBODIMENT])
    positions = weights[f"{ACTION_HEAD}position_embedding.weight"][:ACTION_HORIZON]
    results = []
    for request, (context, is_image) in zip(requests, contexts, strict=True):
        state, actions = encode_state(torch.from_numpy(request["state"]), robot), torch.from_numpy(request["noise"])
        for step in range(DENOISING_STEPS):
            time = torch.tensor([step * 1000 // DENOISING_STEPS])
            hidden_states = expert(
                hidden_states=torch.cat([state, encode_actions(actions, time, robot) + positions], dim=1),
                encoder_hidden_states=context,
                timestep=time,
                image_mask=is_image[None],
                backbone_attention_mask=torch.ones_like(is_image)[None],
            )
            velocity = decode_actions(hidden_states, robot)[:, -ACTION_HORIZON:]
            actions = actions + velocity / DENOISING_STEPS
        results.append(actions)
    return results


def with_weights(network: Any, weights: dict[str, Tensor], prefix: str) -> Any:
    """The network with the checkpoint's own tensors. A missing or unexpected tensor fails."""
    network.load_state_dict(chosen_weights(weights, prefix), assign=True)
    return network.eval()


def chosen_weights(weights: dict[str, Tensor], prefix: str) -> dict[str, Tensor]:
    return {name.removeprefix(prefix): tensor for name, tensor in weights.items() if name.startswith(prefix)}


def load_module(path: Path) -> Any:
    spec = util.spec_from_file_location(path.stem, path)
    module = util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module

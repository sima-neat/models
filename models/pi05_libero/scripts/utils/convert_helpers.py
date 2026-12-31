"""Write π0.5's policy files and run LeRobot's policy and the exported graphs on the same request for convert.py."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
from surgery import (
    ACTION_HORIZON,
    CAMERAS,
    EXPERT,
    EXPERT_WIDTH,
    IMAGE_SIZE,
    IMAGE_TOKENS,
    LAYERS,
    LLM_WIDTH,
    PADDED_ACTION_SIZE,
    PADDED_PROMPT_TOKENS,
    PREFIX_STATES,
    PREFIX_TOKENS,
    parts,
    rotary_embedding,
)

TOKENIZER = "tokenizer.json"
# PaliGemma ties its token embedding to the output layer, and the checkpoint stores only that copy.
TOKEN_EMBEDDINGS = "model.paligemma_with_expert.paligemma.lm_head.weight"
MAX_PROMPT_TOKENS = 200
DENOISING_STEPS = 10
# The periods of the time embedding, as config.json sets them.
MIN_PERIOD, MAX_PERIOD = 4e-3, 4.0


def write_policy_files(checkpoint: Path, normalizer: Path, tokenizer: Path, directory: Path) -> None:
    """Write what inference.py reads beside the MPKs."""
    import torch
    from safetensors import safe_open

    shutil.copyfile(tokenizer, directory / TOKENIZER)
    with safe_open(checkpoint, framework="pt") as weights:
        np.save(directory / "time_modulation.npy", time_modulation(weights))
        embeddings = weights.get_tensor(TOKEN_EMBEDDINGS)
        # The checkpoint stores them in BF16. NumPy has no such type, so the file holds the bits.
        np.save(directory / "token_embeddings.npy", embeddings.view(torch.uint16).numpy())
    with safe_open(normalizer, framework="np") as statistics:
        names = {"state": "observation.state", "action": "action"}
        arrays = {
            f"{short}_{statistic}": statistics.get_tensor(f"{name}.{statistic}")
            for short, name in names.items()
            for statistic in ("mean", "std")
        }
    np.savez(directory / "normalization.npz", **arrays)


def time_modulation(weights: Any) -> np.ndarray:
    """[steps, 2 * LAYERS + 1, 3 * EXPERT_WIDTH]: the scale, shift and gate of every normalization of the expert.

    They depend only on the time, which is the same in every request. Keeping them in the graph would add 116 million
    weights to the action expert.
    """
    import torch

    def linear(name: str, values: Any) -> Any:
        return values @ weights.get_tensor(name + ".weight").double().T + weights.get_tensor(name + ".bias").double()

    times = 1 - torch.arange(DENOISING_STEPS, dtype=torch.float64) / DENOISING_STEPS
    fractions = torch.linspace(0, 1, EXPERT_WIDTH // 2, dtype=torch.float64)
    angles = times[:, None] * 2 * np.pi / (MIN_PERIOD * (MAX_PERIOD / MIN_PERIOD) ** fractions)
    silu = torch.nn.functional.silu
    condition = silu(linear("model.time_mlp_in", torch.cat([angles.sin(), angles.cos()], dim=1)))
    condition = silu(linear("model.time_mlp_out", condition))

    names = [
        f"{EXPERT}layers.{layer}.{norm}.dense"
        for layer in range(LAYERS)
        for norm in ("input_layernorm", "post_attention_layernorm")
    ]
    table = torch.stack([linear(name, condition) for name in (*names, f"{EXPERT}norm.dense")], dim=1)
    table[..., :EXPERT_WIDTH] += 1
    return table.float().numpy()


def synthetic_request(seed: int) -> dict[str, np.ndarray]:
    """Two noise frames, a prompt of random tokens and the actions' starting noise. Even seeds fill the prompt."""
    rng = np.random.default_rng(seed)
    count = MAX_PROMPT_TOKENS if seed % 2 == 0 else 40
    return {
        "frames": rng.uniform(-1, 1, (CAMERAS, 3, IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32),
        "tokens": rng.integers(1000, 200_000, count),
        "noise": rng.standard_normal((ACTION_HORIZON, PADDED_ACTION_SIZE)).astype(np.float32),
    }


def run_policy(checkpoint: Path, requests: list[dict[str, np.ndarray]]) -> list[dict[str, np.ndarray]]:
    """LeRobot's own image tokens, prefix keys and values, and normalized actions, in float32."""
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from safetensors import safe_open

    config = PreTrainedConfig.from_pretrained(checkpoint.parent)
    config.device, config.dtype, config.compile_model = "cpu", torch.float32, False
    policy = PI05Policy.from_pretrained(checkpoint.parent, config=config, local_files_only=True)
    # LeRobot only prints a warning when it cannot load the weights.
    with safe_open(checkpoint, framework="pt") as weights:
        name = "model.action_in_proj.weight"
        if not torch.equal(policy.state_dict()[name], weights.get_tensor(name)):
            raise ValueError("LeRobot did not load the checkpoint")

    model, results = policy.model.eval(), []
    for request in requests:
        seen: dict[str, Any] = {}
        embed_image, denoise_step = type(model.paligemma_with_expert).embed_image, type(model).denoise_step

        def keep_image_tokens(image: Any, *, embed: Any = embed_image, seen: dict[str, Any] = seen) -> Any:
            seen["image_tokens"] = embed(model.paligemma_with_expert, image)
            return seen["image_tokens"]

        def keep_prefix(*, step: Any = denoise_step, seen: dict[str, Any] = seen, **arguments: Any) -> Any:
            seen["prefix"] = arguments["past_key_values"]
            return step(model, **arguments)

        model.paligemma_with_expert.embed_image, model.denoise_step = keep_image_tokens, keep_prefix
        frames = [torch.from_numpy(frame)[None] for frame in request["frames"]]
        tokens = torch.zeros(1, MAX_PROMPT_TOKENS, dtype=torch.long)
        tokens[0, : len(request["tokens"])] = torch.from_numpy(request["tokens"])
        with torch.inference_mode():
            actions = model.sample_actions(
                frames,
                [torch.ones(1, dtype=torch.bool)] * CAMERAS,
                tokens,
                torch.arange(MAX_PROMPT_TOKENS)[None] < len(request["tokens"]),
                noise=torch.from_numpy(request["noise"])[None],
            )
        used = CAMERAS * IMAGE_TOKENS + len(request["tokens"])
        layers = seen["prefix"].layers
        results.append(
            {
                "image_tokens": seen["image_tokens"].numpy(),
                "prefix_keys": torch.stack([layer.keys[0, 0, :used] for layer in layers]).numpy(),
                "prefix_values": torch.stack([layer.values[0, 0, :used] for layer in layers]).numpy(),
                "actions": actions[0].numpy(),
            }
        )
    return results


def run_graphs(directory: Path, request: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The same outputs from the exported graphs and policy files, connected as inference.py connects them."""
    import torch
    from model_utils.onnx_graph import open_session

    embeddings = np.load(directory / "token_embeddings.npy", mmap_mode="r")[request["tokens"]]
    prompt = np.zeros((1, LLM_WIDTH, 1, PADDED_PROMPT_TOKENS), np.float32)
    rows = (embeddings.astype(np.uint32) << 16).view(np.float32) * np.sqrt(LLM_WIDTH, dtype=np.float32)
    prompt[0, :, 0, : len(rows)] = rows.T
    used = CAMERAS * IMAGE_TOKENS + len(rows)
    padding = np.zeros((1, PREFIX_TOKENS, 1, 1), np.float32)
    padding[:, used:] = 1

    tensors: dict[str, np.ndarray] = {"prompt_embeddings": prompt, "prefix_padding": padding}
    vision = open_session(directory / "vision.onnx")
    for camera, frame in enumerate(request["frames"]):
        (tensors[f"image_tokens_{camera}"],) = vision.run(None, {"frame": frame[None]})
    for name, (inputs, outputs) in parts("llm").items():
        results = open_session(directory / f"{name}.onnx").run(None, {key: tensors[key] for key in inputs})
        tensors.update(zip(outputs, results, strict=True))

    tensors["action_rotary"] = rotary_embedding(used + torch.arange(ACTION_HORIZON)).numpy()
    expert = open_session(directory / "action_expert.onnx")
    names = [item.name for item in expert.get_inputs()]
    actions = request["noise"].T[None, :, None]
    for table in np.load(directory / "time_modulation.npy"):
        tensors |= {"noisy_actions": actions, "time_modulation": table.T[None, :, None]}
        (velocity,) = expert.run(None, {name: tensors[name] for name in names})
        actions = actions - velocity / DENOISING_STEPS

    # Each layer's key and value in turn: [2 * LAYERS, tokens, HEAD_DIM].
    states = np.concatenate([tensors[name] for name in PREFIX_STATES], axis=2)[0].transpose(1, 2, 0)[:, :used]
    return {
        "image_tokens": np.stack([tensors[f"image_tokens_{camera}"][0, :, 0].T for camera in range(CAMERAS)]),
        "prefix_keys": states[::2],
        "prefix_values": states[1::2],
        "actions": actions[0, :, 0].T,
    }

"""Write OpenFlyV2's policy files and run its original code and the exported graphs on the same request."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
from model_utils.onnx_graph import open_session
from surgery import (
    ACTION_HORIZON,
    ACTION_VALUES,
    COMPONENTS,
    CONFIG,
    EVENT_STEPS,
    EVENT_TOKENS,
    EVENTS,
    HEADING_TOKENS,
    IMAGE_HEIGHT,
    IMAGE_TOKENS,
    IMAGE_WIDTH,
    KEYS_VALUES,
    LLM_WIDTH,
    MASK_VALUE,
    MEMORY_TOKENS,
    MERGE,
    PADDED_STATE_VALUES,
    PATCH_COLUMNS,
    PATCH_ROWS,
    PATCH_SIZE,
    PREFIX_TOKENS,
    ROTARY_BASE,
    ROTARY_DIM,
    STATE_VALUES,
    SYSTEM_TOKENS,
    parts,
    rotary_embedding,
    rotary_frequencies,
)

TOKENIZER = "tokenizer.json"
TOKEN_EMBEDDINGS = "qwen3_5_with_expert.vlm_backbone.model.language_model.embed_tokens.weight"
MOTION_TEMPLATES = ("template_distance", "template_yaw", "template_z", "noise_cholesky", "length_scale")


def write_policy_files(checkpoint: Path, tokenizer: Path, directory: Path) -> None:
    """Write what inference.py reads beside the MPKs."""
    import torch
    from safetensors import safe_open

    shutil.copyfile(tokenizer, directory / TOKENIZER)
    config = json.loads((checkpoint.parent / "config.json").read_text(encoding="utf-8"))["motion_prior_config"]
    with safe_open(checkpoint, framework="pt") as weights:
        # The checkpoint stores them in BF16. NumPy has no such type, so the file holds the bits.
        embeddings = weights.get_tensor(TOKEN_EMBEDDINGS)
        np.save(directory / "token_embeddings.npy", embeddings.view(torch.uint16).numpy())
        templates = {name: weights.get_tensor(f"motion_prior.{name}").float().numpy() for name in MOTION_TEMPLATES}
    limits = {name: np.float32(config[name]) for name in ("noise_scale", "max_normalized_length", "max_abs_yaw")}
    np.savez(directory / "motion_prior.npz", **templates, **limits)

    actions, states = value_ranges(checkpoint.parent)
    environments = config["environments"]
    np.savez(
        directory / "normalization.npz",
        environments=np.array(environments),
        action_range=np.array([[actions[name][end] for end in ("min", "max")] for name in environments], np.float32),
        state_range=np.array([[states[name][end] for end in ("min", "max")] for name in environments], np.float32),
    )


def value_ranges(source: Path) -> tuple[dict, dict]:
    """The ranges of actions and states in each environment, which only the original code holds."""
    # Loaded by path, because its package has the name of inference.py.
    spec = importlib.util.spec_from_file_location("preprocessing", source / "inference" / "preprocessing.py")
    preprocessing = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preprocessing)
    return preprocessing.env_action_statistics, preprocessing.env_state_statistics


def synthetic_request(seed: int, events: int, instruction_tokens: int) -> dict[str, np.ndarray]:
    """Noise frames, random tokens and a random flight of so many events."""
    rng = np.random.default_rng(seed)
    text = rng.integers(1_000, 100_000, SYSTEM_TOKENS + instruction_tokens)
    # An event starts where the one before it ends. The first holds one step.
    ends = np.cumsum([0, 0, *rng.integers(4, 20, EVENTS)])[: events + 1] if events else np.zeros(0, int)
    return {
        "frame": rng.uniform(-1, 1, (3, IMAGE_HEIGHT, IMAGE_WIDTH)).astype(np.float32),
        "event_frames": rng.uniform(-1, 1, (len(ends), 3, IMAGE_HEIGHT, IMAGE_WIDTH)).astype(np.float32),
        "event_ends": ends,
        "waypoints": rng.uniform(-1, 1, (int(ends.max(initial=-1)) + 1, ACTION_VALUES)).astype(np.float32),
        "tokens": text,
        "state": rng.uniform(-1, 1, STATE_VALUES).astype(np.float32),
    }


def run_policy(checkpoint: Path, requests: list[dict[str, np.ndarray]]) -> list[dict[str, np.ndarray]]:
    """The original code's image tokens, prefix keys and values, motion prediction, and actions, in float32."""
    import torch

    sys.path.insert(0, str(checkpoint.parent))
    try:
        from model.aerobrain import AeroBrain
    finally:
        sys.path.remove(str(checkpoint.parent))
    policy, loaded = AeroBrain.from_pretrained(
        checkpoint.parent, local_files_only=True, dtype=torch.float32, output_loading_info=True
    )
    if loaded["missing_keys"] or loaded["unexpected_keys"] or loaded["mismatched_keys"]:
        raise ValueError(f"The original code did not load the checkpoint: {loaded}")
    # config.json keeps the language model in BF16 through the load. BF16 to float32 is exact.
    policy.float().eval()

    results = []
    network, prior = policy.qwen3_5_with_expert, policy.motion_prior
    forward, predict = type(network).forward, type(prior).forward
    for request in requests:
        seen: dict[str, Any] = {}

        def keep_prefix(*arguments: Any, seen: dict[str, Any] = seen, **options: Any) -> Any:
            outputs = forward(network, *arguments, **options)
            if "layers" not in seen:
                attention = [layer for layer in outputs[1].layers if getattr(layer, "keys", None) is not None]
                seen["layers"] = [(layer.keys[0].clone(), layer.values[0].clone()) for layer in attention]
            return outputs

        def keep_motion(*arguments: Any, seen: dict[str, Any] = seen, **options: Any) -> Any:
            seen["motion"] = predict(prior, *arguments, **options)
            return seen["motion"]

        network.forward, prior.forward = keep_prefix, keep_motion
        with torch.inference_mode():
            arguments = policy_arguments(request, policy.config)
            actions, noisy_actions = policy.sample_actions(**arguments, generator=torch.Generator().manual_seed(0))
            image_tokens = network.vlm_backbone.model.get_image_features(
                arguments["pixel_values"], arguments["image_grid_thw"], return_dict=True
            ).pooler_output[0]
        logits, coefficients, _ = seen["motion"]
        results.append(
            {
                "image_tokens": image_tokens.numpy(),
                "prefix_keys": torch.cat([keys for keys, _ in seen["layers"]]).numpy(),
                "prefix_values": torch.cat([values for _, values in seen["layers"]]).numpy(),
                "motion_logits": logits[0].numpy(),
                "motion_coefficients": coefficients[0].flatten().numpy(),
                "noisy_actions": noisy_actions[0].numpy(),
                "actions": actions[0].numpy(),
            }
        )
    return results


def policy_arguments(request: dict[str, np.ndarray], config: Any) -> dict[str, Any]:
    import torch

    def row(values: Any) -> Any:
        return torch.as_tensor(np.asarray(values))[None]

    system, instruction = np.split(request["tokens"], [SYSTEM_TOKENS])
    instruction = instruction.copy()
    instruction[-3] = config.history_token_id
    ids = np.concatenate([system, np.full(IMAGE_TOKENS, config.vlm_config.image_token_id), instruction])
    grid = torch.tensor([[1, PATCH_ROWS, PATCH_COLUMNS]])
    arguments = {
        "input_ids": row(ids),
        "attention_mask": row(np.ones_like(ids)),
        "mm_token_type_ids": row((ids == config.vlm_config.image_token_id).astype(np.int32)),
        "pixel_values": qwen_patches(request["frame"]),
        "image_grid_thw": grid,
        "states": row(request["state"])[None],
        "denoise_steps": 1,
        "motion_environment": torch.zeros(1, dtype=torch.long),
    }
    ends = request["event_ends"]
    if not len(ends):
        return arguments

    # The original code keeps the last steps of a flight at the end of a fixed window.
    first = config.mam_history_steps - len(request["waypoints"])
    actions = np.zeros((config.mam_history_steps, ACTION_VALUES), np.float32)
    actions[first:] = request["waypoints"]
    empty = [0] * (EVENTS + 1 - len(ends))
    starts, stops = [*(first + ends[:-1]), *empty], [*(first + ends[1:]), *empty]
    places = np.arange(len(ends) - 1)
    return arguments | {
        "mam_history_actions": row(actions),
        "mam_history_mask": row(np.arange(config.mam_history_steps) >= first),
        "mam_anchor_pixel_values": torch.cat([qwen_patches(frame) for frame in request["event_frames"]]),
        "mam_anchor_grid_thw": grid.repeat(len(ends), 1),
        "mam_anchor_n": torch.tensor([len(ends)]),
        "mam_event_indices": row(stops),
        "mam_event_mask": row(np.arange(EVENTS) < len(places)),
        "mam_seg_start": row(starts),
        "mam_seg_end": row(stops),
        "mam_event_anchor_start": row([*places, *empty]),
        "mam_event_anchor_end": row([*(places + 1), *empty]),
    }


def qwen_patches(frame: np.ndarray) -> Any:
    """[patches, values]: the frame twice, as Qwen orders its patches, by image token."""
    import torch

    grid = torch.from_numpy(frame).reshape(
        3, PATCH_ROWS // MERGE, MERGE, PATCH_SIZE, PATCH_COLUMNS // MERGE, MERGE, PATCH_SIZE
    )
    patches = grid.permute(1, 4, 2, 5, 0, 3, 6)
    return torch.stack([patches] * 2, dim=5).reshape(PATCH_ROWS * PATCH_COLUMNS, -1)


def run_graphs(directory: Path, request: dict[str, np.ndarray], noisy_actions: np.ndarray) -> dict[str, np.ndarray]:
    """The same outputs from the exported graphs and policy files, connected as inference.py connects them."""
    import torch

    vision = open_session(directory / "vision.onnx")
    images = [vision.run(None, {"frame": frame[None]})[0] for frame in (request["frame"], *request["event_frames"])]
    tensors = llm_inputs(directory, request, images)
    for name, (inputs, outputs) in parts("llm").items():
        results = open_session(directory / f"{name}.onnx").run(None, {key: tensors[key] for key in inputs})
        tensors.update(zip(outputs, results, strict=True))

    # The text after an image continues after its longer side.
    first = MEMORY_TOKENS + len(request["tokens"]) + max(PATCH_ROWS, PATCH_COLUMNS) // MERGE
    positions = first + torch.arange(1 + ACTION_HORIZON)
    rotary = rotary_embedding(rotary_frequencies(ROTARY_DIM, ROTARY_BASE)[:, None] * positions)
    tensors |= {"action_rotary": rotary.numpy(), "noisy_actions": noisy_actions.T[None, :, None]}
    expert = open_session(directory / f"{COMPONENTS[-1]}.onnx")
    (velocity,) = expert.run(None, {item.name: tensors[item.name] for item in expert.get_inputs()})

    used = tensors["prefix_mask"][0, :, 0, 0] == 0
    layers = [tensors[name][0].transpose(1, 2, 0)[:, used] for name in KEYS_VALUES]
    keys, values = (np.concatenate(halves) for halves in zip(*(np.split(layer, 2) for layer in layers), strict=True))
    coefficients = tensors["motion_coefficients"].reshape(-1, 2)
    # inference.py applies the softplus that keeps each length positive.
    coefficients[:, 0] = np.logaddexp(0, coefficients[:, 0])
    outputs = {
        "image_tokens": images[0][0, :, 0].T,
        "prefix_values": values,
        "motion_logits": tensors["motion_logits"].flatten(),
        "motion_coefficients": coefficients.flatten(),
        "actions": noisy_actions - velocity[0, :, 0].T,
    }
    if len(request["event_ends"]) > EVENTS:
        # The original code starts a shorter memory at position 0. That rotates all keys, and attention stays the same.
        outputs["prefix_keys"] = keys
    return outputs


def llm_inputs(directory: Path, request: dict[str, np.ndarray], images: list[np.ndarray]) -> dict[str, np.ndarray]:
    table = np.load(directory / "token_embeddings.npy", mmap_mode="r")
    config = json.loads((directory / TOKENIZER).read_text(encoding="utf-8"))
    history_token = next(item["id"] for item in config["added_tokens"] if item["content"] == "<|history_token|>")

    def embed(tokens: Any) -> np.ndarray:
        return (table[tokens].astype(np.uint32) << 16).view(np.float32).T

    tokens = request["tokens"].copy()
    tokens[-3] = history_token
    ends = request["event_ends"]
    places = max(len(ends) - 1, 0)
    used = MEMORY_TOKENS + len(tokens) + IMAGE_TOKENS
    first = MEMORY_TOKENS - (HEADING_TOKENS + places * EVENT_TOKENS if places else 0)
    embeddings = np.zeros((1, LLM_WIDTH, 1, PREFIX_TOKENS), np.float32)
    if places:
        embeddings[0, :, 0, first : first + HEADING_TOKENS] = embed(CONFIG["mam_prompt_token_ids"])
    text = [embed(tokens[:SYSTEM_TOKENS]), images[0][0, :, 0], embed(tokens[SYSTEM_TOKENS:])]
    embeddings[0, :, 0, MEMORY_TOKENS:used] = np.concatenate(text, axis=1)
    mask = np.full((1, PREFIX_TOKENS, 1, 1), MASK_VALUE, np.float32)
    mask[:, first:used] = 0

    waypoints = np.zeros((1, ACTION_VALUES, EVENTS, EVENT_STEPS), np.float32)
    weights = np.zeros((1, EVENT_STEPS, EVENTS, 1), np.float32)
    for place, (start, end) in enumerate(zip(ends[:-1], ends[1:], strict=True), EVENTS - places):
        steps = end + 1 - start
        waypoints[0, :, place, :steps] = request["waypoints"][start : end + 1].T
        weights[0, :steps, place] = 1 / steps
    empty = [np.zeros_like(images[0])] * (EVENTS + 1 - len(ends))
    state = np.zeros((1, PADDED_STATE_VALUES, 1, 1), np.float32)
    state[0, :STATE_VALUES, 0, 0] = request["state"]
    return {
        "prefix_mask": mask,
        "state": state,
        "prefix_embeddings": embeddings,
        "event_waypoints": waypoints,
        "event_step_weights": weights,
        "event_image_tokens": np.concatenate([*empty, *images[1:]], axis=3),
    }

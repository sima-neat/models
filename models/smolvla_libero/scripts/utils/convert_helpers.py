"""Run SmolVLA's float graphs as a policy for convert.py."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from model_utils.onnx_graph import open_session
from surgery import EXPERT_WIDTH, MASK_SHAPE, MASK_VALUE, PREFIX_TOKENS, rotary_embedding

DENOISING_STEPS = 10


def run_graphs(
    graphs: list[Path], requests: list[dict[str, Any]], token_embeddings: np.ndarray
) -> Iterator[np.ndarray]:
    """Denoise each request's actions, with LeRobot's prepared frames, tokens and state as inputs."""
    import torch
    from lerobot.policies.common.vla_utils import create_sinusoidal_pos_embedding

    vision, llm, action_expert = (open_session(graph, intra_op_num_threads=8) for graph in graphs)
    times = 1 - torch.arange(DENOISING_STEPS, dtype=torch.float32) / DENOISING_STEPS
    time_embeddings = create_sinusoidal_pos_embedding(times, EXPERT_WIDTH, 4e-3, 4.0, times.device).float().numpy()

    for request in requests:
        # Images and the state are always valid. Only the instruction has padding.
        valid = np.ones(PREFIX_TOKENS, bool)
        valid[-1 - request["token_mask"].shape[1] : -1] = request["token_mask"][0].numpy()
        mask = np.full(MASK_SHAPE, MASK_VALUE, np.float32)
        mask[..., :PREFIX_TOKENS][..., valid] = 0
        positions = torch.from_numpy(np.cumsum(valid) - 1)
        action_positions = int(valid.sum()) + torch.arange(request["noise"].shape[1])

        image_tokens = [_run(vision, [frame.numpy()])[0] for frame in request["frames"]]
        prefix = [
            *image_tokens,
            token_embeddings[request["tokens"].numpy()],
            request["state"].numpy()[None],
            rotary_embedding(positions).numpy(),
            mask,
        ]
        first_layers, *other_layers = _run(llm, prefix)
        context = [rotary_embedding(action_positions).numpy(), first_layers, mask, *other_layers]
        actions = request["noise"].numpy()
        for time_embedding in time_embeddings:
            (velocity,) = _run(action_expert, [actions, time_embedding[None, None], *context])
            actions = actions - velocity / DENOISING_STEPS
        yield actions


def _run(session: Any, tensors: list[np.ndarray]) -> list[np.ndarray]:
    return session.run(None, {node.name: tensor for node, tensor in zip(session.get_inputs(), tensors, strict=True)})

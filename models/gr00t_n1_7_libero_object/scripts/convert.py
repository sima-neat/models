"""Export GR00T N1.7's vision encoder, LLM and action expert and compare the actions they denoise with NVIDIA's code.

See docs/getting-started.md for setup and commands.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from model_registry.model import conversion_outputs
from model_utils.convert import fetch_source, parse_arguments
from surgery import (
    ACTION_HORIZON,
    EXPERT_WEIGHTS_FILE,
    IMAGE_SIZE,
    PADDED_VALUES,
    STATE_VALUES,
    TEXT_TOKENS,
    load_weights,
    prepare_model,
    step_modulation,
)
from utils.convert_helpers import ORIGINAL_CODE, QWEN, QWEN_FILES, reference_outputs, run_graphs

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "libero_object/config.json"
WEIGHTS = tuple(f"libero_object/model-0000{part}-of-00002.safetensors" for part in (1, 2))
STATISTICS = "libero_object/statistics.json"
TOKEN_EMBEDDINGS = "backbone.model.model.language_model.embed_tokens.weight"
# The robot's state and action values, in the order the policy reads them.
ROBOT_VALUES = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
SEEDS = (440, 441)
INSTRUCTIONS = ("open the drawer", "pick up the alphabet soup and place it in the basket")
PADDED_STATE_SHAPE, NOISE_SHAPE = (1, 1, PADDED_VALUES), (1, ACTION_HORIZON, PADDED_VALUES)
ATOL = 1e-3


def convert(source: Path, output_dir: Path) -> None:
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"{output_dir.name}-", dir=output_dir.parent) as temporary:
        directory = Path(temporary)
        prepare_model(source, directory)
        write_policy_files(source, directory)
        difference = compare_outputs(source, directory)

        output_dir.mkdir()
        for name in (*conversion_outputs(MODEL_DIR), EXPERT_WEIGHTS_FILE):
            shutil.move(directory / name, output_dir / name)

    print(f"Actions match NVIDIA's policy with seeds {SEEDS}, largest difference {difference:.2e}: {output_dir}")


def validate_source(source: dict[str, Any]) -> None:
    files = {item["path"] for item in source.get("files", [])}
    expected = {CHECKPOINT, *WEIGHTS, STATISTICS, *QWEN_FILES, *ORIGINAL_CODE}
    if source.get("entrypoint") != CHECKPOINT or not expected <= files:
        raise ValueError(f"Expected {CHECKPOINT} with {sorted(expected)}, model.yaml declares {sorted(files)}")


def write_policy_files(source: Path, directory: Path) -> None:
    """Save what inference.py reads: the tokenizer, the token embeddings, the statistics and the time table."""
    import torch

    shutil.copyfile(source.parents[1] / QWEN / "tokenizer.json", directory / "tokenizer.json")
    weights = load_weights(source)
    np.save(directory / "step_modulation.npy", step_modulation(weights).numpy())
    # NumPy has no BF16, so this holds the checkpoint's bits.
    np.save(directory / "token_embeddings.npy", weights.tensors[TOKEN_EMBEDDINGS].view(torch.uint16).numpy())

    statistics = json.loads((source.parents[1] / STATISTICS).read_text(encoding="utf-8"))["libero_sim"]
    # GR00T scales between the 1st and the 99th percentile of its training data.
    ranges = {
        f"{feature}_{bound}": np.concatenate([statistics[feature][value][quantile] for value in ROBOT_VALUES])
        for feature in ("state", "action")
        for bound, quantile in (("low", "q01"), ("high", "q99"))
    }
    np.savez(directory / "normalization.npz", **{name: values.astype(np.float32) for name, values in ranges.items()})


def compare_outputs(source: Path, directory: Path) -> float:
    """Denoise the same requests with NVIDIA's code and with the exported graphs."""
    embeddings = np.load(directory / "token_embeddings.npy", mmap_mode="r")
    modulation = np.load(directory / "step_modulation.npy")

    difference = 0.0
    for seed, instruction in zip(SEEDS, INSTRUCTIONS, strict=True):
        rng = np.random.default_rng(seed)
        images = rng.integers(0, 256, (2, IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)
        state, noise = np.zeros(PADDED_STATE_SHAPE, np.float32), rng.standard_normal(NOISE_SHAPE, np.float32)
        state[..., :STATE_VALUES] = rng.uniform(-1, 1, STATE_VALUES)

        text_ids, expected = reference_outputs(source, images, instruction, state, noise)
        text = np.zeros((1, TEXT_TOKENS, embeddings.shape[1]), np.float32)
        text[0, : len(text_ids)] = (embeddings[text_ids].astype(np.uint32) << 16).view(np.float32)
        # The policy fills the state up with zeros, which add nothing to its first layer, so the graph reads only the
        # robot's 8 values.
        state = state[..., :STATE_VALUES]
        actual = run_graphs(directory, images, text, len(text_ids), state, noise, modulation)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=ATOL)
        difference = max(difference, float(np.abs(actual - expected).max()))

    return difference


def main() -> None:
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()

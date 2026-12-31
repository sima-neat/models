"""Export GR00T N1.6's three components and compare the actions they denoise with upstream's networks.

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
    EXPERT_WEIGHTS,
    LLM,
    TOKENIZER,
    load_tokenizer,
    load_weights,
    marker_tokens,
    prepare_model,
    step_modulation,
)
from utils.convert_helpers import UPSTREAM_MODULES, run_graphs, run_upstream, synthetic_request

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
STATISTICS = "statistics.json"
# RoboCasa's Panda arm in statistics.json, with its values in the order the policy reads and writes them.
ROBOT = "robocasa_panda_omron"
STATE = (
    "end_effector_position_relative",
    "end_effector_rotation_relative",
    "gripper_qpos",
    "base_position",
    "base_rotation",
)
ACTION = ("end_effector_position", "end_effector_rotation", "gripper_close", "base_motion", "control_mode")
TOKENIZER_FILES = ("vocab.json", "merges.txt", "tokenizer_config.json")

SEEDS = range(440, 442)
# A short prompt, and one that needs no padding.
PROMPT_TOKENS = (30, 89)
# Largest difference from upstream, relative to the largest value of each output. FP32 rounding separates them.
RELATIVE_TOLERANCE = 1e-3


def convert(source: Path, output_dir: Path) -> None:
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"{output_dir.name}-", dir=output_dir.parent) as temporary:
        directory = Path(temporary)
        prepare_model(source, directory)
        weights = load_weights(source)
        write_policy_files(weights, source, directory)
        difference = compare_outputs(weights, source, directory)

        output_dir.mkdir()
        for name in (*conversion_outputs(MODEL_DIR), EXPERT_WEIGHTS):
            shutil.move(directory / name, output_dir / name)
    print(
        f"Check against upstream's networks passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, "
        f"largest relative difference {difference:.1e}: {output_dir}"
    )


def validate_source(source: dict[str, Any]) -> None:
    files = {item["path"] for item in source.get("files", [])}
    expected = {*CHECKPOINT, STATISTICS, *UPSTREAM_MODULES, *(f"{TOKENIZER}/{name}" for name in TOKENIZER_FILES)}
    if source.get("entrypoint") != CHECKPOINT[0] or files != expected:
        raise ValueError(f"Expected {CHECKPOINT[0]} with {sorted(expected)}, model.yaml declares {sorted(files)}")


def write_policy_files(weights: dict[str, Any], source: Path, directory: Path) -> None:
    """Save what inference.py reads besides the components."""
    load_tokenizer(source).save(str(directory / "tokenizer.json"))
    embeddings = weights[f"{LLM}embed_tokens.weight"].numpy()
    np.save(directory / "token_embeddings.npy", embeddings.astype(np.float16))
    np.save(directory / "step_modulation.npy", step_modulation(weights).numpy())

    statistics = json.loads((source.parent / STATISTICS).read_text(encoding="utf-8"))[ROBOT]
    ranges = {
        f"{name}_{bound}": np.float32([value for key in keys for value in statistics[name][key][statistic]])
        for name, keys in (("state", STATE), ("action", ACTION))
        for bound, statistic in (("low", "min"), ("high", "max"))
    }
    np.savez(directory / "normalization.npz", **ranges)


def compare_outputs(weights: dict[str, Any], source: Path, directory: Path) -> float:
    """Compare the keys, the values and the actions of seeded requests and return the largest relative difference."""
    vocabulary = len(weights[f"{LLM}embed_tokens.weight"])
    requests = [synthetic_request(seed, size, vocabulary) for seed, size in zip(SEEDS, PROMPT_TOKENS, strict=True)]
    references = run_upstream(weights, marker_tokens(source), source.parent, requests)
    largest = 0.0
    for request, reference in zip(requests, references, strict=True):
        outputs = run_graphs(directory, request)
        for name, expected in reference.items():
            difference = float(np.abs(outputs[name] - expected).max() / np.abs(expected).max())
            if not difference <= RELATIVE_TOLERANCE:
                raise ValueError(f"{name} differs from upstream by {difference:.1e} of its largest value")
            largest = max(largest, difference)
    return largest


def main() -> None:
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()

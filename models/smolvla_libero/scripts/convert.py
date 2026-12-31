"""Export SmolVLA's three networks and compare the actions they denoise with LeRobot's policy.

See docs/getting-started.md for setup and commands.
"""

from __future__ import annotations

import math
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from model_registry.model import conversion_outputs
from model_utils.convert import fetch_source, parse_arguments
from surgery import ACTION_HORIZON, LLM_WIDTH, PADDED_VALUES, prepare_model
from utils.convert_helpers import run_graphs

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "model.safetensors"
# The policy names its vision-language backbone. LeRobot reads the backbone's configuration and tokenizer from here,
# never its weights, because the checkpoint holds the fine-tuned ones.
BACKBONE = "SmolVLM2-500M-Video-Instruct"
NORMALIZATION = "policy_preprocessor_step_5_normalizer_processor.safetensors"
TOKEN_EMBEDDINGS = "model.vlm_with_expert.vlm.model.text_model.embed_tokens.weight"
SEEDS = range(440, 443)
# One short instruction, one of typical length, and one longer than the 48 tokens the policy reads.
INSTRUCTIONS = ("open the drawer", "put the white mug on the left plate", "pick up the red book and " * 12)
# The largest difference measured was 2.1e-5 on x86 and 7.5e-5 on arm64. LeRobot's own actions differ by up to 6.6e-5
# between the two.
ATOL = 2e-4


def convert(source: Path, output_dir: Path) -> None:
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"{output_dir.name}-", dir=output_dir.parent) as temporary:
        directory = Path(temporary)
        graphs = prepare_model(source, directory)
        write_runtime_files(source, directory)
        difference = compare_outputs(source.parent, graphs, np.load(directory / "token_embeddings.npy", mmap_mode="r"))
        output_dir.mkdir()
        for name in conversion_outputs(MODEL_DIR):
            shutil.move(directory / name, output_dir / name)

    print(
        f"Actions match LeRobot's policy with seeds {SEEDS.start}-{SEEDS.stop - 1}, "
        f"largest difference {difference:.2e}: {output_dir}"
    )


def validate_source(source: dict[str, Any]) -> None:
    files = {item["path"] for item in source.get("files", [])}
    expected = {CHECKPOINT, NORMALIZATION, "config.json", f"{BACKBONE}/tokenizer.json"}
    if source.get("entrypoint") != CHECKPOINT or not expected <= files:
        raise ValueError(f"Expected {CHECKPOINT} with {sorted(expected)}, model.yaml declares {sorted(files)}")


def write_runtime_files(source: Path, directory: Path) -> None:
    """Save what inference.py reads: the tokenizer, the LLM's scaled token embeddings, and the statistics."""
    from safetensors import safe_open
    from safetensors.numpy import load_file

    shutil.copyfile(source.parent / BACKBONE / "tokenizer.json", directory / "tokenizer.json")
    with safe_open(source, framework="pt") as weights:
        embeddings = weights.get_tensor(TOKEN_EMBEDDINGS).float() * math.sqrt(LLM_WIDTH)
    np.save(directory / "token_embeddings.npy", embeddings.numpy())
    statistics = load_file(source.parent / NORMALIZATION)
    np.savez(
        directory / "normalization.npz",
        **{
            f"{name}_{statistic}": statistics[f"{feature}.{statistic}"]
            for name, feature in (("state", "observation.state"), ("action", "action"))
            for statistic in ("mean", "std")
        },
    )


def compare_outputs(checkpoint_dir: Path, graphs: list[Path], token_embeddings: np.ndarray) -> float:
    """Denoise the same requests with LeRobot's policy and with the three graphs."""
    requests = [policy_request(checkpoint_dir, seed, text) for seed, text in zip(SEEDS, INSTRUCTIONS, strict=True)]
    expected = policy_actions(checkpoint_dir, requests)
    actual = list(run_graphs(graphs, requests, token_embeddings))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=ATOL)
    return float(np.abs(np.subtract(actual, expected)).max())


def policy_request(checkpoint_dir: Path, seed: int, instruction: str) -> dict[str, Any]:
    """One seeded request after LeRobot's own preprocessing."""
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors

    rng = np.random.default_rng(seed)
    observation = {
        "observation.images.image": torch.from_numpy(rng.random((3, 256, 256), np.float32)),
        "observation.images.image2": torch.from_numpy(rng.random((3, 256, 256), np.float32)),
        "observation.state": torch.from_numpy(rng.random(8, np.float32)),
        "task": instruction,
    }
    preprocess, _ = make_pre_post_processors(
        PreTrainedConfig.from_pretrained(checkpoint_dir),
        pretrained_path=str(checkpoint_dir),
        preprocessor_overrides={
            "device_processor": {"device": "cpu"},
            "tokenizer_processor": {"tokenizer_name": str(checkpoint_dir / BACKBONE)},
        },
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    noise = torch.from_numpy(rng.standard_normal((1, ACTION_HORIZON, PADDED_VALUES), np.float32))
    return {**preprocess(observation), "noise": noise}


def policy_actions(checkpoint_dir: Path, requests: list[dict[str, Any]]) -> list[np.ndarray]:
    """LeRobot's FP32 policy, which shares no code with the rewrite. Its prepared tensors join each request."""
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    config = PreTrainedConfig.from_pretrained(checkpoint_dir)
    config.device, config.load_vlm_weights = "cpu", False
    config.vlm_model_name = str(checkpoint_dir / BACKBONE)
    policy = SmolVLAPolicy.from_pretrained(checkpoint_dir, config=config, strict=True).float().eval()

    actions = []
    with torch.inference_mode():
        for request in requests:
            images, image_masks = policy.prepare_images(request)
            request.update(frames=images, state=policy.prepare_state(request))
            tokens, token_mask = request["observation.language.tokens"], request["observation.language.attention_mask"]
            request.update(tokens=tokens, token_mask=token_mask)
            actions.append(
                policy.model.sample_actions(
                    images, image_masks, tokens, token_mask, request["state"], noise=request["noise"]
                ).numpy()
            )
    return actions


def main() -> None:
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()

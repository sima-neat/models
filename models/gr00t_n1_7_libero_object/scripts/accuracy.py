"""Measure how far GR00T N1.7's actions are from recorded LIBERO Object demonstrations on a DevKit.

See docs/getting-started.md for environment setup. Evaluation protocol:
- Split: LIBERO Object's demonstrations in LeRobot's format, one episode per sample, drawn by subset.sample when
  --limit is set.
- Prediction: every 8 steps the policy reads the recorded images, state and instruction and predicts the next actions.
  The first 8 are scored, as many as NVIDIA's LIBERO evaluation executes before it asks again. The robot never executes
  them, so an error does not change what the policy sees next.
- Metrics: the mean absolute and mean squared error over an episode's steps and 7 action values, in robot units,
  averaged over the episodes. The policy's gripper value, 1 for open and 0 for closed, is scored on the dataset's
  scale, -1 for open and 1 for closed.
- Deviation: the noise that denoising starts from is seeded per episode, so every run repeats the same predictions.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from inference import Gr00t_N1_7_LiberoObject
from model_inputs import subset
from model_inputs.package import model_package, runtime_directory
from model_report.accuracy import log_progress, parse_accuracy_args, parse_mpks, save_accuracy_report
from utils.accuracy_helpers import Demonstrations, Episode

SPLIT = "train"
EXECUTED_ACTIONS = 8
# The policy's order: the scene camera, then the wrist camera.
CAMERAS = ("observation.images.image", "observation.images.wrist_image")


def load_dataset(dataset: Path, limit: int | None) -> tuple[Demonstrations, list[int], int]:
    demonstrations = Demonstrations(dataset, CAMERAS)
    episodes = list(range(len(demonstrations)))
    return demonstrations, subset.sample(episodes, limit), len(episodes)


def predict(policy: Gr00t_N1_7_LiberoObject, episode: Episode) -> np.ndarray:
    """The actions predicted for every step of an episode. Requests run one at a time, as on a robot."""
    rng = np.random.default_rng(0)
    chunks = []
    for step in range(0, len(episode.actions), EXECUTED_ACTIONS):
        noise = rng.standard_normal((policy.ACTION_HORIZON, policy.PADDED_VALUES))
        actions = policy.infer(episode.images(step), episode.states[step], episode.instruction, noise=noise)
        chunks.append(actions[:EXECUTED_ACTIONS])

    predicted = np.concatenate(chunks)[: len(episode.actions)]
    predicted[:, -1] = 1 - 2 * predicted[:, -1]
    return predicted


def evaluate(policy: Gr00t_N1_7_LiberoObject, demonstrations: Demonstrations, episodes: list[int]) -> dict[str, float]:
    started = time.monotonic()
    absolute, squared = [], []
    for index in episodes:
        episode = demonstrations.load(index)
        error = predict(policy, episode) - episode.actions
        absolute.append(np.abs(error).mean())
        squared.append(np.square(error).mean())
        log_progress(len(absolute), len(episodes), started, every=10, unit="episodes")
    return {"action_mae": float(np.mean(absolute)), "action_mse": float(np.mean(squared))}


def main(argv: list[str] | None = None) -> int:
    args = parse_accuracy_args(__doc__, argv)
    mpks = parse_mpks(args.mpk, Gr00t_N1_7_LiberoObject.COMPONENTS)
    policy_files = runtime_directory(
        mpks["vision"], args.resources, component="vision", folder="policy", marker="normalization.npz"
    )
    demonstrations, episodes, available = load_dataset(args.dataset_dir, args.limit)

    with (
        model_package("gr00t_n1_7_libero_object", mpks, {"policy": policy_files}) as model_package_dir,
        Gr00t_N1_7_LiberoObject(model_package_dir) as policy,
    ):
        metrics = evaluate(policy, demonstrations, episodes)

    save_accuracy_report(
        args.output,
        args.dataset_id,
        metrics,
        split=SPLIT,
        evaluated_samples=len(episodes),
        available_samples=available,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

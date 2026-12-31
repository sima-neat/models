"""Measure how far GR00T N1.6 RoboCasa's actions are from recorded demonstrations on a DevKit.

See docs/getting-started.md for environment setup. Evaluation protocol, after NVIDIA's open_loop_eval.py
(https://github.com/NVIDIA/Isaac-GR00T/blob/main/gr00t/eval/open_loop_eval.py):
- Split: RoboCasa's Panda demonstrations, one episode per sample, drawn by subset.sample when --limit is set.
- Prediction: every 16 steps the policy reads the recorded images, state and instruction and predicts the next 16
  actions. The robot never executes them, so an error does not change what the policy sees next.
- Metrics: the mean absolute and mean squared error over an episode's first 200 steps and 12 action values, in robot
  units, averaged over the episodes.
- Deviation: the noise that denoising starts from is seeded per episode, so every run repeats the same predictions.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from inference import Gr00t_N1_6_Robocasa
from model_inputs import subset
from model_inputs.package import model_package, runtime_directory
from model_report.accuracy import log_progress, parse_accuracy_args, parse_mpks, save_accuracy_report
from utils.accuracy_helpers import Episode, episode_files, load_episode, read_frames

SPLIT = "train"
MAX_STEPS = 200
# The policy's order of cameras, state and action values.
CAMERAS = ("left_view", "right_view", "wrist_view")
# The same as convert.py's STATE and ACTION.
STATE_KEYS = (
    "end_effector_position_relative",
    "end_effector_rotation_relative",
    "gripper_qpos",
    "base_position",
    "base_rotation",
)
ACTION_KEYS = ("end_effector_position", "end_effector_rotation", "gripper_close", "base_motion", "control_mode")


def load_dataset(dataset: Path, limit: int | None) -> tuple[list[Path], int]:
    episodes = episode_files(dataset)
    if not episodes:
        raise SystemExit(f"no episodes in {dataset}")
    return subset.sample(episodes, limit), len(episodes)


def predict(policy: Gr00t_N1_6_Robocasa, episode: Episode) -> np.ndarray:
    """The predicted actions of an episode's scored steps. Requests run one at a time, as on a robot."""
    scored_steps = min(MAX_STEPS, len(episode.actions))
    steps = range(0, scored_steps, policy.ROBOT_ACTIONS)
    views = [read_frames(video, steps) for video in episode.videos]
    rng = np.random.default_rng(0)

    chunks = []
    for step, *images in zip(steps, *views, strict=True):
        noise = rng.standard_normal((policy.ACTION_HORIZON, policy.PADDED_VALUES))
        chunks.append(policy.infer(images, episode.states[step], episode.instruction, noise=noise))
    return np.concatenate(chunks)[:scored_steps]


def evaluate(policy: Gr00t_N1_6_Robocasa, paths: list[Path]) -> dict[str, float]:
    started = time.monotonic()
    absolute, squared = [], []
    for path in paths:
        episode = load_episode(path, CAMERAS, STATE_KEYS, ACTION_KEYS)
        predicted = predict(policy, episode)
        error = predicted - episode.actions[: len(predicted)]
        absolute.append(np.abs(error).mean())
        squared.append(np.square(error).mean())
        log_progress(len(absolute), len(paths), started)
    return {"action_mae": float(np.mean(absolute)), "action_mse": float(np.mean(squared))}


def main(argv: list[str] | None = None) -> int:
    args = parse_accuracy_args(__doc__, argv)
    mpks = parse_mpks(args.mpk, Gr00t_N1_6_Robocasa.COMPONENTS)
    policy_files = runtime_directory(
        mpks["vision"], args.resources, component="vision", folder="policy", marker="normalization.npz"
    )
    paths, available = load_dataset(args.dataset_dir, args.limit)

    with (
        model_package("gr00t_n1_6_robocasa", mpks, {"policy": policy_files}) as model_package_dir,
        Gr00t_N1_6_Robocasa(model_package_dir) as policy,
    ):
        metrics = evaluate(policy, paths)

    save_accuracy_report(
        args.output,
        args.dataset_id,
        metrics,
        split=SPLIT,
        evaluated_samples=len(paths),
        available_samples=available,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

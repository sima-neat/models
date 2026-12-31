"""Read recorded robot episodes in LeRobot's format for accuracy.py and baseline_accuracy.py."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class Episode:
    """One demonstration. Every array and video has one entry per time step."""

    videos: list[Path]
    states: np.ndarray
    actions: np.ndarray
    instruction: str


def episode_files(dataset: Path) -> list[Path]:
    """Every episode of every task, in a fixed order."""
    return sorted(dataset.glob("*/data/chunk-*/episode_*.parquet"))


def load_episode(
    path: Path, cameras: tuple[str, ...], state_keys: tuple[str, ...], action_keys: tuple[str, ...]
) -> Episode:
    """Read an episode with its state and action values in the order the policy uses."""
    from pyarrow import parquet

    chunk, task = path.parent.name, path.parents[2]
    layout = json.loads((task / "meta" / "modality.json").read_text())
    lines = (task / "meta" / "tasks.jsonl").read_text().splitlines()
    instructions = {row["task_index"]: row["task"] for row in map(json.loads, lines)}
    table = parquet.read_table(path)

    def values(column: str, spans: dict[str, Any], keys: Sequence[str]) -> np.ndarray:
        rows = np.array(table[column].to_pylist(), np.float32)
        return np.concatenate([rows[:, spans[key]["start"] : spans[key]["end"]] for key in keys], axis=1)

    originals = [layout["video"][camera]["original_key"] for camera in cameras]
    return Episode(
        videos=[task / "videos" / chunk / name / f"{path.stem}.mp4" for name in originals],
        states=values("observation.state", layout["state"], state_keys),
        actions=values("action", layout["action"], action_keys),
        instruction=instructions[table["annotation.human.action.task_description"][0].as_py()],
    )


def read_frames(video: Path, steps: range) -> list[np.ndarray]:
    """The RGB frames at these time steps."""
    capture = cv2.VideoCapture(str(video))
    frames = []
    try:
        for step in range(steps[-1] + 1):
            if not capture.grab():
                raise ValueError(f"{video} ends before step {step}")
            if step in steps:
                frames.append(cv2.cvtColor(capture.retrieve()[1], cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    return frames

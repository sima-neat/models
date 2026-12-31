"""Read recorded robot episodes in LeRobot's format for accuracy.py and baseline_accuracy.py."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class Episode:
    """One demonstration. The states and actions have one row per time step."""

    captures: list[Any]
    first_frames: list[int]
    states: np.ndarray
    actions: np.ndarray
    instruction: str

    def images(self, step: int) -> list[np.ndarray]:
        """The RGB frame of each camera at this time step."""
        frames = []
        for capture, first_frame in zip(self.captures, self.first_frames, strict=True):
            capture.set(cv2.CAP_PROP_POS_FRAMES, first_frame + step)
            read, frame = capture.read()
            if not read:
                raise ValueError(f"a video ends before step {step}")
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return frames


class Demonstrations:
    """Every episode of a LeRobot dataset. One Parquet or video file holds several of them."""

    def __init__(self, directory: Path, cameras: Sequence[str]) -> None:
        from pyarrow import parquet

        self.directory, self.cameras = directory, cameras
        self.fps = json.loads((directory / "meta" / "info.json").read_text())["fps"]
        tasks = parquet.read_table(directory / "meta" / "tasks.parquet")
        # The only other column holds the instructions. Its name depends on the writer's Pandas version.
        (texts,) = tasks.drop_columns("task_index").to_pydict().values()
        self.instructions = dict(zip(tasks["task_index"].to_pylist(), texts, strict=True))
        files = sorted((directory / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
        self.episodes = [row for file in files for row in parquet.read_table(file).to_pylist()]
        if not self.episodes:
            raise SystemExit(f"no episodes in {directory}")

    def __len__(self) -> int:
        return len(self.episodes)

    @contextmanager
    def open(self, index: int) -> Iterator[Episode]:
        from pyarrow import parquet

        row = self.episodes[index]
        table = parquet.read_table(
            self._file("data", row, "data") + ".parquet", filters=[("episode_index", "=", row["episode_index"])]
        )
        videos = [f"videos/{camera}" for camera in self.cameras]
        captures = [cv2.VideoCapture(self._file(video, row, video) + ".mp4") for video in videos]
        try:
            yield Episode(
                captures=captures,
                first_frames=[round(row[f"{video}/from_timestamp"] * self.fps) for video in videos],
                states=np.array(table["observation.state"].to_pylist(), np.float32),
                actions=np.array(table["action"].to_pylist(), np.float32),
                instruction=self.instructions[table["task_index"][0].as_py()],
            )
        finally:
            for capture in captures:
                capture.release()

    def _file(self, folder: str, row: dict[str, Any], prefix: str) -> str:
        chunk, file = row[f"{prefix}/chunk_index"], row[f"{prefix}/file_index"]
        return str(self.directory / folder / f"chunk-{chunk:03d}" / f"file-{file:03d}")

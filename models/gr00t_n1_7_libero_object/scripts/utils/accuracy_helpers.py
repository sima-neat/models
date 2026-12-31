"""Read recorded robot episodes in LeRobot's format for accuracy.py and baseline_accuracy.py."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Episode:
    """One demonstration. Everything but the instruction has one entry per time step."""

    frames: list[list[bytes]]  # one list of encoded images per camera
    states: np.ndarray
    actions: np.ndarray
    instruction: str

    def images(self, step: int) -> list[np.ndarray]:
        """The RGB image of each camera at this time step."""
        encoded = [np.frombuffer(camera[step], np.uint8) for camera in self.frames]
        return [cv2.cvtColor(cv2.imdecode(image, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for image in encoded]


class Demonstrations:
    """Every episode of a LeRobot dataset that stores its images in its Parquet files."""

    def __init__(self, directory: Path, cameras: Sequence[str]) -> None:
        from pyarrow import parquet

        self.directory, self.cameras = directory, cameras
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

    def load(self, index: int) -> Episode:
        from pyarrow import parquet

        row = self.episodes[index]
        file = f"chunk-{row['data/chunk_index']:03d}/file-{row['data/file_index']:03d}.parquet"
        table = parquet.read_table(
            self.directory / "data" / file, filters=[("episode_index", "=", row["episode_index"])]
        )
        return Episode(
            frames=[[image["bytes"] for image in table[camera].to_pylist()] for camera in self.cameras],
            states=np.array(table["observation.state"].to_pylist(), np.float32),
            actions=np.array(table["action"].to_pylist(), np.float32),
            instruction=self.instructions[table["task_index"][0].as_py()],
        )

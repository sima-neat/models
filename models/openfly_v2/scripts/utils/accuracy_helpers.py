"""Read recorded OpenFlyV2 flights in LeRobot's format for accuracy.py and baseline_accuracy.py."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class RecordedFlight:
    """One flight with one row per step. A waypoint is the move from its step's position to the next one's."""

    video: Path
    states: np.ndarray
    waypoints: np.ndarray
    instruction: str

    def frames(self, steps: range) -> dict[int, np.ndarray]:
        """The RGB frames taken at these steps, cropped from the recorded square to 16:9 around the center."""
        capture, frames = cv2.VideoCapture(str(self.video)), {}
        try:
            for step in range(steps[-1] + 1):
                read, frame = capture.read()
                if not read:
                    raise ValueError(f"{self.video} ends before step {step}")
                if step in steps:
                    height, width = frame.shape[:2]
                    cropped = width * 9 // 16
                    top = (height - cropped) // 2
                    frames[step] = cv2.cvtColor(frame[top : top + cropped], cv2.COLOR_BGR2RGB)
        finally:
            capture.release()
        return frames


class RecordedFlights:
    """Every flight of one environment. Each has its own Parquet and video file."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.files = sorted((directory / "data").glob("chunk-*/episode_*.parquet"))
        if not self.files:
            raise SystemExit(f"no flights in {directory}")
        info = json.loads((directory / "meta" / "info.json").read_text(encoding="utf-8"))
        (self.camera,) = (name for name, feature in info["features"].items() if feature["dtype"] == "video")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> RecordedFlight:
        from pyarrow import parquet

        file = self.files[index]
        table = parquet.read_table(file)
        return RecordedFlight(
            video=self.directory / "videos" / file.parent.name / self.camera / f"{file.stem}.mp4",
            states=np.array(table["observation.states"].to_pylist(), np.float32),
            waypoints=np.array(table["actions"].to_pylist(), np.float32),
            instruction=table["caption"][0].as_py(),
        )

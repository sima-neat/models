"""Provide performance.py with prompt asset discovery and seeded COCO frame loading."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
from model_inputs.frame import letterbox_to_720p, read_rgb
from model_inputs.package import runtime_directory


def load_inputs(
    dataset: Path, annotations_file: str, images_dir: str, prompt_slots: int
) -> tuple[list[str], Path, np.ndarray]:
    """The 80 COCO names in category-ID order, and one val2017 image, chosen with a fixed seed, in a 720p frame."""
    annotations = json.loads((dataset / annotations_file).read_text())
    categories = sorted(annotations["categories"], key=lambda item: item["id"])
    if len(categories) != prompt_slots:
        raise SystemExit(f"expected {prompt_slots} COCO categories, found {len(categories)}")

    record = random.Random(0).choice(sorted(annotations["images"], key=lambda item: item["id"]))
    image_path = dataset / images_dir / record["file_name"]
    names = [item["name"] for item in categories]
    frame = letterbox_to_720p(read_rgb(image_path))

    return names, image_path, frame


def prompt_runtime_dirs(mpks: dict[str, Path], resources: Path | None) -> dict[str, Path]:
    return {
        "prompt_assets": runtime_directory(
            mpks["text_encoder"],
            resources,
            component="text_encoder",
            folder="prompt_assets",
            marker="tokenizer.json",
        )
    }

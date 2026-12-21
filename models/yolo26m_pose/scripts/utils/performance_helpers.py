"""Provide performance.py with YOLO26m-pose's CLI parsing and seeded 720p COCO person frame loader."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from model_inputs.frame import letterbox_to_720p, read_rgb


def parse_args(argv: list[str] | None, description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help="coco-2017-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args(argv)

    if "=" not in args.dataset:
        parser.error("--dataset must be <id>=<extracted directory>")

    args.dataset_id, dataset_dir = args.dataset.split("=", 1)
    args.dataset_dir = Path(dataset_dir)

    return args


def load_inputs(dataset: Path, annotations: str, images_subdir: str) -> tuple[Path, np.ndarray]:
    """Choose, with a fixed seed, a val2017 image with a labelled person, as pose accuracy scores, in a 720p frame."""
    coco = json.loads((dataset / annotations).read_text(encoding="utf-8"))
    labelled = sorted({annotation["image_id"] for annotation in coco["annotations"] if annotation["num_keypoints"]})
    if not labelled:
        raise SystemExit(f"{dataset / annotations} labels no person keypoints")

    file_names = {record["id"]: record["file_name"] for record in coco["images"]}
    image = dataset / images_subdir / file_names[random.Random(0).choice(labelled)]
    frame = letterbox_to_720p(read_rgb(image))

    return image, frame

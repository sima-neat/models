"""Provide performance.py with CLI parsing, prompt asset discovery and seeded COCO frame loading."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from model_inputs.frame import letterbox_to_720p, read_rgb
from model_inputs.package import runtime_directory

COMPONENTS = ("text_encoder", "detector")


def parse_args(argv: list[str] | None, description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="component=<path>; text_encoder and detector")
    parser.add_argument("--dataset", required=True, help="coco-2017-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--resources", type=Path, help="package root; prompt_assets default to the MPK location")
    args = parser.parse_args(argv)

    if "=" not in args.dataset:
        parser.error("--dataset must be coco-2017-val=<extracted directory>")

    dataset_id, directory = args.dataset.split("=", 1)
    if dataset_id != "coco-2017-val":
        parser.error("expected coco-2017-val")

    args.dataset_id = dataset_id
    args.dataset_dir = Path(directory)

    return args


def parse_mpks(values: list[str]) -> dict[str, Path]:
    mpks = dict(value.split("=", 1) for value in values if "=" in value)
    if len(values) != len(COMPONENTS) or set(mpks) != set(COMPONENTS) or not all(mpks.values()):
        raise SystemExit("--mpk must name exactly text_encoder=<path> and detector=<path>")

    return {name: Path(path) for name, path in mpks.items()}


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

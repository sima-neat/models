"""LightGlue SuperPoint's performance support: reproducible feature-pair loading."""

from __future__ import annotations

import random
from pathlib import Path

from calibration import IMAGE_HEIGHT, IMAGE_WIDTH, Pair, dataset_root, features, usable_pairs
from inference import Features


def load_inputs(dataset: Path, keypoints: int) -> tuple[Pair, Features, Features]:
    root = dataset_root(dataset)
    pairs = sorted(usable_pairs(root), key=lambda item: (item.name0, item.name1))
    if not pairs:
        raise SystemExit(f"{root} has no pairs with {keypoints} keypoints per image")

    pair = random.Random(0).choice(pairs)
    features_a = Features(*features(root, pair.name0), image_size=(IMAGE_WIDTH, IMAGE_HEIGHT))
    features_b = Features(*features(root, pair.name1), image_size=(IMAGE_WIDTH, IMAGE_HEIGHT))

    return pair, features_a, features_b

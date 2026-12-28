"""Provide accuracy.py with Pittsburgh 30k listing IO and dataset image-size probing.

baseline_accuracy.py loads this module through accuracy.py on a host, so it imports no PyNeat.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image


class Listing(NamedTuple):
    """The test split's database and query image paths with their UTM positions, in the official order."""

    database: list[str]
    database_utm: np.ndarray
    queries: list[str]
    query_utm: np.ndarray


def read_listing(dataset: Path, listing_file: str = "pitts30k_test.tsv") -> Listing:
    rows = [line.split("\t") for line in (dataset / listing_file).read_text(encoding="utf-8").splitlines()]
    split = {role: [row for row in rows if row[0] == role] for role in ("database", "query")}
    if not split["database"] or not split["query"] or len(rows) != len(split["database"]) + len(split["query"]):
        raise ValueError(f"{listing_file} must list database and query rows only")

    positions = {role: np.asarray([row[2:4] for row in items], dtype=np.float64) for role, items in split.items()}

    return Listing(
        database=[row[1] for row in split["database"]],
        database_utm=positions["database"],
        queries=[row[1] for row in split["query"]],
        query_utm=positions["query"],
    )


def max_image_size(dataset: Path, images_dir: str, names: Sequence[str], minimum: tuple[int, int]) -> tuple[int, int]:
    max_width, max_height = minimum
    for name in names:
        with Image.open(dataset / images_dir / name) as source:
            width, height = source.size
        max_width = max(max_width, width)
        max_height = max(max_height, height)

    return max_width, max_height

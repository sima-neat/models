"""Support accuracy.py and baseline_accuracy.py for SmolVLA: the simulator host's messages."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

# The checkpoint's n_action_steps, and the camera size of the LIBERO dataset it was trained on.
ACTION_STEPS, IMAGE_SIZE = 10, [256, 256]


def hello(episodes: list[tuple[str, int, int]], manifest: Path) -> dict[str, Any]:
    """What the simulator host needs to run these episodes for this policy."""
    return {
        "benchmark": "libero",
        "episodes": [list(episode) for episode in episodes],
        "action_steps": ACTION_STEPS,
        "image_size": IMAGE_SIZE,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }


def records_of(episodes: list[tuple[str, int, int]], records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The host's record of each episode, in order. An episode without a result would shrink what is scored."""
    found = {(record["suite"], record["task"], record["episode"]): record for record in records}
    missing = [episode for episode in episodes if found.get(episode, {}).get("success") is None]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(episodes)} episodes have no result, first {missing[:5]}")
    return [found[episode] for episode in episodes]

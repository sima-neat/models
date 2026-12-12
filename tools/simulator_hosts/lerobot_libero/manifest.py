"""Describe the LIBERO episodes LeRobot's protocol scores, as the manifest an accuracy dataset pins.

LeRobot evaluates a LIBERO policy on four suites of 10 tasks, 10 episodes per task: episode e of a task starts from
the task's fixed initial state e, is seeded with 1000 + e, and ends at success or at the suite's step cap. The
manifest lists every task with its instruction, its step cap, and the SHA-256 of the task's BDDL and initial-state
files, the cameras' render size, and a digest of LIBERO's scene assets, so a host whose LIBERO, assets or LeRobot
differs from the pinned dataset refuses the run instead of scoring other episodes. The accuracy script reads the same
file from the dataset to list and draw the episodes.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path
from typing import Any

MANIFEST = "manifest.json"
# The dataset carries LIBERO's MIT licence beside the manifest, which records facts of LIBERO's task files.
LICENSE = "LICENSE"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
# LeRobot's LIBERO protocol: 10 episodes per task, seeded from lerobot-eval's --seed=1000.
EPISODES_PER_TASK = 10
SEED_BASE = 1000
# The cameras' render size, [height, width]: the camera size of the LIBERO dataset the LeRobot checkpoints were
# trained on, and so the size their compiled packages take. LeRobot 0.7.0's lerobot-eval renders 360 x 360 unless
# told otherwise; scores at another size do not compare, so the size is part of the manifest.
IMAGE_SIZE = (256, 256)


def build_manifest(max_steps: Mapping[str, int]) -> dict[str, Any]:
    """The manifest of the installed LIBERO, with each suite's step cap from the installed LeRobot."""
    from libero.libero import benchmark, get_libero_path

    tasks = []
    for suite_name in SUITES:
        suite = benchmark.get_benchmark_dict()[suite_name]()
        for index, task in enumerate(suite.tasks):
            initial_states = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
            tasks.append({
                "suite": suite_name,
                "task": index,
                "name": task.name,
                "instruction": task.language,
                "max_steps": int(max_steps[suite_name]),
                "bddl_sha256": _sha256(Path(suite.get_task_bddl_file_path(index))),
                "init_states_sha256": _sha256(initial_states),
            })
    return {
        "benchmark": "libero",
        "protocol": "lerobot",
        "lerobot": metadata.version("lerobot"),
        "episodes_per_task": EPISODES_PER_TASK,
        "seed_base": SEED_BASE,
        "image_size": list(IMAGE_SIZE),
        "assets_sha256": assets_digest(Path(get_libero_path("assets"))),
        "tasks": tasks,
    }


def assets_digest(folder: Path) -> str:
    """The SHA-256 of a folder's files: each file's path relative to the folder and its SHA-256, in sorted order."""
    digest = hashlib.sha256()
    for path in sorted(path for path in folder.rglob("*") if path.is_file()):
        digest.update(f"{path.relative_to(folder).as_posix()}\0{_sha256(path)}\n".encode())
    return digest.hexdigest()


def manifest_bytes(manifest: Mapping[str, Any]) -> bytes:
    """The manifest file's exact bytes; its SHA-256 is what a DevKit's hello must name."""
    return (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode()


def write_dataset(directory: Path, manifest: Mapping[str, Any]) -> None:
    """Write the accuracy dataset's files: the manifest and the licence of the installed LIBERO."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / MANIFEST).write_bytes(manifest_bytes(manifest))
    (directory / LICENSE).write_text(metadata.distribution("hf_libero").read_text("licenses/LICENSE"))


def episodes(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every episode the protocol scores, in the manifest's order."""
    return [
        {"suite": task["suite"], "task": task["task"], "episode": episode,
         "seed": manifest["seed_base"] + episode, "max_steps": task["max_steps"]}
        for task in manifest["tasks"]
        for episode in range(manifest["episodes_per_task"])
    ]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

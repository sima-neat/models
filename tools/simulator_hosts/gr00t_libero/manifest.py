"""Describe the LIBERO episodes Isaac-GR00T's evaluation scores, as the manifest an accuracy dataset pins.

NVIDIA evaluates its GR00T LIBERO checkpoints with Isaac-GR00T's gr00t/eval/rollout_policy.py: each task runs in the
gym environment `libero_sim/<task name>` that Isaac-GR00T registers, with the robot's objects placed at random by
the reset's seed instead of LIBERO's fixed initial states, for at most 720 steps, ending at success, executing the
first 8 actions of each 16-action chunk. NVIDIA's documented command passes no seed; here each episode is its own
call of NVIDIA's evaluation function with the episode's seed, so every episode is repeatable alone. The manifest
lists every task of the four suites with its environment name, its instruction, the SHA-256 of the BDDL file its
registered environment loads, and the seed of each of its episodes, with the commits of Isaac-GR00T and LIBERO, the
step cap, the executed actions, the render size and a digest of LIBERO's scene assets, so a host whose installation
differs from the pinned dataset refuses the run. The accuracy script reads the same file to list and draw episodes.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

MANIFEST = "manifest.json"
# The dataset carries LIBERO's MIT licence beside the manifest, which records facts of LIBERO's task files.
LICENSE = "LICENSE"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
# NVIDIA's LIBERO table counts 200 episodes per suite, 20 for each of its 10 tasks; its documented command runs 10.
EPISODES_PER_TASK = 20
# Episode e of every task runs with seed 1000 + e, as the other LIBERO variant's episodes do.
SEED_BASE = 1000
# NVIDIA's documented client command: --n-action-steps 8 of the libero_sim modality's 16-step action chunk.
ACTION_STEPS = 8
ACTION_HORIZON = 16
# libero_env.py renders both cameras at 256 x 256, [height, width].
IMAGE_SIZE = (256, 256)
ENVIRONMENT_PREFIX = "libero_sim/"


def build_manifest(installation: Mapping[str, str], max_episode_steps: int) -> dict[str, Any]:
    """The manifest of the installed Isaac-GR00T and LIBERO, with the step cap of NVIDIA's evaluation client.

    `installation` holds the commits of Isaac-GR00T and of its LIBERO submodule, under isaac_gr00t and libero.
    """
    import gymnasium as gym
    from gr00t.eval.sim.LIBERO.libero_env import register_libero_envs
    from libero.libero import benchmark, get_libero_path

    register_libero_envs()
    suites = {name: [task.name for task in benchmark.get_benchmark_dict()[name]().tasks] for name in SUITES}
    registered = {f"{ENVIRONMENT_PREFIX}{task}": gym.spec(f"{ENVIRONMENT_PREFIX}{task}").kwargs
                  for tasks in suites.values() for task in tasks}
    return {
        "benchmark": "libero",
        "protocol": "isaac-gr00t",
        "isaac_gr00t": installation["isaac_gr00t"],
        "libero": installation["libero"],
        "max_episode_steps": int(max_episode_steps),
        "action_steps": ACTION_STEPS,
        "action_horizon": ACTION_HORIZON,
        "terminate_on_success": True,
        "image_size": list(IMAGE_SIZE),
        "episodes_per_task": EPISODES_PER_TASK,
        "assets_sha256": assets_digest(Path(get_libero_path("assets"))),
        "tasks": manifest_tasks(suites, registered),
    }


def manifest_tasks(suites: Mapping[str, list[str]], registered: Mapping[str, Mapping[str, Any]]) -> list[dict]:
    """Each task of each suite, as the environment registered under its name runs it.

    Isaac-GR00T registers the suites' environments by task name, libero_90 last, so a name two suites share runs the
    task file registered last; the BDDL's SHA-256 is that of the file the registered environment loads.
    """
    tasks = []
    for suite, names in suites.items():
        for index, name in enumerate(names):
            environment = registered[f"{ENVIRONMENT_PREFIX}{name}"]
            tasks.append({
                "suite": suite,
                "task": index,
                "name": name,
                "env_name": f"{ENVIRONMENT_PREFIX}{name}",
                "instruction": environment["task_description"],
                "bddl_sha256": _sha256(Path(environment["task_bddl_file"])),
                "seeds": [SEED_BASE + episode for episode in range(EPISODES_PER_TASK)],
            })
    return tasks


def assets_digest(folder: Path) -> str:
    """The SHA-256 of a folder's files: each file's path relative to the folder and its SHA-256, in sorted order."""
    digest = hashlib.sha256()
    for path in sorted(path for path in folder.rglob("*") if path.is_file()):
        digest.update(f"{path.relative_to(folder).as_posix()}\0{_sha256(path)}\n".encode())
    return digest.hexdigest()


def manifest_bytes(manifest: Mapping[str, Any]) -> bytes:
    """The manifest file's exact bytes; its SHA-256 is what a DevKit's hello must name."""
    return (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode()


def write_dataset(directory: Path, manifest: Mapping[str, Any], libero_licence: Path) -> None:
    """Write the accuracy dataset's files: the manifest and the licence of the installed LIBERO."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / MANIFEST).write_bytes(manifest_bytes(manifest))
    (directory / LICENSE).write_bytes(libero_licence.read_bytes())


def episodes(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every episode the protocol scores, in the manifest's order, with its seed."""
    return [
        {"suite": task["suite"], "task": task["task"], "episode": episode, "seed": seed}
        for task in manifest["tasks"]
        for episode, seed in enumerate(task["seeds"])
    ]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

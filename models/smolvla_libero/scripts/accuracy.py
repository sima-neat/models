"""Score how many LIBERO tasks SmolVLA completes in the simulator, with the policy on a DevKit.

See docs/local-accuracy-development.md for setup. The simulator runs on a GPU host inside LeRobot's evaluation loop and
asks this script for actions. The protocol is LeRobot's: 4 suites of 10 tasks with 10 episodes each, the first 10 of
each request's 50 actions executed. The noise follows from the episode's seed and the request's index, so the score
does not depend on how many simulators run at once.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from inference import SmolvlaLibero
from model_inputs import subset
from model_inputs.package import model_package, runtime_directory
from model_report import log
from model_report.accuracy import parse_accuracy_args, parse_mpks, save_accuracy_report
from utils.accuracy_helpers import hello, records_of

if TYPE_CHECKING:
    from model_inputs import closed_loop

DATASET, SPLIT, MANIFEST = "libero-lerobot", "lerobot", "manifest.json"
# LeRobot's names for the scene and the wrist camera, already turned by 180 degrees, and for the robot state.
CAMERAS = ("observation.images.image", "observation.images.image2")
STATE = "observation.state"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")

# The suite, the task and the number of an episode.
Episode = tuple[str, int, int]


def load_dataset(dataset_dir: Path, limit: int | None) -> tuple[list[Episode], int]:
    """Every task's episodes in the manifest's order, or the seeded sample of them."""
    manifest = json.loads((dataset_dir / MANIFEST).read_text(encoding="utf-8"))
    available = [
        (task["suite"], task["task"], episode)
        for task in manifest["tasks"]
        for episode in range(manifest["episodes_per_task"])
    ]
    return subset.sample(available, limit), len(available)


def request_inputs(request: closed_loop.Request) -> tuple[list[np.ndarray], np.ndarray, str, np.ndarray]:
    """The images, the state, the instruction and the noise of one request."""
    shape = SmolvlaLibero.ACTION_HORIZON, SmolvlaLibero.PADDED_VALUES
    noise = np.random.default_rng([request.episode["seed"], request.index]).standard_normal(shape, np.float32)
    return [request.arrays[name] for name in CAMERAS], request.arrays[STATE], request.text, noise


def predict(model: Any, episodes: list[Episode], dataset_dir: Path, finish: Any) -> None:
    """Answer the simulator host until it has run every episode. Each request depends on the actions before it."""
    from model_inputs import closed_loop

    def answer(request: closed_loop.Request) -> dict[str, np.ndarray]:
        images, state, instruction, noise = request_inputs(request)
        return {"actions": model.infer(images, state, instruction, noise=noise)}

    address, token = closed_loop.address_from_environment()
    closed_loop.answer_requests(address, token, hello(episodes, dataset_dir / MANIFEST), answer, finish)


def evaluate(records: list[dict[str, Any]]) -> dict[str, float]:
    """The share of episodes that succeeded, over all of them and per suite."""
    episodes = Counter(record["suite"] for record in records)
    successes = Counter(record["suite"] for record in records if record["success"])
    rates = {f"{suite}_success_rate": successes[suite] / episodes[suite] for suite in SUITES if episodes[suite]}
    return {"libero_success_rate": successes.total() / len(records), **rates}


def main(argv: list[str] | None = None) -> int:
    args = parse_accuracy_args(__doc__, argv)
    if args.dataset_id != DATASET:
        raise SystemExit(f"--dataset must name {DATASET}")

    mpks = parse_mpks(args.mpk, SmolvlaLibero.COMPONENTS)
    policy = runtime_directory(
        mpks["vision"], args.resources, component="vision", folder="policy", marker="tokenizer.json"
    )

    episodes, available = load_dataset(args.dataset_dir, args.limit)
    log(f"scoring {len(episodes)} of {available} episodes on the simulator host")
    started = time.monotonic()

    def finish(run: closed_loop.Run) -> dict[str, bytes]:
        records = records_of(episodes, run.records)
        save_accuracy_report(
            args.output,
            DATASET,
            evaluate(records),
            split=SPLIT,
            evaluated_samples=len(records),
            available_samples=available,
            details={"inference_seconds": round(time.monotonic() - started, 1), "simulator_host": run.host},
        )
        # The host keeps a copy beside its own records.
        return {"model-report.json": (args.output / "model-report.json").read_bytes()}

    # The policy is loaded before the port opens, so a host that connects finds it ready.
    with (
        model_package("smolvla_libero", mpks, {"policy": policy}) as model_package_dir,
        SmolvlaLibero(model_package_dir) as model,
    ):
        predict(model, episodes, args.dataset_dir, finish)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

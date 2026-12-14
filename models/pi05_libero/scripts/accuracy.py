"""Score how many LIBERO tasks π0.5 LIBERO completes in the simulator, driving the robot from the DevKit.

Usage: POLICY_HOST=<devkit-address> POLICY_PORT=<port> PYTHONPATH=tools \
    python accuracy.py --deployment <deployment folder> --dataset libero-lerobot=<extracted dataset> \
    --output <directory> [--limit <episodes>]

LIBERO runs on a GPU machine, the simulator host, inside LeRobot's own evaluation loop
(tools/simulator_hosts/lerobot_libero). The protocol is LeRobot's: four suites of 10 tasks with 10 episodes each,
episode e of a task starting from the task's fixed initial state e with seed 1000 + e, and ending at success or at
the suite's step cap. The dataset's manifest lists those 400 episodes; this script draws them with subset.sample,
loads the compiled policy, serves the host on POLICY_HOST:POLICY_PORT, and answers each of the host's requests. A
request holds the two camera images as LeRobot's environment produces them, turned by 180 degrees, the 8-value robot
state and the task instruction; the reply is the chunk of 50 actions in robot units, of which the host executes the
first 10, as LeRobot's evaluation of this checkpoint does. The flow-matching noise of each request is drawn here from
the episode's seed and the request's index in the episode, so the result does not depend on how many simulator copies
run, and the FP32 baseline uses the same noise. The host returns one record per episode, and the score is the share
of drawn episodes whose task succeeded, overall and per suite. The script writes model-report.json and
episodes.jsonl into --output and sends both to the host, which saves them with its own evidence.

`--feeding-proof <folder>` checks the inputs instead of running episodes: the folder holds requests and the FP32
policy's actions saved by fp32_baseline_accuracy.py --save-requests, and the script prints how closely the compiled
policy's actions follow them when fed as in a run, with the images not turned, and with the cameras swapped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from model_inputs import closed_loop, subset
from model_report import from_accuracy, log

DATASET = "libero-lerobot"
SPLIT = "lerobot"
MANIFEST = "manifest.json"
# The package's camera order: the agent view, then the wrist. The checkpoint takes LeRobot's LIBERO observation
# names as they are; its third, empty camera is filled inside the package.
CAMERAS = ("observation.images.image", "observation.images.image2")
STATE = "observation.state"
# The host executes the first 10 actions of each chunk, then asks again. The checkpoint's configuration says 50;
# LeRobot's π0.5 documentation evaluates and trains this checkpoint with n_action_steps 10.
ACTION_STEPS = 10
# The camera size of the LIBERO dataset the checkpoint was trained on, which the host renders.
IMAGE_SIZE = [256, 256]
# One chunk: 50 actions of 7 values; the noise covers the chunk at the model's padded action size of 32.
ACTION_SHAPE = (50, 7)
NOISE_SHAPE = (50, 32)
# Suites in the manifest's order; libero_10 is the long-horizon suite.
SUITE_METRICS = {
    "libero_spatial": "libero_spatial_success_rate",
    "libero_object": "libero_object_success_rate",
    "libero_goal": "libero_goal_success_rate",
    "libero_10": "libero_10_success_rate",
}
# The feeds the feeding proof compares: as a run feeds the policy, and the two mistakes it must tell apart.
FEEDS = ("as_run", "images_not_turned", "cameras_swapped")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--deployment", type=Path, required=True, help="the build's deployment folder")
    parser.add_argument("--dataset", help=f"{DATASET}=<extracted dataset>")
    parser.add_argument("--output", type=Path, help="directory for model-report.json and episodes.jsonl")
    parser.add_argument("--limit", type=int, help="score the seeded sample of this many episodes")
    parser.add_argument("--feeding-proof", type=Path, metavar="FOLDER",
                        help="compare with the FP32 actions saved by fp32_baseline_accuracy.py, then exit")
    args = parser.parse_args(argv)
    deployment = args.deployment.resolve(strict=True)
    if args.feeding_proof:
        print(json.dumps(feeding_proof(load_model(deployment), args.feeding_proof)))
        return 0
    if not args.dataset or not args.output:
        parser.error("--dataset and --output are required")
    dataset_id, separator, directory = args.dataset.partition("=")
    if dataset_id != DATASET or not separator:
        parser.error(f"--dataset must be {DATASET}=<directory>")
    manifest = (Path(directory) / MANIFEST).read_bytes()
    address, token = closed_loop.address_from_environment()

    available = episodes(json.loads(manifest))
    drawn = subset.sample(available, args.limit)
    model = load_model(deployment)  # before the port opens, so that a port that answers means a ready policy
    log(f"scoring {len(drawn)} of {len(available)} episodes on the simulator host")
    started = time.monotonic()
    closed_loop.answer_requests(address, token, hello(drawn, manifest), lambda request: answer(model, request),
                                lambda run: write_report(run, drawn, len(available), args.output, started))
    return 0


def write_report(run: closed_loop.Run, drawn: list[tuple[str, int, int]], available: int, output: Path,
                 started: float) -> dict[str, bytes]:
    """Write model-report.json and episodes.jsonl from the host's records into `output`, and return both files by
    name for the host.

    Raises:
        SystemExit: a drawn episode has no result.
    """
    records = drawn_records(drawn, run.records)
    output.mkdir(parents=True, exist_ok=True)
    episodes_file = output / "episodes.jsonl"
    episodes_file.write_text("".join(json.dumps(record) + "\n" for record in records))
    metrics = success_rates(records)
    report = from_accuracy({
        DATASET: {
            "metrics": metrics,
            "split": SPLIT,
            "evaluated_samples": len(records),
            "available_samples": available,
            "details": {
                "inference_seconds": round(time.monotonic() - started, 1),
                "successes": sum(record["success"] for record in records),
                "attempts_above_one": sum(record["attempts"] > 1 for record in records),
                "devkit": run.devkit,
                "simulator_host": {name: run.host.get(name) for name in ("host", "copies", "versions")},
            },
        },
    })
    report_file = report.save(output)
    print(json.dumps({name: round(value, 4) for name, value in metrics.items()}))
    return {path.name: path.read_bytes() for path in (report_file, episodes_file)}


def episodes(manifest: dict[str, Any]) -> list[tuple[str, int, int]]:
    """Every episode the protocol scores, as (suite, task, episode), in the manifest's order."""
    return [(task["suite"], task["task"], episode)
            for task in manifest["tasks"] for episode in range(manifest["episodes_per_task"])]


def hello(drawn: list[tuple[str, int, int]], manifest: bytes) -> dict[str, Any]:
    """What the host needs to run the drawn episodes for this policy."""
    return {
        "benchmark": "libero",
        "episodes": [list(key) for key in drawn],
        "action_steps": ACTION_STEPS,
        "image_size": IMAGE_SIZE,
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
    }


def load_model(deployment: Path) -> Any:
    import pyneat

    return pyneat.VisionLanguageActionModel(str(deployment))


def answer(model: Any, request: closed_loop.Request) -> dict[str, np.ndarray]:
    """The chunk of actions for one request, in robot units, fed with the noise of its episode and index."""
    images = [request.arrays[name] for name in CAMERAS]
    noise = request_noise(request.episode["seed"], request.index)
    return {"actions": act(model, images, request.arrays[STATE], request.text, noise)}


def request_noise(seed: int, index: int) -> np.ndarray:
    """The flow-matching noise of an episode's index-th request: the same for any number of simulator copies."""
    return np.random.default_rng([seed, index]).standard_normal(NOISE_SHAPE).astype(np.float32)


def act(model: Any, images: list[np.ndarray], state: np.ndarray, instruction: str, noise: np.ndarray) -> np.ndarray:
    import pyneat

    request = pyneat.ActionRequest()
    # The runtime exports the arrays through DLPack, which needs writable memory.
    request.images = [np.array(image, dtype=np.uint8, copy=True) for image in images]
    request.state = [np.array(state, dtype=np.float32, copy=True)]
    request.instruction = instruction
    request.noise = [np.array(noise, dtype=np.float32, copy=True)]
    actions = model.run(request).actions[0].to_numpy().astype(np.float32)
    if actions.shape != ACTION_SHAPE:
        raise ValueError(f"actions of shape {actions.shape}: expected {ACTION_SHAPE}")
    if not np.isfinite(actions).all():
        raise ValueError("actions hold a value that is not finite")
    return actions


def drawn_records(drawn: list[tuple[str, int, int]], records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The host's record of each drawn episode, in the drawn order.

    Raises:
        SystemExit: a drawn episode has no record or no result, so the score would cover fewer episodes.
    """
    by_key = {(record["suite"], record["task"], record["episode"]): record for record in records}
    missing = [key for key in drawn if by_key.get(key, {}).get("success") is None]
    if missing:
        reasons = [by_key.get(key, {}).get("error") or "no record" for key in missing]
        raise SystemExit(f"{len(missing)} of {len(drawn)} episodes have no result: "
                         + "; ".join(f"{key}: {reason}" for key, reason in list(zip(missing, reasons))[:10]))
    return [by_key[key] for key in drawn]


def success_rates(records: list[dict[str, Any]]) -> dict[str, float]:
    """The share of episodes that succeeded, over all and per suite that the records hold."""
    episodes_per_suite = Counter(record["suite"] for record in records)
    successes_per_suite = Counter(record["suite"] for record in records if record["success"])
    metrics = {"libero_success_rate": sum(successes_per_suite.values()) / len(records)}
    for suite, metric in SUITE_METRICS.items():
        if episodes_per_suite[suite]:
            metrics[metric] = successes_per_suite[suite] / episodes_per_suite[suite]
    return metrics


def feeding_proof(model: Any, folder: Path) -> dict[str, dict[str, float]]:
    """How closely the compiled policy's actions follow the FP32 policy's on the same saved requests, per feed.

    Fed as in a run, the cosine of each 50 x 7 chunk is near 1; with the images not turned or the cameras swapped
    it must be clearly lower, or a wrong feed would show only as a lower success rate. Each feed reports the median,
    mean and minimum cosine and the share of requests at or above 0.999. A correct feed has a median near 1 and most
    requests at or above 0.999, while the wrong feeds are far below. A few low requests are expected even when fed
    right: where the gripper closes or opens a few steps apart from the FP32 chunk's, the cosine is about 0.96.
    """
    saved = sorted(folder.glob("*.npz"))
    if not saved:
        raise SystemExit(f"{folder} holds no saved requests: expected fp32_baseline_accuracy.py --save-requests")
    cosines: dict[str, list[float]] = {feed: [] for feed in FEEDS}
    for path in saved:
        with np.load(path) as request:
            images = [request[name] for name in CAMERAS]
            reference = request["actions"].reshape(-1)
            for feed in FEEDS:
                actions = act(model, fed_images(images, feed), request[STATE], str(request["text"]), request["noise"])
                cosines[feed].append(_cosine(actions.reshape(-1), reference))
    return {feed: {"median": round(float(np.median(values)), 5), "mean": round(float(np.mean(values)), 5),
                   "min": round(float(np.min(values)), 5),
                   "share_at_least_0.999": round(float(np.mean(np.asarray(values) >= 0.999)), 4)}
            for feed, values in cosines.items()}


def fed_images(images: list[np.ndarray], feed: str) -> list[np.ndarray]:
    if feed == "images_not_turned":
        return [np.rot90(image, 2) for image in images]  # undoes LeRobot's 180-degree turn
    if feed == "cameras_swapped":
        return images[::-1]
    return images


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right)))


if __name__ == "__main__":
    raise SystemExit(main())

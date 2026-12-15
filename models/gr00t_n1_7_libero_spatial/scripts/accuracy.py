"""Score how many LIBERO Spatial tasks GR00T N1.7 LIBERO Spatial completes in the simulator, driving the robot from
the DevKit.

Usage: POLICY_HOST=<devkit-address> POLICY_PORT=<port> PYTHONPATH=tools \
    python accuracy.py --deployment <deployment folder> --dataset libero-gr00t=<extracted dataset> \
    --output <directory> [--limit <episodes>]

LIBERO runs on a GPU machine, the simulator host, inside Isaac-GR00T's own evaluation loop
(tools/simulator_hosts/gr00t_libero), as NVIDIA evaluates its GR00T LIBERO checkpoints: the robot's objects placed at
random by each episode's seed, at most 720 steps, ending at success. The dataset's manifest lists 20 seeded episodes
for each task of four suites; this checkpoint was fine-tuned on libero_spatial, so this script scores that suite's
200 episodes, draws them with subset.sample, loads the compiled policy, serves the host on POLICY_HOST:POLICY_PORT, and
answers each of the host's requests. A request holds the two camera images as NVIDIA's environment renders them, turned
by 180 degrees, the robot state's seven named values (8 numbers) and the task instruction; the reply is the chunk of 16
actions in robot units, of which the host executes the first 8, as NVIDIA's evaluation does. The flow-matching noise of
each request is drawn here from the episode's seed and the request's index in the episode, so the result does not depend
on how many simulator copies run, and the FP32 baseline uses the same noise. The host returns one record per episode,
and the score is the share of drawn episodes whose task succeeded. The script writes model-report.json and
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
from pathlib import Path
from typing import Any

import numpy as np
from model_inputs import closed_loop, subset
from model_report import from_accuracy, log

# The LIBERO suite this checkpoint was fine-tuned on, and the only one it is scored on.
SUITE = "libero_spatial"
DATASET = "libero-gr00t"
SPLIT = "gr00t"
MANIFEST = "manifest.json"
# The host's names for the two cameras, in the package's order: the agent view, then the wrist camera.
CAMERAS = ("video.image", "video.wrist_image")
# The host's names for the robot state, in the package's order of its 8 values: the end effector's position and its
# orientation as an axis-angle vector, then the two gripper finger positions.
STATES = ("state.x", "state.y", "state.z", "state.roll", "state.pitch", "state.yaw", "state.gripper")
# NVIDIA's evaluation of these checkpoints executes the first 8 actions of each chunk of 16, then asks again.
ACTION_STEPS = 8
ACTION_HORIZON = 16
# The camera size of NVIDIA's LIBERO environment, which the host renders.
IMAGE_SIZE = [256, 256]
# One chunk: 16 actions of 7 values; the noise covers the action head's horizon of 40 at its padded action size of
# 132, from the checkpoint's config.json.
ACTION_SHAPE = (ACTION_HORIZON, 7)
NOISE_SHAPE = (40, 132)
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
    """Every episode of the suite the protocol scores, as (suite, task, episode), in the manifest's order."""
    return [(task["suite"], task["task"], episode)
            for task in manifest["tasks"] if task["suite"] == SUITE for episode in range(len(task["seeds"]))]


def hello(drawn: list[tuple[str, int, int]], manifest: bytes) -> dict[str, Any]:
    """What the host needs to run the drawn episodes for this policy."""
    return {
        "benchmark": "libero",
        "episodes": [list(key) for key in drawn],
        "action_steps": ACTION_STEPS,
        "action_horizon": ACTION_HORIZON,
        "image_size": IMAGE_SIZE,
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
    }


def load_model(deployment: Path) -> Any:
    import pyneat

    return pyneat.VisionLanguageActionModel(str(deployment))


def answer(model: Any, request: closed_loop.Request) -> dict[str, np.ndarray]:
    """The chunk of actions for one request, in robot units, fed with the noise of its episode and index."""
    noise = request_noise(request.episode["seed"], request.index)
    return {"actions": act(model, *request_inputs(request.arrays), request.text, noise)}


def request_inputs(arrays: dict[str, np.ndarray]) -> tuple[list[np.ndarray], np.ndarray]:
    """The package's camera images and 8-value state from the host's named arrays."""
    images = [arrays[name] for name in CAMERAS]
    state = np.concatenate([np.asarray(arrays[name], dtype=np.float32).reshape(-1) for name in STATES])
    if state.shape != (8,):
        raise ValueError(f"a state of {state.shape[0]} values: expected 8")
    return images, state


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
    """The share of episodes that succeeded: LIBERO's required metric and the suite's, the same episodes."""
    rate = sum(bool(record["success"]) for record in records) / len(records)
    return {"libero_success_rate": rate, f"{SUITE}_success_rate": rate}


def feeding_proof(model: Any, folder: Path) -> dict[str, dict[str, float]]:
    """How closely the compiled policy's actions follow the FP32 policy's on the same saved requests, per feed.

    Fed as in a run, the cosine of each 16 x 7 chunk is near 1; with the images not turned or the cameras swapped
    it must be clearly lower, or a wrong feed would show only as a lower success rate. Each feed reports the median,
    mean and minimum cosine and the share of requests at or above 0.999. A few low requests are expected even when
    fed right: where the gripper closes or opens a few steps apart from the FP32 chunk's.
    """
    saved = sorted(folder.glob("*.npz"))
    if not saved:
        raise SystemExit(f"{folder} holds no saved requests: expected fp32_baseline_accuracy.py --save-requests")
    cosines: dict[str, list[float]] = {feed: [] for feed in FEEDS}
    for path in saved:
        with np.load(path) as request:
            images, state = request_inputs({name: request[name] for name in (*CAMERAS, *STATES)})
            reference = request["actions"].reshape(-1)
            for feed in FEEDS:
                actions = act(model, fed_images(images, feed), state, str(request["text"]), request["noise"])
                cosines[feed].append(_cosine(actions.reshape(-1), reference))
    return {feed: {"median": round(float(np.median(values)), 5), "mean": round(float(np.mean(values)), 5),
                   "min": round(float(np.min(values)), 5),
                   "share_at_least_0.999": round(float(np.mean(np.asarray(values) >= 0.999)), 4)}
            for feed, values in cosines.items()}


def fed_images(images: list[np.ndarray], feed: str) -> list[np.ndarray]:
    if feed == "images_not_turned":
        return [np.rot90(image, 2) for image in images]  # undoes the environment's 180-degree turn
    if feed == "cameras_swapped":
        return images[::-1]
    return images


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right)))


if __name__ == "__main__":
    raise SystemExit(main())

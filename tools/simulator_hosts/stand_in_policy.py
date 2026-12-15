"""Take the DevKit's place in a closed-loop accuracy run without a model, to test a simulator host and its link.

It speaks the protocol of model_inputs.closed_loop as a model's accuracy.py does: it serves on POLICY_HOST:POLICY_PORT,
draws the episodes from the dataset's episode manifest with the same seeded --limit sample, sends the hello a policy
sends, and answers every request with zero actions of the policy's shape. The robot then stays still, so the episodes
run to their step caps and fail; the run tests the machines, the connection and the host's evaluation loop, not a
policy. At the end it writes stand-in-report.json and episodes.jsonl into --output and sends both to the host, which
saves them under devkit/ in its own output folder, as for a model. It needs only the Python standard library and
NumPy, with tools/ on PYTHONPATH:

    POLICY_HOST=<devkit-address> POLICY_PORT=<port> PYTHONPATH=tools python3 -m simulator_hosts.stand_in_policy \\
        --dataset <extracted dataset> --output <directory> [--limit <episodes>]

The defaults are SmolVLA LIBERO's: chunks of 50 actions of 7 values, of which the host executes the first 10. A
manifest that states the chunk itself, as the Isaac-GR00T LIBERO host's does with action_steps 8 and action_horizon 16,
sets the hello's values; pass --action-shape 16 7 there. --action-steps or --action-shape that contradict the manifest
stop the stand-in before it listens. SIMULATOR_HOST_TOKEN, when set, must match the host's. It exits 0 once the host
has the report.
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

MANIFEST = "manifest.json"
# The actions the host executes from each chunk when the manifest does not say: SmolVLA LIBERO's.
ACTION_STEPS = 10


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True, help="the extracted dataset with the episode manifest")
    parser.add_argument("--output", type=Path, required=True, help="directory for stand-in-report.json")
    parser.add_argument("--limit", type=int, help="run the seeded sample of this many episodes")
    parser.add_argument("--action-shape", type=int, nargs=2, default=[50, 7], metavar=("ACTIONS", "VALUES"),
                        help="the shape of one chunk of actions")
    parser.add_argument("--action-steps", type=int,
                        help=f"actions the host executes from each chunk; default: the manifest's, else {ACTION_STEPS}")
    args = parser.parse_args(argv)
    manifest = (args.dataset / MANIFEST).read_bytes()
    stated = json.loads(manifest)
    if args.action_steps is not None and stated.get("action_steps", args.action_steps) != args.action_steps:
        parser.error(f"--action-steps {args.action_steps}: the manifest's host executes {stated['action_steps']}")
    if stated.get("action_horizon", args.action_shape[0]) != args.action_shape[0]:
        parser.error(f"--action-shape {args.action_shape[0]} {args.action_shape[1]}: the manifest's chunk has "
                     f"{stated['action_horizon']} actions")
    action_steps = stated.get("action_steps", args.action_steps or ACTION_STEPS)
    address, token = closed_loop.address_from_environment()

    available = episodes(json.loads(manifest))
    drawn = subset.sample(available, args.limit)
    actions = np.zeros(args.action_shape, np.float32)
    shapes: dict[str, list[Any]] = {}

    def answer(request: closed_loop.Request) -> dict[str, np.ndarray]:
        shapes.update({name: [array.dtype.name, list(array.shape)] for name, array in request.arrays.items()})
        return {"actions": actions}

    started = time.monotonic()
    closed_loop.answer_requests(address, token, hello(drawn, manifest, action_steps), answer,
                                lambda run: write_report(run, len(available), shapes, args.output, started))
    return 0


def episodes(manifest: dict[str, Any]) -> list[tuple[str, int, int]]:
    """Every episode of the manifest, as (suite, task, episode), in its order, as a LIBERO accuracy.py lists them."""
    return [(task["suite"], task["task"], episode)
            for task in manifest["tasks"] for episode in range(manifest["episodes_per_task"])]


def hello(drawn: list[tuple[str, int, int]], manifest: bytes, action_steps: int) -> dict[str, Any]:
    """The hello a policy sends: the manifest's benchmark and render size, its SHA-256, and the drawn episodes.

    The chunk's action_steps and action_horizon are the manifest's where it states them; action_horizon is sent only
    then, and action_steps is `action_steps` otherwise.
    """
    content = json.loads(manifest)
    chunk = {"action_steps": content.get("action_steps", action_steps)}
    if "action_horizon" in content:
        chunk["action_horizon"] = content["action_horizon"]
    return {"benchmark": content["benchmark"], "episodes": [list(key) for key in drawn], **chunk,
            "image_size": content["image_size"], "manifest_sha256": hashlib.sha256(manifest).hexdigest()}


def write_report(run: closed_loop.Run, available: int, shapes: dict[str, list[Any]], output: Path,
                 started: float) -> dict[str, bytes]:
    """Write what the run shows about the machines and the link, and return the files for the host."""
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "episodes": len(run.records),
        "available_episodes": available,
        "with_result": sum(record.get("success") is not None for record in run.records),
        "seconds": round(time.monotonic() - started, 1),
        "request_arrays": shapes,
        "devkit": run.devkit,
        "simulator_host": {name: run.host.get(name) for name in ("host", "copies", "versions")},
    }
    files = {"stand-in-report.json": (json.dumps(report, indent=1) + "\n").encode(),
             "episodes.jsonl": "".join(json.dumps(record) + "\n" for record in run.records).encode()}
    for name, data in files.items():
        (output / name).write_bytes(data)
    print(json.dumps({name: report[name] for name in ("episodes", "with_result", "seconds")}))
    return files


if __name__ == "__main__":
    raise SystemExit(main())

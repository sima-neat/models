"""Serve one closed-loop LIBERO accuracy run, in LeRobot's evaluation loop, for the policy on one DevKit.

Run it on a machine with an NVIDIA GPU, from a clone of this repository after setup.sh beside this file, or in a
container image that holds the same pinned installation, with the clone mounted read-only:

    POLICY_HOST=<devkit-address> POLICY_PORT=<port> PYTHONPATH=<repository>/tools \\
        python -m simulator_hosts.lerobot_libero.serve --copies <copies> --output <directory>

It checks the installed packages against constraints.txt, connects to the DevKit's accuracy script at
POLICY_HOST:POLICY_PORT, again until the port answers, runs the drawn episodes in several simulator copies, sends the
records to the DevKit, saves the report the DevKit answers with under devkit/ in the output folder beside
episodes.jsonl and summary.json, and exits: 0 when every episode has a result and the report arrived; 2 when this
host's installation differs from constraints.txt or POLICY_HOST and POLICY_PORT are not set; 3 when no DevKit run
started within --first-wait, the DevKit's hello was rejected, for example for another token or manifest, the DevKit
was lost, or no report arrived; and 4 when an episode still failed after its second attempt or every copy exited.
SIMULATOR_HOST_TOKEN, when set, must match the DevKit's. `--write-manifest <directory>` writes the files of the
accuracy dataset, the episode manifest and LIBERO's licence, from this installation, and exits.
"""

from __future__ import annotations

import argparse
import hashlib
import socket
import subprocess
import sys
import threading
from importlib import metadata
from pathlib import Path
from typing import Any

from model_inputs.closed_loop import address_from_environment

from simulator_hosts.broker import EXIT_INSTALL, Broker, Plan, Rejected, run_copy
from simulator_hosts.installation import installed_mismatches, installed_version, physical_cores, pins
from simulator_hosts.lerobot_libero import manifest as libero_manifest

CONSTRAINTS = Path(__file__).with_name("constraints.txt")
# A wall-clock budget per control step for the episode limit: a step takes about 0.1 s, simulation plus its share of
# waiting for the DevKit behind the other copies, so an episode slower than 2 s a step, ten times the slowest seen,
# is a copy hung inside the simulator. The longest LIBERO suite's cap of 520 steps gives about 17 minutes.
SLOW_STEP_S = 2.0
# One DevKit answers a SmolVLA request in about 130 ms and eight copies keep it about 85 % busy, so more copies
# only lengthen the DevKit's queue. Each copy needs about one physical core.
MAX_COPIES = 8


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, help="folder for episodes.jsonl and summary.json")
    parser.add_argument("--copies", type=int, default=min(MAX_COPIES, physical_cores()),
                        help=f"simulator copies; default: the physical cores, at most {MAX_COPIES}")
    parser.add_argument("--first-wait", type=float, default=1800.0, help="seconds to wait for the DevKit's run")
    parser.add_argument("--rejoin-wait", type=float, default=60.0,
                        help="seconds to connect to the DevKit again after a dropped connection")
    parser.add_argument("--write-manifest", type=Path, metavar="DIRECTORY",
                        help="write the episode manifest of this installation and exit")
    parser.add_argument("--copy", type=int, help=argparse.SUPPRESS)  # one simulator copy, started by serve
    args = parser.parse_args(argv)
    if args.copy:
        from simulator_hosts.lerobot_libero.simulation import run_unit

        run_copy(args.copy, run_unit)
        return 0

    pinned = pins(CONSTRAINTS.read_text())
    mismatches = installed_mismatches(pinned, installed_version) + cv2_mismatch(pinned, _imported_cv2_version())
    if mismatches:
        print("the installation differs from constraints.txt; run setup.sh of this commit:\n  " +
              "\n  ".join(mismatches), file=sys.stderr)
        return EXIT_INSTALL
    from lerobot.sim.integrations.libero import TASK_SUITE_MAX_STEPS

    manifest = libero_manifest.build_manifest(TASK_SUITE_MAX_STEPS)
    if args.write_manifest:
        libero_manifest.write_dataset(args.write_manifest, manifest)
        print(f"wrote {libero_manifest.MANIFEST} and {libero_manifest.LICENSE} into {args.write_manifest}")
        return 0
    if not args.output:
        parser.error("--output is required to serve a run")
    if args.copies < 1:
        parser.error(f"--copies {args.copies}: expected at least 1")
    try:
        address, token = address_from_environment()
    except SystemExit as error:
        print(error, file=sys.stderr)
        return EXIT_INSTALL
    return serve(args, address, token, manifest)


def serve(args: argparse.Namespace, address: tuple[str, int], token: str, manifest: dict[str, Any]) -> int:
    copy_listener = socket.create_server(("127.0.0.1", 0))
    accept = {"benchmark": "libero", "host": "lerobot_libero", "copies": args.copies,
              "versions": {name: metadata.version(name) for name in ("lerobot", "hf_libero", "mujoco", "robosuite")}}
    broker = Broker(token, lambda hello: check_hello(manifest, hello), accept, args.output,
                    first_wait_s=args.first_wait, rejoin_wait_s=args.rejoin_wait)
    threading.Thread(target=broker.connect_devkit, args=(address,), daemon=True).start()
    threading.Thread(target=broker.serve_copies, args=(copy_listener,), daemon=True).start()
    args.output.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "simulator_hosts.lerobot_libero.serve", "--copy",
               str(copy_listener.getsockname()[1])]
    copies = [
        subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        for log in (open(args.output / f"copy-{index}.log", "w") for index in range(1, args.copies + 1))
    ]
    print(f"connecting to the DevKit with {args.copies} simulator copies", flush=True)
    try:
        return broker.run()
    finally:
        for copy in copies:
            copy.terminate()


def check_hello(manifest: dict[str, Any], hello: dict[str, Any]) -> Plan:
    """The units a DevKit's hello asks for: each task's drawn episodes, longest suites first so copies end together.

    Raises:
        Rejected: the hello names another benchmark, another manifest, an unknown or repeated episode, or settings
            outside what LeRobot's LIBERO environment takes.
    """
    if hello.get("benchmark") != "libero":
        raise Rejected(f"benchmark {hello.get('benchmark')!r}: this host runs libero")
    expected = hashlib.sha256(libero_manifest.manifest_bytes(manifest)).hexdigest()
    if hello.get("manifest_sha256") != expected:
        raise Rejected(f"manifest sha256 {hello.get('manifest_sha256')!r} differs from this host's LIBERO and "
                       f"LeRobot, {expected}: run setup.sh of the commit that pins the dataset")
    action_steps, image_size = hello.get("action_steps"), manifest["image_size"]
    if not isinstance(action_steps, int) or isinstance(action_steps, bool) or action_steps < 1:
        raise Rejected(f"action_steps {action_steps!r}: expected a positive integer")
    if "image_size" in hello and hello["image_size"] != image_size:
        raise Rejected(f"image_size {hello['image_size']!r}: the manifest renders the cameras at {image_size}")
    known = {(episode["suite"], episode["task"], episode["episode"]): episode
             for episode in libero_manifest.episodes(manifest)}
    entries = hello.get("episodes")
    if not isinstance(entries, list) or not all(_is_episode_key(entry) for entry in entries):
        raise Rejected("episodes must be a list of [suite, task, episode] with a text suite and integer indices")
    drawn = [tuple(key) for key in entries]
    unknown = [key for key in drawn if key not in known]
    if not drawn or unknown or len(set(drawn)) != len(drawn):
        raise Rejected(f"episodes must be distinct [suite, task, episode] of the manifest; unknown: {unknown[:3]}")
    units: dict[tuple, list[dict[str, Any]]] = {}
    for key in drawn:
        episode = known[key]
        units.setdefault(key[:2], []).append({name: episode[name] for name in ("suite", "task", "episode", "seed")})
    order = sorted(units, key=lambda task: -known[(*task, 0)]["max_steps"])
    longest = max(known[(*task, 0)]["max_steps"] for task in units)
    return Plan(units=[units[task] for task in order],
                settings={"action_steps": action_steps, "image_size": image_size},
                episode_limit_s=longest * SLOW_STEP_S)


def _is_episode_key(entry: Any) -> bool:
    return (isinstance(entry, list) and len(entry) == 3 and isinstance(entry[0], str)
            and all(isinstance(index, int) and not isinstance(index, bool) for index in entry[1:]))


def cv2_mismatch(pinned: dict[str, str], imported: str | None) -> list[str]:
    """The cv2 that imports, when it is not opencv-python's pinned release.

    The pins hold two distributions of the same cv2 module, because LeRobot requires opencv-python-headless below
    4.14 while robosuite and LIBERO require opencv-python. Both install into one cv2 folder, so which one imports
    depends on the order pip installed them; the host checks the module itself.
    """
    expected = ".".join(pinned["opencv-python"].split(".")[:3])
    return [] if imported == expected else [f"cv2: imports {imported or 'nothing'}, pinned opencv-python {expected}"]


def _imported_cv2_version() -> str | None:
    try:
        import cv2
    except ImportError:
        return None
    return str(cv2.__version__)


if __name__ == "__main__":
    raise SystemExit(main())

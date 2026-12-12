"""Serve one closed-loop LIBERO accuracy run, in LeRobot's evaluation loop, for the policy on one DevKit.

Run it from a clone of this repository on a machine with an NVIDIA GPU, prepared by setup.sh beside this file:

    SIMULATOR_HOST_TOKEN=<token> PYTHONPATH=tools python -m simulator_hosts.lerobot_libero.serve \\
        --listen 0.0.0.0:<port> --output <directory>

It checks the installed packages against constraints.txt, prints `listening <port>`, waits for the DevKit's
accuracy script to dial in, runs the drawn episodes in several simulator copies, sends the records to the DevKit,
writes episodes.jsonl and summary.json into the output folder, and exits: 0 when every episode has a result; 2 when
this host's installation differs from constraints.txt or its token is not set; 3 when no DevKit run was accepted
within --first-wait, which includes a DevKit rejected for another token or manifest, or when the DevKit was lost;
and 4 when an episode still failed after its second attempt or every copy exited. No CI workflow starts a host
yet: the run is manual until the infrastructure wiring exists. `--write-manifest <directory>` writes the files of
the accuracy dataset, the episode manifest and LIBERO's licence, from this installation, and exits.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import socket
import subprocess
import sys
import threading
from importlib import metadata
from pathlib import Path
from typing import Any

from model_inputs.closed_loop import TOKEN_VARIABLE
from packaging.version import InvalidVersion, Version

from simulator_hosts.broker import EXIT_INSTALL, Broker, Plan, Rejected, run_copy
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
    parser.add_argument("--listen", help="<address>:<port> the DevKit dials, such as 0.0.0.0:47333")
    parser.add_argument("--output", type=Path, help="folder for episodes.jsonl and summary.json")
    parser.add_argument("--copies", type=int, default=min(MAX_COPIES, physical_cores()),
                        help=f"simulator copies; default: the physical cores, at most {MAX_COPIES}")
    parser.add_argument("--first-wait", type=float, default=1800.0, help="seconds to wait for the DevKit")
    parser.add_argument("--rejoin-wait", type=float, default=60.0, help="seconds a dropped DevKit has to dial again")
    parser.add_argument("--write-manifest", type=Path, metavar="DIRECTORY",
                        help="write the episode manifest of this installation and exit")
    parser.add_argument("--copy", type=int, help=argparse.SUPPRESS)  # one simulator copy, started by serve
    args = parser.parse_args(argv)
    if args.copy:
        from simulator_hosts.lerobot_libero.simulation import run_unit

        run_copy(args.copy, run_unit)
        return 0

    pins = _pins(CONSTRAINTS.read_text())
    mismatches = installed_mismatches(pins, _installed_version) + cv2_mismatch(pins, _imported_cv2_version())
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
    if not args.listen or not args.output:
        parser.error("--listen and --output are required to serve a run")
    if args.copies < 1:
        parser.error(f"--copies {args.copies}: expected at least 1")
    token = os.environ.get(TOKEN_VARIABLE, "")
    if not token:
        print(f"{TOKEN_VARIABLE} is not set: expected the token the DevKit will send", file=sys.stderr)
        return EXIT_INSTALL
    return serve(args, token, manifest)


def serve(args: argparse.Namespace, token: str, manifest: dict[str, Any]) -> int:
    address, _, port = args.listen.rpartition(":")
    devkit_listener = socket.create_server((address.strip("[]"), int(port)))
    copy_listener = socket.create_server(("127.0.0.1", 0))
    accept = {"benchmark": "libero", "host": "lerobot_libero", "copies": args.copies,
              "versions": {name: metadata.version(name) for name in ("lerobot", "hf_libero", "mujoco", "robosuite")}}
    broker = Broker(token, lambda hello: check_hello(manifest, hello), accept, args.output,
                    first_wait_s=args.first_wait, rejoin_wait_s=args.rejoin_wait)
    threading.Thread(target=broker.serve_devkit, args=(devkit_listener,), daemon=True).start()
    threading.Thread(target=broker.serve_copies, args=(copy_listener,), daemon=True).start()
    args.output.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "simulator_hosts.lerobot_libero.serve", "--copy",
               str(copy_listener.getsockname()[1])]
    copies = [
        subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        for log in (open(args.output / f"copy-{index}.log", "w") for index in range(1, args.copies + 1))
    ]
    print(f"listening {devkit_listener.getsockname()[1]}", flush=True)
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


def installed_mismatches(pins: dict[str, str], installed_version) -> list[str]:
    """Each pinned package whose installed version differs, ignoring a local label such as +cpu.

    Versions compare as pip compares them: a package may record 0.1.1-2209072238 for the pinned 0.1.1.post2209072238.
    """
    mismatches = []
    for name, version in pins.items():
        installed = installed_version(name)
        if installed is None or _public(installed) != _public(version):
            mismatches.append(f"{name}: installed {installed or 'nothing'}, pinned {version}")
    return mismatches


def _public(version: str) -> str:
    try:
        return Version(version).public
    except InvalidVersion:
        return version.split("+")[0]


def physical_cores() -> int:
    """The machine's physical cores, counting each group of hyperthreads once."""
    groups = {path.read_text().strip()
              for path in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/topology/core_cpus_list")}
    return len(groups) or os.cpu_count() or 1


def _pins(constraints: str) -> dict[str, str]:
    pins = {}
    for line in constraints.splitlines():
        if line.strip() and not line.startswith("#"):
            name, version = line.split("==")
            pins[_normalized(name)] = version.strip()
    return pins


def cv2_mismatch(pins: dict[str, str], imported: str | None) -> list[str]:
    """The cv2 that imports, when it is not opencv-python's pinned release.

    The pins hold two distributions of the same cv2 module, because LeRobot requires opencv-python-headless below
    4.14 while robosuite and LIBERO require opencv-python. Both install into one cv2 folder, so which one imports
    depends on the order pip installed them; the host checks the module itself.
    """
    expected = ".".join(pins["opencv-python"].split(".")[:3])
    return [] if imported == expected else [f"cv2: imports {imported or 'nothing'}, pinned opencv-python {expected}"]


def _imported_cv2_version() -> str | None:
    try:
        import cv2
    except ImportError:
        return None
    return str(cv2.__version__)


def _installed_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _normalized(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


if __name__ == "__main__":
    raise SystemExit(main())

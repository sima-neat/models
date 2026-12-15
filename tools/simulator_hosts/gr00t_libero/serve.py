"""Serve one closed-loop LIBERO accuracy run, in Isaac-GR00T's evaluation loop, for the policy on one DevKit.

Run it on a machine with an NVIDIA GPU, from a clone of this repository after setup.sh beside this file, or in a
container image that holds the same pinned installation, with the clone mounted read-only:

    . <install-directory>/env.sh
    POLICY_HOST=<devkit-address> POLICY_PORT=<port> PYTHONPATH=<repository>/tools \\
        python -m simulator_hosts.gr00t_libero.serve --copies <copies> --output <directory>

It checks the installation, the Isaac-GR00T and LIBERO commits and the packages of installed.txt, connects to the
DevKit's accuracy script at POLICY_HOST:POLICY_PORT, again until the port answers, runs the drawn episodes in several
simulator copies, sends the records to the DevKit, saves the report the DevKit answers with under devkit/ in the
output folder beside episodes.jsonl, summary.json and one video per episode, and exits: 0 when every episode has a
result and the report arrived; 2 when this host's installation differs from what setup.sh of this commit installs or
POLICY_HOST and POLICY_PORT are not set; 3 when no DevKit run started within --first-wait, the DevKit's hello was
rejected, for example for another token or manifest, the DevKit was lost, or no report arrived; and 4 when an episode
still failed after its second attempt or every copy exited. SIMULATOR_HOST_TOKEN, when set, must match the DevKit's.
`--write-manifest <directory>` writes the files of the accuracy dataset, the episode manifest and LIBERO's licence,
from this installation, and exits.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import re
import shutil
import socket
import subprocess
import sys
import threading
from importlib import metadata
from pathlib import Path
from typing import Any

from model_inputs.closed_loop import address_from_environment

from simulator_hosts.broker import EXIT_INSTALL, Broker, Plan, Rejected, run_copy
from simulator_hosts.gr00t_libero import manifest as gr00t_manifest
from simulator_hosts.installation import installed_mismatches, installed_version, physical_cores, pins

# Every package of the simulator's environment, verified to run the evaluation; setup.sh installs exactly these and
# serve.py refuses to start when one differs.
INSTALLED = Path(__file__).with_name("installed.txt")
# Isaac-GR00T's commit whose evaluation loop and LIBERO environments the host runs, and its LIBERO submodule's;
# setup.sh clones the same two. The host checks the checkouts gr00t and libero import from, wherever they are: LIBERO
# as Isaac-GR00T's submodule or as a separate checkout.
ISAAC_GR00T_COMMIT = "83485ee431d67abd90f3d7032e917df368bef05f"
LIBERO_COMMIT = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
# A wall-clock budget per environment step for the episode limit: a step takes 30 to 40 ms on one core, plus its
# share of waiting for the DevKit behind the other copies, and each episode first builds its environment in about
# 5 s. An episode slower than 2 s a step is a copy hung inside the simulator; the 720-step cap gives 24 minutes.
SLOW_STEP_S = 2.0
# One DevKit answers a GR00T N1.7 request in about 193 ms, once per 8 steps of a copy, so about three copies keep it
# busy and the DevKit bounds the run. Eight copies, as a GPU machine with eight physical cores runs, queue at most
# eight requests, about 1.5 s, far inside the 15 s after which NVIDIA's client gives up on a request.
MAX_COPIES = 8


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, help="folder for episodes.jsonl, summary.json and the videos")
    parser.add_argument("--copies", type=int, default=min(MAX_COPIES, physical_cores()),
                        help=f"simulator copies; default: the physical cores, at most {MAX_COPIES}")
    parser.add_argument("--first-wait", type=float, default=1800.0, help="seconds to wait for the DevKit's run")
    parser.add_argument("--rejoin-wait", type=float, default=60.0,
                        help="seconds to connect to the DevKit again after a dropped connection")
    parser.add_argument("--write-manifest", type=Path, metavar="DIRECTORY",
                        help="write the episode manifest of this installation and exit")
    parser.add_argument("--copy", type=int, help=argparse.SUPPRESS)  # one simulator copy, started by serve
    parser.add_argument("--videos", type=Path, help=argparse.SUPPRESS)  # where that copy writes the videos
    args = parser.parse_args(argv)
    if args.copy:
        from simulator_hosts.gr00t_libero.simulation import Copy

        run_copy(args.copy, Copy(args.videos))
        return 0

    gr00t, libero = _package_folder("gr00t"), _package_folder("libero")
    mismatches = installation_mismatches(gr00t, libero, _git, shutil.which) + installed_mismatches(
        pins(INSTALLED.read_text()), installed_version)
    if mismatches:
        print("the installation differs from what setup.sh of this commit installs; run it again:\n  " +
              "\n  ".join(mismatches), file=sys.stderr)
        return EXIT_INSTALL
    from gr00t.eval.rollout_policy import DEFAULT_MAX_EPISODE_STEPS

    manifest = gr00t_manifest.build_manifest({"isaac_gr00t": ISAAC_GR00T_COMMIT, "libero": LIBERO_COMMIT},
                                             DEFAULT_MAX_EPISODE_STEPS)
    if args.write_manifest:
        licence = Path(_git(libero, "rev-parse", "--show-toplevel")) / "LICENSE"
        gr00t_manifest.write_dataset(args.write_manifest, manifest, licence)
        print(f"wrote {gr00t_manifest.MANIFEST} and {gr00t_manifest.LICENSE} into {args.write_manifest}")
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
    accept = {"benchmark": "libero", "host": "gr00t_libero", "copies": args.copies,
              "versions": {"isaac_gr00t": ISAAC_GR00T_COMMIT, "libero": LIBERO_COMMIT,
                           **{name: metadata.version(name) for name in ("mujoco", "robosuite")}}}
    broker = Broker(token, lambda hello: check_hello(manifest, hello), accept, args.output,
                    first_wait_s=args.first_wait, rejoin_wait_s=args.rejoin_wait)
    threading.Thread(target=broker.connect_devkit, args=(address,), daemon=True).start()
    threading.Thread(target=broker.serve_copies, args=(copy_listener,), daemon=True).start()
    videos = args.output / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "simulator_hosts.gr00t_libero.serve", "--copy",
               str(copy_listener.getsockname()[1]), "--videos", str(videos)]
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
    """The units a DevKit's hello asks for: one drawn episode each, in the manifest's order.

    Each episode builds its own environment inside NVIDIA's evaluation function, so a unit gains nothing from
    holding several, and units of one episode keep every copy busy to the end of the run.

    Raises:
        Rejected: the hello names another benchmark, another manifest, an unknown or repeated episode, or settings
            other than NVIDIA's evaluation of the checkpoints uses.
    """
    if hello.get("benchmark") != "libero":
        raise Rejected(f"benchmark {hello.get('benchmark')!r}: this host runs libero")
    expected = hashlib.sha256(gr00t_manifest.manifest_bytes(manifest)).hexdigest()
    if hello.get("manifest_sha256") != expected:
        raise Rejected(f"manifest sha256 {hello.get('manifest_sha256')!r} differs from this host's Isaac-GR00T and "
                       f"LIBERO, {expected}: run setup.sh of the commit that pins the dataset")
    for name in ("action_steps", "action_horizon"):
        if hello.get(name) != manifest[name] or isinstance(hello.get(name), bool):
            raise Rejected(f"{name} {hello.get(name)!r}: NVIDIA's evaluation of these checkpoints uses "
                           f"{manifest[name]}")
    if "image_size" in hello and hello["image_size"] != manifest["image_size"]:
        raise Rejected(f"image_size {hello['image_size']!r}: the manifest renders the cameras at "
                       f"{manifest['image_size']}")
    entries = hello.get("episodes")
    if not isinstance(entries, list) or not all(_is_episode_key(entry) for entry in entries):
        raise Rejected("episodes must be a list of [suite, task, episode] with a text suite and integer indices")
    drawn = [tuple(key) for key in entries]
    known = {(episode["suite"], episode["task"], episode["episode"]): episode
             for episode in gr00t_manifest.episodes(manifest)}
    unknown = [key for key in drawn if key not in known]
    if not drawn or unknown or len(set(drawn)) != len(drawn):
        raise Rejected(f"episodes must be distinct [suite, task, episode] of the manifest; unknown: {unknown[:3]}")
    chosen = set(drawn)
    tasks = {(task["suite"], task["task"]): task["env_name"] for task in manifest["tasks"]}
    return Plan(
        units=[[episode] for key, episode in known.items() if key in chosen],
        settings={"action_steps": manifest["action_steps"], "max_episode_steps": manifest["max_episode_steps"],
                  "env_names": {f"{suite}/{task}": tasks[(suite, task)]
                                for suite, task in sorted({key[:2] for key in drawn})}},
        episode_limit_s=manifest["max_episode_steps"] * SLOW_STEP_S,
    )


def _is_episode_key(entry: Any) -> bool:
    return (isinstance(entry, list) and len(entry) == 3 and isinstance(entry[0], str)
            and all(isinstance(index, int) and not isinstance(index, bool) for index in entry[1:]))


class GitError(Exception):
    """git refused a command; the message is git's own."""


def installation_mismatches(gr00t: Path | None, libero: Path | None, git, which) -> list[str]:
    """What differs from the installation setup.sh makes: git itself, the Isaac-GR00T or LIBERO commit, a changed
    tracked file of either, or the ffmpeg program NVIDIA's client records each episode's video with.

    `gr00t` and `libero` are the folders the two packages import from, None when one is not importable.
    `git(folder, *arguments)` returns git's output in `folder` or raises GitError; `which(program)` returns its path
    or None.
    """
    mismatches = []
    if which("git") is None:
        mismatches.append("git: not found; the host checks the Isaac-GR00T and LIBERO checkouts with it")
    else:
        for name, package, folder, commit in (("Isaac-GR00T", "gr00t", gr00t, ISAAC_GR00T_COMMIT),
                                              ("LIBERO", "libero", libero, LIBERO_COMMIT)):
            if folder is None:
                mismatches.append(f"{package}: not importable; source env.sh of the folder setup.sh installed")
            else:
                mismatches += checkout_mismatches(name, folder, commit, git)
    if which("ffmpeg") is None:
        mismatches.append("ffmpeg: not found; NVIDIA's client records each episode's video with it")
    return mismatches


def checkout_mismatches(name: str, folder: Path, commit: str, git) -> list[str]:
    """What differs in the git checkout that holds `folder` from `commit`: its HEAD, or a tracked file.

    Only tracked files that are checked out count: a sparse checkout leaves the others out, and untracked files, such
    as Python's caches, are not part of the commit.
    """
    try:
        head = git(folder, "rev-parse", "HEAD")
        changed = git(folder, "status", "--porcelain", "--untracked-files=no", "--ignore-submodules=all")
    except GitError as error:
        refused = re.search(r"dubious ownership in repository at '([^']+)'", str(error))
        if refused:
            return [f"{name}: the checkout at {refused[1]} belongs to another user, so git refuses to read it; mark it "
                    f"safe in git's system configuration (git config --system --add safe.directory {refused[1]}) or "
                    "give it to the user who runs the host"]
        return [f"{name}: {folder} is not in a git checkout ({str(error).splitlines()[0]}); "
                "setup.sh clones it with its history"]
    mismatches = []
    if head != commit:
        mismatches.append(f"{name}: at {head}, pinned {commit}")
    if changed:
        mismatches.append(f"{name}: tracked files differ from the commit: {changed.splitlines()[:3]}")
    return mismatches


def _package_folder(name: str) -> Path | None:
    """The folder an installed package imports from, found without importing it; a namespace package's first one."""
    spec = importlib.util.find_spec(name)
    locations = spec.submodule_search_locations if spec else None
    folder = next(iter(locations), None) if locations is not None else None
    return Path(folder).resolve() if folder else None


def _git(folder: Path, *arguments: str) -> str:
    result = subprocess.run(["git", "-C", str(folder), *arguments], capture_output=True, text=True)
    if result.returncode != 0:
        raise GitError(result.stderr.strip() or f"git {arguments[0]} exited with {result.returncode}")
    return result.stdout.rstrip("\n")


if __name__ == "__main__":
    raise SystemExit(main())

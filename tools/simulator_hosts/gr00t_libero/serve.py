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

# The packages of the simulator's environment as NVIDIA's setup_libero.sh installs them with constraints.txt,
# verified to run the evaluation; setup.sh installs them and serve.py refuses to start when one differs.
INSTALLED = Path(__file__).with_name("installed.txt")
# Isaac-GR00T's commit whose evaluation loop and LIBERO environments the host runs, and its LIBERO submodule's;
# setup.sh clones the same two.
ISAAC_GR00T_COMMIT = "83485ee431d67abd90f3d7032e917df368bef05f"
LIBERO_COMMIT = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
LIBERO_SUBMODULE = "external_dependencies/LIBERO"
# A wall-clock budget per environment step for the episode limit: a step takes 30 to 40 ms on one core, plus its
# share of waiting for the DevKit behind the other copies, and each episode first builds its environment in about
# 5 s. An episode slower than 2 s a step is a copy hung inside the simulator; the 720-step cap gives 24 minutes.
SLOW_STEP_S = 2.0
# One DevKit answers a GR00T N1.7 request in about 193 ms, once per 8 steps of a copy, so about three copies keep it
# busy; more only lengthen its queue, against NVIDIA's client, which gives up on a request after 15 s.
MAX_COPIES = 4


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

    root = _isaac_gr00t_root()
    mismatches = installation_mismatches(root, _git, shutil.which) + installed_mismatches(
        pins(INSTALLED.read_text()), installed_version)
    if mismatches:
        print("the installation differs from what setup.sh of this commit installs; run it again:\n  " +
              "\n  ".join(mismatches), file=sys.stderr)
        return EXIT_INSTALL
    from gr00t.eval.rollout_policy import DEFAULT_MAX_EPISODE_STEPS

    manifest = gr00t_manifest.build_manifest({"isaac_gr00t": ISAAC_GR00T_COMMIT, "libero": LIBERO_COMMIT},
                                             DEFAULT_MAX_EPISODE_STEPS)
    if args.write_manifest:
        gr00t_manifest.write_dataset(args.write_manifest, manifest, root / LIBERO_SUBMODULE / "LICENSE")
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


def installation_mismatches(root: Path | None, git, which) -> list[str]:
    """What differs from the clone setup.sh makes: the Isaac-GR00T or LIBERO commit, a changed tracked file of either,
    or the ffmpeg program NVIDIA's client records each episode's video with.

    `git(folder, *arguments)` returns git's output in `folder`; `which(program)` returns its path or None.
    """
    if root is None:
        return ["gr00t: not importable; source env.sh of the folder setup.sh installed"]
    mismatches = []
    head = git(root, "rev-parse", "HEAD")
    if head != ISAAC_GR00T_COMMIT:
        mismatches.append(f"Isaac-GR00T: at {head or 'no commit'}, pinned {ISAAC_GR00T_COMMIT}")
    changed = git(root, "status", "--porcelain", "--untracked-files=no", "--ignore-submodules=all")
    if changed:
        mismatches.append(f"Isaac-GR00T: tracked files differ from the commit: {changed.splitlines()[:3]}")
    libero = git(root / LIBERO_SUBMODULE, "rev-parse", "HEAD")
    if libero != LIBERO_COMMIT:
        mismatches.append(f"LIBERO: at {libero or 'no commit'}, pinned {LIBERO_COMMIT}")
    changed = git(root / LIBERO_SUBMODULE, "status", "--porcelain", "--untracked-files=no")
    if changed:
        mismatches.append(f"LIBERO: tracked files differ from the commit: {changed.splitlines()[:3]}")
    if which("ffmpeg") is None:
        mismatches.append("ffmpeg: not found; NVIDIA's client records each episode's video with it")
    return mismatches


def _isaac_gr00t_root() -> Path | None:
    """The Isaac-GR00T clone the installed gr00t package comes from, found without importing it."""
    spec = importlib.util.find_spec("gr00t")
    return Path(spec.origin).resolve().parents[1] if spec and spec.origin else None


def _git(folder: Path, *arguments: str) -> str:
    result = subprocess.run(["git", "-C", str(folder), *arguments], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else ""


if __name__ == "__main__":
    raise SystemExit(main())

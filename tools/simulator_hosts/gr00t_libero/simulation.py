"""Run LIBERO episodes in Isaac-GR00T's own evaluation loop against a policy server that forwards to the DevKit.

One simulator copy runs one drawn episode at a time. It calls NVIDIA's `run_gr00t_sim_policy` from
gr00t/eval/rollout_policy.py, the function NVIDIA's documented client command calls, with that command's values
(720 steps at most, 8 actions executed per chunk, the policy server on the loopback interface) and three of its own:
one episode, one environment, and the episode's seed. NVIDIA's loop seeds only the first reset of each environment
and lets later episodes reset unseeded, so a call of one episode is the only way each episode is repeatable alone,
whatever the number of copies or their order. The call builds its environment, runs the episode, and returns its
success and length in environment steps; nothing of NVIDIA's code is changed or patched.

The policy server is the copy's shim (shim.py), started once and kept for every episode of the run: NVIDIA's
function takes the server's host and port, opens its own client per call, and asks get_modality_config, reset and
get_action, so the same server serves each call in turn. NVIDIA's client always records a video of each episode;
they go under the host's output folder, one folder per episode and attempt.
"""

from __future__ import annotations

import contextlib
import io
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from simulator_hosts.gr00t_libero.shim import Shim


class Copy:
    """A simulator copy's unit runner: one shim for the whole run, and NVIDIA's evaluation once per episode."""

    def __init__(self, videos: Path, evaluate: Callable[..., Any] | None = None) -> None:
        self.videos = videos
        self.evaluate = evaluate
        self.shim: Shim | None = None

    def __call__(self, episodes: list[dict[str, Any]], settings: dict[str, Any], client: Any) -> None:
        if self.shim is None:
            self.shim = Shim(client.ask)
            self.shim.start()
        if self.evaluate is None:
            from gr00t.eval.rollout_policy import run_gr00t_sim_policy

            self.evaluate = run_gr00t_sim_policy
        for episode in episodes:
            record = run_episode(self.evaluate, self.shim, episode, settings, self.videos)
            with self.shim.exchange:
                client.record(record)


def run_episode(evaluate: Callable[..., Any], shim: Shim, episode: dict[str, Any], settings: dict[str, Any],
                videos: Path) -> dict[str, Any]:
    """Run one episode with NVIDIA's evaluation function and return its record, with the error when it failed."""
    record = {name: episode[name] for name in ("suite", "task", "episode", "seed")}
    shim.begin(episode)
    started = time.monotonic()
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            result = evaluate(
                env_name=settings["env_names"][f"{episode['suite']}/{episode['task']}"],
                n_episodes=1,
                max_episode_steps=settings["max_episode_steps"],
                policy_client_host="127.0.0.1",
                policy_client_port=shim.port,
                n_envs=1,
                n_action_steps=settings["action_steps"],
                video_dir=str(video_folder(videos, episode)),
                seed=episode["seed"],
            )
        record["success"], record["steps"] = success_and_steps(result)
    except Exception as error:  # recorded; the broker runs the episode again once
        record.update(success=None, steps=None, error=error_text(error))
    finally:
        # NVIDIA's function prints where it saved the video; the copy's log keeps its prints without paths.
        print(without_paths(printed.getvalue()), end="", flush=True)
    wall = time.monotonic() - started
    requests, waited = shim.end()
    # Simulation time is the call's time without the DevKit's: building the environment, resets, steps and video.
    record.update(requests=requests, simulator_seconds=round(wall - waited, 3), wall_seconds=round(wall, 3))
    return record


def error_text(error: BaseException) -> str:
    """An episode's error as its record carries it to the DevKit, whose log may be public: without the simulator
    machine's paths, and naming NVIDIA's 15 s limit when its client gave up waiting for an answer."""
    if any(kind.__name__ == "Again" for kind in type(error).__mro__):  # ZeroMQ's timeout
        return "NVIDIA's client gave up after waiting 15 s for the policy server's answer"
    return without_paths(f"{type(error).__name__}: {error}")


# An absolute path: a slash after a start, space, quote or bracket, then at least two path parts.
_PATH = re.compile(r"(?<![\w.~-])/(?:[\w.+@~-]+/)+([\w.+@~-]*)")


def without_paths(text: str) -> str:
    """`text` with each absolute path replaced by its last part, as <...>/name."""
    return _PATH.sub(lambda match: f"<...>/{match.group(1)}", text)


def success_and_steps(result: Any) -> tuple[bool, int]:
    """The episode's success and its length in environment steps, from NVIDIA's (env_name, successes, infos).

    Raises:
        ValueError: the result holds other than one episode.
    """
    _, successes, infos = result
    lengths = infos["episode_lengths"]
    if len(successes) != 1 or len(lengths) != 1:
        raise ValueError(f"{len(successes)} results and {len(lengths)} lengths: expected one episode")
    return bool(successes[0]), int(lengths[0])


def video_folder(videos: Path, episode: dict[str, Any]) -> Path:
    """A new folder for the episode's video: a run of the episode again on any copy keeps the first one's."""
    base = videos / episode["suite"] / f"task{episode['task']:02d}-episode{episode['episode']:02d}"
    folder, attempt = base, 1
    while folder.exists():
        attempt += 1
        folder = base.with_name(f"{base.name}-attempt{attempt}")
    folder.mkdir(parents=True)
    return folder

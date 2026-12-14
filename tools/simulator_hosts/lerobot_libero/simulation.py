"""Run LIBERO episodes in LeRobot's own evaluation loop with a policy that forwards each call to the DevKit.

One simulator copy runs one unit at a time: the drawn episodes of one task. It builds the task's environment as
lerobot-eval does, then runs each episode with `lerobot_eval.rollout`, seeded with the episode's seed and started
from the episode's initial state. Only the policy differs from lerobot-eval: it sends the observation that
LeRobot's environment processor produced to the DevKit and executes the first `action_steps` rows of the chunk it
gets back. Those rows are in robot units, the package's output, so no policy post-processor runs on them.
"""

from __future__ import annotations

import re
import time
from collections import deque
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

# The observation names of LeRobot's LIBERO environment: the agent-view and wrist cameras, turned by 180 degrees
# as LeRobot turns them, and the 8-value robot state.
IMAGE_NAMES = ("observation.images.image", "observation.images.image2")
STATE_NAME = "observation.state"
# A LIBERO action: the end effector's 6-value relative pose change and the gripper command.
ACTION_SIZE = 7


class Forwarder:
    """Executes the first `action_steps` rows of each chunk `ask` returns, and asks again when they run out."""

    def __init__(self, ask: Callable[[int, dict[str, np.ndarray], str], Mapping[str, np.ndarray]],
                 action_steps: int, action_size: int) -> None:
        self.ask = ask
        self.action_steps = action_steps
        self.action_size = action_size
        self.requests = 0
        self.queue: deque[np.ndarray] = deque()

    def next_action(self, arrays: dict[str, np.ndarray], text: str) -> np.ndarray:
        if not self.queue:
            actions = np.asarray(self.ask(self.requests, arrays, text)["actions"], dtype=np.float32)
            if actions.ndim != 2 or actions.shape[0] < self.action_steps or actions.shape[1] != self.action_size:
                raise ValueError(f"actions of shape {actions.shape}: expected at least {self.action_steps} rows "
                                 f"of {self.action_size}")
            if not np.isfinite(actions).all():
                raise ValueError("actions hold a value that is not finite")
            self.requests += 1
            self.queue.extend(actions[: self.action_steps])
        return self.queue.popleft()


def run_unit(episodes: list[dict[str, Any]], settings: dict[str, Any], client: Any) -> None:
    """Run one task's drawn episodes and record each, with its error when it failed."""
    from lerobot.envs import close_envs, make_env, make_env_pre_post_processors
    from lerobot.envs.configs import LiberoEnvConfig

    suite, task = episodes[0]["suite"], episodes[0]["task"]
    height, width = settings["image_size"]
    config = LiberoEnvConfig(task=suite, task_ids=[task], observation_height=height, observation_width=width)
    environments = make_env(config, n_envs=1, use_async_envs=False)
    environment_processors = make_env_pre_post_processors(config, None)
    try:
        for episode in episodes:
            client.record(run_episode(environments[suite][task], environment_processors, episode, settings, client))
    finally:
        close_envs(environments)


def run_episode(vector_environment: Any, environment_processors: tuple[Any, Any], episode: dict[str, Any],
                settings: dict[str, Any], client: Any) -> dict[str, Any]:
    from lerobot.scripts.lerobot_eval import rollout

    environment = _TimedEnvironment(vector_environment)
    libero = _libero_environment(vector_environment)
    libero.init_state_id = episode["episode"]  # reset() starts from this initial state
    forwarder = Forwarder(
        lambda index, arrays, text: client.ask(episode, index, text, arrays),
        settings["action_steps"], ACTION_SIZE,
    )
    record = {name: episode[name] for name in ("suite", "task", "episode", "seed")}
    started = time.monotonic()
    try:
        data = rollout(env=environment, policy=_forwarding_policy(forwarder),
                       env_preprocessor=environment_processors[0], env_postprocessor=environment_processors[1],
                       preprocessor=_Unchanged(), postprocessor=_Unchanged(), seeds=[episode["seed"]])
        record["success"], record["steps"] = success_and_steps(data["done"], data["success"])
    except Exception as error:  # recorded; the broker runs the episode again once
        record.update(success=None, steps=None, error=error_text(error))
    record.update(requests=forwarder.requests, simulator_seconds=round(environment.seconds, 3),
                  wall_seconds=round(time.monotonic() - started, 3))
    return record


def error_text(error: BaseException) -> str:
    """An episode's error as its record carries it to the DevKit, whose log may be public: without the simulator
    machine's paths. The copy reaches its broker over the loopback without a time limit, so no transport timeout
    reaches a record; an episode that runs too long is the broker's to record."""
    return without_paths(f"{type(error).__name__}: {error}")


# An absolute path: a slash after a start, space, quote or bracket, then at least two path parts.
_PATH = re.compile(r"(?<![\w.~-])/(?:[\w.+@~-]+/)+([\w.+@~-]*)")


def without_paths(text: str) -> str:
    """`text` with each absolute path replaced by its last part, as <...>/name."""
    return _PATH.sub(lambda match: f"<...>/{match.group(1)}", text)


def success_and_steps(done: Any, success: Any) -> tuple[bool, int]:
    """lerobot-eval's success rule for one episode: a success flag at any step up to the first done.

    Adapted from `eval_policy` in LeRobot's lerobot/scripts/lerobot_eval.py, Copyright 2024 The HuggingFace Inc.
    team, under the Apache License 2.0.
    """
    import torch

    steps = done.shape[1]
    first_done = torch.argmax(done.to(int), dim=1)  # argmax returns the first of equal values
    mask = (torch.arange(steps)[None, :] <= (first_done + 1)[:, None]).int()
    return bool((success * mask).any(dim=1)[0]), int(first_done[0]) + 1


def observation_arrays(observation: Mapping[str, Any]) -> tuple[dict[str, np.ndarray], str]:
    """The request for one policy call: each camera as uint8 height x width x 3, the state, and the instruction.

    LeRobot hands the policy each image as float32 channels-first in [0, 1], made from the camera's uint8 pixels,
    so scaling by 255 and rounding gives the pixels back exactly.
    """
    arrays = {}
    for name in IMAGE_NAMES:
        image = observation[name][0].detach().cpu().float()
        arrays[name] = (image * 255.0).round().clamp(0, 255).byte().permute(1, 2, 0).contiguous().numpy()
    arrays[STATE_NAME] = observation[STATE_NAME][0].detach().cpu().numpy().astype(np.float32)
    return arrays, str(observation["task"][0])


def _forwarding_policy(forwarder: Forwarder) -> Any:
    import torch

    class ForwardingPolicy(torch.nn.Module):
        """lerobot-eval's policy slot: each action comes from the forwarder, as a batch of one."""

        def reset(self) -> None:
            forwarder.queue.clear()

        def select_action(self, observation: Mapping[str, Any], **_: Any) -> Any:
            return torch.from_numpy(forwarder.next_action(*observation_arrays(observation)).copy())[None, :]

    return ForwardingPolicy()


def _libero_environment(vector_environment: Any) -> Any:
    """The LiberoEnv behind LeRobot's vector environment of one, which LeRobot builds on first use."""
    vector_environment._build()
    return vector_environment._envs[0]


class _Unchanged:
    """The policy pre- and post-processor slots: the package normalizes, tokenizes and returns robot units."""

    def __call__(self, value: Any) -> Any:
        return value

    def reset(self) -> None:
        pass


class _TimedEnvironment:
    """The vector environment, timing the simulator's resets and steps."""

    def __init__(self, environment: Any) -> None:
        self.__dict__.update(_environment=environment, seconds=0.0)

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        return self._timed(self._environment.reset, *args, **kwargs)

    def step(self, *args: Any, **kwargs: Any) -> Any:
        return self._timed(self._environment.step, *args, **kwargs)

    def _timed(self, function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            self.__dict__["seconds"] += time.perf_counter() - started

    def __getattr__(self, name: str) -> Any:
        return getattr(self._environment, name)

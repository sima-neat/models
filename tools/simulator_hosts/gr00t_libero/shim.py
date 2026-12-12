"""Serve NVIDIA's policy server on a loopback port with a policy that forwards each request to the DevKit.

Isaac-GR00T's evaluation client, gr00t/eval/rollout_policy.py, asks a policy server over ZeroMQ for each chunk of
actions. The shim is that server, built from NVIDIA's own classes: PolicyServer, serving Gr00tSimPolicyWrapper,
which checks each observation and each reply as NVIDIA's LIBERO server checks them and turns the simulator's flat
keys into nested ones, around ForwardingPolicy, which takes the model's place. ForwardingPolicy answers the
modality configuration from the installed Isaac-GR00T and sends each observation to the DevKit through the broker
as one request of model_inputs.closed_loop's wire format, a batch of one:

    NVIDIA's observation                                   one request
    video.image, video.wrist_image  uint8 (1,1,256,256,3)  arrays video.image, video.wrist_image  uint8 (256,256,3)
    state.x ... state.yaw  float32 (1,1,1)                 arrays state.x ... state.yaw  float32 (1,)
    state.gripper  float32 (1,1,2)                         array state.gripper  float32 (2,)
    annotation.human.action.task_description  ("...",)     header text

    the DevKit's reply                                     NVIDIA's reply
    actions  float32 (16,7) in robot units                 action.x ... action.gripper  float32 (1,16,1)

The client executes the first 8 actions of each chunk; the environment maps the gripper command itself, so the
shim passes the DevKit's values on unchanged. One shim serves one simulator copy for the whole run; the copy runs
one episode at a time and tells the shim which, so each request carries its episode and its index in the episode.
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

# NVIDIA's LIBERO embodiment: the modality configuration the checkpoints were fine-tuned with.
EMBODIMENT = "libero_sim"
CAMERAS = ("image", "wrist_image")
STATES = {"x": 1, "y": 1, "z": 1, "roll": 1, "pitch": 1, "yaw": 1, "gripper": 2}
ACTIONS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
INSTRUCTION = "annotation.human.action.task_description"
# The action chunk of the libero_sim modality configuration: 16 steps of the 7 action values.
ACTION_HORIZON = 16
# How long the copy waits for a forward still under way, such as one NVIDIA's client gave up on, before it starts
# the next episode: longer than the broker waits for a DevKit to dial again or to answer, so the broker decides.
FORWARD_WAIT_S = 300.0


def request_arrays(observation: Mapping[str, Any]) -> tuple[dict[str, np.ndarray], str]:
    """One request's arrays and instruction, from the nested observation Gr00tSimPolicyWrapper hands its policy.

    The arrays keep NVIDIA's flat names and drop the batch and time axes, which are 1 here: each camera as uint8
    height x width x 3, turned by 180 degrees as the environment renders it, and each state value as float32.

    Raises:
        ValueError: a missing key, a batch or time axis other than 1, or a value of another type or size.
    """
    arrays = {}
    for name in CAMERAS:
        image = _single(observation["video"], name, 5)
        if image.dtype != np.uint8 or image.shape[-1] != 3:
            raise ValueError(f"video.{name} is {image.dtype} {image.shape}: expected uint8 (1, 1, H, W, 3)")
        arrays[f"video.{name}"] = np.ascontiguousarray(image[0, 0])
    for name, size in STATES.items():
        state = _single(observation["state"], name, 3)
        if state.shape[-1] != size:
            raise ValueError(f"state.{name} has shape {state.shape}: expected (1, 1, {size})")
        arrays[f"state.{name}"] = np.ascontiguousarray(state[0, 0], dtype=np.float32)
    language = observation["language"].get(INSTRUCTION)
    if not isinstance(language, (list, tuple)) or len(language) != 1 or len(language[0]) != 1 \
            or not isinstance(language[0][0], str):
        raise ValueError(f"{INSTRUCTION} is {language!r}: expected one instruction of one step")
    return arrays, language[0][0]


def _single(group: Mapping[str, Any], name: str, dimensions: int) -> np.ndarray:
    if name not in group:
        raise ValueError(f"the observation has no {name!r}: expected {sorted(group)} to hold it")
    value = np.asarray(group[name])
    if value.ndim != dimensions or value.shape[:2] != (1, 1):
        raise ValueError(f"{name} has shape {value.shape}: expected a batch of 1 with 1 time step, as one "
                         "simulator environment per copy gives")
    return value


def action_chunk(actions: np.ndarray) -> dict[str, np.ndarray]:
    """NVIDIA's reply from the DevKit's chunk: the first 16 rows, each of the 7 values as (1, 16, 1) float32.

    Raises:
        ValueError: fewer than 16 rows, other than 7 values per row, or a value that is not finite.
    """
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 2 or actions.shape[0] < ACTION_HORIZON or actions.shape[1] != len(ACTIONS):
        raise ValueError(f"actions of shape {actions.shape}: expected at least {ACTION_HORIZON} rows of "
                         f"{len(ACTIONS)}")
    if not np.isfinite(actions).all():
        raise ValueError("actions hold a value that is not finite")
    chunk = actions[:ACTION_HORIZON]
    return {name: np.ascontiguousarray(chunk[None, :, index, None]) for index, name in enumerate(ACTIONS)}


class Shim:
    """Forwards each policy call of the copy's current episode to the DevKit, one call at a time.

    `ask(episode, index, text, arrays)` sends one request through the broker and returns the DevKit's arrays; the
    copy uses the same broker connection to record episodes, so both go through `exchange`, one at a time.
    """

    def __init__(self, ask: Callable[[Mapping[str, Any], int, str, Mapping[str, np.ndarray]], Mapping[str, Any]],
                 forward_wait_s: float = FORWARD_WAIT_S) -> None:
        self.ask = ask
        self.forward_wait_s = forward_wait_s
        self.exchange = threading.Lock()
        self.state = threading.Condition()
        self.episode: dict[str, Any] | None = None
        self.requests = 0
        self.forward_seconds = 0.0
        self.forwarding = False
        self.server: Any = None
        self.port: int | None = None

    def forward(self, arrays: Mapping[str, np.ndarray], text: str) -> dict[str, np.ndarray]:
        """NVIDIA's reply for one observation of the current episode, from the DevKit."""
        with self.state:
            if self.episode is None:
                raise RuntimeError("a policy call outside an episode")
            episode, index = self.episode, self.requests
            self.requests += 1
            self.forwarding = True
        started = time.perf_counter()
        try:
            with self.exchange:
                answer = self.ask(episode, index, text, arrays)
            return action_chunk(answer["actions"])
        finally:
            with self.state:
                self.forward_seconds += time.perf_counter() - started
                self.forwarding = False
                self.state.notify_all()

    def begin(self, episode: Mapping[str, Any]) -> None:
        """Start forwarding for `episode`, from request index 0."""
        with self.state:
            self._wait_for_forward()
            self.episode = {name: episode[name] for name in ("suite", "task", "episode", "seed")}
            self.requests, self.forward_seconds = 0, 0.0

    def end(self) -> tuple[int, float]:
        """Stop forwarding for the current episode, once a forward still under way has its answer.

        Returns:
            The episode's requests and the seconds they waited for the DevKit.
        """
        with self.state:
            self._wait_for_forward()
            self.episode = None
            return self.requests, self.forward_seconds

    def _wait_for_forward(self) -> None:
        if not self.state.wait_for(lambda: not self.forwarding, self.forward_wait_s):
            raise RuntimeError(f"a request to the DevKit is still unanswered after {self.forward_wait_s:.0f} s")

    def start(self) -> int:
        """Serve NVIDIA's PolicyServer on a free loopback port in a thread, and return the port.

        The server lives as long as the copy's process: a ZeroMQ socket must not be closed from another thread
        than the one blocked on it, and the process's exit ends both.
        """
        from gr00t.policy.gr00t_policy import Gr00tSimPolicyWrapper
        from gr00t.policy.server_client import PolicyServer

        port = _free_loopback_port()
        policy = Gr00tSimPolicyWrapper(forwarding_policy(self.forward), strict=True)
        self.server = PolicyServer(policy, host="127.0.0.1", port=port)
        threading.Thread(target=self.server.run, daemon=True).start()
        self.port = port
        return port


def forwarding_policy(forward: Callable[[Mapping[str, np.ndarray], str], dict[str, np.ndarray]]) -> Any:
    """The policy NVIDIA's Gr00tSimPolicyWrapper wraps, with `forward` in the model's place."""
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    from gr00t.policy.policy import BasePolicy

    class ForwardingPolicy(BasePolicy):
        """Answers with the DevKit's chunk; the modality configuration is the installed Isaac-GR00T's."""

        def __init__(self) -> None:
            super().__init__(strict=False)  # Gr00tSimPolicyWrapper, strict, checks both directions
            self.modality_configs = MODALITY_CONFIGS[EMBODIMENT]

        def get_modality_config(self) -> dict[str, Any]:
            return self.modality_configs

        def check_observation(self, observation: dict[str, Any]) -> None:
            pass

        def check_action(self, action: dict[str, Any]) -> None:
            pass

        def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
            return {}  # the copy starts each episode's request index itself

        def _get_action(self, observation: dict[str, Any],
                        options: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
            return forward(*request_arrays(observation)), {}

    return ForwardingPolicy()


def _free_loopback_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]

"""Check what each component receives, the CLI, the request benchmark, and the published performance report."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

COMPONENTS = ("vision", "llm", "action_expert")
# Half the distance between two BF16 values just below 1.
BF16_ERROR = 2**-9


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_performance_times_a_whole_request_and_each_component(performance: dict[str, Any]) -> None:
    assert set(performance["components"]) == set(COMPONENTS)
    for component in performance["components"].values():
        assert (component["mla_layer_stats"]["status"], component["mla_stage_stats"]["status"]) == ("ok", "ok")
        assert component["metrics"]["avg_power_watts"] > 0


@pytest.fixture
def benchmark(load_script, monkeypatch, requests):
    """performance.py on the stand-in policy. Every span ends after four runs and each push or pull takes 1 ms."""
    benchmark = load_script("performance")
    clock = SimpleNamespace(now=0.0, perf_counter=lambda: clock.now)
    monkeypatch.setattr(benchmark, "time", clock)
    for name, value in {"WARMUP_RUNS": 2, "MEASURED_RUNS": 4, "MIN_DURATION_S": 0}.items():
        monkeypatch.setattr(benchmark, name, value)
    policy, _ = requests
    for name in ("push", "pull"):
        call = getattr(policy, name)

        def timed(*args: Any, call: Any = call) -> Any:
            clock.now += 0.001
            return call(*args)

        monkeypatch.setattr(policy, name, timed)
    return benchmark


def test_each_component_is_timed_on_the_requests_runners_with_the_requests_inputs(benchmark, requests):
    policy, received = requests
    request = benchmark.synthetic_request(8, "7 8")
    policy.infer(*request.inputs, noise=request.noise)
    expected = {name: received[name][0] for name in COMPONENTS}
    runners = dict(policy._runners)

    inputs = benchmark.component_inputs(policy, request)

    for name in COMPONENTS:
        received[name].clear()
        latencies, throughput = benchmark.measure_component(policy, name, inputs[name])
        assert latencies == pytest.approx([0.002] * 4)
        assert (throughput.runs, throughput.rate) == (4, pytest.approx(500))
        for run in received[name]:
            for tensor, first in zip(run, expected[name], strict=True):
                np.testing.assert_array_equal(tensor, first)
        assert not policy._runners[name].waiting
    assert policy._runners == runners


def test_the_request_is_timed_to_actions_in_robot_units(benchmark, requests):
    policy, received = requests
    request = benchmark.synthetic_request(8, "7 8")

    latencies = benchmark.measure_latency(lambda: policy.infer(*request.inputs, noise=request.noise))
    # Two images, the LLM and ten steps, each with a push and a pull.
    assert latencies == pytest.approx([0.026] * 4)
    received["llm"].clear()
    throughput = benchmark.measure_throughput(policy, request)
    # Two warm-up requests, four measured ones and the one that was read ahead.
    assert (throughput.runs, len(received["llm"])) == (4, 7)

    report = benchmark.core_report([0.01, 0.03], benchmark.Throughput(4, 2.0, None))
    assert (report.latency_ms, report.fps, report.throughput_samples) == (20, 2, 4)


def test_cli_passes_the_scene_then_the_wrist_as_rgb_and_saves_the_actions(load_script, monkeypatch, tmp_path):
    cv2 = pytest.importorskip("cv2")
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=object))
    inference = load_script("inference")
    red, blue = (np.full((8, 8, 3), color, np.uint8) for color in ((255, 0, 0), (0, 0, 255)))
    for name, image in {"scene": red, "wrist": blue}.items():
        cv2.imwrite(str(tmp_path / f"{name}.png"), image[:, :, ::-1])
    actions = np.arange(350, dtype=np.float32).reshape(50, 7)
    requests: list[tuple[Any, ...]] = []

    class Policy(inference.SmolvlaLibero):
        def __init__(self, package: Path, *, max_image_side: int) -> None:
            assert max_image_side == 8
            self._runners = {}

        def infer(self, images: Any, state: Any, instruction: str, *, noise: Any = None) -> np.ndarray:
            requests.append((images, state, instruction))
            return actions

    monkeypatch.setattr(inference, "SmolvlaLibero", Policy)
    arguments = ["--model-package-dir", str(tmp_path), "--input", str(tmp_path / "scene.png")]
    arguments += [str(tmp_path / "wrist.png"), "--state", *map(str, range(8)), "--instruction", "lift the bowl"]
    assert inference.main([*arguments, "--output", str(tmp_path / "actions.npy")]) == 0

    ((images, state, instruction),) = requests
    np.testing.assert_array_equal(images, [red, blue])
    np.testing.assert_array_equal(state, np.arange(8))
    assert instruction == "lift the bowl"
    np.testing.assert_array_equal(np.load(tmp_path / "actions.npy"), actions)


class Tensor:
    """A Neat tensor. NumPy reads a BF16 one only as UInt16, as on Neat 0.6.2."""

    def __init__(self, array: np.ndarray, dtype: Any = None) -> None:
        self.array, self.dtype = array, dtype

    @classmethod
    def from_numpy(cls, array: np.ndarray, **_: Any) -> Tensor:
        return cls(array, array.dtype)

    def to_numpy(self, **_: Any) -> np.ndarray:
        assert self.dtype == "UInt16"
        return self.array


def float32(tensor: Tensor) -> np.ndarray:
    assert tensor.dtype == "BF16"
    return (tensor.array.astype(np.uint32) << 16).view(np.float32)


def bf16(array: np.ndarray) -> Tensor:
    """For values that BF16 holds exactly."""
    return Tensor((np.asarray(array, np.float32).view(np.uint32) >> 16).astype(np.uint16), "BF16")


@pytest.fixture
def requests(load_script, monkeypatch, tmp_path):
    """A policy on stand-in components, and the inputs each one got. The expert's velocity is its noisy actions."""
    pytest.importorskip("cv2")

    class Tokenizer:
        from_file = classmethod(lambda cls, _: cls())

        def enable_truncation(self, max_length: int, direction: str) -> None:
            self.kept = {"left": slice(-max_length, None), "right": slice(max_length)}[direction]

        def encode(self, text: str, add_special_tokens: bool) -> SimpleNamespace:
            # Each number in the text is a token, and token 1 is the line break.
            return SimpleNamespace(ids=[int(word) for word in text.replace("\n", " 1").split()][self.kept])

    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=Tokenizer))
    inference, surgery = load_script("inference"), load_script("surgery")
    monkeypatch.setattr(inference.pyneat, "Tensor", Tensor)
    monkeypatch.setattr(inference.pyneat, "TensorDType", SimpleNamespace(BFloat16="BF16", UInt16="UInt16"))
    policy = tmp_path / "policy"
    policy.mkdir()
    np.save(policy / "token_embeddings.npy", np.arange(100, dtype=np.float32)[:, None] * np.ones(960, np.float32))
    statistics = {"state_mean": np.full(8, 1.0), "state_std": np.full(8, 2.0)}
    np.savez(policy / "normalization.npz", **statistics, action_mean=np.full(7, 3.0), action_std=np.full(7, 4.0))
    for component in COMPONENTS:
        (tmp_path / f"smolvla_libero_w8a16_{component}_mpk.tar.gz").touch()

    received: dict[str, list[list[np.ndarray]]] = {component: [] for component in COMPONENTS}
    closed = received["closed"] = []
    outputs = {
        "vision": lambda inputs: [bf16(np.full((1, 64, 960), inputs[0].array[-1, -1, 0] // 10))],
        # Each of the LLM's outputs is filled with its own number.
        "llm": lambda _: [bf16(np.full((1, 20, 177, 64), number)) for number, _ in enumerate(surgery.OUTPUTS["llm"])],
        "action_expert": lambda inputs: [Tensor(inputs[0].array, "BF16")],
    }

    class Runner:
        def __init__(self, component: str) -> None:
            self.component, self.waiting = component, []

        def push(self, inputs: list[Tensor]) -> bool:
            received[self.component].append([t.array if self.component == "vision" else float32(t) for t in inputs])
            self.waiting.append(outputs[self.component](inputs))
            return True

        def pull(self, _: int) -> SimpleNamespace:
            return SimpleNamespace(tensors=self.waiting.pop(0))

        def close(self) -> None:
            closed.append(self.component)

    def model(path: str, options: Any) -> SimpleNamespace:
        (component,) = [name for name in COMPONENTS if f"_{name}_" in path]
        assert options.inference_terminal.mla_only is True
        # Only vision keeps the steps Neat adds around the MLA. Its preprocessing is one of them.
        if component == "vision":
            return SimpleNamespace(build=lambda _, run_options: Runner(component))
        return SimpleNamespace(inference=lambda: component)

    class Graph:
        def __init__(self, component: str) -> None:
            self.component, self.nodes = component, []

        def add(self, node: Any) -> None:
            self.nodes.append(node)

        def build(self, inputs: list[Tensor], options: Any) -> Runner:
            assert self.nodes[1] == self.component and len(self.nodes) == 3
            return Runner(self.component)

    monkeypatch.setattr(inference.pyneat, "Model", model)
    monkeypatch.setattr(inference.pyneat, "ModelOptions", MagicMock)
    monkeypatch.setattr(inference.pyneat, "Graph", Graph)
    return inference.SmolvlaLibero(tmp_path), received


def test_inference_uses_the_sizes_the_networks_are_exported_with(load_script, requests):
    policy, _ = requests
    surgery = load_script("surgery")
    for name in (
        "CAMERAS",
        "IMAGE_TOKENS",
        "INSTRUCTION_TOKENS",
        "PREFIX_TOKENS",
        "PADDED_PREFIX_TOKENS",
    ):
        assert getattr(policy, name) == getattr(surgery, name), name
    for name in ("HEAD_DIM", "ROTARY_BASE", "ACTION_HORIZON", "PADDED_VALUES", "MASK_VALUE"):
        assert getattr(policy, name) == getattr(surgery, name), name
    assert policy.TIME_EMBEDDING_VALUES == surgery.EXPERT_WIDTH


def test_each_component_gets_the_request_and_the_actions_come_back_in_robot_units(load_script, requests):
    policy, received = requests
    # Neat binds inputs by position, so read them by the names of the compiled graph.
    order = load_script("surgery").INPUTS
    # Neat resizes the squares, so the CPU only pads.
    tall, wide = np.full((256, 128, 3), 10, np.uint8), np.full((128, 256, 3), 20, np.uint8)
    noise = np.random.default_rng(0).standard_normal((50, 32)).astype(np.float32)

    actions = policy.infer([tall, wide], np.full(8, 5.0), "7 8", noise=noise)

    (scene,), (wrist,) = received["vision"]
    assert scene.shape == wrist.shape == (256, 256, 3)
    assert (scene[:, 128:] == 10).all() and (scene[:, :128] == 0).all()
    assert (wrist[128:] == 20).all() and (wrist[:128] == 0).all()

    ((*inputs,),) = received["llm"]
    llm = dict(zip(order["llm"], inputs, strict=True))
    instruction, state, rotary, mask = (
        llm[name] for name in ("instruction_embeddings", "state", "prefix_rotary", "prefix_mask")
    )
    assert (llm["image_tokens_0"] == 1).all() and (llm["image_tokens_1"] == 2).all()
    np.testing.assert_array_equal(instruction[0, :, 0], [7, 8, 1] + [0] * 45)
    np.testing.assert_allclose(state[0, 0], [2.0] * 8 + [0] * 24)
    # 128 image tokens, 3 instruction tokens, and the state token at the end of the 177.
    padding = -9_984  # -10,000 in BF16
    np.testing.assert_array_equal(mask[0, 0], [0] * 131 + [padding] * 45 + [0] + [padding] * 15)
    # The first channel of each half turns by one radian per token. Padding does not count.
    np.testing.assert_allclose(rotary[0, [1, 130, 176], 0], np.cos([1, 130, 131]), atol=BF16_ERROR)
    np.testing.assert_allclose(rotary[0, [1, 130, 176], 32], np.sin([1, 130, 131]), atol=BF16_ERROR)

    steps = received["action_expert"]
    assert len(steps) == 10
    expert = dict(zip(order["action_expert"], steps[1], strict=True))
    noisy_actions, time_embedding, action_rotary = (
        expert[name] for name in ("noisy_actions", "time_embedding", "action_rotary")
    )
    np.testing.assert_allclose(noisy_actions[0], noise * 0.9, rtol=4 * BF16_ERROR)
    np.testing.assert_allclose(time_embedding[0, 0, 0], np.sin(2 * np.pi * 0.9 / 0.004), atol=BF16_ERROR)
    np.testing.assert_allclose(
        time_embedding[0, 0, 1], np.sin(2 * np.pi * 0.9 / (0.004 * 1000 ** (1 / 359))), atol=BF16_ERROR
    )
    np.testing.assert_allclose(time_embedding[0, 0, 359], np.sin(2 * np.pi * 0.9 / 4), atol=BF16_ERROR)
    np.testing.assert_allclose(time_embedding[0, 0, 719], np.cos(2 * np.pi * 0.9 / 4), atol=BF16_ERROR)
    np.testing.assert_array_equal(expert["prefix_mask"], mask)
    np.testing.assert_allclose(action_rotary[0, [0, 49], 32], np.sin([132, 181]), atol=BF16_ERROR)
    for number, name in enumerate(load_script("surgery").OUTPUTS["llm"]):
        assert (expert[name] == number).all(), name
    np.testing.assert_allclose(actions, noise[:, :7] * 0.9**10 * 4 + 3, atol=4 * BF16_ERROR)


def test_a_failed_component_closes_every_runner(requests, monkeypatch):
    policy, received = requests
    image = np.zeros((8, 8, 3), np.uint8)
    policy.infer([image, image], np.zeros(8), "7 8")
    monkeypatch.setattr(policy._runners["llm"], "pull", lambda _: None)

    with pytest.raises(RuntimeError, match="llm returned nothing"):
        policy.infer([image, image], np.zeros(8), "7 8")
    assert sorted(received["closed"]) == sorted(COMPONENTS)


def test_refuses_an_image_larger_than_the_buffer(requests):
    policy, _ = requests
    small, large = np.zeros((8, 8, 3), np.uint8), np.zeros((8, 1921, 3), np.uint8)
    with pytest.raises(ValueError, match="1921x8 image exceeds max_image_side=1920"):
        policy.infer([small, large], np.zeros(8), "7 8")


def test_a_long_instruction_keeps_its_end(requests):
    policy, received = requests
    image = np.zeros((8, 8, 3), np.uint8)
    policy.infer([image, image], np.zeros(8), " ".join(map(str, range(2, 62))))

    ((_, _, instruction, _, _, mask),) = received["llm"]
    np.testing.assert_array_equal(instruction[0, :, 0], [*range(15, 62), 1])
    assert (mask[0, 0, :177] == 0).all()


def test_bf16_rounds_to_the_nearest_value_and_ties_to_even(load_script, requests):
    policy, _ = requests
    step = 2.0**-7  # between BF16 values from 1 to 2
    values = [1 + step / 4, 1 + step / 2, 1 + 3 * step / 2, 1 + 0.75 * step, -1.5, 0]
    expected = [1, 1, 1 + 2 * step, 1 + step, -1.5, 0]
    tensor = policy.tensor(np.array(values))
    np.testing.assert_array_equal(policy.array(tensor), expected)
    # The next component can still read the tensor.
    assert tensor.dtype == "BF16"

"""Check GR00T N1.6's command line, the tensors its components exchange and the published speed report."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

STATE_LOW, STATE_HIGH = np.zeros(16, np.float32), np.full(16, 2, np.float32)
# The fifth state value never varied in training.
STATE_HIGH[4] = 0
WIDTH = 2048
CORE_REPORT = json.loads((Path(__file__).parents[4] / "tests/fixtures/core-benchmark-report.json").read_text())
COMPONENTS = ("vision", "llm", "action_expert")


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_performance_reports_every_component_on_the_mla(performance: dict[str, Any]) -> None:
    assert set(performance["components"]) == set(COMPONENTS)
    for component in performance["components"].values():
        assert (component["mla_layer_stats"]["status"], component["mla_stage_stats"]["status"]) == ("ok", "ok")


class Tensor:
    """A tensor that holds the bits of BF16 values, as pyneat.Tensor does."""

    def __init__(self, bits: np.ndarray) -> None:
        self.bits = bits
        self.dtype = "UInt16"

    def to_numpy(self, *, copy: bool) -> np.ndarray:
        # Neat 0.6.2 cannot read a BF16 tensor.
        assert self.dtype == "UInt16"
        return self.bits.copy()


def bfloat16(value: float, *shape: int) -> Tensor:
    """What a component returns. BF16 holds the values used here exactly."""
    return Tensor((np.full((1, *shape), value, np.float32).view(np.uint32) >> 16).astype(np.uint16))


def values(tensor: Tensor) -> np.ndarray:
    """What the MLA reads from an input."""
    assert tensor.dtype == "BFloat16"
    return (tensor.bits.astype(np.uint32) << 16).view(np.float32)


class Device:
    """Stands in for the three compiled components and records what they read, in order."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[Any]]] = []
        self.closed: list[str] = []
        self.encoded = 0
        self.outputs = {
            # Keys and values of the text and of the images in turn.
            "llm": [bfloat16(0, 128, rows, 48) for rows in (112, 243) * 4],
            # The four steps add up to a move of 0.5 from the noise.
            "action_expert": [bfloat16(0.5, 50, 128)],
        }

    def model(self, path: str, options: Any) -> SimpleNamespace:
        # Neat converts the outputs to FP32 without this option.
        assert options.inference_terminal.mla_only is True
        (component,) = (name for name in COMPONENTS if path.endswith(f"_{name}_mpk.tar.gz"))
        if component == "vision":
            normalize = options.preprocess.normalize
            assert (normalize.mean, normalize.stddev, normalize.has_explicit_stats) == ([0.5] * 3, [0.5] * 3, True)

        def push(inputs: list[Any]) -> bool:
            self.calls.append((component, inputs))
            return True

        def pull(timeout_ms: int) -> SimpleNamespace:
            if component == "vision":
                # The image tokens hold the number of their run.
                self.encoded += 1
                return SimpleNamespace(tensors=[bfloat16(self.encoded, 81, WIDTH)])
            return SimpleNamespace(tensors=self.outputs[component])

        runner = SimpleNamespace(
            push=push,
            pull=pull,
            close=lambda: self.closed.append(component),
        )

        def build(inputs: list[Any], run_options: Any) -> SimpleNamespace:
            # Neat copies every output without this option.
            assert run_options.output_memory == "ZeroCopy"
            return runner

        # Only build() normalizes images, and only a graph around inference() takes BF16 as it is.
        if component == "vision":
            return SimpleNamespace(build=build)
        return SimpleNamespace(inference=lambda: build)


class Graph:
    """A graph of an input, one model's MLA programs and an output."""

    def __init__(self, name: str) -> None:
        self.nodes: list[Any] = []

    def add(self, node: Any) -> None:
        self.nodes.append(node)

    def build(self, inputs: list[Any], run_options: Any) -> SimpleNamespace:
        before, build, after = self.nodes
        assert (before, after) == (("input", "BF16"), "output")
        return build(inputs, run_options)


@pytest.fixture
def device() -> Device:
    return Device()


@pytest.fixture
def inference(load_script, monkeypatch, device):
    """inference.py on the fake device, with a tokenizer that knows one word."""
    module = load_script("inference")

    def encode(text: str, add_special_tokens: bool) -> SimpleNamespace:
        return SimpleNamespace(ids=[int(word == "drawer") for word in text.split()])

    monkeypatch.setattr(module, "Tokenizer", SimpleNamespace(from_file=lambda path: SimpleNamespace(encode=encode)))
    nodes = SimpleNamespace(input=lambda name, options: ("input", options.format), output=lambda name: "output")
    fakes = {
        "Model": device.model,
        "ModelOptions": MagicMock,
        "RunOptions": MagicMock,
        "Graph": Graph,
        "nodes": nodes,
        "Format": SimpleNamespace(BF16="BF16"),
        "OutputMemory": SimpleNamespace(ZeroCopy="ZeroCopy"),
        "TensorDType": SimpleNamespace(UInt16="UInt16", BFloat16="BFloat16"),
    }
    for name, fake in fakes.items():
        monkeypatch.setattr(module.pyneat, name, fake)
    monkeypatch.setattr(module.pyneat.Tensor, "from_numpy", lambda array, **options: Tensor(array.copy()))
    return module


def write_package(directory: Path) -> Path:
    policy = directory / "policy"
    policy.mkdir(parents=True)
    np.save(policy / "token_embeddings.npy", np.stack([np.full(WIDTH, 5), np.full(WIDTH, 7)]).astype(np.float16))
    steps = np.arange(4, dtype=np.float32).reshape(4, 1, 1, 1)
    np.save(policy / "step_modulation.npy", np.broadcast_to(steps, (4, 1, 67, 1536)))
    ranges = {"action_low": np.full(12, 10, np.float32), "action_high": np.full(12, 30, np.float32)}
    np.savez(policy / "normalization.npz", state_low=STATE_LOW, state_high=STATE_HIGH, **ranges)
    for component in COMPONENTS:
        (directory / f"build_{component}_mpk.tar.gz").touch()
    return directory


def test_command_line_turns_images_state_and_text_into_actions(inference, device, tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    zeros = SimpleNamespace(standard_normal=lambda shape: np.zeros(shape))
    monkeypatch.setattr(inference.np.random, "default_rng", lambda: zeros)
    # Each camera sees its own color inside the policy's crop and white outside it.
    colors = [(200, 40, 10), (20, 180, 60), (30, 70, 220)]
    images = [str(tmp_path / f"{name}.png") for name in ("side_0", "side_1", "wrist")]
    for path, color in zip(images, colors, strict=True):
        image = np.full((256, 256, 3), 255, np.uint8)
        image[6:249, 6:249] = color
        assert cv2.imwrite(path, image[..., ::-1])
    package, output = write_package(tmp_path / "package"), tmp_path / "actions.npy"

    status = inference.main(
        ["--model-package-dir", str(package), "--input", *images, "--state", *["1.5"] * 16]
        + ["--instruction", "Drawer!", "--output", str(output)]
    )

    assert status == 0
    assert [component for component, _ in device.calls] == ["vision"] * 3 + ["llm"] + ["action_expert"] * 4
    for (_, (view,)), color in zip(device.calls, colors):
        assert view.bits.shape == (252, 252, 3) and (view.bits == color).all()

    # The MLA reads the inputs in the order of surgery.py's INPUTS.
    text_embeddings, *image_tokens, text_mask = device.calls[3][1]
    for camera, tokens in enumerate(image_tokens, start=1):
        np.testing.assert_array_equal(tokens.bits, bfloat16(camera, 81, WIDTH).bits)
    padding = int((values(text_mask) < 0).sum())
    assert (values(text_mask)[..., :padding] == np.float32(-9984)).all() and padding > 0
    assert not values(text_mask)[..., padding:].any() and not values(text_embeddings)[:, :padding].any()
    assert values(text_embeddings)[0, padding:, 0].tolist()[-1] == 7

    for step, (_, inputs) in enumerate(device.calls[4:]):
        state, noisy_actions, modulation, first_keys_values, mask, *keys_values = inputs
        assert (values(noisy_actions) == step * 0.125).all() and (values(modulation) == step).all()
        assert values(state)[0, 0, :17].tolist() == [0.5] * 4 + [0] + [0.5] * 11 + [0]
        assert [first_keys_values, *keys_values] == device.outputs["llm"] and mask is text_mask
    # 0.5 on the scale from -1 to 1 lies three quarters of the way from 10 to 30.
    np.testing.assert_allclose(np.load(output), np.full((16, 12), 25))
    assert sorted(device.closed) == sorted(COMPONENTS)


@pytest.mark.parametrize(
    ("component", "outputs", "message"),
    [
        ("llm", [], "llm returned nothing"),
        ("action_expert", [bfloat16(np.nan, 50, 128)], "non-finite actions"),
    ],
)
def test_a_failed_request_closes_every_runner(inference, device, tmp_path, component, outputs, message):
    policy = inference.Gr00t_N1_6_Robocasa(write_package(tmp_path / "package"))
    device.outputs[component] = outputs

    with pytest.raises((RuntimeError, ValueError), match=message):
        policy.infer([np.zeros((8, 8, 3), np.uint8)] * 3, np.ones(16), "drawer")

    assert sorted(device.closed) == sorted({name for name, _ in device.calls})
    assert not policy._runners


def test_tensors_hold_the_nearest_bfloat16_value_and_can_be_read_twice(inference):
    policy = inference.Gr00t_N1_6_Robocasa
    # BF16 steps by 1/128 above 1. The second and third values lie halfway between two steps.
    tensor = policy.tensor(np.array([-2.5, 1 + 1 / 256, 1 + 3 / 256, 1 + 1.1 / 256]))

    nearest = [-2.5, 1, 1 + 2 / 128, 1 + 1 / 128]
    assert policy.array(tensor).tolist() == nearest
    # The MLA can still read the tensor.
    assert values(tensor).tolist() == nearest


def test_vision_runs_while_the_next_image_is_prepared(inference, device, tmp_path, monkeypatch):
    policy = inference.Gr00t_N1_6_Robocasa(write_package(tmp_path / "package"))
    started = []

    def camera_view(image: np.ndarray) -> np.ndarray:
        started.append((len(device.calls), device.encoded))
        return image

    monkeypatch.setattr(policy, "camera_view", camera_view)
    policy.encode_prefix([np.zeros((8, 8, 3), np.uint8)] * 3, np.ones(16), "drawer")

    # The runs started and the results read before each image.
    assert started == [(0, 0), (1, 0), (2, 0)]


def test_throughput_reads_the_next_request_while_it_denoises(load_script, monkeypatch):
    performance = load_script("performance")
    for name, value in {"WARMUP_RUNS": 1, "MEASURED_RUNS": 3, "MIN_DURATION_S": 0}.items():
        monkeypatch.setattr(performance, name, value)
    encoded = []
    # Each request after the first is read during the denoising of the one before it, or this times out.
    overlap = threading.Barrier(2, timeout=10)

    def encode_prefix(image: str) -> int:
        encoded.append(image)
        if len(encoded) > 1:
            overlap.wait()
        return len(encoded)

    policy = SimpleNamespace(encode_prefix=encode_prefix, denoise_actions=lambda noise, prefix: overlap.wait())

    throughput = performance.measure_throughput(policy, SimpleNamespace(inputs=("image",), noise="noise"))

    # The warm-up is not counted, and nothing denoises the request that was read last.
    assert throughput.runs == 3 and len(encoded) == 5


def test_a_run_that_fails_while_timed_stops_the_monitor(load_script, monkeypatch):
    performance = load_script("performance")
    monitor = MagicMock()
    monkeypatch.setattr(performance.pyneat, "TelemetryMonitor", lambda: monitor)

    with pytest.raises(RuntimeError, match="llm returned nothing"):
        performance.measure_rate(MagicMock(side_effect=RuntimeError("llm returned nothing")))

    monitor.start.assert_called_once_with()
    monitor.stop.assert_called_once_with()


def test_the_benchmark_and_a_request_pass_inputs_in_the_order_of_the_mla(
    inference, device, load_script, tmp_path, monkeypatch
):
    pytest.importorskip("cv2")
    performance, surgery = load_script("performance"), load_script("surgery")
    channels_last = load_script("utils.compile_helpers").channels_last
    for name, value in {"WARMUP_RUNS": 1, "MEASURED_RUNS": 2, "MIN_DURATION_S": 0}.items():
        monkeypatch.setattr(performance, name, value)
    request = performance.synthetic_request(256, "drawer")

    with inference.Gr00t_N1_6_Robocasa(write_package(tmp_path / "package")) as policy:
        policy.infer(*request.inputs, noise=request.noise)
        assert performance.measure_throughput(policy, request).runs == 2
        alone = performance.component_inputs(policy, request)

    for component in ("llm", "action_expert"):
        runs = [inputs for name, inputs in [*device.calls, *alone.items()] if name == component]
        shapes = {tuple(tensor.bits.shape for tensor in inputs) for inputs in runs}
        assert shapes == {tuple(map(tuple, channels_last(surgery.INPUTS[component]).values()))}


def test_a_component_is_timed_in_the_runner_of_a_request(load_script, monkeypatch):
    performance = load_script("performance")
    for name, value in {"WARMUP_RUNS": 1, "MEASURED_RUNS": 3, "MIN_DURATION_S": 0}.items():
        monkeypatch.setattr(performance, name, value)
    calls = []
    policy = SimpleNamespace(
        run=lambda component, inputs: calls.append("run"),
        push=lambda component, inputs: calls.append("push"),
        pull=lambda component: calls.append("pull"),
    )

    latencies, throughput = performance.measure_component(policy, "llm", [])

    # One warm-up and three timed runs, then three more with a second run always waiting.
    assert calls == ["run"] * 4 + ["push"] + ["run"] * 3 + ["pull"]
    assert len(latencies) == throughput.runs == 3


def test_a_component_report_joins_the_policys_times_and_cores_mla_statistics(load_script, monkeypatch, tmp_path):
    performance = load_script("performance")

    class CoreResult(SimpleNamespace):
        """A result that, like Core's, turns into JSON only through save()."""

        def save(self, path: Path) -> None:
            path.write_text(json.dumps(self.saved | {k: v for k, v in vars(self).items() if k in self.saved}))

    monkeypatch.setattr(performance.pyneat, "BenchmarkReport", lambda: CoreResult(saved=CORE_REPORT))
    monkeypatch.setattr(performance.pyneat, "__version__", "0.6.2", raising=False)
    monkeypatch.setattr(performance.pyneat, "build_info", lambda: {})
    model = SimpleNamespace(benchmark=lambda options: CoreResult(saved=CORE_REPORT))
    telemetry = CoreResult(saved=CORE_REPORT["telemetry"] | {"status": "the policy's"})

    report = performance.component_report("llm", model, [0.25, 0.75], performance.Throughput(30, 10, telemetry))

    saved = json.loads(report.save(tmp_path).read_text())
    assert (saved["metrics"]["latency_avg_ms"], saved["metrics"]["throughput_fps"]) == (500, 3)
    assert saved["telemetry"]["status"] == "the policy's"
    for statistics in ("mla_layer_stats", "mla_stage_stats"):
        assert saved["components"]["llm"][statistics] == CORE_REPORT[statistics]


def test_failed_request_stops_the_benchmark_before_timing(inference, load_script, tmp_path, monkeypatch):
    performance = load_script("performance")
    events = []

    def infer(self, images, state, instruction, *, noise):
        events.append((len(images), state.shape, bool(instruction), noise.shape))
        raise RuntimeError("the request failed")

    monkeypatch.setattr(inference.Gr00t_N1_6_Robocasa, "infer", infer)
    monkeypatch.setattr(inference.Gr00t_N1_6_Robocasa, "close", lambda self: events.append("closed"))
    for stage in ("measure_latency", "measure_throughput", "measure_component"):
        monkeypatch.setattr(performance, stage, lambda *_: events.append("timed"))
    package, output = write_package(tmp_path / "package"), tmp_path / "output"
    mpks = [f"--mpk={component}={package}/build_{component}_mpk.tar.gz" for component in COMPONENTS]

    with pytest.raises(RuntimeError, match="the request failed"):
        performance.main([*mpks, "--resources", str(package), "--output", str(output)])

    assert events == [(3, (16,), True, (50, 128)), "closed"]
    assert not output.exists()


def test_policy_rejects_requests_it_cannot_represent(inference, tmp_path):
    policy = inference.Gr00t_N1_6_Robocasa(write_package(tmp_path / "package"))

    with pytest.raises(ValueError, match="tokens too long"):
        policy.text_tensors("drawer " * 90)
    with pytest.raises(ValueError, match="16 finite state values"):
        policy.state_tensor(np.full(16, np.nan))
    with pytest.raises(ValueError, match="uint8 RGB"):
        list(policy.frame_tensors([np.zeros((8, 8, 3), np.float32)] * 3))
    with pytest.raises(ValueError, match="expected 3 images"):
        list(policy.frame_tensors([np.zeros((8, 8, 3), np.uint8)] * 2))

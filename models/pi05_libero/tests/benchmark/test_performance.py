"""Check π0.5's command line, the tensors its components exchange and the published speed report."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import jsonschema
import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

WIDTH = 2048
SCHEMA = Path(__file__).parents[4] / "schemas" / "model-report.schema.json"
CORE_REPORT = json.loads((SCHEMA.parents[1] / "tests" / "fixtures" / "core-benchmark-report.json").read_text())
WORDS = "<bos> Task: open the drawer drawer, State: -1 0 64 128 255 128; 255; Action:".split()


def test_performance_meets_its_expected_values(performance, model_dir, build_profile):
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_performance_reports_the_mla_times_core_can_measure(performance):
    assert set(performance["components"]) == {"vision", "llm", "action_expert"}
    for name, component in performance["components"].items():
        if name == "action_expert":
            assert component["mla_stage_stats"]["status"].startswith("unavailable")
            continue
        assert component["mla_stage_stats"]["status"] == "ok"
        # The compiler writes the LLM's layer statistics as YAML that Neat cannot read. Remove this exception once a
        # published report has them.
        assert name == "llm" or component["mla_layer_stats"]["status"] == "ok"


@pytest.fixture
def package(tmp_path):
    policy = tmp_path / "package" / "policy"
    policy.mkdir(parents=True)
    # Each row holds its token's number as BF16, the upper half of FP32.
    rows = np.repeat(np.arange(len(WORDS), dtype=np.float32)[:, None], WIDTH, axis=1)
    np.save(policy / "token_embeddings.npy", (rows.view(np.uint32) >> 16).astype(np.uint16))
    # Each denoising step's table holds the step's number.
    steps = np.arange(10, dtype=np.float32)[:, None, None]
    np.save(policy / "time_modulation.npy", np.tile(steps, (1, 37, 3072)))
    np.savez(
        policy / "normalization.npz",
        state_mean=np.zeros(8),
        state_std=np.ones(8),
        action_mean=np.arange(7.0),
        action_std=np.full(7, 2.0),
    )
    for component in ("vision", "llm", "action_expert"):
        (policy.parent / f"pi05_libero_w8a16_{component}_mpk.tar.gz").touch()
    return policy.parent


class WordTokenizer:
    """Turns each word into its number in WORDS, so a test reads the prompt back from the embeddings."""

    def token_to_id(self, word):
        return WORDS.index(word)

    def encode(self, text, add_special_tokens):
        return SimpleNamespace(ids=[WORDS.index(word) for word in text.split()])


class Runner:
    """Answers each component with tensors of its output shapes, and keeps the inputs."""

    def __init__(self, component, shapes, calls):
        self.component, self.shapes, self.calls, self.outputs = component, shapes, calls, []

    def push(self, inputs):
        self.calls.append((self.component, inputs))
        # Image tokens hold their image's largest value, and the LLM's outputs 1 to 18. Ten steps move the noise by 1.
        values = {"vision": (inputs[0].max(),), "llm": range(1, 19), "action_expert": (-1,)}[self.component]
        shaped = zip(self.shapes, values, strict=True)
        # Views of memory they do not own, as Neat's outputs are.
        self.outputs.append([np.broadcast_to(np.float32(value), shape) for shape, value in shaped])
        return True

    def pull(self, timeout_ms):
        return SimpleNamespace(tensors=self.outputs.pop(0))

    def close(self):
        self.calls.append(("closed", self.component))


@pytest.fixture
def inference(load_script, monkeypatch):
    module, surgery = load_script("inference"), load_script("surgery")
    channels_last = load_script("utils.compile_helpers").channels_last
    module.calls = []

    def runner(component):
        return Runner(component, channels_last(surgery.OUTPUTS[component]).values(), module.calls)

    def model(path, options):
        (component,) = [name for name in module.Pi05Libero.COMPONENTS if f"_{name}_mpk" in path]
        return SimpleNamespace(
            build=lambda inputs, run_options: runner(component),
            inference=lambda: component,
            benchmark=lambda options: Saved(**CORE_REPORT),
            execution_plan=lambda: SimpleNamespace(to_json=lambda: json.dumps({"model": component})),
        )

    class Graph:
        """The graph around one component's inference(), which stands for the component's name here."""

        def __init__(self, name):
            self.nodes = []

        def add(self, node):
            self.nodes.append(node)

        def build(self, inputs, options):
            return runner(self.nodes[1])

    monkeypatch.setattr(module.pyneat, "Model", model)
    monkeypatch.setattr(module.pyneat, "Graph", Graph)
    monkeypatch.setattr(module, "Tokenizer", SimpleNamespace(from_file=lambda path: WordTokenizer()))
    monkeypatch.setattr(module.pyneat.Tensor, "from_numpy", lambda array, **options: array)
    monkeypatch.setattr(module.Pi05Libero, "tensor", staticmethod(lambda array: np.array(array, np.float32)))
    monkeypatch.setattr(module.Pi05Libero, "array", staticmethod(lambda tensor: tensor))
    return module


def test_command_line_turns_images_state_and_text_into_actions(inference, load_script, package, tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    surgery, channels_last = load_script("surgery"), load_script("utils.compile_helpers").channels_last
    zeros = SimpleNamespace(standard_normal=lambda shape: np.zeros(shape))
    monkeypatch.setattr(inference.np.random, "default_rng", lambda: zeros)
    images = [str(tmp_path / f"{name}.png") for name in ("scene", "wrist")]
    # The scene camera is black. The wrist camera is pure red, which OpenCV writes as its third channel.
    assert cv2.imwrite(images[0], np.zeros((64, 64, 3), np.uint8))
    assert cv2.imwrite(images[1], np.full((64, 128, 3), (0, 0, 200), np.uint8))
    output = tmp_path / "actions.npy"

    status = inference.main(
        ["--model-package-dir", str(package), "--input", *images, "--output", str(output)]
        + ["--state", "-2", "-1", "-0.5", "0", "0.999", "3", "3", "3", "--instruction", " open the_drawer\n"]
    )

    assert status == 0
    assert [name for name, _ in inference.calls[:13]] == ["vision"] * 2 + ["llm"] + ["action_expert"] * 10
    *image_tokens, prompt_embeddings, prefix_padding = inference.calls[2][1]
    assert [tokens.max() for tokens in image_tokens] == [0, 200]
    assert inference.calls[1][1][0][0, 0].tolist() == [200, 0, 0]

    tokens = np.rint(prompt_embeddings[0, 0, :, 0] / np.sqrt(WIDTH)).astype(int)
    prompt = "<bos> Task: open the drawer, State: -1 0 64 128 255 255 255 255; Action:".split()
    assert tokens[: len(prompt)].tolist() == [WORDS.index(word) for word in prompt]
    used = 512 + len(prompt)
    assert not prefix_padding[..., :used].any() and (prefix_padding[..., used:] == 1).all()

    # Neat matches inputs by position, in the order the compiled packages list them.
    noisy_actions, time_modulation, action_rotary, first_states, padding, *later_states = inference.calls[4][1]
    assert list(surgery.INPUTS["llm"])[-2:] == ["prompt_embeddings", "prefix_padding"]
    assert list(surgery.INPUTS["action_expert"]) == (
        ["noisy_actions", "time_modulation", "action_rotary", "prefix_states_0", "prefix_padding"]
        + list(surgery.OUTPUTS["llm"])[1:]
    )
    np.testing.assert_allclose(noisy_actions, 0.1)
    assert [inputs[1].flat[0] for _, inputs in inference.calls[3:13]] == list(range(10))
    assert padding is prefix_padding
    assert [tensor.max() for tensor in (first_states, *later_states)] == list(range(1, 19))
    # The compiled packages accept these shapes only.
    sent = {"prompt_embeddings": prompt_embeddings, "prefix_padding": prefix_padding, "noisy_actions": noisy_actions}
    sent |= {"time_modulation": time_modulation, "action_rotary": action_rotary}
    expected = channels_last(surgery.INPUTS["llm"] | surgery.INPUTS["action_expert"])
    assert {name: list(tensor.shape) for name, tensor in sent.items()} == {name: expected[name] for name in sent}
    # The first action follows the last used token.
    np.testing.assert_allclose(action_rotary[0, 0, 0, [0, 128]], [np.cos(used), np.sin(used)], atol=1e-5)
    np.testing.assert_allclose(np.load(output), np.tile(np.arange(7) + 2, (50, 1)), rtol=1e-5)


def test_tensors_hold_bf16_rounded_to_the_nearest_value(load_script, monkeypatch):
    inference = load_script("inference")
    monkeypatch.setattr(
        inference.pyneat.Tensor, "from_numpy", lambda bits, **_: SimpleNamespace(to_numpy=lambda copy: bits)
    )
    # BF16 keeps 7 bits after the point. Halfway between two values, the even one wins.
    step = 2**-7

    tensor = inference.Pi05Libero.tensor([1 + 0.4 * step, 1 + 0.5 * step, 1 + 1.5 * step, -1 - 0.6 * step, 0])

    assert inference.Pi05Libero.array(tensor).tolist() == [1, 1, 1 + 2 * step, -1 - step, 0]
    assert tensor.dtype is inference.pyneat.TensorDType.BFloat16


def test_long_instructions_are_cut_and_bad_requests_refused(inference, package):
    policy = inference.Pi05Libero(package)

    _, padding, _ = policy.text_tensors(np.zeros(8), "drawer " * 400)
    assert int((padding == 0).sum()) == 512 + 200
    with pytest.raises(ValueError, match="8 finite state values"):
        policy.text_tensors(np.full(8, np.nan), "open")
    with pytest.raises(ValueError, match="uint8 RGB"):
        policy.frame_tensors([np.zeros((8, 8, 3), np.float32)] * 2)
    with pytest.raises(ValueError, match="at most 4096"):
        inference.Pi05Libero(package, max_frame_width=5000)
    with pytest.raises(ValueError, match="exceeds the configured 1280x720"):
        policy.frame_tensors([np.zeros((8, 8, 3), np.uint8), np.zeros((1080, 1920, 3), np.uint8)])


def test_a_failed_request_closes_every_runner(inference, package, monkeypatch):
    pull = Runner.pull
    monkeypatch.setattr(Runner, "pull", lambda self, ms: None if self.component == "action_expert" else pull(self, ms))
    images, noise = [np.zeros((8, 8, 3), np.uint8)] * 2, np.zeros((50, 32))
    policy = inference.Pi05Libero(package)

    with pytest.raises(RuntimeError, match="action_expert returned nothing"):
        policy.infer(images, np.zeros(8), "open the drawer", noise=noise)

    closed = {component for name, component in inference.calls if name == "closed"}
    assert closed == set(policy.COMPONENTS)


class PipelinePolicy:
    """Counts both halves of a request, and can fail in one denoising run."""

    def __init__(self, failing_request=None):
        self.failing_request, self.encoded, self.finished = failing_request, 0, 0

    def encode_prefix(self, images, state, instruction):
        self.encoded += 1
        return self.encoded

    def denoise_actions(self, noise, prefix):
        self.finished += 1
        assert prefix == self.finished
        if self.finished == self.failing_request:
            raise RuntimeError("denoising failed")


class Saved(SimpleNamespace):
    """A Core result whose save() writes its fields as the JSON Core would."""

    def save(self, path):
        Path(path).write_text(json.dumps(vars(self)), encoding="utf-8")


@pytest.fixture
def pipeline(load_script, monkeypatch):
    """performance.py with one warm-up run, three measured ones and a monitor that records its state."""
    performance = load_script("performance")
    monitor = SimpleNamespace(active=False)
    monitor.start = lambda: setattr(monitor, "active", True)
    monitor.stop = lambda: setattr(monitor, "active", False) or Saved(**CORE_REPORT["telemetry"])
    monkeypatch.setattr(performance.pyneat, "TelemetryMonitor", lambda: monitor)
    monkeypatch.setattr(performance.pyneat, "BenchmarkReport", lambda: Saved(**CORE_REPORT))
    monkeypatch.setattr(performance.pyneat, "__version__", "0.6.2", raising=False)
    monkeypatch.setattr(performance.pyneat, "build_info", lambda: {"version": "0.6.2"})
    settings = {"WARMUP_RUNS": 1, "MEASURED_RUNS": 3, "MIN_DURATION_S": 0, "INSTRUCTION": "open the drawer"}
    for name, value in settings.items():
        monkeypatch.setattr(performance, name, value)
    request = SimpleNamespace(inputs=(["scene", "wrist"], None, None), noise=None)
    return SimpleNamespace(performance=performance, monitor=monitor, request=request)


def test_throughput_counts_only_the_requests_after_the_warm_up(pipeline):
    policy = PipelinePolicy()

    throughput = pipeline.performance.measure_throughput(policy, pipeline.request)

    # One warm-up, three timed requests, and the prefix that was read while the last one was denoised.
    assert throughput.runs == 3 and (policy.finished, policy.encoded) == (4, 5)
    assert not pipeline.monitor.active


def test_a_request_that_fails_while_timed_stops_the_monitor(pipeline):
    with pytest.raises(RuntimeError, match="denoising failed"):
        pipeline.performance.measure_throughput(PipelinePolicy(failing_request=3), pipeline.request)

    assert not pipeline.monitor.active


def test_each_component_is_timed_through_the_runner_a_request_uses(pipeline, monkeypatch):
    calls = []
    policy = SimpleNamespace(
        run=lambda name, inputs: calls.append("run"),
        push=lambda name, inputs: calls.append("push"),
        pull=lambda name: calls.append("pull"),
    )

    latencies, throughput = pipeline.performance.measure_component(policy, "llm", ["tokens"])

    # One warm-up and three timed runs, then three timed runs behind one that is already waiting.
    assert calls == ["run"] * 4 + ["push"] + ["run"] * 3 + ["pull"]
    assert len(latencies) == throughput.runs == 3
    assert not pipeline.monitor.active


def test_the_report_holds_the_request_and_each_component(inference, pipeline, load_script, package, tmp_path):
    performance, surgery = pipeline.performance, load_script("surgery")
    channels_last = load_script("utils.compile_helpers").channels_last
    arguments = ["--output", str(tmp_path / "output"), "--resources", str(package)]
    for component in performance.Pi05Libero.COMPONENTS:
        arguments += ["--mpk", f"{component}={package}/pi05_libero_w8a16_{component}_mpk.tar.gz"]

    performance.main(arguments)

    report = json.loads((tmp_path / "output" / "model-report.json").read_text())
    jsonschema.Draft202012Validator(json.loads(SCHEMA.read_text())).validate(report)
    assert list(report["components"]) == ["vision", "llm", "action_expert"]
    for name, component in report["components"].items():
        assert component["workload"].startswith(f"{name} alone, on ")
        # Core gives the MLA times it can measure, and the script its own latency and rate.
        unavailable = {"status": performance.MLA_STATS_UNAVAILABLE, "stages": []}
        assert component["mla_stage_stats"] == (
            unavailable if name == "action_expert" else CORE_REPORT["mla_stage_stats"]
        )
        assert component["metrics"]["latency_avg_ms"] != CORE_REPORT["latency_ms"]
    # Requests and components alone pass the same tensors, in the order the compiled packages list them.
    for name in ("llm", "action_expert"):
        shapes = {tuple(tuple(x.shape) for x in inputs) for ran, inputs in inference.calls if ran == name}
        assert shapes == {tuple(tuple(shape) for shape in channels_last(surgery.INPUTS[name]).values())}
    # Neat takes 16 separate buffers per run. The LLM's 18 outputs share one, and a copy of each would not.
    steps = [inputs for ran, inputs in inference.calls if ran == "action_expert"]
    assert all(states.base is not None for inputs in steps for states in (inputs[3], *inputs[5:]))


def test_a_failing_request_stops_the_benchmark_before_timing(load_script, tmp_path, monkeypatch):
    performance = load_script("performance")
    policy_class, events = performance.Pi05Libero, []

    def infer(self, *inputs, noise):
        events.append("infer")
        raise RuntimeError("prediction failed")

    monkeypatch.setattr(policy_class, "load_policy_files", lambda self, directory: None)
    monkeypatch.setattr(policy_class, "infer", infer)
    monkeypatch.setattr(policy_class, "close", lambda self: events.append("close"))
    monkeypatch.setattr(performance, "measure_latency", lambda *arguments: events.append("timed"))
    (tmp_path / "policy").mkdir()
    (tmp_path / "policy" / "normalization.npz").touch()
    arguments = ["--output", str(tmp_path / "output")]
    for component in policy_class.COMPONENTS:
        archive = tmp_path / f"pi05_libero_w8a16_{component}_mpk.tar.gz"
        archive.touch()
        arguments += ["--mpk", f"{component}={archive}"]

    with pytest.raises(RuntimeError, match="prediction failed"):
        performance.main(arguments)

    assert events == ["infer", "close"]
    assert not (tmp_path / "output" / "model-report.json").exists()

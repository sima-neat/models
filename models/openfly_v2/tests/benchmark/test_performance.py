"""Check OpenFlyV2's command line, the memory of a flight, refused requests and the published speed report."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import jsonschema
import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

WIDTH = 1024
VOCABULARY = 200
PROMPT = "<|vision_end|>Instruction:fly to the tower; <|history_token|><|im_end|>"
SCHEMA = Path(__file__).parents[4] / "schemas" / "model-report.schema.json"
CORE_REPORT = json.loads((SCHEMA.parents[1] / "tests" / "fixtures" / "core-benchmark-report.json").read_text())


def test_performance_meets_its_expected_values(performance, model_dir, build_profile):
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_performance_reports_every_component_on_the_mla(performance):
    assert set(performance["components"]) == {"vision", "llm", "action_expert"}
    for name, component in performance["components"].items():
        assert component["mla_stage_stats"]["status"] == "ok"
        # The compiler writes one cycle count of the LLM's last part in a form that Neat cannot read, so the LLM has no
        # layer times.
        if name != "llm":
            assert component["mla_layer_stats"]["status"] == "ok"


class Tokenizer:
    """The heading and the system text at their real lengths, and one token per word of the instruction."""

    @staticmethod
    def from_file(path):
        return Tokenizer()

    def encode(self, text, add_special_tokens):
        fixed = {"Recent": range(120, 124), "<|im_start|>system": range(100, 120)}
        return SimpleNamespace(ids=list(fixed.get(text.split()[0], range(1, len(text.split()) + 1))))


class Runner:
    """Answers each component as a network would, with the inputs kept. The next run overwrites its last outputs."""

    def __init__(self, component, calls):
        self.component, self.calls, self.outputs = component, calls, []

    def push(self, inputs):
        self.calls.append((self.component, inputs))
        for tensor in self.outputs:
            tensor.bits[:] = 0
        self.outputs = getattr(self, self.component)()
        return True

    def pull(self, timeout_ms):
        return SimpleNamespace(tensors=self.outputs)

    def vision(self):
        # Each frame's tokens hold the number of the request, so a test can find them again.
        requests = sum(name == "vision" for name, _ in self.calls)
        return [bf16(np.full((1, 1, 60, WIDTH), requests))]

    def llm(self):
        # Each attention layer's keys and values hold the layer's place.
        keys_values = [bf16(np.full((1, 4, 512, 256), layer)) for layer in range(6)]
        # The second motion template wins, with a length of softplus(0) and a turn of pi / 4. The MLA pads the four
        # logits to eight values.
        return [*keys_values, bf16([[[[0, 1, 0, 0, 9, 9, 9, 9]]]]), bf16([[[[9, 9, 0, 0.25, 9, 9, 9, 9]]]])]

    def action_expert(self):
        # Four velocities a step, padded to eight values.
        return [bf16(np.tile(np.repeat([0.125, 9], 4), (1, 1, 12, 1)))]

    def close(self):
        self.calls.append(("closed", self.component))


class Tensor:
    """BF16 bits that, as on Neat 0.6.2, only become a NumPy array as integers."""

    def __init__(self, bits, **options):
        assert bits.dtype in (np.uint8, np.uint16)
        self.bits, self.dtype = bits.copy(), "UInt16"

    def to_numpy(self, *, copy):
        assert self.dtype == "UInt16"
        return self.bits.copy() if copy else self.bits


def bf16(values):
    tensor = Tensor((np.array(values, np.float32).view(np.uint32) >> 16).astype(np.uint16))
    tensor.dtype = "BFloat16"
    return tensor


def floats(tensor):
    assert tensor.dtype == "BFloat16"
    return (tensor.bits.astype(np.uint32) << 16).view(np.float32)


@pytest.fixture
def package(tmp_path):
    """A package whose environments span -1 to 1 in one and -2 to 2 in the other."""
    policy = tmp_path / "package" / "policy"
    policy.mkdir(parents=True)
    # Each row holds its token's number as BF16, the upper half of FP32.
    rows = np.repeat(np.arange(VOCABULARY, dtype=np.float32)[:, None], WIDTH, axis=1)
    np.save(policy / "token_embeddings.npy", (rows.view(np.uint32) >> 16).astype(np.uint16))
    ranges = np.array([[[-1] * 4, [1] * 4], [[-2] * 4, [2] * 4]], np.float32)
    # The noise along x also moves y at the same step.
    cholesky = np.eye(36, dtype=np.float32)
    cholesky[1::3, ::3] = np.eye(12)
    names = np.array(["env_airsim_18", "env_airsim_26"])
    np.savez(policy / "normalization.npz", environments=names, state_range=ranges, action_range=ranges)
    np.savez(
        policy / "motion_prior.npz",
        length_scale=np.float32([1, 2]),
        max_normalized_length=np.float32(2),
        max_abs_yaw=np.float32(1.5),
        noise_scale=np.float32(0.25),
        noise_cholesky=np.stack([cholesky] * 4),
        template_yaw=np.zeros((4, 12), np.float32),
        template_z=np.full((4, 12), 0.25, np.float32),
        # Only the second template moves forward.
        template_distance=np.float32([[0], [0.5], [0], [0]]) * np.ones(12, np.float32),
    )
    for component in ("vision", "llm", "action_expert"):
        (policy.parent / f"openfly_v2_w8a16_{component}_mpk.tar.gz").touch()
    return policy.parent


@pytest.fixture
def inference(load_script, monkeypatch):
    module = load_script("inference")
    module.calls = []

    def model(path, options):
        (component,) = [name for name in module.OpenflyV2.COMPONENTS if f"_{name}_mpk" in path]
        assert options.inference_terminal.mla_only is True
        if component == "vision":
            normalize = options.preprocess.normalize
            assert (normalize.mean, normalize.stddev) == ([0.5] * 3, [0.5] * 3)
            return SimpleNamespace(build=lambda inputs, run_options: runner(component, run_options))
        # Model.build() would convert the inputs of the others, so only inference() is here.
        return SimpleNamespace(inference=lambda: component)

    def runner(component, options):
        assert options.output_memory is module.pyneat.OutputMemory.ZeroCopy
        return Runner(component, module.calls)

    class Graph:
        def __init__(self, name):
            self.nodes = []

        def add(self, node):
            self.nodes.append(node)

        def build(self, inputs, options):
            source, component, _ = self.nodes
            assert source.format is module.pyneat.Format.BF16
            return runner(component, options)

    dtypes = SimpleNamespace(BFloat16="BFloat16", UInt16="UInt16")
    nodes = SimpleNamespace(input=lambda name, options: options, output=lambda name: name)
    fakes = {"Model": model, "Graph": Graph, "TensorDType": dtypes, "nodes": nodes}
    fakes["Tensor"] = SimpleNamespace(from_numpy=Tensor)
    # Every call returns options of its own, as Neat's classes do.
    fakes |= {name: lambda: MagicMock() for name in ("ModelOptions", "RunOptions", "InputOptions")}
    for name, value in fakes.items():
        monkeypatch.setattr(module.pyneat, name, value)
    monkeypatch.setattr(module, "Tokenizer", Tokenizer)
    return module


def test_command_line_turns_a_flights_frames_into_waypoints(inference, package, tmp_path, monkeypatch):
    zeros = SimpleNamespace(standard_normal=lambda shape: np.zeros(shape))
    monkeypatch.setattr(inference.np.random, "default_rng", lambda: zeros)
    frames = [str(tmp_path / f"{index}.png") for index in range(2)]
    for frame in frames:
        inference.Image.fromarray(np.zeros((360, 640, 3), np.uint8)).save(frame)
    output = tmp_path / "waypoints.npy"

    status = inference.main(
        ["--model-package-dir", str(package), "--instruction", "fly to the tower", "--output", str(output)]
        + ["--input", *frames, "--state", "0", "0", "0", "0", "--state", "0.5", "0", "0", "9"]
    )

    assert status == 0
    # Each step is 0.5 * ln 2 long and turns by a 12th of pi / 4. The velocity then takes 0.125 off every value.
    np.testing.assert_allclose(np.load(output), np.tile([0.2208, -0.1023, 0.0483, -0.125], (2, 12, 1)), atol=1e-4)
    assert [name for name, _ in inference.calls[:6]] == ["vision", "llm", "action_expert"] * 2
    first, second = ([floats(tensor) for tensor in inputs] for name, inputs in inference.calls if name == "llm")
    prefix, step_weights, waypoints, images, mask, state = second

    # The state is scaled and clipped, then padded.
    np.testing.assert_allclose(state.ravel(), [0.5, 0, 0, 1] + [0] * 12)
    # Without a memory the prefix is the system text, the image and the prompt.
    text = 156 + len(PROMPT.split())
    np.testing.assert_array_equal(first[4].ravel(), [-16384] * 76 + [0] * (text - 76) + [-16384] * (512 - text))
    tokens = [*range(100, 120), *[1] * 60, *range(1, len(PROMPT.split()) + 1)]
    np.testing.assert_array_equal(first[0][0, 0, :, 0], [0] * 76 + tokens + [0] * (512 - text))
    # The 12 equal waypoints flown since make two events: the first waypoint alone, then all of them.
    np.testing.assert_array_equal(np.flatnonzero(mask == 0), range(76 - 4 - 2 * 6, text))
    np.testing.assert_array_equal(prefix[0, 0, 60:64, 0], range(120, 124))
    assert not waypoints[0, :10].any() and not waypoints[0, 10, 1:].any() and not waypoints[0, 11, 12:].any()
    np.testing.assert_allclose(waypoints[0, 11, :12], np.load(output)[0], rtol=2**-8)
    np.testing.assert_allclose(step_weights[0, 10:, 0].sum(axis=1), 1, rtol=2**-8)
    np.testing.assert_allclose(step_weights[0, 11, 0, :13], [1 / 12] * 12 + [0], rtol=2**-8)
    # Both events start at the first frame, and the last ends next to the second.
    np.testing.assert_array_equal(images[0, 0, ::60, 0], [0] * 10 + [1, 1, 2])


def test_the_action_expert_starts_from_the_predicted_motion(inference, package):
    policy = inference.OpenflyV2(package, environment="env_airsim_26")
    noise = np.zeros((12, 4), np.float32)
    noise[3] = 1, 0, 0, 0.5

    policy.infer(np.zeros((360, 640, 3), np.uint8), np.zeros(4), "fly to the tower", inference.Flight(), noise=noise)
    state, actions, rotary, first, mask, *later = inference.calls[2][1]

    # Lengths and value ranges are twice those above, so the scaled path is the same.
    expected = np.tile([0.3458, 0.0227, 0.1733, 0], (12, 1))
    expected[3] += 0.25, 0.25, 0, 0.5
    np.testing.assert_allclose(floats(actions)[0, 0], expected, rtol=2**-8, atol=1e-4)
    assert (mask, state) == tuple(inference.calls[1][1][4:])
    # The LLM's keys and values reach the action expert as they are, in the order of its layers.
    assert [floats(tensor).max() for tensor in (first, *later)] == list(range(6))
    # 76 memory and 20 system tokens, 10 positions of the image and the prompt come first.
    angles = np.outer(106 + len(PROMPT.split()) + np.arange(13), 10_000_000.0 ** (-np.arange(32) / 32))
    np.testing.assert_allclose(
        floats(rotary)[0, 0], np.concatenate([np.cos(angles), np.sin(angles)], axis=1), rtol=2**-8
    )


def test_values_round_to_the_nearest_bf16(inference):
    # Steps of 2 ** -7 follow 1. A value halfway between two goes to the even one.
    values = np.float32([1, 1 + 2**-8, 1 + 3 * 2**-8, -1 - 0.9 * 2**-7, 0, -16384])

    tensor = inference.OpenflyV2.tensor(values)

    rounded = [1, 1, 1 + 2**-6, -1 - 2**-7, 0, -16384]
    np.testing.assert_array_equal(inference.OpenflyV2.array(tensor), rounded)
    # Reading a tensor leaves it BF16 for the next component.
    np.testing.assert_array_equal(floats(tensor), rounded)


def test_the_onnx_baseline_runs_the_same_request(inference, package, load_script, monkeypatch):
    baseline, surgery = load_script("baseline_accuracy"), load_script("surgery")
    fed = {}
    interfaces = {name: shapes for part in surgery.COMPONENTS for name, shapes in surgery.parts(part).items()}

    def open_session(path):
        inputs, outputs = interfaces[path.stem]

        def run(names, feed):
            assert {name: list(value.shape) for name, value in feed.items()} == inputs
            fed.update(feed)
            return [np.zeros(shape, np.float32) for shape in outputs.values()]

        nodes = ([SimpleNamespace(name=name) for name in names] for names in (inputs, outputs))
        return SimpleNamespace(run=run, **dict(zip(("get_inputs", "get_outputs"), map(lambda n: lambda: n, nodes))))

    monkeypatch.setattr(baseline.onnx_baseline, "open_session", open_session)
    policy, flight = baseline.FP32Policy(package / "policy"), inference.Flight()

    for _ in range(2):
        waypoints = policy.infer(np.zeros((504, 896, 3), np.uint8), np.zeros(4), "fly", flight)

    assert waypoints.shape == (12, 4) and np.isfinite(waypoints).all()
    # The graphs read the system text's embeddings as FP32 values.
    np.testing.assert_array_equal(fed["prefix_embeddings"][0, 0, 0, 76:96], range(100, 120))


def test_an_event_ends_where_the_motion_changes_or_after_40_steps(inference):
    flight = inference.Flight()
    assert flight.event_ends() == []

    # The motion changes at rows 3, 10 and 12. The first and the last come less than 4 steps after an event's end.
    speeds = np.zeros((60, 4), np.float32)
    speeds[3:10, 0], speeds[10:12, 0] = 1, 2
    flight = flight.advanced(speeds, "now")

    assert flight.event_ends() == [0, 0, 10, 50, 59]


def test_the_memory_keeps_the_newest_12_events_and_their_images(inference):
    flight = inference.Flight()
    for request in range(30):
        # Alternating waypoints end an event every fourth step.
        flown = np.tile(np.float32([[1], [-1]]), (6, 4)) if request else np.zeros((0, 4), np.float32)
        flight = flight.advanced(flown, request)

    ends = flight.event_ends()

    assert len(ends) == 13 and set(np.diff(ends)) <= {1, 4, 3} and ends[-1] == 239
    assert flight.step == 348 and len(flight.waypoints) == 240
    # Row 239 is step 347, one before the frame of the last request.
    assert flight.image_at(239) == 29
    assert min(flight.images) == 108


def test_a_failed_request_closes_every_runner_and_can_be_sent_again(inference, package, monkeypatch):
    policy, flight = inference.OpenflyV2(package), inference.Flight()
    request = np.zeros((360, 640, 3), np.uint8), np.zeros(4), "fly", flight
    noise = np.zeros((12, 4), np.float32)
    first = policy.infer(*request, noise=noise)

    with monkeypatch.context() as patch:
        patch.setattr(Runner, "action_expert", lambda self: [])
        with pytest.raises(RuntimeError, match="action_expert returned nothing"):
            policy.infer(*request, noise=noise)
    closed = {component for name, component in inference.calls if name == "closed"}

    assert closed == set(policy.COMPONENTS)
    assert (flight.step, sorted(flight.images)) == (0, [0])
    np.testing.assert_array_equal(flight.answer, first)
    policy.infer(*request, noise=noise)
    assert (flight.step, sorted(flight.images)) == (12, [0, 12])


def test_a_stop_signal_ends_the_motion(inference, package):
    policy = inference.OpenflyV2(package, environment="env_airsim_26")
    normalized = np.full((1, 1, 12, 4), 0.5, np.float32)
    normalized[..., 3] = 0.3
    normalized[0, 0, 7:, 3] = 0.5

    waypoints = policy.robot_waypoints(normalized)

    np.testing.assert_allclose(waypoints[:7], [[1, 1, 1, 0.6]] * 7, rtol=1e-6)
    np.testing.assert_allclose(waypoints[7:], [[0, 0, 0, 1]] * 5)


@pytest.mark.parametrize(("width", "height"), [(1920, 1080), (1280, 800), (896, 504), (1917, 1079), (426, 240)])
def test_strips_resize_a_frame_like_one_whole_resize(inference, width, height):
    pytest.importorskip("PIL")
    frame = np.random.default_rng(0).integers(0, 256, (height, width, 3), np.uint8)
    Image = inference.Image
    whole = Image.fromarray(frame).resize((320, 192), Image.Resampling.BICUBIC)
    np.testing.assert_array_equal(inference.OpenflyV2.resize_frame(frame), np.array(whole))


def test_bad_requests_are_refused(inference, package):
    policy = inference.OpenflyV2(package)
    frame, state, flight = np.zeros((360, 640, 3), np.uint8), np.zeros(4), inference.Flight()

    # The authors' recorded frames are square. Each frame shape needs a package of its own.
    with pytest.raises(ValueError, match="16:9"):
        policy.infer(np.zeros((896, 896, 3), np.uint8), state, "fly", flight)
    with pytest.raises(ValueError, match="4 finite state values"):
        policy.infer(frame, np.full(4, np.nan), "fly", flight)
    with pytest.raises(ValueError, match="shorten it"):
        policy.infer(frame, state, "fly " * 400, flight)
    assert inference.calls == []
    with pytest.raises(ValueError, match="env_airsim_18, env_airsim_26"):
        inference.OpenflyV2(package, environment="elsewhere")


def stage_stats(component):
    microseconds = {"vision": 5_000.0, "llm": 50_000.0, "action_expert": 8_000.0}[component]
    return {"status": "ok", "stages": [{"stage_index": 0, "latency_us": microseconds}]}


class Saved(SimpleNamespace):
    """A Core result whose save() writes its fields as the JSON Core would."""

    def save(self, path):
        Path(path).write_text(json.dumps(vars(self)), encoding="utf-8")


@pytest.fixture
def benchmark(inference, load_script, package, tmp_path, monkeypatch):
    """performance.py on the fake runners, with a clock that every run and request moves, and a monitor in `events`."""
    performance = load_script("performance")
    policy, events, clock = performance.OpenflyV2, [], SimpleNamespace(now=0.0)

    def timed(method, seconds, name):
        def call(self, *arguments, **options):
            clock.now += seconds
            events.append(name or arguments[0])
            return method(self, *arguments, **options)

        return call

    monkeypatch.setattr(policy, "infer", timed(policy.infer, 0.5, "request"))
    monkeypatch.setattr(policy, "pull", timed(policy.pull, 0.25, None))
    monkeypatch.setattr(policy, "close", timed(policy.close, 0, "close"))
    monkeypatch.setattr(performance, "time", SimpleNamespace(perf_counter=lambda: clock.now))

    telemetry = Saved(**CORE_REPORT["telemetry"])
    monitor = SimpleNamespace(start=lambda: events.append("start"), stop=lambda: events.append("stop") or telemetry)
    model = performance.pyneat.Model

    def benchmarked(path, options):
        (component,) = [name for name in policy.COMPONENTS if f"_{name}_mpk" in path]
        # Core times the component on inputs of its own, which the report must not show.
        alone = CORE_REPORT | {"latency_ms": 777, "mla_stage_stats": stage_stats(component)}
        fake = model(path, options)
        fake.benchmark = lambda options: events.append(f"core {component}") or Saved(**alone)
        fake.execution_plan = lambda: SimpleNamespace(to_json=lambda: json.dumps({"model": component}))
        return fake

    # A report made by hand has no telemetry and no MLA statistics.
    empty = {"telemetry": {}} | {name: {"status": "unavailable"} for name in ("mla_layer_stats", "mla_stage_stats")}
    fakes = {
        "TelemetryMonitor": lambda: monitor,
        "Model": benchmarked,
        "BenchmarkReport": lambda: Saved(**CORE_REPORT | empty),
        "build_info": lambda: {"version": "0.6.2"},
    }
    for name, value in fakes.items():
        monkeypatch.setattr(performance.pyneat, name, value)
    monkeypatch.setattr(performance.pyneat, "__version__", "0.6.2", raising=False)
    for name, value in {"WARMUP_RUNS": 2, "MEASURED_RUNS": 3, "MIN_DURATION_S": 5, "FRAME_SIZE": (360, 640)}.items():
        monkeypatch.setattr(performance, name, value)
    arguments = ["--output", str(tmp_path / "output"), "--resources", str(package)]
    for component in policy.COMPONENTS:
        arguments += ["--mpk", f"{component}={package / f'openfly_v2_w8a16_{component}_mpk.tar.gz'}"]
    return SimpleNamespace(module=performance, events=events, clock=clock, arguments=arguments)


def test_runs_are_timed_after_the_warm_up_until_both_limits(benchmark):
    def run():
        benchmark.clock.now += 2
        benchmark.events.append("run")

    latencies, throughput = benchmark.module.measure_latency(run)

    # Three runs take 6 of at least 5 seconds.
    assert benchmark.events == ["run"] * 2 + ["start"] + ["run"] * 3 + ["stop"]
    assert latencies == [2] * 3 and throughput.rate == 0.5


def test_throughput_keeps_a_second_run_of_the_component_waiting(benchmark):
    calls = []

    def pull(name):
        benchmark.clock.now += 2
        calls.append("pull")

    policy = SimpleNamespace(run=lambda name, inputs: None, push=lambda name, inputs: calls.append("push"), pull=pull)
    benchmark.module.MIN_DURATION_S = 0

    _, throughput = benchmark.module.measure_component(policy, "llm", ["tokens"])

    assert calls == ["push"] + ["push", "pull"] * 3 + ["pull"]
    assert (throughput.runs, throughput.rate) == (3, 0.5)


def test_the_report_holds_the_latency_of_whole_requests(benchmark, load_script):
    helpers = load_script("utils.performance_helpers")

    report = helpers.core_report([0.1] * 99 + [1.1], helpers.Throughput(100, 12.5, None))

    assert report.latency_ms == pytest.approx(110)
    assert report.latency_p50_ms == report.latency_p95_ms == pytest.approx(100)
    assert (report.fps, report.throughput_samples) == (8, 100)


def test_the_report_holds_the_request_and_each_component_alone(benchmark, inference, load_script, tmp_path):
    surgery, helpers = load_script("surgery"), load_script("utils.compile_helpers")

    benchmark.module.main(benchmark.arguments)

    report = json.loads((tmp_path / "output" / "model-report.json").read_text())
    jsonschema.Draft202012Validator(json.loads(SCHEMA.read_text())).validate(report)
    # A request takes half a second and its three runs a quarter each.
    assert report["metrics"]["latency_avg_ms"] == pytest.approx(1250)
    assert list(report["components"]) == ["vision", "llm", "action_expert"]
    for name, component in report["components"].items():
        assert component["workload"].startswith(f"{name} alone, on ")
        assert component["metrics"]["latency_avg_ms"] == pytest.approx(250)
        assert component["mla_stage_stats"] == stage_stats(name)
        assert component["mla_layer_stats"] == CORE_REPORT["mla_layer_stats"]
        # Core knows no plan for the graphs that inference.py builds.
        assert (component["execution_plan"] == {"model": name}) == (name == "vision")
    # The publication needs the power of every measurement.
    for measured in (report, *report["components"].values()):
        assert {"avg_power_watts", "energy_per_inference_joules", "throughput_fps"} <= set(measured["metrics"])

    # Requests and components alone pass the same shapes, in the order the compiled packages list them.
    for name in ("llm", "action_expert"):
        shapes = {
            tuple(tuple(tensor.bits.shape) for tensor in inputs) for ran, inputs in inference.calls if ran == name
        }
        expected = tuple(tuple(shape) for shape in helpers.channels_last(surgery.INPUTS[name]).values())
        assert shapes == {expected}
    # Core runs a component alone only once the policy has closed its runners.
    assert benchmark.events[-4:] == ["close", "core vision", "core llm", "core action_expert"]


def test_a_failing_request_stops_the_benchmark_before_timing(benchmark, monkeypatch, tmp_path):
    def infer(self, *inputs, flown_waypoints, noise):
        benchmark.events.append("request")
        raise RuntimeError("prediction failed")

    monkeypatch.setattr(benchmark.module.OpenflyV2, "infer", infer)

    with pytest.raises(RuntimeError, match="prediction failed"):
        benchmark.module.main(benchmark.arguments)

    assert benchmark.events == ["request", "close"]
    assert not (tmp_path / "output" / "model-report.json").exists()

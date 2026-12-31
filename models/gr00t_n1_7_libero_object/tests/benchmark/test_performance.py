"""Check GR00T N1.7's performance report and a whole request of the standalone inference script."""

from __future__ import annotations

import json
import re
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import jsonschema
import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

REPOSITORY = Path(__file__).parents[4]
CORE_REPORT = json.loads((REPOSITORY / "tests/fixtures/core-benchmark-report.json").read_text(encoding="utf-8"))
WORDS = {"<|im_start|>": 1, "pick": 2, "up": 3, "the": 4, "soup": 5}


def test_performance_meets_its_expected_values(performance, model_dir, build_profile):
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_performance_times_a_whole_request_and_each_component(performance):
    assert set(performance["components"]) == {"vision", "llm", "action_expert"}
    for component in performance["components"].values():
        assert component["mla_stage_stats"]["stages"]
        assert component["mla_layer_stats"]["status"] == "ok"
    assert "Not timed:" in performance["workload"]


class Tensor:
    """Holds BF16 values as integers, as PyNeat does, because NumPy has no BF16."""

    def __init__(self, array, dtype=None):
        self.array, self.dtype = array, dtype

    @staticmethod
    def from_numpy(array, copy, **_):
        # PyNeat rejects these arrays.
        assert copy and array.flags.writeable and array.flags.c_contiguous
        return Tensor(array.copy())

    @staticmethod
    def bf16(array):
        return Tensor((array.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16), "BFloat16")

    def to_numpy(self, copy):
        # Neat 0.6.2 cannot give NumPy a BF16 tensor.
        assert copy and self.dtype == "UInt16"
        return self.array.copy()

    def values(self):
        if self.dtype is None:  # an image
            return self.array
        assert self.dtype == "BFloat16" and self.array.dtype == np.uint16
        return (self.array.astype(np.uint32) << 16).view(np.float32)


class Runner:
    """Returns tensors that show which inputs a component received, one result per push, in order."""

    def __init__(self, component, pushed):
        self.component, self.pushed, self.results = component, pushed, deque()

    def push(self, inputs):
        arrays = [tensor.values() for tensor in inputs]
        self.pushed.append((self.component, arrays))
        if self.component == "vision":
            outputs = [np.full((1, 64, 2048), arrays[0].mean() + index) for index in range(4)]
        elif self.component == "llm":
            # The keys and values of text and image blocks in turn.
            outputs = [np.full((1, 48, 128, 128 if index % 2 else 80), index) for index in range(8)]
        else:
            # Each step moves every action by the time's modulation divided by the number of steps.
            outputs = [np.full((1, 40, 136), arrays[2].mean())]
        self.results.append([Tensor.bf16(output) for output in outputs])
        return True

    def pull(self, _):
        return SimpleNamespace(tensors=self.results.popleft())

    def close(self):
        self.pushed.append((self.component, "closed"))


class Model:
    """Model.build() converts FP32 inputs, so only vision, which reads an image, may use it."""

    def __init__(self, path, options, pushed):
        assert options.inference_terminal.mla_only is True
        self.options = options
        self.component, self.pushed = path.rsplit("w8a16_")[1].removesuffix("_mpk.tar.gz"), pushed

    def build(self, _, run_options):
        assert self.component == "vision" and run_options.output_memory == "ZeroCopy"
        return Runner(self.component, self.pushed)

    def inference(self):
        return SimpleNamespace(only_the_mla_steps_of=self)

    def benchmark(self, _):
        # Core's statistics are objects of its own, and only save() writes them as JSON.
        return SimpleNamespace(save=Saved(**CORE_REPORT).save, mla_layer_stats=object(), mla_stage_stats=object())

    def execution_plan(self):
        return SimpleNamespace(to_json=lambda: "{}")


class Saved(SimpleNamespace):
    """A Core result whose save() writes its fields as JSON."""

    def save(self, path):
        Path(path).write_text(json.dumps(vars(self)), encoding="utf-8")


class Graph:
    def __init__(self, _):
        self.nodes = []

    def add(self, node):
        self.nodes.append(node)

    def build(self, _, run_options):
        (_, ingress), inference, _ = self.nodes
        assert (ingress.payload_type, ingress.format) == ("Tensor", "BF16") and run_options.output_memory == "ZeroCopy"
        model = inference.only_the_mla_steps_of
        return Runner(model.component, model.pushed)


@pytest.fixture
def pushed(load_script, monkeypatch):
    """What each component receives, in order, with PyNeat replaced."""
    calls = []
    pyneat, tokenizers = MagicMock(), MagicMock()
    pyneat.Tensor, pyneat.Graph = Tensor, Graph
    pyneat.Model = lambda path, options: Model(path, options, calls)
    pyneat.ModelOptions = MagicMock  # new options for each call
    pyneat.PayloadType.Tensor, pyneat.Format.BF16 = "Tensor", "BF16"
    pyneat.TensorDType.BFloat16, pyneat.TensorDType.UInt16 = "BFloat16", "UInt16"
    pyneat.OutputMemory.ZeroCopy = "ZeroCopy"
    pyneat.nodes.input = lambda *arguments: arguments
    tokenizers.Tokenizer.from_file.return_value.encode = lambda text, **_: SimpleNamespace(
        ids=[WORDS.get(word, 0) for word in text.replace("\n", " ").replace("|>", "|> ").replace("<", " <").split()]
    )
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    monkeypatch.setitem(sys.modules, "tokenizers", tokenizers)
    return calls


@pytest.fixture
def package(tmp_path):
    (tmp_path / "policy").mkdir()
    for component in ("vision", "llm", "action_expert"):
        (tmp_path / f"gr00t_n1_7_libero_object_w8a16_{component}_mpk.tar.gz").touch()
    rows = np.arange(8, dtype=np.float32)[:, None].repeat(2048, axis=1)
    np.save(tmp_path / "policy/token_embeddings.npy", (rows.view(np.uint32) >> 16).astype(np.uint16))
    steps = np.array([0.1, 0.2, 0.3, 0.4], np.float32)
    np.save(tmp_path / "policy/step_modulation.npy", np.tile(steps[:, None, None], (1, 67, 1536)))
    np.savez(
        tmp_path / "policy/normalization.npz",
        state_low=np.zeros(8, np.float32),
        state_high=np.full(8, 2, np.float32),
        action_low=np.full(7, -10, np.float32),
        action_high=np.full(7, 10, np.float32),
    )
    return tmp_path


def test_main_returns_actions_for_two_images_and_an_instruction(load_script, pushed, package, capsys):
    cv2 = pytest.importorskip("cv2")
    inference = load_script("inference")
    for name, value in (("scene", 10), ("wrist", 200)):
        cv2.imwrite(str(package / f"{name}.png"), np.full((512, 512, 3), value, np.uint8))

    arguments = ["--model-package-dir", str(package), "--instruction", "Pick up the soup!"]
    arguments += ["--input", str(package / "scene.png"), str(package / "wrist.png"), "--state", *"01234567"]
    assert inference.main([*arguments, "--output", str(package / "actions.npy")]) == 0

    actions = np.load(package / "actions.npy")
    assert (actions.shape, actions.dtype) == ((16, 7), np.float32)
    assert "[" in capsys.readouterr().out
    order = [component for component, inputs in pushed if inputs != "closed"]
    assert order == ["vision", "vision", "llm", *["action_expert"] * 4]
    assert sorted(component for component, inputs in pushed if inputs == "closed") == ["action_expert", "llm", "vision"]


def test_infer_passes_each_component_the_tensors_it_reads(load_script, pushed, package):
    pytest.importorskip("cv2")
    policy = load_script("inference").Gr00t_N1_7_LiberoObject(package)
    images = [np.full((256, 256, 3), value, np.uint8) for value in (10, 200)]
    actions = policy.infer(images, [0, 1, 2, 3, 1, 1, 1, 1], "Pick up the soup!", noise=np.zeros((40, 132)))

    # Neat binds the inputs by position, in the order the first ELF reads them.
    llm = next(inputs for component, inputs in pushed if component == "llm")
    scene_tokens, wrist_tokens, embeddings, *deepstack, mask = llm
    assert [round(float(tensor.mean())) for tensor in (scene_tokens, wrist_tokens)] == [10, 200]
    assert [round(float(tensor.mean())) for tensor in deepstack] == [11, 201, 12, 202, 13, 203]
    used = int((mask == 0).sum())
    assert mask.shape == (1, 1, 80) and (mask[0, 0, used:] < -9_000).all()
    assert embeddings[0, :used, 0].tolist().count(WORDS["soup"]) == 1
    assert not embeddings[0, used:].any()

    state, noisy_actions, modulation, first, text_mask, *others = next(
        inputs for component, inputs in pushed if component == "action_expert"
    )
    assert not noisy_actions.any() and noisy_actions.shape == (1, 40, 132) and modulation.shape == (1, 67, 1536)
    assert [tensor.mean() for tensor in (first, *others)] == list(range(8)) and np.array_equal(text_mask, mask)
    # Values outside the training range are clipped.
    assert state.shape == (1, 1, 8) and state[0, 0, :5].tolist() == [-1, 0, 1, 1, 0]
    # Four steps add (0.1 + 0.2 + 0.3 + 0.4) / 4, and 0.25 is 2.5 on a range of -10 to 10.
    np.testing.assert_allclose(actions, 2.5, atol=0.02)


def test_images_are_cropped_and_scaled_as_the_checkpoint_expects(load_script, pushed, package):
    pytest.importorskip("cv2")
    policy = load_script("inference").Gr00t_N1_7_LiberoObject(package)
    # Each pixel holds its column, or its row once transposed, so the central 243 of 256 run from 6 to 248.
    columns = np.tile(np.arange(256, dtype=np.uint8)[None, :, None], (256, 1, 3))
    view = policy.camera_view(columns)
    assert view.shape == (256, 256, 3)
    assert (view[0, 0, 0], view[0, -1, 0]) == (6, 248)
    rows = policy.camera_view(columns.transpose(1, 0, 2))
    assert (rows[0, 0, 0], rows[-1, 0, 0]) == (6, 248)

    normalize = policy.vision.options.preprocess.normalize
    assert (normalize.mean, normalize.stddev, normalize.has_explicit_stats) == ([0.5] * 3, [0.5] * 3, True)


def test_prompt_has_the_image_positions_of_the_compiled_llm(load_script, pushed):
    pytest.importorskip("cv2")
    prompt = load_script("inference").Gr00t_N1_7_LiberoObject.PROMPT
    tokens = re.findall(r"<\|\w+\|>|\w+|\n", prompt)
    first, second = (index for index, token in enumerate(tokens) if token == "<|vision_end|>")
    # An image's rows go in front of its end marker.
    assert (first, second - first) == load_script("surgery").TEXT_BEFORE_IMAGES


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"images": 1}, "expected the images"),
        ({"shape": (240, 256, 3)}, "square image"),
        ({"state": [0] * 7}, "8 finite state values"),
        ({"state": [np.nan] * 8}, "8 finite state values"),
        ({"instruction": "soup " * 80}, "tokens too long"),
    ],
)
def test_infer_rejects_wrong_inputs_and_closes_its_runners(load_script, pushed, package, change, message):
    pytest.importorskip("cv2")
    policy = load_script("inference").Gr00t_N1_7_LiberoObject(package)
    images = [np.zeros(change.get("shape", (256, 256, 3)), np.uint8)] * change.get("images", 2)
    with pytest.raises(ValueError, match=message):
        policy.infer(images, change.get("state", [0] * 8), change.get("instruction", "pick up"))
    assert not policy._runners


def test_infer_refuses_non_finite_actions_and_closes_its_runners(load_script, pushed, package):
    pytest.importorskip("cv2")
    policy = load_script("inference").Gr00t_N1_7_LiberoObject(package)
    noise = np.full((40, 132), np.nan, np.float32)
    with pytest.raises(RuntimeError, match="non-finite"):
        policy.infer([np.zeros((256, 256, 3), np.uint8)] * 2, [0] * 8, "pick up", noise=noise)
    assert not policy._runners


def test_tensors_round_to_the_nearest_bf16_value(load_script, pushed):
    pytest.importorskip("cv2")
    policy = load_script("inference").Gr00t_N1_7_LiberoObject
    # BF16 keeps 7 bits after the point. Halfway between two values, the even one wins.
    step = 2**-7
    tensor = policy.tensor(np.array([1 + 0.4 * step, 1 + 0.5 * step, 1 + 1.5 * step, -1 - 0.6 * step, 0]))
    assert policy.array(tensor).tolist() == [1, 1, 1 + 2 * step, -1 - step, 0]
    # Another component can still read the tensor.
    assert tensor.dtype == "BFloat16"


def test_report_times_the_request_and_each_component(load_script, pushed, package, tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    benchmark, surgery = load_script("performance"), load_script("surgery")
    pyneat, monitor = sys.modules["pyneat"], MagicMock()
    monitor.stop.return_value = Saved(**CORE_REPORT["telemetry"])
    pyneat.TelemetryMonitor, pyneat.BenchmarkReport = lambda: monitor, lambda: Saved(**CORE_REPORT)
    pyneat.__version__, pyneat.build_info = "0.6.2", lambda: {"version": "0.6.2"}
    for name, value in (("WARMUP_RUNS", 1), ("MEASURED_RUNS", 3), ("MIN_DURATION_S", 0)):
        monkeypatch.setattr(benchmark, name, value)

    components = benchmark.Gr00t_N1_7_LiberoObject.COMPONENTS
    mpks = [f"--mpk={name}={next(package.glob(f'*_{name}_mpk.tar.gz'))}" for name in components]
    benchmark.main([*mpks, "--resources", str(package), "--output", str(tmp_path / "output")])

    report = json.loads((tmp_path / "output/model-report.json").read_text(encoding="utf-8"))
    schema = json.loads((REPOSITORY / "schemas/model-report.schema.json").read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(report)
    assert list(report["components"]) == list(components)
    for name, component in report["components"].items():
        # Core gives the MLA times, and the runner a request uses gives the latency.
        assert component["mla_stage_stats"] == CORE_REPORT["mla_stage_stats"]
        assert component["metrics"]["latency_avg_ms"] != CORE_REPORT["latency_ms"]
        assert ("BF16 tensors" in component["execution_plan"].get("reason", "")) == (name != "vision")
    # Requests and components alone pass the same tensors, in the order the packages list them.
    for name in ("llm", "action_expert"):
        runs = [arrays for component, arrays in pushed if component == name and arrays != "closed"]
        expected = tuple(tuple(shape) for shape in surgery.INPUTS[name].values())
        assert {tuple(array.shape for array in arrays) for arrays in runs} == {expected}


def test_action_expert_alone_reads_the_llms_own_outputs(load_script, pushed, package, monkeypatch):
    pytest.importorskip("cv2")
    benchmark, policy = load_script("performance"), load_script("inference").Gr00t_N1_7_LiberoObject(package)
    outputs = [Tensor.bf16(np.zeros(1)) for _ in range(8)]
    monkeypatch.setattr(policy, "run", lambda component, inputs: outputs)

    inputs = benchmark.component_inputs(policy, benchmark.synthetic_request(256, "pick up"))["action_expert"]
    # They share one buffer. Copies would count as separate ones, and Neat refuses more than 16.
    assert [tensor for tensor in inputs if tensor in outputs] == outputs


def test_failed_request_stops_the_benchmark_before_timing(load_script, pushed, package, tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    benchmark, policy = load_script("performance"), load_script("inference").Gr00t_N1_7_LiberoObject
    monkeypatch.setattr(policy, "denoise_actions", MagicMock(side_effect=RuntimeError("the action expert failed")))
    monkeypatch.setattr(benchmark, "measure_latency", MagicMock())
    mpks = [f"--mpk={name}={next(package.glob(f'*_{name}_mpk.tar.gz'))}" for name in policy.COMPONENTS]
    output = tmp_path / "output"

    with pytest.raises(RuntimeError, match="the action expert failed"):
        benchmark.main([*mpks, "--resources", str(package), "--output", str(output)])

    assert not benchmark.measure_latency.called and not output.exists()
    assert sorted(component for component, inputs in pushed if inputs == "closed") == ["llm", "vision"]

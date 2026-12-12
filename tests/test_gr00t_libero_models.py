"""The GR00T N1.7 LIBERO models, one per suite checkpoint, measure the same way, so their scores compare.

Each model holds its own benchmark scripts, as every model does, and they differ only in the suite: the SUITE
constant of accuracy.py, and the suite's name where the text names the model.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
MODELS = sorted(path.parent for path in ROOT.glob("models/gr00t_n1_7_libero_*/model.yaml"))
SCRIPTS = ("accuracy.py", "fp32_baseline_accuracy.py", "performance.py")


def suite(model_dir: Path) -> str:
    """The suite a model's folder names: gr00t_n1_7_libero_spatial is the checkpoint of libero_spatial."""
    return "libero_" + model_dir.name.removeprefix("gr00t_n1_7_libero_")


def without_suite(model_dir: Path, script: str) -> str:
    """The script's text with the model's own names in neutral form: its display name, suite name and suite ID."""
    display_name = yaml.safe_load((model_dir / "model.yaml").read_text(encoding="utf-8"))["display_name"]
    suite_name = display_name.removeprefix("GR00T N1.7 ")
    text = (model_dir / "scripts" / script).read_text(encoding="utf-8")
    for name, neutral in ((display_name, "<model>"), (suite_name, "<suite name>"), (suite(model_dir), "<suite>")):
        text = text.replace(name, neutral)
    return text


def test_the_repository_holds_gr00t_libero_models_to_check() -> None:
    assert MODELS


@pytest.mark.parametrize("model_dir", MODELS, ids=[path.name for path in MODELS])
def test_a_gr00t_libero_model_scores_the_suite_its_folder_names(model_dir: Path) -> None:
    source = (model_dir / "scripts" / "accuracy.py").read_text(encoding="utf-8")

    assigned = {target.id: node.value for node in ast.parse(source).body if isinstance(node, ast.Assign)
                for target in node.targets if isinstance(target, ast.Name)}

    assert ast.literal_eval(assigned["SUITE"]) == suite(model_dir)


@pytest.mark.parametrize("script", SCRIPTS)
def test_gr00t_libero_models_differ_only_in_their_suite(script: str) -> None:
    first = without_suite(MODELS[0], script)

    differing = [model_dir.name for model_dir in MODELS[1:] if without_suite(model_dir, script) != first]

    assert differing == [], f"{script} differs from {MODELS[0].name}'s beyond the suite"


# The FP32 baseline's replacements inside NVIDIA's policy, with stand-in modules: no torch or Isaac-GR00T needed.


def _baseline(monkeypatch: pytest.MonkeyPatch, model_dir: Path = MODELS[0]) -> types.ModuleType:
    scripts = model_dir / "scripts"
    modules = {}
    for name in ("accuracy", "fp32_baseline_accuracy"):
        spec = importlib.util.spec_from_file_location(name, scripts / f"{name}.py")
        modules[name] = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, modules[name])
        spec.loader.exec_module(modules[name])
    return modules["fp32_baseline_accuracy"]


class _Tensor:
    def __init__(self, array: np.ndarray, dtype: Any = None, device: Any = None) -> None:
        self.array, self.dtype, self.device = array, dtype, device

    def __getitem__(self, index: Any) -> _Tensor:
        return _Tensor(self.array[index])

    def to(self, dtype: Any = None, device: Any = None) -> _Tensor:
        return _Tensor(self.array, dtype, device)


_TORCH = types.SimpleNamespace(from_numpy=_Tensor, float32="float32", bfloat16="bfloat16")


def test_the_baselines_noise_returns_the_requests_noise_for_one_draw_of_the_action_heads_shape(monkeypatch):
    baseline = _baseline(monkeypatch)
    noise = np.arange(40 * 132, dtype=np.float32).reshape(40, 132)
    drawing = baseline._NoiseTorch(_TORCH, noise)

    drawn = drawing.randn((1, 40, 132), dtype="float32", device="cuda")

    assert drawing.calls == 1 and drawn.array.shape == (1, 40, 132) and (drawn.array[0] == noise).all()
    assert (drawn.dtype, drawn.device) == ("float32", "cuda")
    assert drawing.from_numpy is _Tensor  # every other name is torch's own


@pytest.mark.parametrize("call", [
    lambda drawing: drawing.randn(1, 40, 131),
    lambda drawing: drawing.randn(1, 40, 132, generator=object()),
    lambda drawing: (drawing.randn(1, 40, 132), drawing.randn(1, 40, 132)),
])
def test_the_baselines_noise_refuses_another_shape_argument_or_a_second_draw(monkeypatch, call):
    baseline = _baseline(monkeypatch)

    with pytest.raises(RuntimeError, match="expected one call of shape"):
        call(baseline._NoiseTorch(_TORCH, np.zeros((40, 132), np.float32)))


def test_the_baselines_replacements_restore_an_own_or_an_inherited_attribute(monkeypatch):
    baseline = _baseline(monkeypatch)

    class Base:
        def load(self) -> str:
            return "base"

    class Own(Base):
        def load(self) -> str:
            return "own"

    class Inherited(Base):
        pass

    for owner, expected in ((Own, "own"), (Inherited, "base")):
        with pytest.raises(ValueError), baseline._replaced(owner, "load", lambda self: "replaced"):
            assert owner().load() == "replaced"
            raise ValueError
        assert owner().load() == expected and ("load" in owner.__dict__) == (owner is Own)


def test_the_baselines_act_feeds_nvidias_observation_layout_and_returns_the_robot_units_chunk(monkeypatch):
    baseline = _baseline(monkeypatch)
    seen = {}

    class Policy:
        def get_action(self, observation):
            seen.update(observation)
            return {f"action.{name}": np.full((1, 16, 1), index, np.float32)
                    for index, name in enumerate(baseline.ACTIONS)}, {}

    def randn(*size, **options):
        drawing = sys.modules["gr00t.model.gr00t_n1d7.gr00t_n1d7"].torch
        return drawing.randn(*size, **options)

    head = types.ModuleType("gr00t.model.gr00t_n1d7.gr00t_n1d7")
    head.torch = _TORCH
    for name in ("gr00t", "gr00t.model", "gr00t.model.gr00t_n1d7"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, head.__name__, head)
    sys.modules["gr00t.model.gr00t_n1d7"].gr00t_n1d7 = head

    class DrawingPolicy(Policy):
        def get_action(self, observation):
            randn((1, 40, 132))
            return super().get_action(observation)

    policy = object.__new__(baseline.Fp32Policy)
    policy.torch = types.SimpleNamespace(no_grad=contextlib.nullcontext, float32="float32", from_numpy=_Tensor)
    policy.gr00t_policy = types.SimpleNamespace(_rec_to_dtype=lambda value, dtype: value)
    policy.policy = DrawingPolicy()
    images = [np.full((256, 256, 3), 1, np.uint8), np.full((256, 256, 3), 2, np.uint8)]
    state = np.arange(8, dtype=np.float32)

    actions = policy.act(images, state, "put the bowl on the plate", np.zeros((40, 132), np.float32))

    assert {name: value.shape for name, value in seen.items() if name.startswith(("video.", "state."))} == {
        "video.image": (1, 1, 256, 256, 3), "video.wrist_image": (1, 1, 256, 256, 3), "state.x": (1, 1, 1),
        "state.y": (1, 1, 1), "state.z": (1, 1, 1), "state.roll": (1, 1, 1), "state.pitch": (1, 1, 1),
        "state.yaw": (1, 1, 1), "state.gripper": (1, 1, 2)}
    assert seen["video.wrist_image"][0, 0, 0, 0, 0] == 2 and seen["state.yaw"][0, 0, 0] == 5
    assert seen["state.gripper"][0, 0].tolist() == [6, 7]
    assert seen["annotation.human.action.task_description"] == ("put the bowl on the plate",)
    assert actions.shape == (16, 7) and actions[0].tolist() == list(range(7))
    assert head.torch is _TORCH  # the action head's torch is back once the request is answered


def test_the_baselines_act_refuses_a_request_whose_action_head_draws_no_noise(monkeypatch):
    baseline = _baseline(monkeypatch)
    head = types.ModuleType("gr00t.model.gr00t_n1d7.gr00t_n1d7")
    head.torch = _TORCH
    for name in ("gr00t", "gr00t.model", "gr00t.model.gr00t_n1d7"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, head.__name__, head)
    sys.modules["gr00t.model.gr00t_n1d7"].gr00t_n1d7 = head
    policy = object.__new__(baseline.Fp32Policy)
    policy.torch = types.SimpleNamespace(no_grad=contextlib.nullcontext, float32="float32", from_numpy=_Tensor)
    policy.gr00t_policy = types.SimpleNamespace(_rec_to_dtype=lambda value, dtype: value)
    policy.policy = types.SimpleNamespace(get_action=lambda observation: ({}, {}))

    with pytest.raises(RuntimeError, match="drew noise 0 times"):
        policy.act([np.zeros((256, 256, 3), np.uint8)] * 2, np.zeros(8, np.float32), "x", np.zeros((40, 132)))


@pytest.mark.parametrize("args, kwargs", [
    (("revision",), {"trust_remote_code": True}),
    ((), {"trust_remote_code": True, "token": "x"}),
    ((), {"trust_remote_code": False}),
])
def test_the_baselines_backbone_loaders_refuse_a_call_isaac_gr00t_does_not_make_today(monkeypatch, args, kwargs):
    baseline = _baseline(monkeypatch)

    with pytest.raises(RuntimeError, match="expected only"):
        baseline._expect_call("the backbone's processor", args, kwargs, baseline.PROCESSOR_ARGUMENTS)
    baseline._expect_call("the backbone's processor", (), {"trust_remote_code": True}, baseline.PROCESSOR_ARGUMENTS)


def test_the_baselines_load_keeps_fp32_and_accepts_only_gr00t_policys_one_move_to_bf16(monkeypatch):
    baseline = _baseline(monkeypatch)
    moved = []

    class Module:
        def to(self, **kwargs):
            moved.append(kwargs)
            return self

    torch = types.SimpleNamespace(bfloat16="bfloat16", nn=types.SimpleNamespace(Module=Module))
    gr00t_policy = types.SimpleNamespace(AutoModel=types.SimpleNamespace(from_pretrained=lambda folder: Module()))

    with baseline._fp32_load(gr00t_policy, torch):
        model = gr00t_policy.AutoModel.from_pretrained("/checkpoint")
        model.to(device="cuda", dtype="bfloat16")
        with pytest.raises(RuntimeError, match="expected device and dtype"):
            model.to(dtype="float16", device="cuda")

    assert moved == [{"device": "cuda"}] and "to" not in model.__dict__
    with pytest.raises(RuntimeError, match="expected one model moved once"), baseline._fp32_load(gr00t_policy, torch):
        gr00t_policy.AutoModel.from_pretrained("/checkpoint")


def test_the_baselines_modality_check_compares_the_keys_and_delta_indices_nvidias_client_reads(monkeypatch):
    baseline = _baseline(monkeypatch)

    def config(keys, indices, action_configs=None):
        return types.SimpleNamespace(modality_keys=keys, delta_indices=indices, action_configs=action_configs)

    served = {"video": config(["image", "wrist_image"], [0]), "action": config(["x", "gripper"], list(range(16)))}

    baseline.check_modality_configs({**served, "action": config(["x", "gripper"], list(range(16)), ["absolute"])},
                                    served)
    with pytest.raises(RuntimeError, match=r"of \['action'\]"):
        baseline.check_modality_configs({**served, "action": config(["x", "gripper"], list(range(40)))}, served)
    with pytest.raises(RuntimeError, match=r"of \['video'\]"):
        baseline.check_modality_configs({**served, "video": config(["wrist_image", "image"], [0])}, served)


def test_the_baselines_warm_up_answers_one_blank_request_of_the_runs_shapes(monkeypatch):
    baseline = _baseline(monkeypatch)
    policy = object.__new__(baseline.Fp32Policy)
    calls = []
    policy.act = lambda images, state, text, noise: calls.append(
        ([image.shape for image in images], state.shape, noise.shape))

    assert policy.warm_up() >= 0
    assert calls == [([(256, 256, 3), (256, 256, 3)], (8,), (40, 132))]

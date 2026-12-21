"""Verify BF16 vs INT8 letterboxing, un-letterboxing, and workload disclosure across all 15 OBB and 5 Pose models."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
OBB_MODELS = sorted(path.parents[1].name for path in (ROOT / "models").glob("*_obb/scripts/inference.py"))
POSE_MODELS = sorted(path.parents[1].name for path in (ROOT / "models").glob("yolo26*_pose/scripts/inference.py"))
ALL_MODELS = [*OBB_MODELS, *POSE_MODELS]


def _class_name(model_id: str) -> str:
    return "".join(part.capitalize() for part in model_id.split("_"))


def _letterbox_geometry(width: int, height: int, size: int) -> tuple[float, int, int]:
    gain = min(size / height, size / width)
    resized_w = round(width * gain)
    resized_h = round(height * gain)
    left = round((size - resized_w) / 2 - 0.1)
    top = round((size - resized_h) / 2 - 0.1)
    return gain, left, top


class _Options(types.SimpleNamespace):
    def __init__(self) -> None:
        super().__init__(
            preprocess=types.SimpleNamespace(
                kind=None,
                input_max_width=None,
                input_max_height=None,
                resize=types.SimpleNamespace(mode=None, enable=None),
                normalize=types.SimpleNamespace(has_explicit_stats=None),
            ),
            decode_type=None,
            top_k=None,
            score_threshold=None,
            nms_iou_threshold=None,
            num_classes=None,
        )


class _Enum:
    def __init__(self, prefix: str) -> None:
        self._prefix = prefix

    def __getattr__(self, name: str) -> str:
        return f"{self._prefix}.{name}"


class _ArrayWrapper:
    def __init__(self, array: np.ndarray) -> None:
        self._array = np.asarray(array)

    def to_numpy(self, copy: bool = False) -> np.ndarray:
        return self._array.copy() if copy else self._array


def _install_fake_pyneat(monkeypatch: pytest.MonkeyPatch, output_dtype: str) -> dict:
    state: dict = {"configured_options": [], "clamp_to": [], "benchmark_inputs": []}

    class FakeModel:
        def __init__(self, path: str, options=None) -> None:
            self.path = path
            self.options = options
            if options is not None:
                state["configured_options"].append(options)

        def preprocess_requirements(self):
            return types.SimpleNamespace(output_dtype=output_dtype)

        def info(self):
            return types.SimpleNamespace(selection=types.SimpleNamespace(selected_post_kind="boxdecode"))

        def benchmark(self, options):
            state["benchmark_inputs"].append(options.inputs)
            return types.SimpleNamespace(fps=100.0, latency_ms=10.0)

    def decode_obb(outputs):
        geometry, scores, class_ids = outputs
        return [
            types.SimpleNamespace(
                geometry=_ArrayWrapper(geometry),
                scores=_ArrayWrapper(scores),
                class_ids=_ArrayWrapper(class_ids),
            )
        ]

    def decode_pose(outputs, *, clamp_to=None, strict=True):
        boxes, keypoints = outputs
        state["clamp_to"].append(clamp_to)
        return [types.SimpleNamespace(boxes=_ArrayWrapper(boxes), keypoints=_ArrayWrapper(keypoints))]

    fake_pyneat = types.SimpleNamespace(
        Model=FakeModel,
        ModelOptions=_Options,
        BenchmarkOptions=types.SimpleNamespace,
        Tensor=types.SimpleNamespace(from_numpy=lambda array, **kwargs: array.copy()),
        decode_obb=decode_obb,
        decode_pose=decode_pose,
        InputKind=_Enum("InputKind"),
        ResizeMode=_Enum("ResizeMode"),
        AutoFlag=_Enum("AutoFlag"),
        PixelFormat=_Enum("PixelFormat"),
        BoxDecodeType=_Enum("BoxDecodeType"),
    )
    monkeypatch.setitem(sys.modules, "pyneat", fake_pyneat)
    return state


def _stage_dummy_package(tmp_path: Path, model_id: str, output_dtype: str) -> Path:
    package_dir = tmp_path / model_id
    package_dir.mkdir(parents=True, exist_ok=True)
    profile = "w16a16" if output_dtype == "EVXX_BFLOAT16" else "w8a8"
    (package_dir / f"{model_id}_{profile}_mpk.tar.gz").write_bytes(b"mpk")
    return package_dir


def test_discovers_all_20_obb_and_pose_models() -> None:
    assert len(OBB_MODELS) == 15
    assert len(POSE_MODELS) == 5


@pytest.mark.parametrize("model_id", OBB_MODELS)
@pytest.mark.parametrize("output_dtype", ["INT8", "EVXX_BFLOAT16"])
@pytest.mark.parametrize(("width", "height"), [(1280, 720), (720, 1280)], ids=["landscape", "portrait"])
def test_obb_letterbox_and_unletterbox(
    model_id: str,
    output_dtype: str,
    width: int,
    height: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    isolated_script_dir,
) -> None:
    state = _install_fake_pyneat(monkeypatch, output_dtype)
    package_dir = _stage_dummy_package(tmp_path, model_id, output_dtype)
    frame = np.full((height, width, 3), 200, dtype=np.uint8)

    with isolated_script_dir(ROOT / "models" / model_id / "scripts"):
        inference = importlib.import_module("inference")
        model_cls = getattr(inference, _class_name(model_id))
        model = model_cls(package_dir, max_frame_width=width, max_frame_height=height)

        (options,) = state["configured_options"]
        tensor = model.frame_tensor(frame)

        # Interior original-frame oriented box (cx, cy, box_w, box_h, angle)
        orig_cx, orig_cy, orig_bw, orig_bh, orig_angle = width * 0.4, height * 0.6, 80.0, 40.0, 0.35

        if output_dtype == "EVXX_BFLOAT16":
            size = model_cls.INPUT_SIZE
            gain, left, top = _letterbox_geometry(width, height, size)
            assert model.uses_cpu_letterbox is True
            assert options.preprocess.input_max_width == size
            assert options.preprocess.input_max_height == size
            assert tensor.shape == (size, size, 3)

            if width > height:
                assert top > 0 and left == 0
                assert np.all(tensor[0, size // 2] == 114)
            else:
                assert left > 0 and top == 0
                assert np.all(tensor[size // 2, 0] == 114)

            canvas_geom = np.array(
                [[orig_cx * gain + left, orig_cy * gain + top, orig_bw * gain, orig_bh * gain, orig_angle]],
                dtype=np.float32,
            )
            result = model.detections(
                [canvas_geom, np.array([0.9], dtype=np.float32), np.array([0], dtype=np.int32)],
                width=width,
                height=height,
            )
            np.testing.assert_allclose(
                result.boxes[0],
                [orig_cx, orig_cy, orig_bw, orig_bh, orig_angle],
                atol=1e-3,
            )
        else:
            assert model.uses_cpu_letterbox is False
            assert options.preprocess.input_max_width == width
            assert options.preprocess.input_max_height == height
            assert tensor.shape == (height, width, 3)
            np.testing.assert_array_equal(tensor, frame)

            raw_geom = np.array([[orig_cx, orig_cy, orig_bw, orig_bh, orig_angle]], dtype=np.float32)
            result = model.detections(
                [raw_geom, np.array([0.9], dtype=np.float32), np.array([0], dtype=np.int32)],
                width=width,
                height=height,
            )
            np.testing.assert_allclose(result.boxes[0], raw_geom[0], atol=1e-5)


@pytest.mark.parametrize("model_id", POSE_MODELS)
@pytest.mark.parametrize("output_dtype", ["INT8", "EVXX_BFLOAT16"])
@pytest.mark.parametrize(("width", "height"), [(1280, 720), (720, 1280)], ids=["landscape", "portrait"])
def test_pose_letterbox_and_unletterbox(
    model_id: str,
    output_dtype: str,
    width: int,
    height: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    isolated_script_dir,
) -> None:
    state = _install_fake_pyneat(monkeypatch, output_dtype)
    package_dir = _stage_dummy_package(tmp_path, model_id, output_dtype)
    frame = np.full((height, width, 3), 200, dtype=np.uint8)

    with isolated_script_dir(ROOT / "models" / model_id / "scripts"):
        inference = importlib.import_module("inference")
        model_cls = getattr(inference, _class_name(model_id))
        model = model_cls(package_dir, max_frame_width=width, max_frame_height=height)

        (options,) = state["configured_options"]
        tensor = model.frame_tensor(frame)

        orig_box = np.array([width * 0.2, height * 0.25, width * 0.7, height * 0.75, 0.85, 0.0], dtype=np.float32)
        orig_kpts = np.zeros((1, model_cls.KEYPOINTS, 3), dtype=np.float32)
        orig_kpts[0, :, 0] = np.linspace(width * 0.25, width * 0.65, model_cls.KEYPOINTS)
        orig_kpts[0, :, 1] = np.linspace(height * 0.3, height * 0.7, model_cls.KEYPOINTS)
        orig_kpts[0, :, 2] = 0.9

        if output_dtype == "EVXX_BFLOAT16":
            size = model_cls.INPUT_SIZE
            gain, left, top = _letterbox_geometry(width, height, size)
            assert model.uses_cpu_letterbox is True
            assert options.preprocess.input_max_width == size
            assert options.preprocess.input_max_height == size
            assert tensor.shape == (size, size, 3)

            if width > height:
                assert top > 0 and left == 0
                assert np.all(tensor[0, size // 2] == 114)
            else:
                assert left > 0 and top == 0
                assert np.all(tensor[size // 2, 0] == 114)

            canvas_box = orig_box.copy()
            canvas_box[[0, 2]] = orig_box[[0, 2]] * gain + left
            canvas_box[[1, 3]] = orig_box[[1, 3]] * gain + top
            canvas_kpts = orig_kpts.copy()
            canvas_kpts[0, :, 0] = orig_kpts[0, :, 0] * gain + left
            canvas_kpts[0, :, 1] = orig_kpts[0, :, 1] * gain + top

            result = model.people([canvas_box[None], canvas_kpts], width, height)
            assert state["clamp_to"] == [(size, size)]
            np.testing.assert_allclose(result.boxes[0], orig_box[:4], atol=1e-3)
            np.testing.assert_allclose(result.scores, [orig_box[4]], atol=1e-5)
            np.testing.assert_allclose(result.keypoints, orig_kpts, atol=1e-3)
        else:
            assert model.uses_cpu_letterbox is False
            assert options.preprocess.input_max_width == width
            assert options.preprocess.input_max_height == height
            assert tensor.shape == (height, width, 3)
            np.testing.assert_array_equal(tensor, frame)

            result = model.people([orig_box[None], orig_kpts], width, height)
            assert state["clamp_to"] == [(width, height)]
            np.testing.assert_allclose(result.boxes[0], orig_box[:4], atol=1e-5)
            np.testing.assert_allclose(result.scores, [orig_box[4]], atol=1e-5)
            np.testing.assert_allclose(result.keypoints, orig_kpts, atol=1e-5)


@pytest.mark.parametrize("model_id", ALL_MODELS)
@pytest.mark.parametrize("output_dtype", ["INT8", "EVXX_BFLOAT16"])
def test_performance_workload_discloses_cpu_letterboxing_only_on_bf16(
    model_id: str,
    output_dtype: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    isolated_script_dir,
) -> None:
    _install_fake_pyneat(monkeypatch, output_dtype)
    captured: dict[str, str] = {}
    fake_model_report = types.SimpleNamespace(
        from_performance=lambda bench, models, workload: captured.setdefault("workload", workload),
    )
    monkeypatch.setitem(sys.modules, "model_report", fake_model_report)
    package_dir = _stage_dummy_package(tmp_path, model_id, output_dtype)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    with isolated_script_dir(ROOT / "models" / model_id / "scripts"):
        inference = importlib.import_module("inference")
        performance = importlib.import_module("performance")
        model_cls = getattr(inference, _class_name(model_id))
        model = model_cls(package_dir)

        performance.benchmark(model, frame, "sample.jpg")

    workload = captured["workload"]
    assert "Not timed:" in workload
    not_timed = workload.split("Not timed:", 1)[1]
    if output_dtype == "EVXX_BFLOAT16":
        assert "CPU letterboxing" in not_timed
    else:
        assert "CPU letterboxing" not in not_timed

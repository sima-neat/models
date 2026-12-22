from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

GRID = (392, 518)


def _inverse_depth(frame: np.ndarray) -> list[np.ndarray]:
    """What the device returns for an RGB image, NCHW: a positive inverse depth that follows the image's pixels."""
    return [(1 + np.resize(frame.sum(axis=-1), (1, 1, *GRID))).astype(np.float32)]


def test_cli_saves_the_inverse_depth_of_an_image_over_the_default_capacity(
    load_script: Callable[[str], ModuleType],
    pyneat_runners: Callable,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    runners = pyneat_runners(_inverse_depth)
    inference = load_script("inference")
    package = tmp_path / "depth_anything_v2_small_392x518_w8a16"
    package.mkdir()
    (package / "depth_anything_v2_small_392x518_w8a16_mpk.tar.gz").touch()
    # A 1080p photo, larger than the 720p frame the class sizes its buffers for by default.
    rgb = np.random.default_rng(0).integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
    image = tmp_path / "frame.png"
    assert cv2.imwrite(str(image), rgb[:, :, ::-1])
    output = tmp_path / "out/depth.npy"

    assert inference.main(["--model-package-dir", str(package), "--input", str(image), "--output", str(output)]) == 0

    # Neat receives the RGB pixels untouched, and the file holds their inverse depth.
    np.testing.assert_array_equal(runners[0].inputs[0][0], rgb, strict=True)
    saved = np.load(output)
    np.testing.assert_array_equal(saved, _inverse_depth(rgb)[0].reshape(GRID), strict=True)
    assert capsys.readouterr().out == f"{output}: relative inverse depth {saved.min():.3f} to {saved.max():.3f}\n"


@pytest.mark.parametrize(
    ("broken", "message"),
    [
        ("missing input", "expected one image file"),
        ("output", "--output must name a .npy file"),
        ("unreadable input", "could not read image"),
        ("no MPK", "expected one *_mpk.tar.gz"),
    ],
)
def test_cli_names_what_is_wrong_and_writes_nothing(
    load_script: Callable[[str], ModuleType],
    pyneat_runners: Callable,
    build_mpk: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    broken: str,
    message: str,
) -> None:
    cv2 = pytest.importorskip("cv2")
    pyneat_runners(_inverse_depth)
    inference = load_script("inference")
    image, output = tmp_path / "frame.png", tmp_path / "out/depth.npy"
    assert cv2.imwrite(str(image), np.zeros((48, 64, 3), np.uint8))
    if broken == "missing input":
        image.unlink()
    elif broken == "output":
        output = output.with_suffix(".txt")
    elif broken == "unreadable input":
        image.write_bytes(b"not an image")
    else:
        build_mpk.unlink()

    with pytest.raises(SystemExit) as error:
        inference.main(["--model-package-dir", str(build_mpk.parent), "--input", str(image), "--output", str(output)])

    # argparse exits with 2 and prints its message; the unreadable image carries its own.
    assert message in capsys.readouterr().err + str(error.value.code)
    assert error.value.code != 0 and not output.parent.exists()


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        (np.zeros((48, 64, 3), np.float32), "expected an HxWx3 uint8 RGB image, got float32"),
        (np.zeros((48, 64), np.uint8), "expected an HxWx3 uint8 RGB image"),
        (np.zeros((48, 64, 4), np.uint8), "expected an HxWx3 uint8 RGB image"),
        (np.zeros((0, 64, 3), np.uint8), "expected an HxWx3 uint8 RGB image"),
        (np.zeros((49, 64, 3), np.uint8), "image 64x49 exceeds the configured 64x48"),
        (np.zeros((48, 65, 3), np.uint8), "image 65x48 exceeds the configured 64x48"),
    ],
)
def test_a_frame_the_model_cannot_take_is_rejected(
    load_script: Callable[[str], ModuleType],
    pyneat_runners: Callable,
    build_mpk: Path,
    frame: np.ndarray,
    message: str,
) -> None:
    runners = pyneat_runners(_inverse_depth)
    inference = load_script("inference")

    with inference.DepthAnythingV2Small392x518(build_mpk.parent, max_frame_width=64, max_frame_height=48) as model:
        with pytest.raises(ValueError, match=message):
            model.infer(frame)

    assert runners == []


@pytest.mark.parametrize("view", ["read-only", "reversed channels", "column crop"])
def test_a_frame_pyneat_would_reject_reaches_it_as_a_writable_contiguous_copy(
    load_script: Callable[[str], ModuleType], pyneat_runners: Callable, build_mpk: Path, view: str
) -> None:
    pyneat_runners(_inverse_depth)
    inference = load_script("inference")
    frame = np.random.default_rng(0).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    if view == "read-only":
        frame.flags.writeable = False
    elif view == "reversed channels":
        frame = frame[:, :, ::-1]
    else:
        frame = frame[:, 8:40]
    received = []

    def from_numpy(array: np.ndarray, **_: Any) -> None:
        assert array.flags.writeable and array.flags.c_contiguous
        received.append(array.copy())

    inference.pyneat.Tensor.from_numpy.side_effect = from_numpy
    with inference.DepthAnythingV2Small392x518(build_mpk.parent) as model:
        model.frame_tensor(frame)

    np.testing.assert_array_equal(received[0], frame, strict=True)


def test_a_failed_run_closes_the_runner_and_the_next_call_builds_another(
    load_script: Callable[[str], ModuleType], pyneat_runners: Callable, build_mpk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runners = pyneat_runners(_inverse_depth)
    inference = load_script("inference")
    frame = np.random.default_rng(0).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    closed = []

    def fail(*_: Any, **__: Any) -> None:
        raise TimeoutError("run timed out")

    with inference.DepthAnythingV2Small392x518(build_mpk.parent) as model:
        expected = model.infer(frame)
        monkeypatch.setattr(runners[0], "run", fail)
        monkeypatch.setattr(runners[0], "close", lambda: closed.append(True))
        with pytest.raises(TimeoutError, match="run timed out"):
            model.infer(frame)
        # The failed runner may still hold the late result, so it must not serve the next frame.
        assert closed == [True]
        np.testing.assert_array_equal(model.infer(frame), expected, strict=True)

    assert len(runners) == 2


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_performance_records_the_execution_plan_the_browser_draws(performance: dict[str, Any]) -> None:
    (component,) = performance["components"].values()
    plan = component["execution_plan"]
    assert (plan["schema"], plan["schema_version"]) == ("sima.neat.execution_plan", 1)
    assert plan["nodes"] and plan["edges"]


def test_mla_stats_collected(performance: dict[str, Any]) -> None:
    (component,) = performance["components"].values()
    layer_stats, stage_stats = component["mla_layer_stats"], component["mla_stage_stats"]
    assert (layer_stats["status"], stage_stats["status"]) == ("ok", "ok")
    assert any(layer["latency_us"] > 0 for layer in layer_stats["layers"]), "Core returned no MLA layer latency"
    assert stage_stats["stages"], "Core returned no MLA stage latency"

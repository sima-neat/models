from __future__ import annotations

import io
import json
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from model_utils.compile import audit_float32_single_mla_mpk

BGR_MEAN = (104, 117, 123)
# The seed-42 order of the 25 numbered training images of numbered_wider. The first 20 calibrate, and model.yaml's
# fidelity selection takes the 5 after them.
CALIBRATION_DRAW = [16, 12, 9, 19, 18, 6, 5, 10, 15, 21, 11, 17, 1, 14, 22, 13, 2, 23, 4, 24]
FIDELITY_DRAW = [7, 8, 0, 3, 20]


@pytest.fixture
def numbered_wider(tmp_path: Path) -> Path:
    """Writes a WIDER FACE folder of gray 6x4 JPEG images: numbers 0 to 24 in WIDER_train, 25 to 27 in WIDER_val.
    Each image's gray value is ten times its number, so the value names it after JPEG rounding."""
    cv2 = pytest.importorskip("cv2")

    dataset = tmp_path / "wider"
    for split, numbers in (("WIDER_train", range(25)), ("WIDER_val", range(25, 28))):
        event = dataset / "mini" / split / "images" / "0--Parade"
        event.mkdir(parents=True)
        for number in numbers:
            image = np.full((4, 6, 3), min(number * 10, 255), np.uint8)
            (event / f"{number:04d}.jpg").write_bytes(cv2.imencode(".jpg", image)[1].tobytes())

    return dataset


def _numbers(images: np.ndarray) -> list[int]:
    """The number of each image in a batch, from its centre pixel's blue value with the mean added back."""
    return np.rint((images[:, 320, 320, 0] + BGR_MEAN[0]) / 10).astype(int).tolist()


def test_calibration_returns_the_seeded_training_images_without_the_compiler(
    numbered_wider: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in [name for name in sys.modules if name.partition(".")[0] in {"afe", "sima_utils"}]:
        monkeypatch.setitem(sys.modules, name, None)

    images = load_script("calibration").prepare_calibration_data(numbered_wider, 20)

    assert images.shape == (20, 640, 640, 3) and images.dtype == np.float32
    # The seeded draw is no fixed prefix, and no WIDER_val number (25 to 27) appears.
    assert _numbers(images) == CALIBRATION_DRAW
    # Letterboxing scales each 6x4 image to 640x427: fill rows 105 and 533 border the image, all minus the BGR mean.
    gray = CALIBRATION_DRAW[0] * 10
    border = np.rint(images[0, [105, 106, 532, 533], 320]).astype(int).tolist()
    fill, pixel = [114 - mean for mean in BGR_MEAN], [gray - mean for mean in BGR_MEAN]
    assert border == [fill, pixel, pixel, fill]


def test_fidelity_samples_are_the_declared_seeded_selection(
    numbered_wider: Path, load_script: Callable[[str], ModuleType]
) -> None:
    samples = load_script("calibration").fidelity_samples(numbered_wider)

    # model.yaml declares the 5 images after the calibration images in the same seeded order, so none calibrates.
    assert _numbers(np.stack(samples)) == FIDELITY_DRAW
    assert not set(FIDELITY_DRAW) & set(CALIBRATION_DRAW)


def test_w8a8_quantizes_the_calibration_images_at_the_model_input(
    numbered_wider: Path, tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    # The compiler's data wrappers pass the {input name: batch} mapping through. The build stops at quantize.
    sys.modules["afe.apis.defines"].InputName.side_effect = str
    sys.modules["sima_utils.data.data_generator"].DataGenerator.side_effect = dict
    sys.modules["afe.core.utils"].convert_data_generator_to_iterable.side_effect = dict
    quantize = recipe.load_model.return_value.quantize
    quantize.side_effect = RuntimeError("stop after quantize")

    with pytest.raises(RuntimeError, match="stop after quantize"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w8a8", numbered_wider)

    batches = quantize.call_args.kwargs["calibration_data"]
    assert list(batches) == ["image"]
    expected = load_script("calibration").prepare_calibration_data(numbered_wider, 20)
    np.testing.assert_array_equal(batches["image"], expected, strict=True)


INT8_ACTIVATIONS = {"asymmetric": True, "per_channel": False, "bits": 8}
INT8_WEIGHTS = {"asymmetric": False, "per_channel": True, "bits": 8}


@pytest.mark.parametrize(
    ("profile_id", "calibrates", "per_token", "activations", "weights"),
    [
        ("w8a8", True, False, INT8_ACTIVATIONS, INT8_WEIGHTS),
        ("w8a16", False, True, "bfloat16", INT8_WEIGHTS),
        ("w16a16", False, False, "bfloat16", "bfloat16"),
    ],
)
def test_quantization_calibrates_only_int8_activations(
    load_script: Callable[[str], ModuleType],
    profile_id: str,
    calibrates: bool,
    per_token: bool,
    activations: dict | str,
    weights: dict | str,
) -> None:
    quantize = load_script("quantize")
    recipe = load_script("compile")
    defines = sys.modules["afe.apis.defines"]
    parameters = recipe.component_parameters(recipe.MODEL_DIR, profile_id, recipe.COMPONENT_ID)
    # Each scheme stands for its own arguments, so the test tells the activation and weight formats apart.
    defines.quantization_scheme.side_effect = lambda **scheme: scheme
    defines.bfloat16_scheme.side_effect = lambda: "bfloat16"

    quantize.quantization_config(parameters)

    arguments = defines.QuantizationParams.call_args.kwargs
    assert parameters.get("calibration_samples") == (20 if calibrates else None)
    assert arguments["activation_quantization_scheme"] == activations
    assert arguments["weight_quantization_scheme"] == weights
    calibration = defines.HistogramMSEMethod.return_value if calibrates else defines.SkipCalibration.return_value
    assert arguments["calibration_method"] is calibration
    assert arguments.get("per_token_quant", False) is per_token
    if calibrates:
        defines.HistogramMSEMethod.assert_called_once_with(2048)
        assert arguments["biascorr_type"] is defines.BiasCorrectionType.REGULAR


def test_the_int8_build_requires_a_calibration_dataset_before_writing(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")

    with pytest.raises(ValueError, match="w8a8 requires --dataset"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w8a8", None)

    with pytest.raises(ValueError, match="cannot select 20 calibration images from 0 WIDER_train images"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w8a8", tmp_path)

    assert not (tmp_path / "out").exists()


def test_a_failed_audit_publishes_no_mpk(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")

    def compile(output_path: str, log_level: int) -> None:
        # An MPK whose manifest has no MLA segment, as a fallback to the host would leave.
        manifest = b"{}"
        Path(output_path).mkdir()
        with tarfile.open(Path(output_path) / "model_mpk.tar.gz", "w:gz") as stream:
            info = tarfile.TarInfo("model_mpk.json")
            info.size = len(manifest)
            stream.addfile(info, io.BytesIO(manifest))

    recipe.load_model.return_value.quantize.return_value.compile.side_effect = compile

    with pytest.raises(RuntimeError, match="invalid MPK"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w16a16", None)

    assert list((tmp_path / "out" / "model").iterdir()) == []


class _HeadSession:
    """Stands in for ONNX Runtime on the converted graph: nine heads that differ per sample and per value."""

    def __init__(self, shapes: dict[str, list[int]]) -> None:
        self.shapes = shapes

    def run(self, names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        (image,) = feed.values()
        assert image.shape == (1, 3, 640, 640)
        return [
            np.arange(np.prod(self.shapes[name]), dtype=np.float32).reshape(self.shapes[name]) + image[0, 0, 320, 320]
            for name in names
        ]


@pytest.mark.parametrize("layout", ["compiler", "onnx"])
def test_fidelity_pairs_each_head_with_the_compiler_output_in_its_layout(
    numbered_wider: Path,
    tmp_path: Path,
    load_script: Callable[[str], ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    layout: str,
) -> None:
    recipe = load_script("compile")
    surgery = load_script("surgery")
    session = _HeadSession(surgery.OUTPUT_SHAPES)
    monkeypatch.setattr(recipe, "open_session", lambda source: session)
    sys.modules["afe.apis.defines"].InputName.side_effect = str

    class Quantized:
        def execute(self, inputs: dict[str, np.ndarray], use_jax: bool) -> list[np.ndarray]:
            # The compiler takes the image channels-last and returns the heads in its own order and layout.
            heads = session.run(surgery.OUTPUTS, {"image": inputs["image"].transpose(0, 3, 1, 2)})
            return [head.transpose(0, 2, 3, 1) if layout == "compiler" else head for head in reversed(heads)]

    if layout == "onnx":
        with pytest.raises(RuntimeError, match="does not restore"):
            recipe.measure_fidelity(tmp_path / "model.onnx", Quantized(), "w8a8", numbered_wider, tmp_path)
        return

    recipe.measure_fidelity(tmp_path / "model.onnx", Quantized(), "w8a8", numbered_wider, tmp_path)

    report = json.loads((tmp_path / "fidelity.json").read_text(encoding="utf-8"))
    assert [metric["name"] for metric in report["metrics"]] == surgery.OUTPUTS
    assert all(metric["cosine_similarity"] == pytest.approx(1) for metric in report["metrics"])
    assert all(metric["normalized_rmse"] == pytest.approx(0, abs=1e-6) for metric in report["metrics"])


def test_compiled_build_holds_one_audited_mpk_and_the_declared_fidelity(
    compiled: Path, model_dir: Path, build_profile: str, load_script: Callable[[str], ModuleType]
) -> None:
    archives = sorted((compiled / "model").glob("*_mpk.tar.gz"))

    assert [archive.name for archive in archives] == [f"{model_dir.name}_{build_profile}_mpk.tar.gz"]
    surgery = load_script("surgery")
    audit_float32_single_mla_mpk(
        archives[0], {surgery.INPUT: surgery.INPUT_SHAPE}, [surgery.OUTPUT_SHAPES[name] for name in surgery.OUTPUTS]
    )
    fidelity = json.loads((compiled / "fidelity.json").read_text(encoding="utf-8"))
    assert [metric["name"] for metric in fidelity["metrics"]] == surgery.OUTPUTS

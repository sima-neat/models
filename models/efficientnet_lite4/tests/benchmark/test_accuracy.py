from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls


def test_inference_cli_prints_the_top_class_of_the_image(
    load_script: Callable[[str], ModuleType],
    pyneat_runners: Callable,
    class_logits: Callable,
    build_mpk: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    pyneat_runners(class_logits)
    image = np.random.default_rng(0).integers(0, 256, (900, 1600, 3), np.uint8)
    path = tmp_path / "frame.png"
    assert cv2.imwrite(str(path), image[..., ::-1])

    inference = load_script("inference")

    assert inference.main(["--model-package-dir", str(build_mpk.parent), "--input", str(path)]) == 0

    (logits,) = class_logits(inference.EfficientnetLite4.prepare_image(image))
    top = int(np.argmax(logits))
    assert capsys.readouterr().out == f"class={top} logit={logits[0, top]:.3f}\n"


def test_queued_accuracy_scores_each_image_as_synchronous_infer(
    load_script: Callable[[str], ModuleType],
    pyneat_runners: Callable,
    class_logits: Callable,
    imagenet_images: list[Path],
    label_imagenet: Callable,
    build_mpk: Path,
    tmp_path: Path,
) -> None:
    pil_image = pytest.importorskip("PIL.Image")
    runners = pyneat_runners(class_logits)
    accuracy, inference = load_script("accuracy"), load_script("inference")
    calibration = load_script("calibration")
    with inference.EfficientnetLite4(build_mpk.parent) as classifier:
        images = [np.asarray(pil_image.open(path).convert("RGB")) for path in imagenet_images]
        ranked = [np.argsort(-classifier.infer(image), kind="stable") for image in images]
    # Per image: the first, fifth or sixth-ranked class. The images fill the queue of four and leave a tail.
    dataset = label_imagenet(imagenet_images, [int(order[(0, 4, 5)[i % 3]]) for i, order in enumerate(ranked)])
    output = tmp_path / "out"

    args = ["--mpk", f"model={build_mpk}", "--dataset", f"imagenet-2012-val={dataset}", "--output", str(output)]
    assert accuracy.main(args) == 0

    # The CPU crop, once normalized, is the image the model was calibrated on.
    for (crop,), path in zip(runners[-1].inputs, imagenet_images, strict=True):
        normalized = (crop / 255 - calibration.MEAN) / calibration.STD
        np.testing.assert_allclose(normalized, calibration.preprocess_image(path.read_bytes()), atol=1e-6)

    scored = json.loads((output / "model-report.json").read_text(encoding="utf-8"))["datasets"]["imagenet-2012-val"]
    assert scored["metrics"] == {"top1_accuracy": 2 / 6, "top5_accuracy": 4 / 6}
    assert (scored["evaluated_samples"], scored["available_samples"]) == (6, 6)


def test_model_options_normalize_the_cropped_image_without_neat_resize(
    load_script: Callable[[str], ModuleType],
    pyneat_runners: Callable,
    class_logits: Callable,
    build_mpk: Path,
) -> None:
    pyneat_runners(class_logits)
    inference = load_script("inference")

    with inference.EfficientnetLite4(build_mpk.parent):
        pass

    options = inference.pyneat.Model.call_args.args[1]
    assert options.preprocess.kind == inference.pyneat.InputKind.Image
    assert options.preprocess.input_max_width == inference.EfficientnetLite4.CROP
    assert options.preprocess.input_max_height == inference.EfficientnetLite4.CROP
    assert options.preprocess.normalize.mean == [0.5, 0.5, 0.5]
    assert options.preprocess.normalize.stddev == [0.5, 0.5, 0.5]
    assert options.preprocess.normalize.has_explicit_stats is True
    assert "resize" not in options.preprocess._mock_children


def test_baseline_scores_the_converted_graph_on_every_labelled_image(
    load_script: Callable[[str], ModuleType], imagenet_images: list[Path], label_imagenet: Callable, tmp_path: Path
) -> None:
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("cv2")
    baseline = load_script("baseline_accuracy")
    # Class 7 always scores highest, then 9, 11, 13 and 15. Class 900 never reaches the top five.
    logits = np.zeros((1, 1000), np.float32)
    logits[0, [7, 9, 11, 13, 15]] = [5, 4, 3, 2, 1]
    helper, dtype = onnx.helper, onnx.TensorProto.FLOAT
    nodes = [
        helper.make_node("ReduceSum", ["pixel_values"], ["total"], keepdims=0),
        helper.make_node("Mul", ["total", "zero"], ["none"]),
        helper.make_node("Add", ["constant", "none"], ["logits"]),
    ]
    graph = helper.make_graph(
        nodes,
        "fixture",
        [helper.make_tensor_value_info("pixel_values", dtype, [1, 3, 380, 380])],
        [helper.make_tensor_value_info("logits", dtype, [1, 1000])],
        [onnx.numpy_helper.from_array(logits, "constant"), onnx.numpy_helper.from_array(np.float32(0), "zero")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.save(model, tmp_path / "model.onnx")
    dataset = label_imagenet(imagenet_images, [7, 15, 900, 7, 15, 900])
    output = tmp_path / "baseline"
    args = ["--model-dir", str(tmp_path), "--dataset", f"imagenet-2012-val={dataset}", "--output", str(output)]

    assert baseline.main([*args, "--validate-only"]) == 0
    assert not output.exists()
    assert baseline.main(args) == 0

    reference = json.loads((output / "reference.json").read_text(encoding="utf-8"))
    (entry,) = reference["reference_metrics"]
    assert entry["metrics"] == {"top1_accuracy": 2 / 6, "top5_accuracy": 4 / 6}
    assert (reference["evaluated_samples"], reference["available_samples"]) == (6, 6)


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    assert accuracy["datasets"]["imagenet-2012-val"]["evaluated_samples"] == 50000

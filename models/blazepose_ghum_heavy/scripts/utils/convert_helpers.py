"""Provide convert.py with repeatable constant names and the output checks against the TFLite and the export."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import onnx
from model_utils.onnx_graph import open_session
from surgery import INPUT, INPUT_SHAPE, OUTPUTS


def name_constants(path: Path) -> None:
    """Name the initializers in order of first use and clear the doc strings, so a repeated conversion writes the
    same bytes."""
    model = onnx.load(path)
    # The doc strings hold the source's path, and tf2onnx numbers its folded constants differently on each run.
    model.doc_string = model.graph.doc_string = ""
    initializers = {value.name: value for value in model.graph.initializer}
    names = {}
    for node in model.graph.node:
        for index, name in enumerate(node.input):
            if name in initializers:
                node.input[index] = names.setdefault(name, f"constant_{len(names)}")
    if len(names) != len(initializers):
        raise ValueError(f"{len(initializers) - len(names)} initializers are not node inputs")

    for name, value in initializers.items():
        value.name = names[name]
    model.graph.initializer.sort(key=lambda value: int(value.name.removeprefix("constant_")))
    onnx.save(model, path)


def output_errors(
    expected: dict[str, np.ndarray], actual: dict[str, np.ndarray], tolerances: dict[str, float]
) -> dict[str, float]:
    """Return each output's largest difference, raising beyond its tolerance."""
    errors = {}
    for name in OUTPUTS:
        if name not in expected or name not in actual:
            raise ValueError(f"Missing output {name}")
        if not np.isfinite(actual[name]).all():
            raise ValueError(f"Output {name} is not finite")
        np.testing.assert_allclose(actual[name], expected[name], rtol=0, atol=tolerances[name], err_msg=name)
        errors[name] = float(np.max(np.abs(actual[name] - expected[name])))
    return errors


def compare_with_tflite(
    source: Path, export: Path, *, seeds: Iterable[int], tolerances: dict[str, float]
) -> dict[str, float]:
    """Run the TFLite and the export on seeded random crops, and return each output's largest difference."""
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(source))
    interpreter.allocate_tensors()
    (image,) = interpreter.get_input_details()
    session = open_session(export)
    errors = dict.fromkeys(OUTPUTS, 0.0)
    for crop in _random_crops(seeds):
        interpreter.set_tensor(image["index"], crop)
        interpreter.invoke()
        expected = {item["name"]: interpreter.get_tensor(item["index"]) for item in interpreter.get_output_details()}
        actual = dict(zip(OUTPUTS, session.run(OUTPUTS, {INPUT: crop}), strict=True))
        for name, error in output_errors(expected, actual, tolerances).items():
            errors[name] = max(errors[name], error)
    return errors


def compare_with_export(export: Path, prepared: Path, *, seeds: Iterable[int], tolerance: float) -> float:
    """Run the export and the rewritten graph on seeded random crops, and return their largest difference."""
    reference, candidate = open_session(export), open_session(prepared)
    tolerances = dict.fromkeys(OUTPUTS, tolerance)
    largest = 0.0
    for crop in _random_crops(seeds):
        expected, actual = (
            dict(zip(OUTPUTS, session.run(OUTPUTS, {INPUT: crop}), strict=True)) for session in (reference, candidate)
        )
        largest = max(largest, *output_errors(expected, actual, tolerances).values())
    return largest


def _random_crops(seeds: Iterable[int]) -> Iterator[np.ndarray]:
    """One crop per seed with uniform pixels in [0, 1], the range the model takes."""
    for seed in seeds:
        yield np.random.RandomState(seed).uniform(0, 1, INPUT_SHAPE).astype(np.float32)

"""Checks of the conversion's interface and of the CPU decode the application and the DevKit stages share."""

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version

OPSET = onnx_opset_version()


@pytest.fixture
def converter(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("convert")


@pytest.fixture
def keypoints(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("keypoints")


def _logits(keypoints: ModuleType, cells: dict[tuple[int, int], int], strength: float = 12.0) -> np.ndarray:
    """Keypoint logits that put every cell in the dustbin except the given (row, column) -> position-in-cell ones."""
    logits = np.zeros((keypoints.KEYPOINT_CHANNELS, keypoints.HEIGHT // 8, keypoints.WIDTH // 8), np.float32)
    logits[-1] = strength
    for (row, column), position in cells.items():
        logits[position, row, column] = 2 * strength
    return logits


def test_decode_places_keypoints_inside_their_cells(keypoints: ModuleType) -> None:
    # Cell (10, 20), position 3 * 8 + 5: pixel x = 20 * 8 + 5, y = 10 * 8 + 3.
    logits = _logits(keypoints, {(10, 20): 3 * 8 + 5, (30, 40): 0})
    descriptors = np.ones((keypoints.DESCRIPTOR_SIZE, 60, 80), np.float32)

    points, scores, unit = keypoints.decode(logits, descriptors)

    np.testing.assert_array_equal(points, [[165, 83], [320, 240]])
    assert (scores > 0.99).all()
    np.testing.assert_allclose(np.linalg.norm(unit, axis=1), 1, rtol=1e-6)


def test_decode_drops_the_border_and_keeps_the_best_first(keypoints: ModuleType) -> None:
    # Position 0 of cell (0, 0) is pixel (0, 0), inside the 4-pixel border.
    logits = _logits(keypoints, {(0, 0): 0, (10, 10): 0, (20, 20): 0})
    logits[0, 20, 20] += 1.0
    descriptors = np.ones((keypoints.DESCRIPTOR_SIZE, 60, 80), np.float32)

    points, scores, _ = keypoints.decode(logits, descriptors, limit=1)

    np.testing.assert_array_equal(points, [[160, 160]])
    assert len(keypoints.decode(logits, descriptors)[0]) == 2


def test_nms_keeps_one_keypoint_per_radius(keypoints: ModuleType) -> None:
    scores = np.zeros((32, 32), np.float32)
    scores[10, 10], scores[10, 13], scores[10, 20] = 0.9, 0.5, 0.4

    kept = keypoints.simple_nms(scores, 4)

    assert {tuple(point) for point in np.argwhere(kept > 0)} == {(10, 10), (10, 20)}


def test_descriptors_sample_bilinearly_between_cells(keypoints: ModuleType) -> None:
    dense = np.zeros((2, 60, 80), np.float32)
    dense[0, :, :40], dense[1, :, 40:] = 1.0, 1.0
    # Upstream maps pixel x to cell (x + 0.5) / 8 - 0.5, so x = 319.5 lies halfway between cells 39 and 40.
    halfway = np.array([[319.5, 100.0]], np.float32)

    sampled = keypoints.sample_descriptors(halfway, dense)

    np.testing.assert_allclose(sampled, [[2 ** -0.5, 2 ** -0.5]], atol=1e-3)


def test_descriptors_read_zeros_outside_the_grid(keypoints: ModuleType) -> None:
    dense = np.zeros((2, 60, 80), np.float32)
    dense[0, :, 0], dense[1, :, 1] = 1.0, 1.0
    # Pixel 0 is cell -0.4375, between the zero padding and cell 0; pixel 4 is cell 0.0625.
    edge = np.array([[0.0, 100.0], [4.0, 100.0]], np.float32)

    sampled = keypoints.sample_descriptors(edge, dense)

    np.testing.assert_allclose(sampled[0], [1, 0], atol=1e-6)
    np.testing.assert_allclose(sampled[1], np.array([0.9375, 0.0625]) / np.hypot(0.9375, 0.0625), atol=1e-6)


def test_preprocess_makes_a_640x480_grayscale_input(keypoints: ModuleType) -> None:
    image = np.zeros((100, 200, 3), np.uint8)
    image[..., 0] = 255

    model_input = keypoints.preprocess(image)

    assert model_input.shape == (480, 640) and model_input.dtype == np.float32
    np.testing.assert_allclose(model_input, 0.2989, rtol=1e-4)


def test_synthetic_scenes_are_seeded(keypoints: ModuleType) -> None:
    np.testing.assert_array_equal(keypoints.synthetic_image(3), keypoints.synthetic_image(3))
    assert not np.array_equal(keypoints.synthetic_image(3), keypoints.synthetic_image(4))


@pytest.mark.parametrize("case", ["valid", "names", "shape", "opset"])
def test_fixed_onnx_interface(tmp_path: Path, case: str, converter: ModuleType) -> None:
    helper = onnx.helper
    interface = dict(converter.INTERFACE)
    if case == "shape":
        interface["descriptors"] = [1, 128, 60, 80]
    names = list(interface)
    if case == "names":
        names[1] = "scores"
    values = [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)
              for name, shape in zip(names, interface.values())]
    nodes = [helper.make_node("Identity", [names[0]], [name]) for name in names[1:]]
    opset = OPSET + 1 if case == "opset" else OPSET
    model = helper.make_model(
        helper.make_graph(nodes, "fixture", values[:1], values[1:]), opset_imports=[helper.make_opsetid("", opset)]
    )
    path = tmp_path / "model.onnx"
    onnx.save(model, path)

    if case == "valid":
        converter.validate_export(path)
    else:
        with pytest.raises(ValueError):
            converter.validate_export(path)


def _upstream_member(path: str) -> dict[str, str]:
    return {"path": path, "uri": f"https://raw.githubusercontent.com/rpautrat/SuperPoint/rev/{path}"}


def test_source_must_be_the_pinned_upstream_files(converter: ModuleType) -> None:
    files = [_upstream_member(converter.CHECKPOINT), _upstream_member(converter.UPSTREAM_CODE)]
    converter.validate_source({"type": "file_set", "entrypoint": converter.CHECKPOINT, "files": files})
    with pytest.raises(ValueError, match="Expected the upstream file set"):
        converter.validate_source({"type": "file_set", "entrypoint": converter.CHECKPOINT, "files": files[:1]})
    with pytest.raises(ValueError, match="Expected the upstream file set"):
        converter.validate_source({"type": "file", "uri": files[0]["uri"]})


def test_exported_heads_decode_to_the_upstream_keypoints(model_dir: Path, converter: ModuleType) -> None:
    torch = pytest.importorskip("torch")
    from model_registry.fetch import Fetcher
    from model_registry.model import load_and_validate_model

    # Upstream's model is code fetched with the weights, so this check runs where conversion runs, with torch.
    checkpoint, *_ = Fetcher().fetch_source(load_and_validate_model(model_dir)["conversion"]["default"]["source"])
    model = converter.load_superpoint(checkpoint)
    image = converter.synthetic_image(converter.SEEDS.start)

    heads = converter.build_heads(model)
    with torch.inference_mode():
        logits, descriptors = (value.numpy() for value in heads(torch.from_numpy(image[None, None])))
    count, error = converter.compare_with_reference(model, image, logits, descriptors)

    assert count > 0 and error <= converter.DESCRIPTOR_TOLERANCE


def test_converted_model_has_the_declared_interface(converted: Path, converter: ModuleType) -> None:
    converter.validate_export(converted)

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


def test_lightglue_sampling_maps_pixels_as_lightglue_does(keypoints: ModuleType) -> None:
    dense = np.zeros((2, 60, 80), np.float32)
    dense[0, :, :40], dense[1, :, 40:] = 1.0, 1.0
    # LightGlue maps pixel x to cell (x - 3.5) / 635.5 * 79, so x = 321.25 lies halfway between cells 39 and 40.
    halfway = np.array([[321.25, 100.0]], np.float32)

    sampled = keypoints.sample_descriptors_lightglue(halfway, dense)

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
        names[1] = "logits"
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


# superpoint_pytorch.py's model and forward pass, reduced to what the check runs, so the test downloads nothing.
UPSTREAM_STAND_IN = """
from types import SimpleNamespace

import torch
import torch.nn.functional as F


def block(c_in, c_out, kernel, relu=True):
    layers = [torch.nn.Conv2d(c_in, c_out, kernel, padding=(kernel - 1) // 2)]
    layers += [torch.nn.ReLU()] if relu else []
    return torch.nn.Sequential(*layers, torch.nn.BatchNorm2d(c_out, eps=0.001))


def max_pool(x, radius):
    return F.max_pool2d(x, kernel_size=radius * 2 + 1, stride=1, padding=radius)


def batched_nms(scores, nms_radius):
    zeros = torch.zeros_like(scores)
    max_mask = scores == max_pool(scores, nms_radius)
    for _ in range(2):
        suppressed = max_pool(max_mask.float(), nms_radius) > 0
        suppressed_scores = torch.where(suppressed, zeros, scores)
        max_mask = max_mask | ((suppressed_scores == max_pool(suppressed_scores, nms_radius)) & ~suppressed)
    return torch.where(max_mask, scores, zeros)


class SuperPoint(torch.nn.Module):
    def __init__(self, **conf):
        super().__init__()
        self.conf = SimpleNamespace(**conf)
        self.stride = 8
        c = self.conf.channels
        self.backbone = torch.nn.Sequential(
            block(1, c[0], 3), block(c[0], c[0], 3), torch.nn.MaxPool2d(2),
            block(c[0], c[1], 3), block(c[1], c[1], 3), torch.nn.MaxPool2d(2),
            block(c[1], c[2], 3), block(c[2], c[2], 3), torch.nn.MaxPool2d(2),
            block(c[2], c[3], 3), block(c[3], c[3], 3),
        )
        self.detector = torch.nn.Sequential(block(c[3], c[4], 3), block(c[4], 65, 1, relu=False))
        self.descriptor = torch.nn.Sequential(
            block(c[3], c[4], 3), block(c[4], self.conf.descriptor_dim, 1, relu=False)
        )

    def forward(self, data):
        features = self.backbone(data["image"])
        dense = F.normalize(self.descriptor(features), p=2, dim=1)
        scores = F.softmax(self.detector(features), 1)[:, :-1]
        b, _, h, w = scores.shape
        scores = scores.permute(0, 2, 3, 1).reshape(b, h, w, 8, 8).permute(0, 1, 3, 2, 4).reshape(b, h * 8, w * 8)
        scores = batched_nms(scores, self.conf.nms_radius)
        pad = self.conf.remove_borders
        scores[:, :pad], scores[:, :, :pad], scores[:, -pad:], scores[:, :, -pad:] = -1, -1, -1, -1
        scores = scores.squeeze(0)
        idxs = torch.where(scores > self.conf.detection_threshold)
        keypoints = torch.stack(idxs[-2:], dim=-1).flip(1).float()
        grid = (keypoints + 0.5) / keypoints.new_tensor([w, h]) / 8 * 2 - 1
        sampled = F.grid_sample(dense, grid.view(1, 1, -1, 2), mode="bilinear", align_corners=False)
        descriptors = F.normalize(sampled.reshape(1, dense.shape[1], -1), p=2, dim=1)
        return {"keypoints": [keypoints], "keypoint_scores": [scores[idxs]], "descriptors": [descriptors[0].T]}
"""


def _stand_in(tmp_path: Path, converter: ModuleType):
    """Upstream's module and a SuperPoint with confident random heads, from the stand-in."""
    torch = pytest.importorskip("torch")
    code = tmp_path / converter.UPSTREAM_CODE
    code.write_text(UPSTREAM_STAND_IN, encoding="utf-8")
    upstream = converter.load_upstream(code)
    torch.manual_seed(0)
    model = upstream.SuperPoint(**{**converter.CONFIG, "detection_threshold": 0.02}).eval()
    # A random initialization scores nearly every pixel 1/65, where float rounding breaks NMS ties differently in
    # torch and NumPy. Larger weights give a confident head, like a trained one; compare keypoints above 0.02.
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, torch.nn.Conv2d):
                torch.nn.init.normal_(layer.weight, 0, 3 / layer.weight[0].numel() ** 0.5)
    return upstream, model


def test_dense_outputs_select_the_upstream_keypoints(tmp_path: Path, converter: ModuleType) -> None:
    upstream, model = _stand_in(tmp_path, converter)
    import torch

    dense = converter.build_dense(upstream, model)
    image = converter.synthetic_image(converter.SEEDS.start)

    with torch.inference_mode():
        scores, descriptors = (value.numpy() for value in dense(torch.from_numpy(image[None, None])))
    count, error = converter.compare_with_reference(model, image, scores, descriptors)

    assert count > 0 and error <= converter.DESCRIPTOR_TOLERANCE


def test_surgery_keeps_raw_heads_that_decode_to_the_dense_keypoints(
    tmp_path: Path, converter: ModuleType, keypoints: ModuleType, load_script: Callable[[str], ModuleType]
) -> None:
    upstream, model = _stand_in(tmp_path, converter)
    import torch

    ort = pytest.importorskip("onnxruntime")
    surgery = load_script("surgery")
    source = tmp_path / "model.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            converter.build_dense(upstream, model), torch.zeros(converter.INPUT["image"]), str(source),
            input_names=list(converter.INPUT), output_names=list(converter.OUTPUTS), opset_version=OPSET,
            do_constant_folding=True, dynamo=False,
        )
    heads = surgery.prepare_model(source, tmp_path / "graphs")
    image = converter.synthetic_image(converter.SEEDS.start)[None, None]

    scores, descriptors = ort.InferenceSession(str(source)).run(None, {"image": image})
    logits, raw = ort.InferenceSession(str(heads)).run(None, {"image": image})
    expected = keypoints.select_keypoints(scores[0], descriptors[0], 0.02)
    actual = keypoints.decode(logits[0], raw[0], 0.02)

    assert [value.name for value in onnx.load(heads).graph.output] == surgery.OUTPUTS
    assert len(expected[0]) > 0 and np.array_equal(actual[0], expected[0])
    np.testing.assert_allclose(actual[1], expected[1], rtol=1e-5)
    np.testing.assert_allclose(actual[2], expected[2], atol=1e-5)


def test_surgery_rejects_a_graph_without_the_dense_outputs(
    tmp_path: Path, converter: ModuleType, load_script: Callable[[str], ModuleType]
) -> None:
    surgery = load_script("surgery")
    helper = onnx.helper
    image = helper.make_tensor_value_info("image", onnx.TensorProto.FLOAT, converter.INPUT["image"])
    logits = helper.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, surgery.OUTPUT_SHAPES["logits"])
    graph = helper.make_graph([helper.make_node("Identity", ["image"], ["logits"])], "fixture", [image], [logits])
    path = tmp_path / "model.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)]), path)

    with pytest.raises(ValueError, match="Unsupported SuperPoint Open graph: outputs"):
        surgery.prepare_model(path, tmp_path / "graphs")


def test_converted_model_has_the_declared_interface(converted: Path, converter: ModuleType) -> None:
    converter.validate_export(converted)

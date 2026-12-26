"""Checks of the conversion's source pin, the graph and vocabulary it publishes, and their agreement with Ultralytics.

The tests of the converted files read the pinned checkpoint through the Fetcher's cache, which the conversion filled,
and run in the conversion environment: they need Ultralytics and torch, which the compile and DevKit environments
lack.
"""

import hashlib
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import onnx
import pytest
from model_registry.conversion import conversion_outputs
from model_registry.dependencies import onnx_opset_version
from model_registry.fetch import Fetcher

OPSET = onnx_opset_version()
FLOAT = onnx.TensorProto.FLOAT
VOCABULARY = 4585
# Ultralytics' sample image, as the pinned Ultralytics wheel ships it.
BUS_SHA256 = "c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63"


def interface(values) -> dict[str, tuple[int, list[int]]]:
    return {
        value.name: (value.type.tensor_type.elem_type, [d.dim_value for d in value.type.tensor_type.shape.dim])
        for value in values
    }


@pytest.fixture
def converter(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("convert")


@pytest.fixture
def published(converted: Path, model_dir: Path) -> dict[str, Path]:
    """The conversion's files, in the order model.yaml declares them."""
    names = conversion_outputs(model_dir)
    assert names == ["model.onnx", "vocabulary.npz"] and converted.name == names[0]
    return {"graph": converted, "vocabulary": converted.with_name(names[1])}


@pytest.fixture
def vocabulary(published: dict[str, Path]) -> dict[str, np.ndarray]:
    with np.load(published["vocabulary"], allow_pickle=False) as saved:
        return dict(saved)


@pytest.fixture
def source_checkpoint(declared_source: dict[str, Any]) -> Path:
    checkpoint, *_ = Fetcher().fetch_source(declared_source)
    return checkpoint


@pytest.fixture
def yoloe(converter: ModuleType, source_checkpoint: Path, tmp_path: Path) -> Any:
    """Ultralytics' YOLOE on the pinned prompt-free checkpoint."""
    pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    return converter.load_model(source_checkpoint, tmp_path)


def _model_class(load_script: Callable[[str], ModuleType], model_dir: Path) -> type:
    """inference.py's model class, named after the model folder; its decode needs no package."""
    pytest.importorskip("cv2")
    # Imported here, as in the benchmark tests: the class is named after the model folder.
    from tests.test_inference_scripts import class_name_for

    return getattr(load_script("inference"), class_name_for(model_dir.name))


def bus(yoloe: Any) -> tuple[Path, np.ndarray]:
    """Ultralytics' bus image, checked against the pinned wheel's copy, and its decoded BGR pixels."""
    import cv2
    from ultralytics.utils import ASSETS

    path = ASSETS / "bus.jpg"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == BUS_SHA256
    return path, cv2.imread(str(path))


def graph_heads(published: dict[str, Path], images: np.ndarray) -> dict[str, np.ndarray]:
    """The prepared graph's heads on one NCHW image, by name, channels-last as the DevKit returns them."""
    from model_utils.onnx_graph import open_session

    session = open_session(published["graph"])
    outputs = session.run(None, {"images": images})
    names = [value.name for value in session.get_outputs()]
    return {name: value[0].transpose(1, 2, 0) for name, value in zip(names, outputs, strict=True)}


def test_converted_graph_has_the_declared_interface(published: dict[str, Path], vocabulary) -> None:
    """A 640x640 image in; per level box distances; at strides 8 and 16 the proposal logit and the class feature; at
    stride 32 the 4585 vocabulary logits; per level 32 mask coefficients; the 160x160 prototypes."""
    model = onnx.load(published["graph"])
    onnx.checker.check_model(model, full_check=True)
    features = vocabulary["weight_0"].shape[0]
    grids = (80, 40, 20)

    assert {entry.domain or "ai.onnx": entry.version for entry in model.opset_import}["ai.onnx"] == OPSET
    assert interface(model.graph.input) == {"images": (FLOAT, [1, 3, 640, 640])}
    assert list(interface(model.graph.output).items()) == [
        *((f"bbox_{level}", (FLOAT, [1, 4, grid, grid])) for level, grid in enumerate(grids)),
        *((f"proposal_logit_{level}", (FLOAT, [1, 1, grid, grid])) for level, grid in enumerate(grids[:2])),
        *((f"class_feature_{level}", (FLOAT, [1, features, grid, grid])) for level, grid in enumerate(grids[:2])),
        ("class_logit_2", (FLOAT, [1, VOCABULARY, 20, 20])),
        *((f"mask_coeff_{level}", (FLOAT, [1, 32, grid, grid])) for level, grid in enumerate(grids)),
        ("mask_proto", (FLOAT, [1, 32, 160, 160])),
    ]
    # Upstream's proposal filter, vocabulary at strides 8 and 16 and decode are cut, so every shape is static.
    assert not {node.op_type for node in model.graph.node} & {"NonZero", "Gather", "Shape", "Where"}


def test_vocabulary_runtime_file_matches_the_checkpoint(vocabulary, yoloe: Any) -> None:
    """The 4585 names in class order, and the vocabulary layers of strides 8 and 16 as the checkpoint holds them; stride
    32's vocabulary stays a convolution of the graph."""
    head = yoloe.model.model[-1]

    assert sorted(vocabulary) == ["bias_0", "bias_1", "names", "weight_0", "weight_1"]
    assert vocabulary["names"].tolist() == [yoloe.names[index] for index in range(VOCABULARY)]
    assert [layer.enabled for layer in head.lrpc] == [True, True, False]
    for level in (0, 1):
        layer = head.lrpc[level].vocab
        np.testing.assert_array_equal(vocabulary[f"weight_{level}"], layer.weight.detach().numpy().T, strict=True)
        np.testing.assert_array_equal(vocabulary[f"bias_{level}"], layer.bias.detach().numpy(), strict=True)


def test_heads_match_the_ultralytics_modules_on_bus(published: dict[str, Path], converter, yoloe) -> None:
    """On the bus, each head is the output of the module upstream computes it with: the LRPC head's box, proposal and
    stride-32 vocabulary convolutions, the class branch's feature, the mask coefficient branch and Proto26."""
    torch = pytest.importorskip("torch")
    from ultralytics.data.augment import LetterBox

    _, image = bus(yoloe)
    letterboxed = LetterBox((640, 640), auto=False)(image=image)
    images = np.ascontiguousarray(letterboxed[..., ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255
    model = converter.prepared_model(yoloe.model)
    head = model.model[-1]
    expected = {}

    def keep(name, channels=slice(None)):
        def hook(module, arguments, output):
            expected.setdefault(name, output[0, channels].permute(1, 2, 0).numpy())

        return hook

    for level in range(3):
        head.lrpc[level].loc.register_forward_hook(keep(f"bbox_{level}"))
        head.cv5[level].register_forward_hook(keep(f"mask_coeff_{level}"))
    for level in (0, 1):
        # Upstream reads only the proposal convolution's first channel; YOLOE-26n-seg-pf's has 512.
        head.lrpc[level].pf.register_forward_hook(keep(f"proposal_logit_{level}", slice(0, 1)))
        head.cv3[level].register_forward_hook(keep(f"class_feature_{level}"))
    head.lrpc[2].vocab.register_forward_hook(keep("class_logit_2"))
    head.proto.register_forward_hook(keep("mask_proto"))
    with torch.inference_mode():
        converter.predict_module(model)(torch.from_numpy(images))

    actual = graph_heads(published, images)

    assert set(actual) == set(expected)
    # The relative part covers float32 export rounding, which grows with the value and with model size.
    for name, value in actual.items():
        np.testing.assert_allclose(value, expected[name], rtol=1e-3, atol=1e-3, err_msg=name)


def test_converted_graph_matches_ultralytics_on_bus(published, load_script, model_dir, yoloe) -> None:
    """On the bus, the class's prompt-free decode of the graph's heads gives the names, scores and boxes of Ultralytics'
    predict with its defaults (score 0.25, class-agnostic NMS at IoU 0.5). Both box sets are rounded up to whole image
    pixels, as the class returns them, and each pair overlaps at IoU 0.99 or more."""
    torch = pytest.importorskip("torch")
    from ultralytics.utils.metrics import box_iou

    model = _model_class(load_script, model_dir)
    path, image = bus(yoloe)
    # The graph takes a 640x640 letterbox; predict pads only to a multiple of the stride unless rect is off.
    reference = yoloe.predict(path, rect=False, verbose=False)[0]
    arguments = yoloe.predictor.args
    assert (arguments.conf, arguments.iou, arguments.agnostic_nms) == (0.25, 0.5, True) and len(reference) >= 5
    vocabulary = model.load_vocabulary(published["vocabulary"])
    prepared, geometry = model.prepare_image(np.ascontiguousarray(image[..., ::-1]))
    heads = graph_heads(published, prepared.transpose(2, 0, 1)[None])

    rows = model.decode_prompt_free(heads, vocabulary, geometry).boxes

    height, width = image.shape[:2]
    expected = np.ceil(reference.boxes.xyxy.numpy().astype(np.float64)).clip(0, [width, height] * 2)
    assert len(rows) == len(reference)
    overlap = box_iou(torch.from_numpy(expected).float(), torch.from_numpy(rows[:, :4]).float())
    for index in range(len(reference)):
        match = int(overlap[index].argmax())
        assert float(overlap[index, match]) >= 0.99, (reference.names[int(reference.boxes.cls[index])], overlap[index])
        assert int(rows[match, 5]) == int(reference.boxes.cls[index])
        assert abs(float(rows[match, 4]) - float(reference.boxes.conf[index])) <= 1e-3


def test_masks_match_ultralytics_on_bus(published, load_script, model_dir, yoloe) -> None:
    """On the bus, each detection's mask from the class's decode, restored to image pixels, matches Ultralytics'
    predict mask at the image's own resolution (retina masks) to a mask IoU of 0.9."""
    pytest.importorskip("torch")

    model = _model_class(load_script, model_dir)
    path, image = bus(yoloe)
    reference = yoloe.predict(path, rect=False, retina_masks=True, verbose=False)[0]
    vocabulary = model.load_vocabulary(published["vocabulary"])
    prepared, geometry = model.prepare_image(np.ascontiguousarray(image[..., ::-1]))

    segmentations = model.decode_prompt_free(
        graph_heads(published, prepared.transpose(2, 0, 1)[None]), vocabulary, geometry
    )

    height, width = image.shape[:2]
    expected = reference.masks.data.numpy() > 0.5
    assert len(segmentations.masks) == len(expected) >= 5
    for box, mask in zip(segmentations.boxes, segmentations.masks, strict=True):
        x1, y1, x2, y2 = box[:4].astype(int)
        frame = np.zeros((height, width), bool)
        frame[y1:y2, x1:x2] = mask
        overlaps = (expected & frame).sum(axis=(1, 2)) / (expected | frame).sum(axis=(1, 2))
        match = int(overlaps.argmax())
        assert overlaps[match] >= 0.9, (box, overlaps[match])
        assert int(box[5]) == int(reference.boxes.cls[match])


def test_source_must_be_the_pinned_checkpoint(declared_source: dict[str, Any], converter: ModuleType) -> None:
    """The prompt-free checkpoint, not the prompted one of the same size, which lacks the vocabulary."""
    converter.validate_source(declared_source)

    prompted = declared_source["uri"].replace("-seg-pf.pt", "-seg.pt")
    with pytest.raises(ValueError, match="-seg-pf.pt"):
        converter.validate_source({**declared_source, "uri": prompted})
    with pytest.raises(ValueError, match="-seg-pf.pt"):
        converter.validate_source({**declared_source, "type": "file_set"})


def test_interface_check_rejects_another_interface(tmp_path: Path, converter: ModuleType) -> None:
    """The export keeps predict's interface: the image in, the decoded kept anchors, whose count a run sets, and the
    prototypes out, in this order."""
    from onnx import helper, numpy_helper

    images = helper.make_tensor_value_info("images", FLOAT, [1, 3, 640, 640])
    proto = helper.make_tensor_value_info("output1", FLOAT, [1, 32, 160, 160])
    decoded = helper.make_tensor_value_info("output0", FLOAT, [1, 4 + VOCABULARY + 32, "anchors"])
    nodes = [
        helper.make_node("Conv", ["images", "weight"], ["output1"], kernel_shape=[4, 4], strides=[4, 4]),
        helper.make_node("ConstantOfShape", ["kept"], ["output0"]),
    ]
    constants = [
        numpy_helper.from_array(np.zeros((32, 3, 4, 4), np.float32), "weight"),
        numpy_helper.from_array(np.array([1, 4 + VOCABULARY + 32, 7]), "kept"),
    ]

    def save(outputs):
        graph = helper.make_graph(nodes, "export", [images], outputs, constants)
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)]), tmp_path / "model.onnx")
        return tmp_path / "model.onnx"

    converter.check_interface(save([decoded, proto]))

    with pytest.raises(ValueError, match="expected"):
        converter.check_interface(save([proto, decoded]))

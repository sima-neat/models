"""Checks of the conversion's source pin, the graphs and tokenizer it publishes, and their agreement with Ultralytics.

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
from model_registry.model import load_model

OPSET = onnx_opset_version()
INT64, FLOAT = onnx.TensorProto.INT64, onnx.TensorProto.FLOAT
# What the compile reads: token IDs at MobileCLIP2's 77-token context to one class embedding, and the detector's
# 640x640 image with 80 class embeddings to Ultralytics' outputs: per anchor 4 box values, 80 class scores and 32
# mask coefficients, then the 160x160 mask prototypes.
TEXT_ENCODER = ({"token_ids": (INT64, [1, 77])}, {"class_embedding": (FLOAT, [1, 512])})
DETECTOR = (
    {"images": (FLOAT, [1, 3, 640, 640]), "text_embeddings": (FLOAT, [1, 80, 512])},
    {"output0": (FLOAT, [1, 4 + 80 + 32, 8400]), "output1": (FLOAT, [1, 32, 160, 160])},
)
TOKENIZER = "tokenizer/tokenizer.json"
# Ultralytics' sample image, as the pinned Ultralytics wheel ships it.
BUS_SHA256 = "c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63"
BUS_CLASSES = ["person", "bus", "shoe"]
PHRASES = [
    "hard hat",
    "traffic cone",
    "a red backpack",
    "a person riding a bicycle",
    "a dog on a leash",
    "white delivery van",
    "person wearing a helmet",
    "a small brown bird",
    "a stack of cardboard boxes",
    "a forklift carrying a pallet",
    "a black cat sleeping",
    "yellow school bus",
    "a man holding an umbrella",
    "an open laptop computer",
    "a green apple",
    "two people shaking hands",
]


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
    assert len(names) == 3 and converted.name == names[0]
    return dict(zip(("text_encoder", "detector", "tokenizer"), (converted.with_name(name) for name in names)))


@pytest.fixture
def source_checkpoint(declared_source: dict[str, Any]) -> Path:
    checkpoint, *_ = Fetcher().fetch_source(declared_source)
    return checkpoint


@pytest.fixture
def yoloe(converter: ModuleType, source_checkpoint: Path, tmp_path: Path) -> Any:
    """Ultralytics' YOLOE on the pinned checkpoint, its text model reading the pinned TorchScript."""
    pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    return converter.load_detector(source_checkpoint, tmp_path)


@pytest.fixture
def coco_names(converter: ModuleType, tmp_path: Path) -> list[str]:
    pytest.importorskip("ultralytics")
    return converter.coco_names(tmp_path)


def test_converted_graphs_have_the_declared_interface(published: dict[str, Path]) -> None:
    for path, (inputs, outputs) in ((published["text_encoder"], TEXT_ENCODER), (published["detector"], DETECTOR)):
        graph = onnx.load(path)
        onnx.checker.check_model(graph, full_check=True)
        assert [(opset.domain, opset.version) for opset in graph.opset_import] == [("", OPSET)]
        assert interface(graph.graph.input) == inputs
        assert list(interface(graph.graph.output).items()) == list(outputs.items())


def test_tokenizer_is_the_pinned_file_and_tokenizes_as_ultralytics(
    published: dict[str, Path], declared_source: dict[str, Any], coco_names: list[str]
) -> None:
    tokenizers = pytest.importorskip("tokenizers")
    clip = pytest.importorskip("clip")
    pin = next(item for item in declared_source["files"] if item["path"] == TOKENIZER)
    shipped = published["tokenizer"]
    data = shipped.read_bytes()
    assert (hashlib.sha256(data).hexdigest(), len(data)) == (pin["sha256"], pin["size_bytes"])

    tokenizer = tokenizers.Tokenizer.from_file(str(shipped))
    for prompt in coco_names + PHRASES:
        ids = tokenizer.encode(prompt).ids
        # Ultralytics' MobileCLIP text model tokenizes with clip.tokenize: zeros after the end-of-text token.
        expected = clip.clip.tokenize([prompt])[0].tolist()
        assert expected == ids + [0] * (len(expected) - len(ids)), prompt


def test_text_encoder_matches_get_text_pe(published: dict[str, Path], yoloe: Any, coco_names: list[str]) -> None:
    clip = pytest.importorskip("clip")
    from model_utils.onnx_graph import open_session

    expected = yoloe.model.get_text_pe(coco_names)[0].numpy().astype(np.float64)
    session = open_session(published["text_encoder"])
    tokens = clip.clip.tokenize(coco_names).numpy().astype(np.int64)
    actual = np.concatenate([session.run(["class_embedding"], {"token_ids": row[None]})[0] for row in tokens])

    cosine = (actual * expected).sum(axis=1) / np.linalg.norm(actual, axis=1) / np.linalg.norm(expected, axis=1)
    assert actual.shape == expected.shape == (80, 512)
    assert cosine.min() >= 0.9999, coco_names[int(cosine.argmin())]


def test_detector_matches_ultralytics_on_bus(published: dict[str, Path], yoloe: Any) -> None:
    """With person, bus and shoe in slots 0-2, Ultralytics' NMS on the graph's outputs gives predict's detections."""
    torch = pytest.importorskip("torch")
    import cv2
    from model_utils.onnx_graph import open_session
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import ASSETS, nms, ops
    from ultralytics.utils.metrics import box_iou

    bus = ASSETS / "bus.jpg"
    assert hashlib.sha256(bus.read_bytes()).hexdigest() == BUS_SHA256
    embeddings = yoloe.model.get_text_pe(BUS_CLASSES)
    yoloe.set_classes(BUS_CLASSES, embeddings)
    # The graph takes a 640x640 letterbox; predict pads only to a multiple of the stride unless rect is off.
    reference = yoloe.predict(bus, rect=False, verbose=False)[0].boxes
    arguments = yoloe.predictor.args
    assert len(reference) >= 3

    # predict's preprocessing: the letterbox, BGR to RGB, divided by 255.
    image = cv2.imread(str(bus))
    letterboxed = LetterBox((640, 640), auto=False)(image=image)
    images = np.ascontiguousarray(letterboxed[..., ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255
    slots = np.zeros((1, 80, 512), np.float32)
    slots[0, : len(BUS_CLASSES)] = embeddings[0].numpy()
    output0, _ = open_session(published["detector"]).run(
        ["output0", "output1"], {"images": images, "text_embeddings": slots}
    )

    # The predictor's NMS sees only the prompted classes: the boxes, their scores, then the mask coefficients.
    classes = len(BUS_CLASSES)
    predictions = torch.from_numpy(np.concatenate([output0[:, : 4 + classes], output0[:, 4 + 80 :]], axis=1))
    (kept,) = nms.non_max_suppression(
        predictions,
        arguments.conf,
        arguments.iou,
        agnostic=arguments.agnostic_nms,
        max_det=arguments.max_det,
        nc=classes,
    )
    boxes = ops.scale_boxes(letterboxed.shape[:2], kept[:, :4].clone(), image.shape[:2])

    assert len(kept) == len(reference)
    overlap = box_iou(reference.xyxy, boxes)
    for index in range(len(reference)):
        match = int(overlap[index].argmax())
        assert float(overlap[index, match]) >= 0.99
        assert int(kept[match, 5]) == int(reference.cls[index])
        assert abs(float(kept[match, 4]) - float(reference.conf[index])) <= 1e-3


def test_source_must_be_the_pinned_checkpoint_text_tower_and_tokenizer(model_dir: Path, converter: ModuleType) -> None:
    source = load_model(model_dir)["conversion"]["default"]["source"]
    converter.validate_source(source)

    def without(path: str) -> dict[str, Any]:
        return {**source, "files": [item for item in source["files"] if item["path"] != path]}

    for changed in (
        without(TOKENIZER),
        without("mobileclip2_b.pt"),
        without("mobileclip2_b.ts"),
        {**source, "entrypoint": "yoloe-26n-seg-pf.pt"},
    ):
        with pytest.raises(ValueError, match="the source must be"):
            converter.validate_source(changed)


@pytest.mark.parametrize("case", ["valid", "opset", "order", "dtype", "shape"])
def test_interface_check_rejects_another_interface(tmp_path: Path, converter: ModuleType, case: str) -> None:
    helper = onnx.helper
    inputs, outputs = TEXT_ENCODER
    actual = {**inputs, **outputs}
    if case == "dtype":
        actual["token_ids"] = (onnx.TensorProto.INT32, [1, 77])
    elif case == "shape":
        actual["class_embedding"] = (FLOAT, [1, 1, 512])
    graph_inputs, graph_outputs = list(inputs), list(outputs)
    if case == "order":
        graph_inputs, graph_outputs = graph_outputs, graph_inputs

    def value(name: str) -> onnx.ValueInfoProto:
        return helper.make_tensor_value_info(name, *actual[name])

    def constant(name: str) -> onnx.NodeProto:
        dtype, shape = actual[name]
        return helper.make_node(
            "Constant", [], [name], value=helper.make_tensor(name, dtype, shape, [0] * np.prod(shape))
        )

    graph = helper.make_graph(
        [constant(name) for name in graph_outputs],
        "fixture",
        [value(name) for name in graph_inputs],
        [value(name) for name in graph_outputs],
    )
    opset = helper.make_opsetid("", OPSET + 1 if case == "opset" else OPSET)
    path = tmp_path / "text_encoder.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[opset], ir_version=10), path)

    if case == "valid":
        converter.check_interface(path, inputs, outputs)
    else:
        with pytest.raises(ValueError):
            converter.check_interface(path, inputs, outputs)

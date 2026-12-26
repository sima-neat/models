"""Checks of the conversion's source pin, the graphs, tokenizer and token table it publishes, and their agreement with
Ultralytics.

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
# What the compile reads: the token embeddings of MobileCLIP2's 77-token context and the end-of-text selector to one
# class embedding; a 640x640 image and the mask of an example region on its stride-8 grid to one class embedding; and
# the detector's 640x640 image with 80 class embeddings and their prompt mask to the box distances, class logits and
# mask coefficients of each level, at strides 8, 16 and 32, and the 160x160 mask prototypes.
TEXT_ENCODER = (
    {"token_embeddings": (FLOAT, [1, 512, 1, 77]), "eos_selector": (FLOAT, [1, 1, 1, 77])},
    {"class_embedding": (FLOAT, [1, 512, 1, 1])},
)
VISUAL_PROMPT_ENCODER = (
    {"images": (FLOAT, [1, 3, 640, 640]), "region_mask": (FLOAT, [1, 1, 80, 80])},
    {"class_embedding": (FLOAT, [1, 512, 1, 1])},
)
DETECTOR = (
    {"images": (FLOAT, [1, 3, 640, 640]), "text_embeddings": (FLOAT, [1, 80, 512]), "prompt_mask": (FLOAT, [1, 80])},
    {
        **{f"bbox_{level}": (FLOAT, [1, 4, grid, grid]) for level, grid in enumerate((80, 40, 20))},
        **{f"class_logit_{level}": (FLOAT, [1, 80, grid, grid]) for level, grid in enumerate((80, 40, 20))},
        **{f"mask_coeff_{level}": (FLOAT, [1, 32, grid, grid]) for level, grid in enumerate((80, 40, 20))},
        "mask_proto": (FLOAT, [1, 32, 160, 160]),
    },
)
# CLIP's vocabulary, each token a 512-wide embedding.
TOKEN_TABLE_SHAPE = (49408, 512)
TOKENIZER = "tokenizer/tokenizer.json"
# Ultralytics' sample image, as the pinned Ultralytics wheel ships it.
BUS_SHA256 = "c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63"
BUS_CLASSES = ["person", "bus", "shoe"]
# The person at the bus image's right edge, in its pixels: the example region of the visual prompt tests.
EXAMPLE_PERSON = (670, 395, 810, 875)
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
def surgery(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("surgery")


@pytest.fixture
def published(converted: Path, model_dir: Path) -> dict[str, Path]:
    """The conversion's files, in the order model.yaml declares them."""
    names = conversion_outputs(model_dir)
    assert len(names) == 5 and converted.name == names[0]
    roles = ("text_encoder", "visual_prompt_encoder", "detector", "tokenizer", "token_table")
    return dict(zip(roles, (converted.with_name(name) for name in names), strict=True))


@pytest.fixture
def token_table(published: dict[str, Path]) -> np.ndarray:
    return np.load(published["token_table"], allow_pickle=False)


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
    for path, (inputs, outputs) in (
        (published["text_encoder"], TEXT_ENCODER),
        (published["visual_prompt_encoder"], VISUAL_PROMPT_ENCODER),
        (published["detector"], DETECTOR),
    ):
        graph = onnx.load(path)
        onnx.checker.check_model(graph, full_check=True)
        assert [(opset.domain, opset.version) for opset in graph.opset_import] == [("", OPSET)]
        assert interface(graph.graph.input) == inputs
        assert list(interface(graph.graph.output).items()) == list(outputs.items())


def test_token_table_is_the_text_towers_token_embedding(
    token_table: np.ndarray, converter: ModuleType, source_checkpoint: Path
) -> None:
    pytest.importorskip("open_clip")
    tower = converter.load_text_tower(source_checkpoint.parent / converter.TEXT_CHECKPOINT)

    assert token_table.shape == TOKEN_TABLE_SHAPE and token_table.dtype == np.float32
    np.testing.assert_array_equal(token_table, tower.text.token_embedding.weight.detach().numpy())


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


def test_compile_tokenizes_the_coco_prompts_as_ultralytics(
    published: dict[str, Path], coco_names: list[str], load_script: Callable[[str], ModuleType]
) -> None:
    """The calibration prompts are Ultralytics' COCO names, and compile.py tokenizes them as clip.tokenize does."""
    pytest.importorskip("tokenizers")
    clip = pytest.importorskip("clip")
    calibration = load_script("calibration")

    assert list(calibration.COCO_PROMPTS) == coco_names
    np.testing.assert_array_equal(
        calibration.tokenize(coco_names + PHRASES, published["tokenizer"]),
        clip.clip.tokenize(coco_names + PHRASES).numpy(),
    )


def test_text_encoder_matches_get_text_pe(
    published: dict[str, Path], token_table: np.ndarray, surgery: ModuleType, yoloe: Any, coco_names: list[str]
) -> None:
    """With each token looked up on the host, the prepared text encoder gives get_text_pe's class embeddings."""
    clip = pytest.importorskip("clip")
    from model_utils.onnx_graph import open_session

    expected = yoloe.model.get_text_pe(coco_names)[0].numpy().astype(np.float64)
    session = open_session(published["text_encoder"])
    tokens = clip.clip.tokenize(coco_names).numpy().astype(np.int64)
    rows = [session.run(["class_embedding"], surgery.token_lookup(row, token_table))[0] for row in tokens]
    actual = np.concatenate([row.reshape(1, -1) for row in rows])

    cosine = (actual * expected).sum(axis=1) / np.linalg.norm(actual, axis=1) / np.linalg.norm(expected, axis=1)
    assert actual.shape == expected.shape == (80, 512)
    assert cosine.min() >= 0.9999, coco_names[int(cosine.argmin())]


def bus_inputs(yoloe: Any) -> tuple[np.ndarray, np.ndarray, Any]:
    """Ultralytics' bus image as predict preprocesses it at 640x640 (letterbox, BGR to RGB, divided by 255), the
    original image, and the class embeddings of person, bus and shoe."""
    import cv2
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import ASSETS

    bus = ASSETS / "bus.jpg"
    assert hashlib.sha256(bus.read_bytes()).hexdigest() == BUS_SHA256
    image = cv2.imread(str(bus))
    letterboxed = LetterBox((640, 640), auto=False)(image=image)
    images = np.ascontiguousarray(letterboxed[..., ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255

    return images, image, yoloe.model.get_text_pe(BUS_CLASSES)


def prompt_slots(embeddings: Any) -> dict[str, np.ndarray]:
    """The class embeddings in the first slots, and the prompt mask that marks them."""
    slots = np.zeros((1, 80, 512), np.float32)
    slots[0, : embeddings.shape[1]] = embeddings[0].numpy()
    mask = np.zeros((1, 80), np.float32)
    mask[0, : embeddings.shape[1]] = 1
    return {"text_embeddings": slots, "prompt_mask": mask}


def test_detector_logits_match_ultralytics_and_masked_slots_score_nothing(
    published: dict[str, Path], converter: ModuleType, yoloe: Any
) -> None:
    """On the bus with three classes, each level's class logits are those of Ultralytics' BNContrastiveHead in the
    used slots, and every masked slot's logit is at most -1e4, so its sigmoid is 0."""
    torch = pytest.importorskip("torch")
    from model_utils.onnx_graph import open_session

    images, _, embeddings = bus_inputs(yoloe)
    inputs = {"images": images, **prompt_slots(embeddings)}
    detector = converter.detector_module(converter.prepared_model(yoloe.model))
    reference = []
    for contrast in detector.model.model[-1].cv4:
        contrast.register_forward_hook(lambda module, arguments, output: reference.append(output.numpy()))
    with torch.inference_mode():
        detector(torch.from_numpy(images), torch.from_numpy(inputs["text_embeddings"]))

    outputs = open_session(published["detector"]).run(None, inputs)

    used = len(BUS_CLASSES)
    # The relative part covers float32 export rounding, which grows with the value and with model size.
    for logits, expected in zip(outputs[3:6], reference, strict=True):
        np.testing.assert_allclose(logits[:, :used], expected[:, :used], rtol=1e-3, atol=2e-4)
        assert logits[:, used:].max() <= -1e4


def test_detector_mask_branch_matches_ultralytics(
    published: dict[str, Path], converter: ModuleType, yoloe: Any
) -> None:
    """On the bus with three classes, each level's mask coefficients are those of the one-to-many branch cv5, and the
    prototypes are Proto26's."""
    torch = pytest.importorskip("torch")
    from model_utils.onnx_graph import open_session

    images, _, embeddings = bus_inputs(yoloe)
    inputs = {"images": images, **prompt_slots(embeddings)}
    detector = converter.detector_module(converter.prepared_model(yoloe.model))
    head = detector.model.model[-1]
    coefficients, prototypes = [], []
    for branch in head.cv5:
        branch.register_forward_hook(lambda module, arguments, output: coefficients.append(output.numpy()))
    head.proto.register_forward_hook(lambda module, arguments, output: prototypes.append(output.numpy()))
    with torch.inference_mode():
        detector(torch.from_numpy(images), torch.from_numpy(inputs["text_embeddings"]))

    outputs = dict(zip(DETECTOR[1], open_session(published["detector"]).run(None, inputs), strict=True))

    # The relative part covers float32 export rounding, which grows with the value and with model size.
    for level, expected in enumerate(coefficients):
        np.testing.assert_allclose(outputs[f"mask_coeff_{level}"], expected, rtol=1e-3, atol=1e-3)
    (expected,) = prototypes
    np.testing.assert_allclose(outputs["mask_proto"], expected, rtol=1e-3, atol=1e-3)


def test_masks_match_ultralytics_on_bus(
    published: dict[str, Path], load_script: Callable[[str], ModuleType], yoloe: Any
) -> None:
    """On the bus with person, bus and shoe in slots 0-2, the host stand-in for BoxDecode's YoloV26Seg decode that
    baseline_accuracy.py scores with, and the inference class's mask restoration, give each object Ultralytics'
    predict mask (class-wise NMS at 0.7, masks at the image's own resolution), to a mask IoU of 0.9."""
    pytest.importorskip("torch")
    from model_utils.onnx_graph import open_session
    from ultralytics.utils import ASSETS

    baseline = load_script("baseline_accuracy")
    calibration = load_script("calibration")
    _, image, embeddings = bus_inputs(yoloe)
    yoloe.set_classes(BUS_CLASSES, embeddings)
    reference = yoloe.predict(
        ASSETS / "bus.jpg", rect=False, iou=0.7, agnostic_nms=False, retina_masks=True, verbose=False
    )[0]
    threshold = yoloe.predictor.args.conf
    assert len(reference) >= 3

    images = calibration.preprocess_image((ASSETS / "bus.jpg").read_bytes()).transpose(2, 0, 1)[None]
    height, width = image.shape[:2]
    detector = open_session(published["detector"])
    boxes, masks = baseline.segment(detector, prompt_slots(embeddings), images, width, height)
    kept = boxes[:, 4] >= threshold
    boxes, masks = boxes[kept], [mask for mask, keep in zip(masks, kept, strict=True) if keep]
    assert len(boxes) == len(reference)

    expected = reference.masks.data.numpy() > 0.5
    for box, mask in zip(boxes, masks, strict=True):
        x1, y1, x2, y2 = box[:4].astype(int)
        frame = np.zeros((height, width), bool)
        frame[y1:y2, x1:x2] = mask
        overlaps = (expected & frame).sum(axis=(1, 2)) / (expected | frame).sum(axis=(1, 2))
        match = int(overlaps.argmax())
        assert overlaps[match] >= 0.9, (box, overlaps[match])
        assert int(box[5]) == int(reference.boxes.cls[match])


def test_detector_matches_ultralytics_on_bus(published: dict[str, Path], converter: ModuleType, yoloe: Any) -> None:
    """With person, bus and shoe in slots 0-2, Ultralytics' decode and NMS on the graph's heads give predict's
    detections."""
    torch = pytest.importorskip("torch")
    from model_utils.onnx_graph import open_session
    from ultralytics.utils import ASSETS, nms, ops
    from ultralytics.utils.metrics import box_iou

    images, image, embeddings = bus_inputs(yoloe)
    yoloe.set_classes(BUS_CLASSES, embeddings)
    # The graph takes a 640x640 letterbox; predict pads only to a multiple of the stride unless rect is off.
    reference = yoloe.predict(ASSETS / "bus.jpg", rect=False, verbose=False)[0].boxes
    arguments = yoloe.predictor.args
    assert len(reference) >= 3

    heads = open_session(published["detector"]).run(None, {"images": images, **prompt_slots(embeddings)})

    # The predictor's NMS sees only the prompted classes: the decoded boxes and their scores.
    classes = len(BUS_CLASSES)
    predictions = torch.from_numpy(converter.decode_heads(heads)[:, : 4 + classes].copy())
    (kept,) = nms.non_max_suppression(
        predictions,
        arguments.conf,
        arguments.iou,
        agnostic=arguments.agnostic_nms,
        max_det=arguments.max_det,
        nc=classes,
    )
    boxes = ops.scale_boxes(images.shape[2:], kept[:, :4].clone(), image.shape[:2])

    assert len(kept) == len(reference)
    overlap = box_iou(reference.xyxy, boxes)
    for index in range(len(reference)):
        match = int(overlap[index].argmax())
        assert float(overlap[index, match]) >= 0.99
        assert int(kept[match, 5]) == int(reference.cls[index])
        assert abs(float(kept[match, 4]) - float(reference.conf[index])) <= 1e-3


def test_decode_matches_ultralytics_nms(
    published: dict[str, Path], load_script: Callable[[str], ModuleType], yoloe: Any
) -> None:
    """On the bus with person, bus and shoe in slots 0-2, the host stand-in for BoxDecode's YoloV26Seg decode that
    baseline_accuracy.py scores with (best class per cell, class-wise NMS at IoU 0.7, the image's letterbox undone)
    keeps the boxes Ultralytics' predict keeps with class-wise NMS at 0.7. BoxDecode rounds corners to whole letterbox
    pixels and the inference class to whole image pixels, so each corner lies within one letterbox pixel and half an
    image pixel of Ultralytics'."""
    torch = pytest.importorskip("torch")
    from model_utils.onnx_graph import open_session
    from ultralytics.utils import ASSETS
    from ultralytics.utils.metrics import box_iou

    baseline = load_script("baseline_accuracy")
    calibration = load_script("calibration")
    _, image, embeddings = bus_inputs(yoloe)
    yoloe.set_classes(BUS_CLASSES, embeddings)
    reference = yoloe.predict(ASSETS / "bus.jpg", rect=False, iou=0.7, agnostic_nms=False, verbose=False)[0].boxes
    threshold = yoloe.predictor.args.conf
    assert (yoloe.predictor.args.iou, yoloe.predictor.args.agnostic_nms) == (0.7, False) and len(reference) >= 3

    images = calibration.preprocess_image((ASSETS / "bus.jpg").read_bytes()).transpose(2, 0, 1)[None]
    height, width = image.shape[:2]
    rows, _ = baseline.segment(open_session(published["detector"]), prompt_slots(embeddings), images, width, height)

    # NMS keeps a box only against better ones, so the boxes above predict's threshold do not depend on the lower one.
    rows = rows[rows[:, 4] >= threshold]
    assert len(rows) == len(reference)
    overlap = box_iou(reference.xyxy, torch.from_numpy(rows[:, :4]).float())
    gain, _, _ = calibration.letterbox_geometry(width, height)
    for index in range(len(reference)):
        match = int(overlap[index].argmax())
        corners = reference.xyxy[index].numpy()
        np.testing.assert_allclose(rows[match, :4], corners, rtol=0, atol=1 / gain + 0.5)
        assert int(rows[match, 5]) == int(reference.cls[index])
        assert abs(float(rows[match, 4]) - float(reference.conf[index])) <= 1e-3


def _model_class(load_script: Callable[[str], ModuleType], model_dir: Path) -> type:
    """inference.py's model class, which maps an example box onto the visual prompt encoder's grid."""
    pytest.importorskip("cv2")
    pytest.importorskip("tokenizers")
    # Imported here, as in the benchmark tests: the class is named after the model folder.
    from tests.test_inference_scripts import class_name_for

    return getattr(load_script("inference"), class_name_for(model_dir.name))


def visual_embedding(published: dict[str, Path], images: np.ndarray, mask: np.ndarray) -> np.ndarray:
    from model_utils.onnx_graph import open_session

    session = open_session(published["visual_prompt_encoder"])
    return session.run(["class_embedding"], {"images": images, "region_mask": mask})[0].reshape(1, -1)


def test_visual_embedding_matches_get_visual_pe(
    published: dict[str, Path], load_script: Callable[[str], ModuleType], model_dir: Path, yoloe: Any
) -> None:
    """One person marked in the bus image: the visual prompt encoder gives get_visual_pe's class embedding for the
    region region_mask marks."""
    torch = pytest.importorskip("torch")
    images, image, _ = bus_inputs(yoloe)
    height, width = image.shape[:2]
    mask = _model_class(load_script, model_dir).region_mask(np.array(EXAMPLE_PERSON), (width, height))

    actual = visual_embedding(published, images, mask)
    with torch.inference_mode():
        expected = yoloe.model.get_visual_pe(torch.from_numpy(images), torch.from_numpy(mask)).numpy().reshape(1, -1)

    cosine = float((actual * expected).sum() / np.linalg.norm(actual) / np.linalg.norm(expected))
    assert mask.shape == (1, 1, 80, 80) and mask.sum() > 1
    # Both are unit vectors, as a text embedding is, so either fills a detector slot.
    assert abs(float(np.linalg.norm(actual)) - 1) <= 1e-5
    assert cosine >= 0.999


@pytest.mark.parametrize(
    ("size", "box"),
    [
        ((810, 1080), EXAMPLE_PERSON),
        ((810, 1080), (20.4, 230.9, 800.2, 740.5)),
        ((1280, 720), (101.3, 64.0, 140.7, 333.3)),
        ((333, 1000), (3.0, 900.0, 333.0, 1000.0)),
    ],
)
def test_region_mask_marks_the_cells_ultralytics_marks(
    load_script: Callable[[str], ModuleType], model_dir: Path, converter: ModuleType, tmp_path: Path, size, box
) -> None:
    """A box inside the image marks the cells Ultralytics' visual prompt predictor marks for it: the box through the
    letterbox onto the stride-8 grid, each cell whose top-left corner lies inside. (Where a box holds no corner along
    an axis, Ultralytics marks nothing and region_mask the cell holding it: test_tiny_box_marks_one_cell.)"""
    pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    converter.import_ultralytics(tmp_path)
    from ultralytics.models.yolo.yoloe.predict import YOLOEVPDetectPredictor

    width, height = size
    expected = YOLOEVPDetectPredictor()._process_single_image((640, 640), (height, width), [0], bboxes=[box])
    actual = _model_class(load_script, model_dir).region_mask(np.array(box), size)

    assert actual.dtype == np.float32 and actual.shape == (1, 1, 80, 80)
    np.testing.assert_array_equal(actual[0], expected.numpy())


def test_one_example_finds_the_other_instances(
    published: dict[str, Path], load_script: Callable[[str], ModuleType], model_dir: Path, yoloe: Any
) -> None:
    """The float graphs: one person marked in the bus image gives a class embedding that, in slot 0, finds at least
    three of the four people Ultralytics predicts for "person", and not the bus. Each person found gets predict's mask
    of that person, to a mask IoU of 0.9: masks come from the image alone, whichever prompt finds the box."""
    torch = pytest.importorskip("torch")
    from model_utils.onnx_graph import open_session
    from ultralytics.utils import ASSETS
    from ultralytics.utils.metrics import box_iou

    images, image, embeddings = bus_inputs(yoloe)
    yoloe.set_classes(BUS_CLASSES, embeddings)
    reference = yoloe.predict(ASSETS / "bus.jpg", rect=False, retina_masks=True, verbose=False)[0]
    threshold = yoloe.predictor.args.conf
    classes = reference.boxes.cls
    people, bus = reference.boxes.xyxy[classes == 0], reference.boxes.xyxy[classes == 1]
    people_masks = reference.masks.data.numpy()[classes.numpy() == 0] > 0.5
    assert (len(people), len(bus)) == (4, 1)

    height, width = image.shape[:2]
    mask = _model_class(load_script, model_dir).region_mask(np.array(EXAMPLE_PERSON), (width, height))
    slots = prompt_slots(torch.from_numpy(visual_embedding(published, images, mask)[None]))
    detector = open_session(published["detector"])
    rows, masks = load_script("baseline_accuracy").segment(detector, slots, images, width, height)
    kept = rows[:, 4] >= threshold
    rows, masks = rows[kept], [mask for mask, keep in zip(masks, kept, strict=True) if keep]
    found = torch.from_numpy(rows[:, :4]).float()

    assert len(found) and set(rows[:, 5].astype(int)) <= {0}
    overlaps = box_iou(people, found).max(dim=1)
    assert int((overlaps.values >= 0.5).sum()) >= 3
    assert float(box_iou(bus, found).max()) < 0.5
    for expected, overlap, row in zip(people_masks, overlaps.values, overlaps.indices.tolist(), strict=True):
        if overlap >= 0.5:
            x1, y1, x2, y2 = rows[row, :4].astype(int)
            frame = np.zeros((height, width), bool)
            frame[y1:y2, x1:x2] = masks[row]
            mask_iou = (frame & expected).sum() / (frame | expected).sum()
            assert mask_iou >= 0.9, (rows[row], mask_iou)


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
    inputs, outputs = converter.TEXT_ENCODER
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

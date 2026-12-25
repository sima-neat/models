"""Export YOLOE-26-seg's MobileCLIP2-B text encoder, visual prompt encoder and open-vocabulary detector to ONNX,
prepare them for the compiler with surgery.py, and check the prepared graphs against PyTorch.

- The text encoder is the path of Ultralytics' get_text_pe from token IDs: MobileCLIP2-B's text tower, as open_clip
  builds it from Apple's checkpoint, then this checkpoint's reprta and the L2 norm. Its output is the class embedding
  the detector takes.
- The visual prompt encoder is the path of Ultralytics' get_visual_pe for one example region: the detector's backbone
  and neck on the image, then SAVPE on the region's mask at the stride-8 grid. Its output is a class embedding too,
  normalized as the text encoder's, which predict takes as it takes a text one.
- The detector is Ultralytics' YOLOE forward pass with the class embeddings as a second input, prepared as
  Ultralytics' ONNX exporter prepares it: the one-to-many branch that predict uses, with the decoded boxes, class
  scores and mask coefficients of every anchor, and the mask prototypes.

The five sizes share this script: the model folder's name gives the checkpoint, the one the detection models
yoloe_26<size> convert too.

See docs/getting-started.md for environment setup and conversion commands.
"""

import copy
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnx
from model_registry.conversion import conversion_outputs
from model_registry.dependencies import onnx_opset_version, require_onnx_opset_version
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import fold_constants, open_session
from surgery import (
    ANCHORS,
    CONTEXT_TOKENS,
    DETECTOR_OUTPUTS,
    GRIDS,
    IMAGE_SIZE,
    MASK_COEFFICIENTS,
    SOURCE_DETECTOR_INPUTS,
    SOURCE_DETECTOR_OUTPUTS,
    SOURCE_TEXT_INPUTS,
    SOURCE_TEXT_OUTPUTS,
    SOURCE_VISUAL_INPUTS,
    SOURCE_VISUAL_OUTPUTS,
    STRIDES,
    prepare_model,
    token_lookup,
)

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = f"yoloe-26{MODEL_DIR.name.removeprefix('yoloe_26').removesuffix('_seg')}-seg.pt"
TEXT_TOWER, TEXT_CHECKPOINT = "MobileCLIP2-B", "mobileclip2_b.pt"
# The TorchScript copy of MobileCLIP2-B that Ultralytics' get_text_pe runs, the reference of the conversion tests.
TEXT_TORCHSCRIPT = "mobileclip2_b.ts"
TOKENIZER = "tokenizer/tokenizer.json"
EXPORTER = "8.4.220"

INT64, FLOAT = onnx.TensorProto.INT64, onnx.TensorProto.FLOAT
# Each exported graph's inputs and outputs, in order, with their element types and shapes.
TEXT_ENCODER = (
    {name: (INT64, shape) for name, shape in SOURCE_TEXT_INPUTS.items()},
    {name: (FLOAT, shape) for name, shape in SOURCE_TEXT_OUTPUTS.items()},
)
VISUAL_PROMPT_ENCODER = (
    {name: (FLOAT, shape) for name, shape in SOURCE_VISUAL_INPUTS.items()},
    {name: (FLOAT, shape) for name, shape in SOURCE_VISUAL_OUTPUTS.items()},
)
DETECTOR = (
    {name: (FLOAT, shape) for name, shape in SOURCE_DETECTOR_INPUTS.items()},
    {name: (FLOAT, shape) for name, shape in SOURCE_DETECTOR_OUTPUTS.items()},
)
# How far the prepared graphs in ONNX Runtime may be from PyTorch: on the class embeddings, and on the detector's boxes
# (pixels), class scores, mask coefficients and prototypes for the bus image with the 80 COCO names.
EMBEDDING_ATOL, BOX_ATOL, SCORE_ATOL, MASK_ATOL = 1e-5, 1e-2, 1e-3, 1e-3
# The example region of the visual prompt encoder's check: the cells of the person at the bus image's right edge, on
# the stride-8 grid of its 640x640 letterbox (rows, columns).
EXAMPLE_CELLS = (slice(30, 65), slice(60, 70))
# Boxes and mask values also get a relative part, because float32 export rounding grows with the value and with model
# size.
BOX_RTOL = MASK_RTOL = 1e-3


def convert(source, output_dir):
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output_files = [output_dir / name for name in conversion_outputs(MODEL_DIR)]
    torch.set_num_threads(4)

    with tempfile.TemporaryDirectory(prefix=f"{MODEL_DIR.name}-") as temporary:
        work = Path(temporary)
        yoloe = load_detector(source, work)
        text_encoder = text_encoder_module(load_text_tower(source.parent / TEXT_CHECKPOINT), yoloe.model)
        prepared = prepared_model(yoloe.model)
        visual_prompt_encoder, detector = visual_prompt_encoder_module(prepared), detector_module(prepared)

        (work / "export").mkdir()
        exports = [work / f"export/{name}.onnx" for name in ("text_encoder", "visual_prompt_encoder", "detector")]
        modules = (text_encoder, visual_prompt_encoder, detector)
        interfaces = (TEXT_ENCODER, VISUAL_PROMPT_ENCODER, DETECTOR)
        for module, path, interface in zip(modules, exports, interfaces, strict=True):
            export(module, path, interface)

        # compile.py compiles the graphs surgery.py prepares, so those are checked and published.
        *graphs, token_table = prepare_model(*exports, work / "prepared")
        compare_outputs(modules, graphs, token_table, work)

        text_graph, visual_graph, detector_graph = graphs
        prepared_files = [text_graph, visual_graph, detector_graph, source.parent / TOKENIZER, token_table]
        for prepared_file, output_file in zip(prepared_files, output_files, strict=True):
            shutil.copyfile(prepared_file, output_file)

    print(
        "PyTorch/ONNX Runtime check passed: the prepared text encoder on the 80 COCO names, the prepared visual prompt "
        "encoder on a person in Ultralytics' bus image, the prepared detector on the bus image with the 80 names' "
        f"embeddings: {output_files[0]}"
    )

    return output_files


def validate_source(source):
    files = {item["path"] for item in source.get("files", [])}
    required = {CHECKPOINT, TEXT_CHECKPOINT, TEXT_TORCHSCRIPT, TOKENIZER}
    if source.get("type") != "file_set" or source.get("entrypoint") != CHECKPOINT or not required <= files:
        raise ValueError(
            f"the source must be the YOLOE checkpoint {CHECKPOINT} with MobileCLIP2-B's {TEXT_CHECKPOINT} and "
            f"{TEXT_TORCHSCRIPT} and the CLIP {TOKENIZER}"
        )


def import_ultralytics(directory):
    """The pinned Ultralytics, which must not install packages or reach the network, with its settings in directory."""
    os.environ.update({"YOLO_AUTOINSTALL": "False", "YOLO_OFFLINE": "True", "YOLO_CONFIG_DIR": str(directory)})
    import ultralytics

    if ultralytics.__version__ != EXPORTER:
        raise RuntimeError(f"Expected Ultralytics {EXPORTER}, found {ultralytics.__version__}")

    return ultralytics


def load_detector(checkpoint, directory):
    """Ultralytics' YOLOE on a private copy of the checkpoint, its text model reading the TorchScript beside it."""
    ultralytics = import_ultralytics(directory)
    from ultralytics.utils import SETTINGS

    # get_text_pe opens mobileclip2_b.ts from the weights directory instead of downloading it.
    SETTINGS.update(weights_dir=str(checkpoint.parent))
    private = directory / CHECKPOINT
    shutil.copyfile(checkpoint, private)

    return ultralytics.YOLOE(str(private))


def load_text_tower(checkpoint):
    import open_clip

    return open_clip.create_model(TEXT_TOWER, pretrained=str(checkpoint)).eval()


def coco_names(directory):
    """The 80 COCO class names, as the pinned Ultralytics lists them."""
    import_ultralytics(directory)
    from ultralytics.utils import ROOT, YAML

    return list(YAML.load(ROOT / "cfg/datasets/coco.yaml")["names"].values())


def text_encoder_module(text_tower, model):
    """get_text_pe from token IDs: the text tower's L2-normed feature, then the head's reprta and L2 norm (get_tpe)."""
    import torch

    if text_tower.context_length != CONTEXT_TOKENS:
        raise ValueError(f"Expected a {CONTEXT_TOKENS}-token text tower, found {text_tower.context_length}")

    class TextEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.text_tower, self.head = text_tower, model.model[-1]

        def forward(self, token_ids):
            return self.head.get_tpe(self.text_tower.encode_text(token_ids, normalize=True))

    return TextEncoder().eval()


def prepared_model(model):
    """A copy of the YOLOE model prepared as Ultralytics' Exporter prepares a model for ONNX, with its classes open:
    fused, the one-to-many head of predict, every anchor decoded."""
    from ultralytics.nn.modules import C2f, Detect
    from ultralytics.nn.modules.block import SPPF

    model = copy.deepcopy(model)
    if hasattr(model, "pe"):
        raise ValueError("The detector must keep its classes open; this model has fixed class embeddings")

    for parameter in model.parameters():
        parameter.requires_grad = False
    model.end2end = False
    model = model.eval().float().fuse(verbose=False)
    for module in model.modules():
        if isinstance(module, SPPF):
            module.export = True
        if isinstance(module, Detect):
            module.dynamic, module.export, module.format, module.shape = False, True, "onnx", None
            module.max_det, module.agnostic_nms, module.xyxy = min(300, ANCHORS), False, False
        elif isinstance(module, C2f):
            module.forward = module.forward_split

    head = model.model[-1]
    if (head.end2end, head.nm, tuple(int(stride) for stride in head.stride)) != (False, MASK_COEFFICIENTS, STRIDES):
        raise ValueError(f"Unexpected YOLOE head: end2end {head.end2end}, {head.nm} mask coefficients, {head.stride}")

    return model


def visual_prompt_encoder_module(model):
    """get_visual_pe on the prepared model for one example region: predict with the region's mask as the visual
    prompt, which returns the L2-normalized SAVPE embedding [1, 1, 512] of the one prompt before the head runs.
    surgery.py drops the prompt axis."""
    import torch

    class VisualPromptEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, images, region_mask):
            return self.model.predict(images, vpe=region_mask, return_vpe=True)

    return VisualPromptEncoder().eval()


def detector_module(model):
    """YOLOEModel.predict on the prepared model, with the class embeddings as an input instead of folded into the
    head."""
    import torch

    class Detector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, images, text_embeddings):
            # predict joins visual prompt embeddings to the class embeddings unchanged (get_vpe), so ready class
            # embeddings, which already passed reprta in the text encoder, go in as such.
            return self.model.predict(images, vpe=text_embeddings)

    return Detector().eval()


def export(module, path, interface):
    """Export with Ultralytics' own ONNX call at the repository's opset, fold constants, and check the interface."""
    import torch
    from ultralytics.utils.export.engine import torch2onnx

    inputs, outputs = interface
    example = tuple(
        torch.zeros(shape, dtype=torch.int64 if dtype == INT64 else torch.float32) for dtype, shape in inputs.values()
    )
    with torch.inference_mode():
        module(*example)  # a dry run, as the exporter's, settles the head's anchors
        torch2onnx(module, example, path, onnx_opset_version(), list(inputs), list(outputs))
    fold_constants(path, {name: shape for name, (_, shape) in inputs.items()})
    check_interface(path, inputs, outputs)


def check_interface(path, inputs, outputs):
    """Require the repository's opset and exactly these inputs and outputs, in order, with their types and shapes."""
    model = onnx.load(path)
    onnx.checker.check_model(model, full_check=True)
    require_onnx_opset_version(model)

    def interface(values):
        return [
            (value.name, (value.type.tensor_type.elem_type, [d.dim_value for d in value.type.tensor_type.shape.dim]))
            for value in values
        ]

    actual = (interface(model.graph.input), interface(model.graph.output))
    if actual != (list(inputs.items()), list(outputs.items())):
        raise ValueError(f"{path.name}: expected inputs {inputs} and outputs {outputs}, found {actual}")


def compare_outputs(modules, graphs, token_table, directory):
    """Compare each prepared graph with the PyTorch module it was exported from (checks the export and the surgery):
    the text encoder on the 80 COCO names, its tokens looked up on the host; the visual prompt encoder on a person in
    Ultralytics' bus image; then the detector on the bus image with the 80 class embeddings, its heads decoded as
    Ultralytics decodes them."""
    import clip
    import cv2
    import torch
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import ASSETS

    text_encoder, visual_prompt_encoder, detector = modules
    text_graph, visual_graph, detector_graph = graphs

    names = coco_names(directory)
    tokens = clip.clip.tokenize(names).to(torch.int64)
    with torch.inference_mode():
        expected = text_encoder(tokens).numpy()
    table = np.load(token_table, allow_pickle=False)
    session = open_session(text_graph)
    rows = [session.run(None, token_lookup(row, table))[0].reshape(1, -1) for row in tokens.numpy()]
    embeddings = np.concatenate(rows)
    np.testing.assert_allclose(embeddings, expected, rtol=0, atol=EMBEDDING_ATOL, err_msg="class_embedding")

    image = LetterBox((IMAGE_SIZE, IMAGE_SIZE), auto=False)(image=cv2.imread(str(ASSETS / "bus.jpg")))
    images = np.ascontiguousarray(image[..., ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255
    region_mask = np.zeros(SOURCE_VISUAL_INPUTS["region_mask"], np.float32)
    region_mask[(0, 0, *EXAMPLE_CELLS)] = 1
    with torch.inference_mode():
        visual = visual_prompt_encoder(torch.from_numpy(images), torch.from_numpy(region_mask)).numpy().reshape(1, -1)
    actual = open_session(visual_graph).run(None, {"images": images, "region_mask": region_mask})[0].reshape(1, -1)
    np.testing.assert_allclose(actual, visual, rtol=0, atol=EMBEDDING_ATOL, err_msg="visual class_embedding")

    with torch.inference_mode():
        reference, prototypes = (
            value.numpy() for value in detector(torch.from_numpy(images), torch.from_numpy(expected[None]))
        )
    inputs = {"images": images, "text_embeddings": expected[None], "prompt_mask": np.ones((1, len(names)), np.float32)}
    heads = open_session(detector_graph).run(list(DETECTOR_OUTPUTS), inputs)
    actual = decode_heads(heads)
    levels = len(STRIDES)
    # Each level's mask coefficients, anchor by anchor as output0 holds them after the class scores.
    coefficients = np.concatenate([head.reshape(1, MASK_COEFFICIENTS, -1) for head in heads[2 * levels : -1]], axis=2)

    for name, value, wanted, rtol, atol in (
        ("boxes", actual[:, :4], reference[:, :4], BOX_RTOL, BOX_ATOL),
        ("class scores", actual[:, 4:], reference[:, 4 : 4 + len(names)], 0, SCORE_ATOL),
        ("mask coefficients", coefficients, reference[:, 4 + len(names) :], MASK_RTOL, MASK_ATOL),
        ("mask prototypes", heads[3 * levels], prototypes, MASK_RTOL, MASK_ATOL),
    ):
        if value.shape != wanted.shape or not np.isfinite(value).all():
            raise ValueError(f"Unexpected or non-finite {name}: {value.shape} vs {wanted.shape}")
        np.testing.assert_allclose(value, wanted, rtol=rtol, atol=atol, err_msg=name)


def decode_heads(heads):
    """Ultralytics' decode of the prepared detector's box and class heads into [1, 4 + slots, anchors]: each anchor's
    box as centre and size in pixels (the cell centre minus left and top, plus right and bottom, in strides), then the
    sigmoid of its class logits, levels from stride 8 to 32. The mask heads after them are left out."""
    boxes, logits = heads[: len(STRIDES)], heads[len(STRIDES) : 2 * len(STRIDES)]
    decoded = []
    for distances, stride, grid in zip(boxes, STRIDES, GRIDS, strict=True):
        rows, columns = np.mgrid[0:grid, 0:grid].astype(np.float32) + 0.5
        left, top, right, bottom = distances[0]
        x1, y1, x2, y2 = columns - left, rows - top, columns + right, rows + bottom
        decoded.append(np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]).reshape(4, -1) * stride)
    # Clipped, so a masked slot's logit gives a score of 0 without overflowing exp.
    logits = np.clip(np.concatenate([value.reshape(value.shape[1], -1) for value in logits], axis=1), -80, 80)
    scores = 1 / (1 + np.exp(-logits))

    return np.concatenate([np.concatenate(decoded, axis=1), scores])[None]


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()

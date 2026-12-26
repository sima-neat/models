"""Export YOLOE-26-seg-pf's prompt-free predict to ONNX, prepare it for the compiler with surgery.py, and check the
prepared graph and the vocabulary it moves to the host against PyTorch.

The export is Ultralytics' YOLOE predict on one 640x640 image, prepared as Ultralytics' ONNX exporter prepares a model
but in predict mode: the one-to-many branch with its LRPC head, which proposes objects at strides 8 and 16, scores the
checkpoint's 4585-name vocabulary only at the anchors whose proposal passes and at every anchor of stride 32, and
decodes the kept anchors' boxes, class scores and mask coefficients, beside the mask prototypes. Ultralytics' own
export scores every anchor instead, so it has no proposal logits to keep.

The five sizes share this script: the model folder's name gives the checkpoint.

See docs/getting-started.md for environment setup and conversion commands.
"""

import copy
import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
import onnx
from model_registry.conversion import conversion_outputs
from model_registry.dependencies import onnx_opset_version, require_onnx_opset_version
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import fold_constants, open_session
from surgery import (
    IMAGE_SIZE,
    MASK_COEFFICIENTS,
    PROPOSAL_LEVELS,
    SOURCE_INPUTS,
    SOURCE_OUTPUTS,
    STRIDES,
    VOCABULARY,
    VOCABULARY_LEVEL,
    prepare_model,
)

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = f"yoloe-26{MODEL_DIR.name.removeprefix('yoloe_26').removesuffix('_seg_pf')}-seg-pf.pt"
EXPORTER = "8.4.220"
# The proposal probability the checkpoint's head keeps at strides 8 and 16 (its conf), which inference.py's decode
# applies to the proposal logits.
PROPOSAL_THRESHOLD = 0.001

FLOAT = onnx.TensorProto.FLOAT
# How far the prepared graph and the host vocabulary may be from PyTorch on the bus image: the boxes (pixels), class
# scores, mask coefficients and prototypes. Boxes and mask values also get a relative part, because float32 export
# rounding grows with the value and with model size.
BOX_ATOL, SCORE_ATOL, MASK_ATOL = 1e-2, 1e-3, 1e-3
BOX_RTOL = MASK_RTOL = 1e-3


def convert(source, output_dir):
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output_files = [output_dir / name for name in conversion_outputs(MODEL_DIR)]
    torch.set_num_threads(4)

    with tempfile.TemporaryDirectory(prefix=f"{MODEL_DIR.name}-") as temporary:
        work = Path(temporary)
        yoloe = load_model(source, work)
        names = [yoloe.names[index] for index in range(len(yoloe.names))]
        module = predict_module(prepared_model(yoloe.model))

        exported = work / "export.onnx"
        export_model(module, exported)

        # compile.py compiles the graph surgery.py prepares, so it and the vocabulary are checked and published.
        prepared = prepare_model(exported, names, work / "prepared")
        compare_outputs(module, *prepared)

        for prepared_file, output_file in zip(prepared, output_files, strict=True):
            shutil.copyfile(prepared_file, output_file)

    print(
        "PyTorch/ONNX Runtime check passed: the prepared graph with the host vocabulary on Ultralytics' bus image: "
        f"{output_files[0]}"
    )

    return output_files


def validate_source(source):
    declared = (source.get("type"), PurePosixPath(str(source.get("uri", ""))).name)
    if declared != ("file", CHECKPOINT):
        raise ValueError(f"Expected the prompt-free checkpoint file {CHECKPOINT}, model.yaml declares {declared}")


def load_model(checkpoint, directory):
    """Ultralytics' YOLOE on a private copy of the checkpoint, with its settings in directory and no network."""
    os.environ.update({"YOLO_AUTOINSTALL": "False", "YOLO_OFFLINE": "True", "YOLO_CONFIG_DIR": str(directory)})
    import ultralytics

    if ultralytics.__version__ != EXPORTER:
        raise RuntimeError(f"Expected Ultralytics {EXPORTER}, found {ultralytics.__version__}")

    private = directory / CHECKPOINT
    shutil.copyfile(checkpoint, private)

    return ultralytics.YOLOE(str(private))


def prepared_model(model):
    """A copy of the YOLOE model prepared as Ultralytics' Exporter prepares a model for ONNX, but left in predict mode:
    fused, the one-to-many head of predict, its LRPC proposal filter on."""
    from ultralytics.nn.modules import C2f, Detect
    from ultralytics.nn.modules.block import SPPF

    model = copy.deepcopy(model)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.end2end = False
    model = model.eval().float().fuse(verbose=False)
    for module in model.modules():
        if isinstance(module, SPPF):
            module.export = True
        if isinstance(module, Detect):
            # Export mode would score every anchor (conf 0) and drop the proposal convolutions.
            module.dynamic, module.export, module.format, module.shape = False, False, "onnx", None
        elif isinstance(module, C2f):
            module.forward = module.forward_split

    head = model.model[-1]
    lrpc = [layer.enabled for layer in getattr(head, "lrpc", [])]
    found = (head.end2end, head.nm, tuple(int(stride) for stride in head.stride), lrpc, getattr(head, "conf", None))
    expected = (False, MASK_COEFFICIENTS, STRIDES, [level in PROPOSAL_LEVELS for level in range(3)], PROPOSAL_THRESHOLD)
    if found != expected or len(model.names) != VOCABULARY:
        raise ValueError(f"Unexpected prompt-free YOLOE head: {found}, {len(model.names)} names")

    return model


def predict_module(model):
    """YOLOEModel.predict on the prepared model: the decoded kept anchors [1, 4 + 4585 + 32, kept] and the
    prototypes."""
    import torch

    class Predict(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, images):
            (decoded, prototypes), _ = self.model.predict(images)
            return decoded, prototypes

    return Predict().eval()


def export_model(module, path):
    """Export with Ultralytics' own ONNX call at the repository's opset, fold constants, and check the interface."""
    import torch
    from ultralytics.utils.export.engine import torch2onnx

    example = (torch.zeros(SOURCE_INPUTS["images"]),)
    with torch.inference_mode():
        module(*example)  # a dry run, as the exporter's, settles the head's anchors
        torch2onnx(module, example, path, onnx_opset_version(), list(SOURCE_INPUTS), list(SOURCE_OUTPUTS))
    fold_constants(path, SOURCE_INPUTS)
    check_interface(path)


def check_interface(path):
    """Require the repository's opset and exactly predict's inputs and outputs, in order, with their types and shapes;
    the kept anchors' dimension is one only a run sets."""
    model = onnx.load(path)
    onnx.checker.check_model(model, full_check=True)
    require_onnx_opset_version(model)

    def interface(values):
        return [
            (value.name, (value.type.tensor_type.elem_type, [d.dim_value for d in value.type.tensor_type.shape.dim]))
            for value in values
        ]

    expected = (
        [(name, (FLOAT, shape)) for name, shape in SOURCE_INPUTS.items()],
        [(name, (FLOAT, shape)) for name, shape in SOURCE_OUTPUTS.items()],
    )
    actual = (interface(model.graph.input), interface(model.graph.output))
    if actual != expected:
        raise ValueError(f"{path.name}: expected inputs and outputs {expected}, found {actual}")


def compare_outputs(module, graph, vocabulary):
    """Compare the prepared graph and the host vocabulary with the PyTorch module they come from, on Ultralytics' bus
    image (checks the export and the surgery): decoded as Ultralytics decodes, the kept anchors, their boxes, class
    scores and mask coefficients, and the prototypes."""
    import cv2
    import torch
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import ASSETS

    image = LetterBox((IMAGE_SIZE, IMAGE_SIZE), auto=False)(image=cv2.imread(str(ASSETS / "bus.jpg")))
    images = np.ascontiguousarray(image[..., ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255
    with torch.inference_mode():
        reference, prototypes = (value.numpy() for value in module(torch.from_numpy(images)))

    session = open_session(graph)
    heads = dict(
        zip((value.name for value in session.get_outputs()), session.run(None, {"images": images}), strict=True)
    )
    with np.load(vocabulary, allow_pickle=False) as saved:
        layers = {level: (saved[f"weight_{level}"], saved[f"bias_{level}"]) for level in PROPOSAL_LEVELS}
    actual = decode_heads(heads, layers)

    if actual.shape != reference.shape:
        raise ValueError(f"The host keeps other anchors than PyTorch: {actual.shape} vs {reference.shape}")

    for name, value, wanted, rtol, atol in (
        ("boxes", actual[:, :4], reference[:, :4], BOX_RTOL, BOX_ATOL),
        ("class scores", actual[:, 4 : 4 + VOCABULARY], reference[:, 4 : 4 + VOCABULARY], 0, SCORE_ATOL),
        ("mask coefficients", actual[:, 4 + VOCABULARY :], reference[:, 4 + VOCABULARY :], MASK_RTOL, MASK_ATOL),
        ("mask prototypes", heads["mask_proto"], prototypes, MASK_RTOL, MASK_ATOL),
    ):
        if not np.isfinite(value).all():
            raise ValueError(f"Non-finite {name}")
        np.testing.assert_allclose(value, wanted, rtol=rtol, atol=atol, err_msg=name)


def decode_heads(heads, layers):
    """Ultralytics' decode of the prepared graph's heads into [1, 4 + 4585 + 32, kept]: at strides 8 and 16 the anchors
    whose proposal probability passes, scored by the host vocabulary layer, and every anchor of stride 32, scored by
    the graph; each kept anchor's box as center and size in pixels (the cell center minus left and top, plus right
    and bottom, in strides), the sigmoid of its class logits and its mask coefficients, levels from stride 8 to 32."""
    columns = []
    for level, stride in enumerate(STRIDES):
        distances = heads[f"bbox_{level}"][0]
        rows, cells = np.mgrid[0 : distances.shape[1], 0 : distances.shape[2]].astype(np.float32) + 0.5
        left, top, right, bottom = distances
        x1, y1, x2, y2 = cells - left, rows - top, cells + right, rows + bottom
        boxes = np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]).reshape(4, -1) * stride
        coefficients = heads[f"mask_coeff_{level}"][0].reshape(MASK_COEFFICIENTS, -1)
        if level == VOCABULARY_LEVEL:
            logits = heads[f"class_logit_{level}"][0].reshape(VOCABULARY, -1)
        else:
            proposals = 1 / (1 + np.exp(-heads[f"proposal_logit_{level}"][0, 0].reshape(-1)))
            kept = proposals > PROPOSAL_THRESHOLD
            features = heads[f"class_feature_{level}"][0].reshape(-1, proposals.size)[:, kept]
            weight, bias = layers[level]
            logits = (features.T @ weight + bias).T
            boxes, coefficients = boxes[:, kept], coefficients[:, kept]
        scores = 1 / (1 + np.exp(-np.clip(logits, -80, 80)))
        columns.append(np.concatenate([boxes, scores, coefficients]))

    return np.concatenate(columns, axis=1)[None]


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    raise SystemExit(main())

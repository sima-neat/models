"""Export YOLOE-26's MobileCLIP2-B text encoder and open-vocabulary detector to ONNX, and check both against PyTorch.

- The text encoder is the path of Ultralytics' get_text_pe from token IDs: MobileCLIP2-B's text tower, as open_clip
  builds it from Apple's checkpoint, then this checkpoint's reprta and the L2 norm. Its output is the class embedding
  the detector takes.
- The detector is Ultralytics' YOLOE forward pass with the class embeddings as a second input, prepared as
  Ultralytics' ONNX exporter prepares it: the one-to-many branch that predict uses, with the decoded boxes, class
  scores and mask coefficients of every anchor, and the mask prototypes.

The five sizes share this script: the model folder's name gives the checkpoint.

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

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = f"yoloe-26{MODEL_DIR.name.removeprefix('yoloe_26')}-seg.pt"
TEXT_TOWER, TEXT_CHECKPOINT = "MobileCLIP2-B", "mobileclip2_b.pt"
# The TorchScript copy of MobileCLIP2-B that Ultralytics' get_text_pe runs, the reference of the conversion tests.
TEXT_TORCHSCRIPT = "mobileclip2_b.ts"
TOKENIZER = "tokenizer/tokenizer.json"
EXPORTER = "8.4.220"

INT64, FLOAT = onnx.TensorProto.INT64, onnx.TensorProto.FLOAT
CONTEXT_TOKENS, EMBEDDING = 77, 512
IMAGE_SIZE, STRIDES, PROMPT_SLOTS, MASK_COEFFICIENTS, PROTOTYPE_SIZE = 640, (8, 16, 32), 80, 32, 160
ANCHORS = sum((IMAGE_SIZE // stride) ** 2 for stride in STRIDES)
# Each graph's inputs and outputs, in order, with their element types and shapes.
TEXT_ENCODER = ({"token_ids": (INT64, [1, CONTEXT_TOKENS])}, {"class_embedding": (FLOAT, [1, EMBEDDING])})
DETECTOR = (
    {"images": (FLOAT, [1, 3, IMAGE_SIZE, IMAGE_SIZE]), "text_embeddings": (FLOAT, [1, PROMPT_SLOTS, EMBEDDING])},
    {
        "output0": (FLOAT, [1, 4 + PROMPT_SLOTS + MASK_COEFFICIENTS, ANCHORS]),
        "output1": (FLOAT, [1, MASK_COEFFICIENTS, PROTOTYPE_SIZE, PROTOTYPE_SIZE]),
    },
)
# How far ONNX Runtime may be from PyTorch: on the class embeddings, and on the detector's outputs for the bus image
# with the 80 COCO names, where the boxes are pixels and the rest are scores, coefficients and prototypes.
EMBEDDING_ATOL, BOX_ATOL, ATOL = 1e-5, 1e-2, 1e-3


def convert(source, output_dir):
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    text_file, detector_file, tokenizer_file = (output_dir / name for name in conversion_outputs(MODEL_DIR))
    torch.set_num_threads(4)

    with tempfile.TemporaryDirectory(prefix=f"{MODEL_DIR.name}-") as temporary:
        work = Path(temporary)
        yoloe = load_detector(source, work)
        text_encoder = text_encoder_module(load_text_tower(source.parent / TEXT_CHECKPOINT), yoloe.model)
        detector = detector_module(yoloe.model)

        export(text_encoder, work / text_file.name, TEXT_ENCODER)
        export(detector, work / detector_file.name, DETECTOR)
        compare_outputs(text_encoder, detector, work / text_file.name, work / detector_file.name, work)

        shutil.copyfile(source.parent / TOKENIZER, work / tokenizer_file.name)
        for output_file in (text_file, detector_file, tokenizer_file):
            shutil.move(work / output_file.name, output_file)

    print(
        "PyTorch/ONNX Runtime check passed: the text encoder on the 80 COCO names, the detector on Ultralytics' bus "
        f"image with their embeddings: {text_file}"
    )

    return [text_file, detector_file, tokenizer_file]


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


def detector_module(model):
    """YOLOEModel.predict on a copy prepared as Ultralytics' Exporter prepares a model for ONNX, but with the class
    embeddings as an input instead of folded into the head."""
    import torch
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


def compare_outputs(text_encoder, detector, text_graph, detector_graph, directory):
    """Compare each graph with the PyTorch module it was exported from (checks the export): the text encoder on the 80
    COCO names, then the detector on Ultralytics' bus image with those 80 class embeddings."""
    import clip
    import cv2
    import torch
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import ASSETS

    names = coco_names(directory)
    tokens = clip.clip.tokenize(names).to(torch.int64)
    with torch.inference_mode():
        expected = text_encoder(tokens).numpy()
    session = open_session(text_graph)
    embeddings = np.concatenate([session.run(None, {"token_ids": row[None].numpy()})[0] for row in tokens])
    np.testing.assert_allclose(embeddings, expected, rtol=0, atol=EMBEDDING_ATOL, err_msg="class_embedding")

    image = LetterBox((IMAGE_SIZE, IMAGE_SIZE), auto=False)(image=cv2.imread(str(ASSETS / "bus.jpg")))
    images = np.ascontiguousarray(image[..., ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255
    inputs = {"images": images, "text_embeddings": expected[None]}
    with torch.inference_mode():
        reference, prototypes = (value.numpy() for value in detector(*map(torch.from_numpy, inputs.values())))
    actual, actual_prototypes = open_session(detector_graph).run(None, inputs)

    for name, value, wanted, atol in (
        ("boxes", actual[:, :4], reference[:, :4], BOX_ATOL),
        ("class scores and mask coefficients", actual[:, 4:], reference[:, 4:], ATOL),
        ("mask prototypes", actual_prototypes, prototypes, ATOL),
    ):
        if value.shape != wanted.shape or not np.isfinite(value).all():
            raise ValueError(f"Unexpected or non-finite {name}: {value.shape} vs {wanted.shape}")
        np.testing.assert_allclose(value, wanted, rtol=0, atol=atol, err_msg=name)


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()

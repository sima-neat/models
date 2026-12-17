"""Export DETR ResNet-101 from its Hugging Face checkpoint, rewrite it for the MLA with surgery.py, and check the
converted ONNX against PyTorch."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnx
from model_registry.dependencies import onnx_opset_version, require_onnx_opset_version
from model_registry.fetch import Fetcher
from model_registry.model import load_and_validate_model
from PIL import Image
from surgery import INPUT, OUTPUT_SHAPES, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]

# A square 640x640 input runs about three times as fast as a stretched 1280x720 input and scores about as well
# in FP32 on COCO val2017. Images of any shape are stretched to it.
INPUT_HEIGHT, INPUT_WIDTH = 640, 640
QUERY_COUNT = 100
# 91 COCO category slots plus the "no object" class.
CLASS_COUNT = 92
BACKBONE = "resnet101"
DILATION = False
# The export's interface, before surgery.py rewrites it and cuts the box head before its sigmoid.
INTERFACE = {
    "input": [1, 3, INPUT_HEIGHT, INPUT_WIDTH],
    "logits": [1, QUERY_COUNT, CLASS_COUNT],
    "pred_boxes": [1, QUERY_COUNT, 4],
}
OUTPUTS = ("logits", "pred_boxes")
SOURCE = ("file_set", "model.safetensors", ["model.safetensors", "config.json", "preprocessor_config.json"])
# Frozen batch norms keep no running counters, so the checkpoint's four downsample counters stay unused.
UNUSED_WEIGHTS = {f"model.backbone.model.layer{stage}.0.downsample.1.num_batches_tracked" for stage in range(1, 5)}
SEEDS = range(123, 126)


def validate_source(source):
    declared = (source.get("type"), source.get("entrypoint"), [item.get("path") for item in source.get("files", [])])
    if declared != SOURCE:
        raise ValueError(f"Expected the Hugging Face file set {SOURCE}, model.yaml declares {declared}")


def validate_config(directory):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    declared = (config.get("model_type"), config.get("backbone"), config.get("dilation"), config.get("num_queries"))
    if declared != ("detr", BACKBONE, DILATION, QUERY_COUNT):
        raise ValueError(f"config.json declares {declared}, expected ('detr', {BACKBONE!r}, {DILATION}, {QUERY_COUNT})")


def validate_export(path):
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)
    names = ([value.name for value in model.graph.input], [value.name for value in model.graph.output])
    if names != (["input"], list(OUTPUTS)):
        raise ValueError(f"Expected input, logits and pred_boxes in that order, found {names}")
    for value in [*model.graph.input, *model.graph.output]:
        tensor = value.type.tensor_type
        shape = [d.dim_value for d in tensor.shape.dim]
        if tensor.elem_type != onnx.TensorProto.FLOAT or shape != INTERFACE[value.name]:
            raise ValueError(f"Unexpected dtype or shape for {value.name}")
    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("This conversion workflow requires one self-contained ONNX file")


def compare_outputs(expected, actual):
    for name, reference, candidate in zip(OUTPUTS, expected, actual, strict=True):
        if list(reference.shape) != INTERFACE[name] or reference.shape != candidate.shape:
            raise ValueError(f"Unexpected shape for {name}")
        if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
            raise ValueError(f"Non-finite output: {name}")
        np.testing.assert_allclose(candidate, reference, rtol=1e-3, atol=1e-3, err_msg=name)


def fold_constants(path):
    from onnxsim import simplify

    model, valid = simplify(
        onnx.load(path),
        perform_optimization=False,
        overwrite_input_shapes={"input": INTERFACE["input"]},
        dynamic_input_shape=False,
    )
    if not valid:
        raise RuntimeError("onnxsim could not validate the folded DETR export")
    onnx.save(model, path)


def load_detector(directory):
    """Load the checkpoint and its image processor, requiring every weight but the unused counters to match."""
    from transformers import AutoImageProcessor, DetrForObjectDetection

    validate_config(directory)
    processor = AutoImageProcessor.from_pretrained(directory, local_files_only=True)
    detector, loading = DetrForObjectDetection.from_pretrained(
        directory,
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="eager",
        output_loading_info=True,
    )
    if set(loading["unexpected_keys"]) != UNUSED_WEIGHTS or any(
        loading.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(f"Checkpoint does not match the model: {loading}")
    return detector.cpu().float().eval(), processor


def synthetic_image(processor, seed):
    """Return a seeded random image, preprocessed as the model expects."""
    image = Image.fromarray(np.random.RandomState(seed).randint(0, 256, (INPUT_HEIGHT, INPUT_WIDTH, 3), dtype=np.uint8))
    size = {"height": INPUT_HEIGHT, "width": INPUT_WIDTH}
    return processor(images=image, size=size, return_tensors="pt")["pixel_values"]


def reference_outputs(detector, samples):
    """Run PyTorch on each sample and return its logits and boxes.

    Tracing leaves the eager model returning different outputs, so the references come before the export. The
    reference passes the all-ones mask explicitly; the export derives the same mask from the input shape.
    """
    import torch

    mask = torch.ones(1, INPUT_HEIGHT, INPUT_WIDTH, dtype=torch.long)
    with torch.inference_mode():
        references = [detector(pixel_values=sample, pixel_mask=mask) for sample in samples]
    return [[result.logits.numpy(), result.pred_boxes.numpy()] for result in references]


def export_detector(detector, sample, path):
    """Export the detector to ONNX, fold its constants, and check the interface of the written file."""
    import torch

    class Wrapper(torch.nn.Module):
        """The upstream forward pass on one unpadded image, so the pixel mask covers every pixel."""

        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, value):
            result = self.model(pixel_values=value, return_dict=True)
            return result.logits, result.pred_boxes

    with torch.inference_mode():
        torch.onnx.export(
            Wrapper(detector),
            (sample,),
            str(path),
            input_names=["input"],
            output_names=list(OUTPUTS),
            opset_version=onnx_opset_version(),
            dynamo=False,
        )
    fold_constants(path)
    validate_export(path)


def compare_graph_with_pytorch(expected, samples, graph):
    """Compare the rewritten graph's logits and its box logits, after the decoder's sigmoid, with PyTorch's logits
    and boxes on each sample."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])
    for sample, reference in zip(samples, expected, strict=True):
        logits, box_logits = session.run(list(OUTPUT_SHAPES), {INPUT: sample.numpy()})
        compare_outputs(reference, [logits, 1 / (1 + np.exp(-box_logits))])


def convert(source, output_dir):
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    torch.set_num_threads(4)
    detector, processor = load_detector(source.parent)
    samples = [synthetic_image(processor, seed) for seed in SEEDS]
    expected = reference_outputs(detector, samples)
    with tempfile.TemporaryDirectory(prefix="detr_resnet_101-") as temporary:
        export = Path(temporary) / "export.onnx"
        export_detector(detector, samples[0], export)
        # The conversion output is the export rewritten for the MLA and ending at the box logits, which is the graph
        # compile.py compiles.
        rewritten_graph = prepare_model(export, Path(temporary) / "graphs")
        compare_graph_with_pytorch(expected, samples, rewritten_graph)
        shutil.move(rewritten_graph, output_graph)
    print(f"Synthetic-input PyTorch/rewritten ONNX check passed for seeds {list(SEEDS)}: {output_graph}")
    return output_graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conversion", default="default", help="conversion entry in model.yaml")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    conversions = load_and_validate_model(MODEL_DIR).get("conversion", {})
    if args.conversion not in conversions:
        parser.error(f"unknown conversion {args.conversion!r}; model.yaml declares: {', '.join(sorted(conversions))}")
    source = conversions[args.conversion]["source"]
    validate_source(source)
    path, *_ = Fetcher().fetch_source(source)
    convert(path, args.output_dir.resolve())


if __name__ == "__main__":
    main()

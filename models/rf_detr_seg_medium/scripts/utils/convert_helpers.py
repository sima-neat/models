"""Provide convert.py with RF-DETR Seg Medium's config check, synthetic input, constant folding, export validation and
comparison against PyTorch and the split graphs."""

import json

import numpy as np
import onnx
from model_registry.dependencies import require_onnx_opset_version
from PIL import Image
from surgery import (
    FEATURES,
    IMAGE_SIZE,
    INPUT,
    INPUT_SHAPE,
    OUTPUT_SHAPES,
    OUTPUTS,
    PROPOSAL_COUNT,
    PROPOSALS,
    QUERY_COUNT,
)

# The export's interface, before surgery.py splits it.
INTERFACE = {INPUT: INPUT_SHAPE, **OUTPUT_SHAPES}


def validate_config(directory):
    model_type = json.loads((directory / "config.json").read_text(encoding="utf-8")).get("model_type")
    if model_type != "rf_detr":
        raise ValueError(f"config.json names model_type {model_type!r}, expected 'rf_detr'")


def synthetic_image(processor, seed):
    """Return a seeded random image, preprocessed as the model expects."""
    image = Image.fromarray(np.random.RandomState(seed).randint(0, 256, (IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8))
    return processor(images=image, return_tensors="pt")["pixel_values"]


def fold_constants(path):
    """Replace the export with its constants folded, which surgery.py matches on."""
    from onnxsim import simplify

    model, valid = simplify(
        onnx.load(path),
        perform_optimization=False,
        overwrite_input_shapes={INPUT: INPUT_SHAPE},
        dynamic_input_shape=False,
    )
    if not valid:
        raise RuntimeError("onnxsim could not validate the folded RF-DETR export")

    onnx.save(model, path)


def validate_export(path):
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)

    inputs = [value.name for value in model.graph.input]
    outputs = [value.name for value in model.graph.output]
    if inputs != [INPUT] or outputs != OUTPUTS:
        raise ValueError(f"Expected input {INPUT} and outputs {OUTPUTS} in that order, got {inputs} and {outputs}")

    for value in [*model.graph.input, *model.graph.output]:
        tensor = value.type.tensor_type
        shape = [d.dim_value for d in tensor.shape.dim]
        if tensor.elem_type != onnx.TensorProto.FLOAT or shape != INTERFACE[value.name]:
            dtype = onnx.TensorProto.DataType.Name(tensor.elem_type)
            raise ValueError(f"Expected {value.name} as FLOAT {INTERFACE[value.name]}, got {dtype} {shape}")

    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("This conversion workflow requires one self-contained ONNX file")


def compare_with_pytorch(reference, export, samples, *, tolerance, tied_score_gap, rms_scaled_outputs):
    """Compare the export with PyTorch, and return the sample the comparison used.

    A sample whose tied proposal scores swap order between the two is skipped, because its outputs
    cannot be compared.
    """
    import onnxruntime as ort
    import torch

    scores = []

    def capture_scores(_module, _inputs, value):
        if value.shape[1] == PROPOSAL_COUNT:
            scores.append(value.detach().amax(-1).numpy())

    # reference.model is the segmenter, which wraps the detector whose encoder scores every proposal before TopK
    # selects.
    reference.model.model.model.enc_out_class_embed[0].register_forward_hook(capture_scores)
    model, selection = with_selection_outputs(export)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])

    for number, sample in enumerate(samples, start=1):
        scores.clear()
        with torch.inference_mode():
            expected = [value.numpy() for value in reference(sample)]

        *actual, proposal_scores, indices = session.run([*OUTPUTS, *selection], {INPUT: sample.numpy()})
        np.testing.assert_allclose(
            proposal_scores, scores[0], rtol=tolerance, atol=tolerance, err_msg="proposal scores"
        )

        expected_indices = top_proposals(scores[0])
        require_same_proposals(proposal_scores, expected_indices, indices, tied_score_gap)
        if np.array_equal(expected_indices, indices):
            compare_outputs(expected, actual, tolerance, rms_scaled_outputs)
            return sample.numpy()

        print(f"Synthetic input {number}: tied proposal scores swapped order, trying the next input")

    raise RuntimeError(f"All {len(samples)} synthetic inputs swapped tied proposals, so no outputs were compared")


def compare_split_with_export(export, backbone, decoder, sample, *, tolerance, tied_score_gap, rms_scaled_outputs):
    """Run the split graphs with the CPU selection between them, and compare each output with the export's."""
    import onnxruntime as ort

    model, (_, indices) = with_selection_outputs(export)
    export_session, backbone_session, decoder_session = (
        ort.InferenceSession(graph, providers=["CPUExecutionProvider"])
        for graph in (model, str(backbone), str(decoder))
    )

    *expected, selected = export_session.run([*OUTPUTS, indices], {INPUT: sample})
    features, scores, boxes = backbone_session.run(None, {INPUT: sample})
    require_same_proposals(scores, top_proposals(scores), selected, tied_score_gap)

    # Run the decoder on TopK's own order, so a tie swap cannot pair queries with other boxes.
    proposals = np.take_along_axis(boxes, selected[..., None], 1).astype(np.float32)
    actual = decoder_session.run(None, {FEATURES: features, PROPOSALS: proposals})
    compare_outputs(expected, actual, tolerance, rms_scaled_outputs)


def with_selection_outputs(path):
    """Also return TopK's proposal scores and selected indices, located by operator type."""
    model = onnx.load(path)
    (topk,) = [node for node in model.graph.node if node.op_type == "TopK"]
    names = [topk.input[0], topk.output[1]]
    model.graph.output.extend(onnx.helper.make_empty_tensor_value_info(name) for name in names)

    return model.SerializeToString(), names


def top_proposals(scores):
    """Rank the proposals as the CPU step between the two graphs does, keeping ties in their original order."""
    return np.argsort(-scores, axis=1, kind="stable")[:, :QUERY_COUNT]


def require_same_proposals(scores, expected_indices, actual_indices, tied_score_gap):
    """Reject two selections that differ by more than the order of tied proposals, which rounding can swap."""
    gaps = np.abs(np.take_along_axis(scores, expected_indices, 1) - np.take_along_axis(scores, actual_indices, 1))
    if gaps.max() > tied_score_gap:
        raise ValueError(f"TopK selects different proposals, largest score gap {gaps.max():.2e}")


def compare_outputs(expected, actual, tolerance, rms_scaled_outputs):
    for name, reference, candidate in zip(OUTPUTS, expected, actual, strict=True):
        if reference.shape != candidate.shape or list(reference.shape) != INTERFACE[name]:
            raise ValueError(f"Expected {name} as {INTERFACE[name]}, got {reference.shape} and {candidate.shape}")

        if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
            raise ValueError(f"Non-finite output: {name}")

        scale = float(np.sqrt(np.mean(np.square(reference)))) if name in rms_scaled_outputs else 1.0
        np.testing.assert_allclose(candidate, reference, rtol=tolerance, atol=tolerance * scale, err_msg=name)

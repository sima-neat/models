"""Check the D-FINE checkpoint, ONNX export and split graphs against the original model."""

import json

import numpy as np
import onnx
from model_registry.dependencies import require_onnx_opset_version
from surgery import CLASSES, DECODER_INPUTS, IMAGE_SIZE, INPUT_SHAPE, MODEL_ID, OUTPUTS, QUERY_COUNT

INTERFACE = {"input": INPUT_SHAPE, **OUTPUTS}
# What the Nano checkpoint's config must declare: encoder width, decoder width, feature levels,
# decoder layers, strides and sampling points, plus the options the export relies on.
CONFIG = {
    "model_type": "d_fine",
    "encoder_hidden_dim": 128,
    "d_model": 128,
    "num_feature_levels": 2,
    "decoder_layers": 3,
    "feat_strides": [16, 32],
    "decoder_n_points": [6, 6],
    "encode_proj_layers": [1],
    "num_queries": QUERY_COUNT,
    "max_num_bins": 32,
    "decoder_method": "default",
    "eval_size": None,
    "learn_initial_query": False,
}
# The checkpoint's distribution refinement parameters. JSON defaults do not govern them.
REFINEMENT = {"reg_scale": 4.0, "up": 0.5}
METADATA = {"model_id": MODEL_ID, "box_format": "normalized_cxcywh", "class_output": "logits"}


def validate_config(directory):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    for key, value in CONFIG.items():
        if config.get(key) != value:
            raise ValueError(f"{MODEL_ID}: config {key}={config.get(key)!r}, expected {value!r}")
    if set(config.get("id2label", {})) != {str(i) for i in range(CLASSES)}:
        raise ValueError("Expected the contiguous 80-class COCO label map")
    processor = json.loads((directory / "preprocessor_config.json").read_text(encoding="utf-8"))
    for key, value in {
        "do_normalize": False,
        "do_pad": False,
        "do_rescale": True,
        "do_resize": True,
        "size": {"height": IMAGE_SIZE, "width": IMAGE_SIZE},
        "rescale_factor": 1 / 255,
    }.items():
        if processor.get(key) != value:
            raise ValueError(f"Unexpected preprocessing {key}: {processor.get(key)!r}")


def validate_export(path):
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    metadata = {item.key: item.value for item in model.metadata_props}
    if any(metadata.get(key) != value for key, value in METADATA.items()):
        raise ValueError(f"Unexpected D-FINE semantic identity: {metadata}")
    require_onnx_opset_version(model)
    if [v.name for v in model.graph.input] != ["input"] or [v.name for v in model.graph.output] != list(OUTPUTS):
        raise ValueError("Expected input, pred_boxes and pred_logits in that order")
    for value in [*model.graph.input, *model.graph.output]:
        tensor = value.type.tensor_type
        if (
            tensor.elem_type != onnx.TensorProto.FLOAT
            or tuple(d.dim_value for d in tensor.shape.dim) != INTERFACE[value.name]
        ):
            raise ValueError(f"Unexpected dtype or static shape for {value.name}")
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in model.graph.initializer):
        raise ValueError("Expected a self-contained ONNX file")


def compare_with_pytorch(reference, export, samples, *, rtol, atol):
    """Compare the export's boxes and logits with PyTorch's on each seeded input.

    Queries are paired through the proposals each side selected, so a rounding-level tie that swaps
    two proposals does not pair a query with another query's box.
    """
    import torch

    diagnostic_model, selection = selection_model(export)
    export_session = session(diagnostic_model)
    captured_scores = []
    # reference.model is the detector, whose encoder scores every proposal before TopK selects.
    reference.model.model.enc_score_head.register_forward_hook(
        lambda _module, _inputs, value: captured_scores.append(value.detach().max(-1).values)
    )
    for sample in samples:
        captured_scores.clear()
        with torch.inference_mode():
            expected = [v.numpy() for v in reference(torch.from_numpy(sample))]
        boxes, logits, scores, indices = export_session.run([*OUTPUTS, *selection], {"input": sample})
        if len(captured_scores) != 1:
            raise ValueError("Expected one proposal scoring call")
        expected_scores = captured_scores[0].numpy()
        expected_indices = captured_scores[0].topk(QUERY_COUNT, dim=1).indices.numpy()
        order = proposal_alignment(expected_scores, scores, expected_indices, indices, rtol=rtol, atol=atol)
        compare_outputs(expected, [boxes[:, order], logits[:, order]], rtol=rtol, atol=atol)


def compare_split_with_export(export, backbone, decoder, samples, *, rtol, atol):
    """Compare the split pipeline with the export on each seeded input.

    The pipeline is the backbone, stable Top300 proposal selection matching calibration.decoder_inputs, and the
    decoder. The decoder's bounded reference logits are an approximation, so this check bounds its error.
    """
    export_session, backbone_session, decoder_session = (session(str(path)) for path in (export, backbone, decoder))
    for sample in samples:
        expected = export_session.run(None, {"input": sample})
        memory, content, scores, references = backbone_session.run(None, {"input": sample})
        order = np.argsort(-scores, axis=1, kind="stable")[0, :QUERY_COUNT]
        selected = (memory, content[:, order, :], references[:, order, :])
        actual = decoder_session.run(None, dict(zip(DECODER_INPUTS, selected, strict=True)))
        compare_outputs(expected, actual, rtol=rtol, atol=atol)


def selection_model(path):
    """Add proposal diagnostics to an in-memory copy; the published ONNX keeps two outputs."""
    model = onnx.load(path)
    constants = {value.name: onnx.numpy_helper.to_array(value) for value in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type == "Constant":
            value = next((attribute.t for attribute in node.attribute if attribute.name == "value"), None)
            if value is not None:
                constants[node.output[0]] = onnx.numpy_helper.to_array(value)
    candidates = [
        node
        for node in model.graph.node
        if node.op_type == "TopK"
        and node.input[1] in constants
        and constants[node.input[1]].size == 1
        and constants[node.input[1]].item() == QUERY_COUNT
    ]
    if len(candidates) != 1:
        raise ValueError("Expected one 300-query proposal TopK")
    topk = candidates[0]
    names = [topk.input[0], topk.output[1]]
    model.graph.output.extend(onnx.helper.make_empty_tensor_value_info(name) for name in names)
    return model.SerializeToString(), names


def session(model):
    """An ONNX Runtime CPU session on a graph path or serialized graph."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])


def proposal_alignment(expected_scores, actual_scores, expected_indices, actual_indices, *, rtol, atol):
    """Match the same selected proposals, allowing only rounding-level rank ties."""
    if expected_scores.shape != actual_scores.shape or expected_scores.ndim != 2 or expected_scores.shape[0] != 1:
        raise ValueError("Unexpected proposal score shape")
    if not np.isfinite(expected_scores).all() or not np.isfinite(actual_scores).all():
        raise ValueError("Non-finite proposal scores")
    np.testing.assert_allclose(actual_scores, expected_scores, rtol=rtol, atol=atol)
    for indices in (expected_indices, actual_indices):
        if indices.shape != (1, QUERY_COUNT) or indices.dtype.kind not in "iu":
            raise ValueError("Expected 300 integer proposal indices")
        if np.any(indices < 0) or np.any(indices >= expected_scores.shape[1]) or np.unique(indices).size != QUERY_COUNT:
            raise ValueError("Invalid or repeated proposal indices")
    left, right = expected_indices[0], actual_indices[0]
    if not np.array_equal(np.sort(left), np.sort(right)):
        raise ValueError("TopK selected different proposals")
    swapped = left != right
    for scores in (expected_scores[0], actual_scores[0]):
        if np.any(np.abs(scores[left[swapped]] - scores[right[swapped]]) > 1e-5):
            raise ValueError("TopK reordered proposals whose scores are not tied")
    positions = {index: row for row, index in enumerate(right)}
    return np.array([positions[index] for index in left])


def compare_outputs(expected, actual, *, rtol, atol):
    """Compare the boxes and logits, and return each output's largest absolute difference."""
    errors = {}
    for name, reference, candidate in zip(OUTPUTS, expected, actual, strict=True):
        if reference.shape != candidate.shape or reference.shape != INTERFACE[name]:
            raise ValueError(f"Unexpected output shape for {name}")
        if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
            raise ValueError(f"Non-finite output: {name}")
        np.testing.assert_allclose(candidate, reference, rtol=rtol, atol=atol, err_msg=name)
        errors[name] = float(np.max(np.abs(reference - candidate)))
    return errors

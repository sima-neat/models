"""Give convert.py its synthetic keypoint pairs, transformers' reference matcher and the match comparison.

The exported couplings are compared after the Sinkhorn iterations and match extraction that the application runs, as
SuperGlue's log_optimal_transport computes them, because a coupling error matters only when it changes a match.
"""

import numpy as np
import onnx
from model_registry.dependencies import require_onnx_opset_version
from surgery import CONFIG, DESCRIPTOR_SIZE, INPUTS, KEYPOINTS, SINKHORN_ITERATIONS


def validate_export(path, interface):
    """Require a valid, self-contained float32 ONNX graph at the pinned opset matching interface."""
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)
    values = [*model.graph.input, *model.graph.output]
    if [value.name for value in values] != list(interface):
        raise ValueError(f"Expected inputs and outputs {list(interface)}")
    for value in values:
        tensor = value.type.tensor_type
        shape = [d.dim_value for d in tensor.shape.dim]
        if tensor.elem_type != onnx.TensorProto.FLOAT or shape != interface[value.name]:
            raise ValueError(f"Unexpected dtype or shape for {value.name}")
    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("This conversion workflow requires one self-contained ONNX file")


def reference_matcher(model):
    """transformers' matcher layers run on one image pair, returning [1, N+1, N+1] couplings; the parity reference."""
    import torch

    class Reference(torch.nn.Module):
        def forward(self, keypoints0, scores0, descriptors0, keypoints1, scores1, descriptors1):
            hidden0 = descriptors0 + model.keypoint_encoder(keypoints0, scores0)[0]
            hidden1 = descriptors1 + model.keypoint_encoder(keypoints1, scores1)[0]
            for layer, kind in zip(model.gnn.layers, CONFIG["gnn_layers_types"]):
                other0, other1 = (hidden1, hidden0) if kind == "cross" else (None, None)
                delta0 = layer(hidden0, encoder_hidden_states=other0)[0]
                delta1 = layer(hidden1, encoder_hidden_states=other1)[0]
                hidden0, hidden1 = hidden0 + delta0, hidden1 + delta1
            projected0, projected1 = model.final_projection(hidden0), model.final_projection(hidden1)
            scores = projected0 @ projected1.transpose(1, 2) / DESCRIPTOR_SIZE**0.5
            right = model.bin_score.expand(1, KEYPOINTS, 1)
            bottom = model.bin_score.expand(1, 1, KEYPOINTS + 1)
            return torch.cat([torch.cat([scores, right], 2), bottom], 1)

    return Reference().eval()


def synthetic_pair(seed):
    """Two keypoint sets in which part of image 1 re-observes image 0, with SuperPoint-like scores and descriptors.

    Returns [N, ...] arrays: to_inputs shapes them for the export, and [None] for the reference.
    """
    rng = np.random.RandomState(seed)
    keypoints0 = rng.uniform(-0.7, 0.7, (KEYPOINTS, 2))
    descriptors0 = rng.normal(0, 1, (KEYPOINTS, DESCRIPTOR_SIZE))
    shared = rng.permutation(KEYPOINTS)[: KEYPOINTS // 2]
    keypoints1 = rng.uniform(-0.7, 0.7, (KEYPOINTS, 2))
    descriptors1 = rng.normal(0, 1, (KEYPOINTS, DESCRIPTOR_SIZE))
    target = rng.permutation(KEYPOINTS)[: len(shared)]
    keypoints1[target] = keypoints0[shared] * 0.95 + 0.02 + rng.normal(0, 0.003, (len(shared), 2))
    descriptors1[target] = descriptors0[shared] + rng.normal(0, 0.3, (len(shared), DESCRIPTOR_SIZE))
    unit = lambda values: values / np.linalg.norm(values, axis=-1, keepdims=True)  # noqa: E731
    sample = {
        "keypoints0": keypoints0,
        "scores0": rng.uniform(0.005, 0.5, KEYPOINTS),
        "descriptors0": unit(descriptors0),
        "keypoints1": keypoints1,
        "scores1": rng.uniform(0.005, 0.5, KEYPOINTS),
        "descriptors1": unit(descriptors1),
    }
    return {name: value.astype(np.float32) for name, value in sample.items()}


def to_inputs(sample):
    """Shape [N, ...] arrays as the exported graph's [1, C, 1, N] inputs."""
    return {
        name: np.ascontiguousarray(sample[name].reshape(KEYPOINTS, -1).T.reshape(shape))
        for name, shape in INPUTS.items()
    }


def couplings_matrix(couplings):
    """Return exported [1, N+1, 1, N+1] couplings as the [N+1, N+1] matrix with image-0 keypoints as rows."""
    return np.asarray(couplings).reshape(KEYPOINTS + 1, KEYPOINTS + 1).T


def compare_matches(expected, actual, minimum):
    """Require the exported couplings to give the reference's matches, after Sinkhorn and match extraction, on at least
    the minimum share of keypoints."""
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError(f"Unexpected or non-finite couplings: {actual.shape} vs {expected.shape}")
    expected_matches, _ = extract_matches(log_sinkhorn(expected, SINKHORN_ITERATIONS))
    actual_matches, _ = extract_matches(log_sinkhorn(actual, SINKHORN_ITERATIONS))
    agreement = float((expected_matches == actual_matches).mean())
    if agreement < minimum or (expected_matches >= 0).sum() == 0:
        raise AssertionError(f"matches agree on only {agreement:.4f} of keypoints, expected {minimum}")

    return agreement


def log_sinkhorn(couplings, iterations):
    """Return the log optimal-transport matrix of [M+1, N+1] couplings, as SuperGlue's log_optimal_transport."""
    rows, columns = couplings.shape[-2] - 1, couplings.shape[-1] - 1
    normalization = -np.log(rows + columns)
    log_mu = np.concatenate([np.full(rows, normalization), [np.log(columns) + normalization]])
    log_nu = np.concatenate([np.full(columns, normalization), [np.log(rows) + normalization]])
    cost = np.asarray(couplings, dtype=np.float64).reshape(rows + 1, columns + 1)
    u, v = np.zeros_like(log_mu), np.zeros_like(log_nu)
    for _ in range(iterations):
        u = log_mu - _logsumexp(cost + v[None, :], axis=1)
        v = log_nu - _logsumexp(cost + u[:, None], axis=0)
    return cost + u[:, None] + v[None, :] - normalization


def _logsumexp(values, axis):
    top = values.max(axis=axis, keepdims=True)
    return (top + np.log(np.exp(values - top).sum(axis=axis, keepdims=True))).squeeze(axis)


def extract_matches(log_transport, threshold=0.0):
    """Return, for each image-0 keypoint, its mutual nearest image-1 keypoint (-1 when unmatched) and match score."""
    inner = log_transport[:-1, :-1]
    best0, best1 = inner.argmax(1), inner.argmax(0)
    mutual = best1[best0] == np.arange(len(best0))
    scores = np.where(mutual, np.exp(inner.max(1)), 0.0)
    valid = mutual & (scores > threshold)
    return np.where(valid, best0, -1), np.where(valid, scores, 0.0)

"""Checkpoint loading and ONNX export of the frame-unrolled graph."""

import pickle
from pathlib import Path

import numpy as np
import onnx
import torch

import model as model_module
from c2_model_loading import get_name_convert_func
from config import (
    CHECKPOINT_URL, DEFAULT_SNAPSHOT, FAST_CLIP_SHAPE, FRAME_NAMES, LOGITS_NAME,
    NUM_CLASSES, SLOW_INDEX, log,
)
from fetch import download, remote_size
from model import SlowFastFrames, SlowFastR50, check_rewrites


# ---------------------------------------------------------------------------
# Checkpoint and export
# ---------------------------------------------------------------------------

def _fit_blob(array, target_shape):
    """Match a Caffe2 blob to a parameter, including Linear weights viewed as 1x1x1 convs."""
    array = np.asarray(array)
    if array.shape == tuple(target_shape):
        return array
    extra = len(target_shape) - array.ndim
    if extra > 0 and array.shape == tuple(target_shape[:array.ndim]) and tuple(target_shape[array.ndim:]) == (1,) * extra:
        return np.reshape(array, target_shape)
    if array.ndim == 1 and len(target_shape) == 1 and target_shape[0] % array.shape[0] == 0:
        return np.tile(array, target_shape[0] // array.shape[0])
    return None


def load_snapshot(model, path: Path) -> None:
    state = model.state_dict()
    if path.suffix == ".pkl":
        convert = get_name_convert_func()
        with path.open("rb") as handle:
            blobs = pickle.load(handle, encoding="latin1")["blobs"]
        incoming = {}
        skipped = []
        for key, value in blobs.items():
            if any(token in key for token in ("momentum", "lr", "model_iter")):
                continue
            name = convert(key)
            if name not in state and "bn.running_" in name:
                split = name.replace("bn.running_", "bn.split_bn.running_")
                if split in state:
                    name = split
            if name not in state:
                skipped.append(f"{key} -> {name}")
                continue
            fitted = _fit_blob(value, state[name].shape)
            if fitted is None:
                raise RuntimeError(
                    f"{key} has shape {np.asarray(value).shape}, {name} expects {tuple(state[name].shape)}"
                )
            incoming[name] = torch.tensor(np.ascontiguousarray(fitted), dtype=state[name].dtype)
        log.info("Caffe2 blobs used: %d, skipped: %d", len(incoming), len(skipped))
    else:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(checkpoint, dict) and "model_state" in checkpoint:
            raw = checkpoint["model_state"]
        elif isinstance(checkpoint, dict):
            raw = checkpoint
        else:
            raise TypeError(f"Unrecognized checkpoint type: {type(checkpoint)}")
        incoming = {}
        for key, value in raw.items():
            if not torch.is_tensor(value):
                continue
            name = key.split("module.", 1)[-1] if key.startswith("module.") else key
            if name not in state:
                continue
            fitted = _fit_blob(value.detach().cpu().numpy(), state[name].shape)
            if fitted is None:
                raise RuntimeError(f"{name} has shape {tuple(value.shape)}, parameter expects {tuple(state[name].shape)}")
            incoming[name] = torch.tensor(np.ascontiguousarray(fitted), dtype=state[name].dtype)

    missing = [key for key in state if key not in incoming and not key.endswith("num_batches_tracked")]
    if missing:
        raise RuntimeError(f"Checkpoint {path} is missing {len(missing)} tensors, including {missing[:8]}")
    model.load_state_dict(incoming, strict=False)
    log.info("Loaded %s (%d tensors)", path, len(incoming))


def _constant_source(name, producers, initializers):
    seen = set()
    while name not in initializers:
        if name in seen:
            return None
        seen.add(name)
        node = producers.get(name)
        if node is None or node.op_type != "Identity" or len(node.input) != 1:
            return None
        name = node.input[0]
    return name


def _fold_conv_weight_identities(model: onnx.ModelProto) -> onnx.ModelProto:
    initializers = {item.name for item in model.graph.initializer}
    producers = {output: node for node in model.graph.node for output in node.output}
    dynamic = []
    for node in model.graph.node:
        if node.op_type != "Conv":
            continue
        for slot in (1, 2):
            if slot >= len(node.input) or not node.input[slot]:
                continue
            source = _constant_source(node.input[slot], producers, initializers)
            if source is None:
                dynamic.append(node.name or node.output[0])
            else:
                node.input[slot] = source
        for attr in node.attribute:
            if attr.name == "strides" and any(int(value) > 2 for value in attr.ints):
                raise RuntimeError(f"{node.name or node.output[0]} still has stride {list(attr.ints)}")
    if dynamic:
        raise RuntimeError("ONNX still has dynamic-weight convolutions: " + ", ".join(dynamic))
    return model


def _check_static_shapes(model: onnx.ModelProto) -> None:
    """A dynamic tensor makes the Model SDK reject the whole graph."""
    dynamic = []
    seen = set()
    for value in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output):
        if value.name in seen:
            continue
        seen.add(value.name)
        dims = value.type.tensor_type.shape.dim
        if not dims or any(not dim.HasField("dim_value") for dim in dims):
            dynamic.append(value.name)
    if dynamic:
        raise RuntimeError(f"ONNX has {len(dynamic)} dynamic tensors, including {dynamic[:8]}")


def export_onnx(snapshot_path: Path, onnx_path: Path) -> Path:
    check_rewrites(SlowFastR50())
    reference_net = SlowFastR50().eval()
    load_snapshot(reference_net, snapshot_path)
    model = SlowFastFrames(reference_net).eval()
    fast_clip = torch.empty(*FAST_CLIP_SHAPE).uniform_(-2, 2)
    slow_clip = fast_clip[:, :, list(SLOW_INDEX)]
    frames = tuple(fast_clip[:, :, t].contiguous() for t in range(len(FRAME_NAMES)))
    with torch.no_grad():
        logits_3d = reference_net(slow_clip, fast_clip)
        reference = model(*frames)
    if tuple(reference.shape) != (1, NUM_CLASSES, 1, 1):
        raise RuntimeError(f"Unexpected logit shape {tuple(reference.shape)}")
    frames_diff = (reference.reshape(-1) - logits_3d.reshape(-1)).abs().max().item()
    if not torch.allclose(reference.reshape(-1), logits_3d.reshape(-1), atol=1e-3, rtol=1e-3):
        raise RuntimeError(f"Frame-unrolled graph diverges from the 3D model (max |diff| = {frames_diff})")
    log.info("Frame-unrolled graph matches the 3D model (max |logit diff| = %.2e)", frames_diff)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = dict(
        input_names=list(FRAME_NAMES),
        output_names=[LOGITS_NAME],
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(model, frames, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, frames, str(onnx_path), **export_kwargs)
    exported = onnx.load(str(onnx_path))
    exported = onnx.shape_inference.infer_shapes(exported)
    exported = _fold_conv_weight_identities(exported)
    _check_static_shapes(exported)
    onnx.checker.check_model(exported)
    onnx.save(exported, str(onnx_path))

    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = session.run([LOGITS_NAME], {name: frame.numpy() for name, frame in zip(FRAME_NAMES, frames)})[0]
    if not np.allclose(got, reference.numpy(), atol=1e-4, rtol=1e-4):
        raise RuntimeError(f"ONNX diverges from PyTorch (max |diff| = {np.abs(got - reference.numpy()).max()})")
    log.info("Exported ONNX -> %s", onnx_path)
    return onnx_path


def ensure_snapshot(path: Path) -> Path:
    if path != DEFAULT_SNAPSHOT:
        if path.is_file():
            return path
        raise FileNotFoundError(f"Snapshot not found: {path}")
    expected = remote_size(CHECKPOINT_URL)
    if path.is_file() and expected > 0 and path.stat().st_size == expected:
        return path
    if path.is_file():
        log.info(
            "Replacing %s (%d bytes). The official checkpoint is %d bytes.",
            path.name, path.stat().st_size, expected,
        )
    download(CHECKPOINT_URL, path)
    if expected > 0 and path.stat().st_size != expected:
        raise RuntimeError(f"Downloaded {path} is {path.stat().st_size} bytes, expected {expected}")
    return path


def ensure_onnx(snapshot_path: Path, onnx_path: Path) -> Path:
    script_mtime = max(Path(__file__).stat().st_mtime, Path(model_module.__file__).stat().st_mtime)
    if (onnx_path.is_file()
            and onnx_path.stat().st_mtime >= snapshot_path.stat().st_mtime
            and onnx_path.stat().st_mtime >= script_mtime):
        log.info("Reusing ONNX %s", onnx_path)
        return onnx_path
    return export_onnx(snapshot_path, onnx_path)

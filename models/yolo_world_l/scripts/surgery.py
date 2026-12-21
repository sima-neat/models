"""Export fixed-input YOLO-World text, detector and calibration graphs with fused BN and raw DFL heads for convert.py."""

from pathlib import Path

import numpy as np
import onnx
from model_registry.dependencies import onnx_opset_version
from model_utils.onnx_graph import finalize_graph, fold_constants
from onnx import numpy_helper

SLOTS = 80
COMPONENTS = ("text_encoder", "detector")
DETECTOR_INPUTS = {"images": (1, 3, 640, 640), "text_embeddings": (1, SLOTS, 512), "prompt_mask": (1, SLOTS)}
TEXT_INPUTS = {"token_embeddings": (1, 512, 1, 77), "eos_selector": (1, 1, 1, 96)}
CALIBRATION_PROMPT_ROWS = 32
BF16_MAX = np.float32(3.3895313892515355e38)
# The files prepare_model writes, which the conversion publishes.
TEXT_ENCODER_GRAPH = "text_encoder.onnx"
DETECTOR_GRAPH = "detector.onnx"
TEXT_CALIBRATION_GRAPH = "text_calibration.onnx"
TOKEN_TABLE_FILE = "token_embedding_table.npy"
# The CLIP tokenizer, which convert.py publishes beside them.
TOKENIZER_FILE = "tokenizer.json"


def prepare_model(source: Path, directory: Path, seed: int) -> dict[str, Path]:
    from clip import token_table

    directory.mkdir(parents=True, exist_ok=True)
    state = load_checkpoint(source)
    table = token_table(state)
    modules = graph_modules(state)

    written = {}
    for name, inputs in example_inputs(table, seed).items():
        module, outputs = modules[name]
        written[name] = directory / name
        export(module, inputs, outputs, written[name])

    written[TOKEN_TABLE_FILE] = directory / TOKEN_TABLE_FILE
    np.save(written[TOKEN_TABLE_FILE], table, allow_pickle=False)

    return written


def load_checkpoint(source):
    import torch

    state = torch.load(source, map_location="cpu", weights_only=False)["state_dict"]
    if not state or any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("expected the original YOLO-World state_dict")

    return state


def example_inputs(table, seed):
    rng = np.random.default_rng(seed)
    embeddings = rng.normal(size=(1, SLOTS, 512)).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=-1, keepdims=True)
    detector_inputs = {
        "images": rng.random(DETECTOR_INPUTS["images"], dtype=np.float32),
        "text_embeddings": embeddings,
        "prompt_mask": np.ones((1, SLOTS), np.float32),
    }

    ids = np.full((1, 77), 49407, np.int64)
    ids[0, :3] = [49406, 2533, 49407]  # "person", padded to the fixed context
    selector = np.zeros(TEXT_INPUTS["eos_selector"], np.float32)
    selector[0, 0, 0, 2] = 1
    text_inputs = {"token_embeddings": table[ids].transpose(0, 2, 1)[:, :, None, :], "eos_selector": selector}

    # Simulation-only graph: independent prompts occupy rows, keeping batch one.
    # The separately compiled text_encoder.onnx and its application contract stay unchanged.
    calibration_inputs = {
        name: np.repeat(value, CALIBRATION_PROMPT_ROWS, axis=2) for name, value in text_inputs.items()
    }

    return {
        TEXT_ENCODER_GRAPH: text_inputs,
        DETECTOR_GRAPH: detector_inputs,
        TEXT_CALIBRATION_GRAPH: calibration_inputs,
    }


def graph_modules(state):
    from clip import TextEncoder
    from detector import OUTPUTS, Detector

    encoder = TextEncoder(state)

    return {
        TEXT_ENCODER_GRAPH: (encoder, ["text_embeddings"]),
        DETECTOR_GRAPH: (Detector(state), OUTPUTS),
        TEXT_CALIBRATION_GRAPH: (encoder, ["text_embeddings"]),
    }


def export(module, inputs, outputs, output):
    import torch

    example = tuple(torch.from_numpy(value) for value in inputs.values())

    with torch.inference_mode():
        torch.onnx.export(
            module,
            example,
            str(output),
            input_names=list(inputs),
            output_names=outputs,
            opset_version=onnx_opset_version(),
            dynamo=False,
            do_constant_folding=True,
        )

    fold_constants(output, perform_optimization=True)
    graph = finite_clip_bounds(onnx.load(output))
    graph = finalize_graph(graph, forbidden_ops=())
    onnx.save(graph, output)


def finite_clip_bounds(model):
    """Bound open-ended Clip max inputs with BF16_MAX because BF16 compilation requires finite clamp bounds."""
    for node in model.graph.node:
        if node.op_type == "Clip" and (len(node.input) == 2 or not node.input[2]):
            name = node.name + "/finite_max"
            model.graph.initializer.append(numpy_helper.from_array(np.array(BF16_MAX), name))
            if len(node.input) == 2:
                node.input.append(name)
            else:
                node.input[2] = name

    return model

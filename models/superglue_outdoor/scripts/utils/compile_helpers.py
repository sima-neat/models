"""SuperGlue outdoor's compile support: ONNX precision-hint plumbing, synthetic reference pair and MPK audit."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
from model_utils.compile import read_mpk_manifest
from surgery import DESCRIPTOR_SIZE, INPUTS, KEYPOINTS, OUTPUT

# MPK manifests record each public tensor's size in bytes. The MPK keeps the ONNX float32 interface.
INPUT_BYTES = {name: math.prod(shape) * 4 for name, shape in INPUTS.items()}
OUTPUT_BYTES = [math.prod(shape) * 4 for shape in OUTPUT.values()]
# The terminal EV74 plugin only converts the MLA result to the float32 interface: BF16 couplings end in a cast and
# INT8 couplings in a dequantization.
OUTPUT_KERNELS = {"pass_through", "cast_transform", "dequantization_transform"}


def value_readers(model: onnx.ModelProto) -> dict[str, list[onnx.NodeProto]]:
    """Map each tensor value name in model to the list of nodes that read it."""
    readers: dict[str, list[onnx.NodeProto]] = defaultdict(list)
    for node in model.graph.node:
        for value in node.input:
            readers[value].append(node)
    return readers


def fused_operation(node: onnx.NodeProto, readers: dict[str, list[onnx.NodeProto]]) -> onnx.NodeProto:
    """The operation a precision annotation follows: the Relu the compiler fuses into a convolution, or the node."""
    after = readers[node.output[0]]
    return after[0] if node.op_type == "Conv" and [reader.op_type for reader in after] == ["Relu"] else node


def first_operations(
    readers: dict[str, list[onnx.NodeProto]], value: str, layout_ops: set[str]
) -> list[onnx.NodeProto]:
    """The operations that read value, looking through layout operations."""
    operations = []
    for reader in readers[value]:
        if reader.op_type in layout_ops:
            for output in reader.output:
                operations.extend(first_operations(readers, output, layout_ops))
        else:
            operations.append(reader)
    return operations


def insert_precision_annotations(model: onnx.ModelProto, marks: dict[str, str]) -> None:
    """Annotate each marked operation's output with its precision for the compiler, in place."""
    nodes = []
    for node in model.graph.node:
        nodes.append(node)
        if node.name in marks:
            value = node.output[0]
            node.output[0] = f"{value}/unannotated"
            nodes.append(
                onnx.helper.make_node(
                    "AnnotatePrecision",
                    [node.output[0]],
                    [value],
                    name=f"{node.name}/AnnotatePrecision",
                    domain="ai.sima",
                    precision=marks[node.name],
                )
            )
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.opset_import.append(onnx.helper.make_opsetid("ai.sima", 1))


def annotated_precisions(graph: onnx.ModelProto) -> Counter[str]:
    """How many AnnotatePrecision nodes in graph give each precision."""
    return Counter(
        onnx.helper.get_attribute_value(attribute).decode()
        for node in graph.graph.node
        if node.op_type == "AnnotatePrecision"
        for attribute in node.attribute
        if attribute.name == "precision"
    )


@dataclass(frozen=True)
class SyntheticPair:
    """Channels-last matcher inputs and the image-0 and image-1 indices of the keypoints image 1 re-observes."""

    inputs: dict[str, np.ndarray]
    shared: np.ndarray
    target: np.ndarray


def synthetic_pair() -> SyntheticPair:
    """One seeded pair in which half of image 1's keypoints re-observe image-0 keypoints.

    Keypoints are in SuperGlue's normalized frame and descriptors are unit vectors, as SuperPoint gives them.
    """
    rng = np.random.RandomState(0)
    keypoints = [rng.uniform(-0.7, 0.7, (KEYPOINTS, 2)) for _ in range(2)]
    descriptors = [rng.normal(0, 1, (KEYPOINTS, DESCRIPTOR_SIZE)) for _ in range(2)]
    shared = rng.permutation(KEYPOINTS)[: KEYPOINTS // 2]
    target = rng.permutation(KEYPOINTS)[: KEYPOINTS // 2]
    keypoints[1][target] = keypoints[0][shared] * 0.95 + 0.02 + rng.normal(0, 0.003, (len(shared), 2))
    descriptors[1][target] = descriptors[0][shared] + rng.normal(0, 0.3, (len(shared), DESCRIPTOR_SIZE))
    columns = {
        "keypoints": keypoints,
        "scores": [rng.uniform(0.005, 0.5, (KEYPOINTS, 1)) for _ in range(2)],
        "descriptors": [value / np.linalg.norm(value, axis=1, keepdims=True) for value in descriptors],
    }
    inputs = {
        f"{kind}{image}": values[image].astype(np.float32)[None, None]
        for kind, values in columns.items()
        for image in range(2)
    }
    return SyntheticPair(inputs, shared, target)


def onnx_reference_couplings(source: Path, inputs: dict[str, np.ndarray]) -> np.ndarray:
    """Run the unmarked ONNX source in ONNX Runtime and return its [KEYPOINTS, KEYPOINTS] match couplings."""
    import onnxruntime as ort

    reference = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"]).run(
        None, {name: np.ascontiguousarray(value.transpose(0, 3, 1, 2)) for name, value in inputs.items()}
    )[0]
    # ONNX gives [1, j, 1, i]. Transpose so image-0 keypoints are rows.
    return np.asarray(reference).reshape(KEYPOINTS + 1, KEYPOINTS + 1).T[:KEYPOINTS, :KEYPOINTS]


def audit_mpk(archive: Path) -> None:
    """Require the whole matcher on one MLA segment, with no host code, and the declared interface."""
    names, manifest = read_mpk_manifest(archive)
    elfs = [name for name in names if name.endswith(".elf")]
    shared_objects = [name for name in names if name.endswith(".so") or ".so." in name]
    plugins = sorted(manifest.get("plugins", []), key=lambda item: item.get("sequence", 0))
    mla_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() == "MLA"]
    host_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() in {"A65", "APU", "CPU"}]
    if len(elfs) != 1 or len(mla_plugins) != 1 or shared_objects or host_plugins:
        raise RuntimeError(
            f"invalid MPK: MLA={len(mla_plugins)}, ELF={len(elfs)}, host={len(host_plugins)}, "
            f"shared_objects={shared_objects}"
        )
    inputs = {node.get("name"): node.get("size") for node in manifest.get("input_nodes", [])}
    if inputs != INPUT_BYTES:
        raise RuntimeError(f"MPK input interface mismatch: {inputs}")
    terminal = plugins[-1] if plugins else {}
    kernel = str(terminal.get("config_params", {}).get("kernel", ""))
    outputs = [node.get("size") for node in terminal.get("output_nodes", [])]
    if kernel not in OUTPUT_KERNELS or outputs != OUTPUT_BYTES:
        raise RuntimeError(f"MPK output interface mismatch: kernel {kernel!r}, sizes {outputs}")

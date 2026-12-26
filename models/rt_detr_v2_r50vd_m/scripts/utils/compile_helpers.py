"""Provide compile.py and quantize.py with RT-DETRv2 R50vd-m's sample files, precision hints and build outputs."""

import json
import shutil

import numpy as np
from model_registry.fetch import sha256_file
from model_utils.compile import find_one_mpk
from model_utils.onnx_graph import index_graph
from onnx import helper
from surgery import BACKBONE_OUTPUTS, DECODER_OUTPUTS, FEATURES, MODEL_ID

COMPONENTS = ("backbone", "decoder")


def channels_last(batch):
    """Return NCHW images or feature maps as the contiguous NHWC batch the compiler takes, and tokens unchanged."""
    return np.ascontiguousarray(batch.transpose(0, 2, 3, 1)) if batch.ndim == 4 else batch


def save_samples(path, names, samples):
    """Keep a copy of each value before the next execution can reuse its buffer."""
    values = {name: [] for name in names}
    for sample in samples:
        for name, value in zip(names, sample, strict=True):
            values[name].append(np.array(value)[0])

    np.savez(path, **{name: np.stack(rows) for name, rows in values.items()})


def compared_outputs(work):
    """Pair each output of the quantized components with the reference's, one dictionary per fidelity image."""
    pairs = {}
    for component, names in (("backbone", BACKBONE_OUTPUTS), ("decoder", DECODER_OUTPUTS)):
        with (
            np.load(work / f"{component}-reference.npz", allow_pickle=False) as reference,
            np.load(work / f"{component}-quantized.npz", allow_pickle=False) as quantized,
        ):
            for name in names:
                expected = channels_last(reference[name]) if name in FEATURES else reference[name]
                pairs[name] = list(zip(expected, quantized[name].reshape(expected.shape), strict=True))

    return [dict(zip(pairs, sample, strict=True)) for sample in zip(*pairs.values(), strict=True)]


# The operations the compiler runs as one: a dense layer with its bias and activation, and an exported GELU.
FUSED_OPERATIONS = (("MatMul", "Add", "Relu"), ("MatMul", "Add"), ("Div", "Erf", "Add", "Mul", "Mul"))


def precision_marks(model, promoted):
    """Mark the promoted operations bfloat16 and the operations that first read their results int8.

    An AnnotatePrecision sets the precision of the operation producing its input. Softmax, LayerNormalization, GELU
    and attention products return to the build's own precision without a mark, so every promoted operation needs one.
    A mark between two fused operations would split them, so a fused group gets one mark, after its last operation.
    """
    users = index_graph(model).users
    marks, fused = {}, set()
    for node in model.graph.node:
        if node.name in promoted and node.name not in fused:
            group = fused_group(node, users)
            fused.update(operation.name for operation in group)
            marks[group[-1].name] = "bfloat16"

        if node.name in promoted:
            for reader in users[node.output[0]]:
                if reader is not None and reader.name not in promoted:
                    marks[reader.name] = "int8"

    return marks


def fused_group(node, users):
    """Return the operations the compiler fuses with node, from node to the last one."""
    chain = [node]
    while len(readers := users[chain[-1].output[0]]) == 1 and readers[0] is not None:
        chain.append(readers[0])

    for operations in FUSED_OPERATIONS:
        if tuple(operation.op_type for operation in chain[: len(operations)]) == operations:
            return chain[: len(operations)]

    return [node]


def insert_precision_hints(model, marks):
    """Follow each marked operation with an AnnotatePrecision of its mark while readers keep the value names."""
    nodes = []
    for node in model.graph.node:
        nodes.append(node)
        if node.name in marks:
            if len(node.output) != 1:
                raise ValueError(f"expected one output to annotate at {node.name}")
            value = node.output[0]
            node.output[0] = f"{value}/unannotated"
            nodes.append(
                helper.make_node(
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
    model.opset_import.append(helper.make_opsetid("ai.sima", 1))


def save_outputs(work, output_dir, profile, graphs):
    """Copy the audited packages and record the precise graph and archive used for each component."""
    output_dir.mkdir(parents=True)
    outputs = []
    archives = {}
    derived_graphs = []
    for name, graph in zip(COMPONENTS, graphs, strict=True):
        archive = find_one_mpk(work / name / "mpk")
        target = output_dir / name / archive.name
        target.parent.mkdir()
        shutil.copyfile(archive, target)
        archives[name] = target
        outputs.append(
            {
                "component_id": name,
                "mpk_path": str(target.relative_to(output_dir)),
                "mpk_sha256": sha256_file(target)[0],
            }
        )
        # A mixed build compiles a marked copy of the converted graph.
        marked = work / name / "marked.onnx"
        compiled = marked if marked.is_file() else graph
        derived_graphs.append({"component_id": name, "sha256": sha256_file(compiled)[0]})

    shutil.copyfile(work / "fidelity.json", output_dir / "fidelity.json")
    document = {
        "model_id": MODEL_ID,
        "build_profile_id": profile,
        "compile_invocation_id": profile,
        "outputs": outputs,
        "derived_graphs": derived_graphs,
    }
    (output_dir / "compile-outputs.json").write_text(json.dumps(document, indent=2) + "\n")

    return archives

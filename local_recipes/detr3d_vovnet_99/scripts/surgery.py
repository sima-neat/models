"""Derive thirteen components and the learned initial state from the original DETR3D ONNX.

No checkpoint, previously partitioned model, or compiler is used. The source remains
unchanged. The name and shape guards deliberately reject a different export.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

IMAGE_SHAPE = [6, 3, 928, 1600]
FEATURE_HW = [(232, 400), (116, 200), (58, 100), (29, 50)]
COMPONENTS = ["camera_backbone", *[name for i in range(6) for name in (f"pre_{i}", f"post_{i}")]]
INPUT = "images"
OUTPUTS = ["class_logits", "box_predictions"]
OUTPUT_SHAPES = {name: [1, 900, 10] for name in OUTPUTS}
QUERY = [1, 900, 256]
INTERFACES = {
    "camera_backbone": (
        {"images": [1, 3, 928, 1600]},
        {f"feature_{i}": [1, 256, h, w] for i, (h, w) in enumerate(FEATURE_HW)},
    )
}
for _i in range(6):
    INTERFACES[f"pre_{_i}"] = ({"query": QUERY}, {"state": QUERY, "weights": [1, 900, 24]})
    INTERFACES[f"post_{_i}"] = (
        {"state": QUERY, "aggregated": QUERY, "reference_logits": [1, 900, 3]},
        {"query": QUERY, "regression": [1, 900, 10], **({"class_logits": [1, 900, 10]} if _i == 5 else {})},
    )


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported DETR3D graph: {message}")


def _shape(value: onnx.ValueInfoProto) -> list[int]:
    return [d.dim_value for d in value.type.tensor_type.shape.dim]


def validate_source(model: onnx.ModelProto) -> None:
    inputs = {v.name: _shape(v) for v in model.graph.input}
    _require(
        inputs == {"images": IMAGE_SHAPE, "lidar2img": [1, 6, 4, 4], "image_hw": [2]},
        f"expected native images, lidar2img, image_hw; got {inputs}",
    )
    _require({v.name: _shape(v) for v in model.graph.output} == OUTPUT_SHAPES, "unexpected final outputs")
    _require(
        all(v.type.tensor_type.elem_type == TensorProto.FLOAT for v in [*model.graph.input, *model.graph.output]),
        "public tensors must be FP32",
    )
    _require(sum(n.op_type == "GridSample" for n in model.graph.node) == 24, "expected 24 GridSample nodes")
    _require({o.domain: o.version for o in model.opset_import}.get("") == 17, "expected the original opset-17 export")
    for node in model.graph.node:
        if node.op_type == "GridSample":
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            _require(
                attrs == {"align_corners": 0, "mode": b"bilinear", "padding_mode": b"zeros"},
                f"unexpected sampling at {node.name}",
            )


class SourceGraph:
    def __init__(self, model: onnx.ModelProto):
        validate_source(model)
        self.model = model
        self.nodes = {n.name: n for n in model.graph.node}
        self.producers = {name: n for n in model.graph.node for name in n.output}

    def output(self, name: str, kind: str) -> str:
        node = self.nodes.get(name)
        _require(node is not None and node.op_type == kind, f"expected {kind} node {name}")
        return node.output[0]

    def extract(self, name: str, inputs: dict[str, list[int]], outputs: dict[str, list[int]]) -> onnx.ModelProto:
        """Keep the ancestors of outputs, stopping exactly at the declared boundary tensors."""
        needed, kept = set(outputs), set()
        pending = list(outputs)
        while pending:
            value = pending.pop()
            if value in inputs:
                continue
            node = self.producers.get(value)
            if node is None or node.name in kept:
                continue
            kept.add(node.name)
            for source in node.input:
                if source not in needed:
                    needed.add(source)
                    pending.append(source)
        initializers = [v for v in self.model.graph.initializer if v.name in needed and v.name not in inputs]
        unknown = needed - set(inputs) - {v.name for v in initializers} - set(self.producers) - {""}
        _require(not unknown, f"uncut external inputs in {name}: {sorted(unknown)}")

        def values(specs):
            return [helper.make_tensor_value_info(k, TensorProto.FLOAT, v) for k, v in specs.items()]

        graph = helper.make_graph(
            [n for n in self.model.graph.node if n.name in kept], name, values(inputs), values(outputs), initializers
        )
        result = helper.make_model(graph, opset_imports=self.model.opset_import)
        result.ir_version = self.model.ir_version
        return result


def _wrap(
    model: onnx.ModelProto, component: str, inputs: list[tuple[str, bool]], outputs: list[tuple[str, bool]]
) -> onnx.ModelProto:
    """Expose the runtime's row tensors while preserving the original graph's internal layout."""
    input_specs, output_specs = INTERFACES[component]
    before, after = [], []
    for (public, shape), (internal, transpose) in zip(input_specs.items(), inputs, strict=True):
        before.append(
            helper.make_node(
                "Transpose" if transpose else "Identity",
                [public],
                [internal],
                name=f"boundary/{public}",
                **({"perm": [1, 0, 2]} if transpose else {}),
            )
        )
    for (public, shape), (internal, transpose) in zip(output_specs.items(), outputs, strict=True):
        if transpose:
            after.append(helper.make_node("Transpose", [internal], [public], name=f"boundary/{public}", perm=[1, 0, 2]))
        else:
            key = f"boundary/{public}_shape"
            model.graph.initializer.append(numpy_helper.from_array(np.array(shape, np.int64), key))
            after.append(helper.make_node("Reshape", [internal, key], [public], name=f"boundary/{public}"))
    nodes = [*before, *model.graph.node, *after]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.input[:]
    del model.graph.output[:]
    model.graph.input.extend(helper.make_tensor_value_info(k, TensorProto.FLOAT, v) for k, v in input_specs.items())
    model.graph.output.extend(helper.make_tensor_value_info(k, TensorProto.FLOAT, v) for k, v in output_specs.items())
    return model


def _fold_and_save(model: onnx.ModelProto, path: Path) -> None:
    from onnxsim import simplify

    model, valid = simplify(model)
    _require(valid, f"constant folding failed for {path.name}")
    # Backbone Clip nodes implement the original eSE hard-sigmoid, rather than camera geometry.
    forbidden = (
        {"GridSample"}
        if path.stem == "camera_backbone"
        else {"GridSample", "Clip", "Log", "Where", "IsNaN", "IsInf", "Greater", "Less", "And"}
    )
    _require(not forbidden.intersection(n.op_type for n in model.graph.node), f"host operations remain in {path.name}")
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)


def prepare_model(source: Path, output_dir: Path) -> list[Path]:
    import onnxruntime as ort

    output_dir.mkdir(parents=True, exist_ok=False)
    graph = SourceGraph(onnx.load(source))
    feature_names = [graph.output(f"/img_neck/fpn_convs.{i}/conv/Conv", "Conv") for i in range(4)]
    backbone = graph.extract(
        "camera_backbone",
        {"images": [1, 3, 928, 1600]},
        {n: [1, 256, h, w] for n, (h, w) in zip(feature_names, FEATURE_HW, strict=True)},
    )
    for value, name in zip(backbone.graph.output, INTERFACES["camera_backbone"][1], strict=True):
        original = value.name
        for node in backbone.graph.node:
            for names in (node.input, node.output):
                for i, old in enumerate(names):
                    if old == original:
                        names[i] = name
        value.name = name
    _fold_and_save(backbone, output_dir / "camera_backbone.onnx")

    query0 = graph.output("/pts_bbox_head/Unsqueeze_1", "Unsqueeze")
    references0 = graph.output("/pts_bbox_head/Sigmoid", "Sigmoid")
    initial = graph.extract("initial_state", {}, {query0: [900, 1, 256], references0: [1, 900, 3]})
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    query, references = ort.InferenceSession(
        initial.SerializeToString(), options, providers=["CPUExecutionProvider"]
    ).run(None, {})
    query.transpose(1, 0, 2).copy().tofile(output_dir / "initial_query.bin")
    references.tofile(output_dir / "initial_references.bin")
    initial_outputs = {
        "query": {"file": "initial_query.bin", "shape": QUERY},
        "references": {"file": "initial_references.bin", "shape": [1, 900, 3]},
    }

    for layer in range(6):
        base = f"/pts_bbox_head/layers.{layer}"
        query_in = (
            query0
            if layer == 0
            else graph.output(f"/pts_bbox_head/layers.{layer - 1}/norms.2/LayerNormalization", "LayerNormalization")
        )
        state = graph.output(f"{base}/norms.0/LayerNormalization", "LayerNormalization")
        weights = graph.output(f"{base}/attentions.1/Sigmoid", "Sigmoid")
        pre = graph.extract(
            f"pre_{layer}", {query_in: [900, 1, 256]}, {state: [900, 1, 256], weights: [1, 1, 900, 6, 1, 4]}
        )
        pre = _wrap(pre, f"pre_{layer}", [(query_in, True)], [(state, True), (weights, False)])
        _fold_and_save(pre, output_dir / f"pre_{layer}.onnx")
        aggregate = graph.output(f"{base}/attentions.1/Transpose_6", "Transpose")
        logits = graph.output(f"{base}/attentions.1/Log", "Log")
        query_out = graph.output(f"{base}/norms.2/LayerNormalization", "LayerNormalization")
        regression = graph.output(f"/pts_bbox_head/reg_branches.{layer}/reg_branches.{layer}.4/Add", "Add")
        post_outputs = {query_out: [900, 1, 256], regression: [1, 900, 10]}
        if layer == 5:
            post_outputs["class_logits"] = [1, 900, 10]
        post = graph.extract(
            f"post_{layer}", {state: [900, 1, 256], aggregate: [900, 1, 256], logits: [1, 900, 3]}, post_outputs
        )
        # Rename an existing final output before wrapping it under its public name.
        if layer == 5:
            for node in post.graph.node:
                for names in (node.input, node.output):
                    for j, value in enumerate(names):
                        if value == "class_logits":
                            names[j] = "original_class_logits"
            post.graph.output[-1].name = "original_class_logits"
        post = _wrap(
            post,
            f"post_{layer}",
            [(state, True), (aggregate, True), (logits, False)],
            [(query_out, True), (regression, False)] + ([("original_class_logits", False)] if layer == 5 else []),
        )
        _fold_and_save(post, output_dir / f"post_{layer}.onnx")

    paths = [output_dir / f"{name}.onnx" for name in COMPONENTS]
    manifest = {
        "source_sha256": sha256(source),
        "source_file": source.name,
        "components": [
            {
                "id": name,
                "file": path.name,
                "sha256": sha256(path),
                "inputs": INTERFACES[name][0],
                "outputs": INTERFACES[name][1],
            }
            for name, path in zip(COMPONENTS, paths, strict=True)
        ],
        "image_hw": [928, 1600],
        "feature_hw": FEATURE_HW,
        "initial_state": {
            k: {**v, "dtype": "float32", "sha256": sha256(output_dir / v["file"])} for k, v in initial_outputs.items()
        },
    }
    (output_dir / "partitions.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()
    for path in prepare_model(arguments.model, arguments.output_dir):
        print(path)

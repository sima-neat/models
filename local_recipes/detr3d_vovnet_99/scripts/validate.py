"""Compare a complete thirteen-component FP32 replay with the unchanged original ONNX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from calibration import assemble, geometry, prepare_scene, reference_logits, refine, sample_and_reduce, scene_manifest
from surgery import COMPONENTS, INTERFACES, sha256


def session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def replay(parts: Path, images: np.ndarray, matrices: np.ndarray, image_hw: np.ndarray) -> list[np.ndarray]:
    backbone = session(parts / "camera_backbone.onnx")
    camera_features = [backbone.run(None, {"images": image.transpose(2, 0, 1)[None]}) for image in images]
    features = [
        np.ascontiguousarray(np.concatenate([c[level] for c in camera_features]).transpose(0, 2, 3, 1))
        for level in range(4)
    ]
    del backbone, camera_features
    query = np.fromfile(parts / "initial_query.bin", np.float32).reshape(1, 900, 256)
    references = np.fromfile(parts / "initial_references.bin", np.float32).reshape(1, 900, 3)
    logits = None
    for layer in range(6):
        pre = session(parts / f"pre_{layer}.onnx")
        state, weights = pre.run(None, {"query": query})
        del pre
        grid, mask = geometry(references, matrices, image_hw)
        reference = reference_logits(references)
        aggregate = sample_and_reduce(features, grid, mask, weights)
        post = session(parts / f"post_{layer}.onnx")
        outputs = post.run(None, {"state": state, "aggregated": aggregate, "reference_logits": reference})
        query, regression = outputs[:2]
        references = refine(regression, reference)
        if layer == 5:
            logits = outputs[2]
        del post
    return [logits, assemble(regression, references)]


def compare_outputs(expected: list[np.ndarray], actual: list[np.ndarray]) -> dict:
    errors = {}
    for name, reference, candidate in zip(["class_logits", "box_predictions"], expected, actual, strict=True):
        if candidate.shape != (1, 900, 10) or not np.isfinite(candidate).all() or not np.isfinite(reference).all():
            raise ValueError(f"Invalid shape or nonfinite values in {name}")
        np.testing.assert_allclose(candidate, reference, rtol=1e-3, atol=1e-3, err_msg=name)
        errors[name] = float(np.max(np.abs(candidate - reference)))
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--parts", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True, help="original camera/calibration manifest")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=1)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    manifest = json.loads((args.parts / "partitions.json").read_text())
    if manifest["source_sha256"] != sha256(args.model):
        raise ValueError("The source differs from the one partitioned")
    for name in COMPONENTS:
        runner = session(args.parts / f"{name}.onnx")
        declared_inputs, declared_outputs = INTERFACES[name]
        assert {v.name: v.shape for v in runner.get_inputs()} == declared_inputs
        assert {v.name: v.shape for v in runner.get_outputs()} == declared_outputs
        del runner
    cases = scene_manifest(args.inputs)["cases"]
    if args.samples > len(cases):
        raise ValueError("Not enough validation scenes")
    report = {"passed": False, "source_sha256": manifest["source_sha256"], "rtol": 1e-3, "atol": 1e-3, "cases": []}
    for case in cases[: args.samples]:
        images, matrices, hw = prepare_scene(case)
        original = session(args.model)
        expected = original.run(None, {"images": images.transpose(0, 3, 1, 2), "lidar2img": matrices, "image_hw": hw})
        del original
        actual = replay(args.parts, images, matrices, hw)
        report["cases"].append({"token": case["token"], "max_abs_errors": compare_outputs(expected, actual)})
    report["passed"] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()

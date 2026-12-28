"""Score LightGlue SiMa's converted FP32 ONNX graph on each declared accuracy dataset.

See docs/local-accuracy-development.md for host setup. Shares accuracy.py's usable pairs, pose AUC scorer, and
calibration.py's input encoding and mutual matching; replaces Neat with channels-first FP32 ONNX Runtime on model.onnx.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import accuracy
import calibration
import numpy as np
import onnxruntime as ort
import yaml
from model_report import onnx_baseline

KEYPOINTS = calibration.KEYPOINTS
SIZE = f"{calibration.IMAGE_WIDTH}x{calibration.IMAGE_HEIGHT}"
# How each dataset's stored SuperPoint Open keypoints and descriptors were decoded, for the reference's conditions.
DECODES = {
    "yfcc100m-superpoint-open": f"from the image stretched to {SIZE}, threshold 0.0005 and NMS radius 4",
    "drone-airfield-renders-superpoint-open-magicleapdemo": (
        f"from the {SIZE} render, decoded as MagicLeapDemoV1 with threshold 0.0005, NMS radius 4 and a 4-pixel border"
    ),
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, required=True, help="directory with converted model.onnx")
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        help="NAME=DIRECTORY for an extracted accuracy dataset, once per dataset to score",
    )
    parser.add_argument("--output", type=Path, required=True, help="directory for reference scores")
    parser.add_argument("--validate-only", action="store_true", help="run one selected pair per dataset without saving")
    args = parser.parse_args(argv)

    directory = Path(__file__).resolve().parents[1]
    args.model_id = directory.name
    declared = yaml.safe_load((directory / "model.yaml").read_text(encoding="utf-8"))["accuracy"]["datasets"]
    pins = {f"{pin['id']}-{pin['variant']}": pin for pin in declared}

    datasets: dict[str, Path] = {}
    for entry in args.dataset:
        name, sep, path = entry.partition("=")
        if not sep or not name or not path:
            parser.error("--dataset must be NAME=DIRECTORY")
        if name not in pins:
            parser.error(f"unknown dataset {name!r}; expected one of {', '.join(pins)}")
        if name in datasets:
            parser.error(f"--dataset names {name!r} twice")
        dataset_dir = Path(path)
        if not dataset_dir.is_dir():
            parser.error(f"missing dataset directory: {path}")
        datasets[name] = dataset_dir

    if not args.model_dir.is_dir():
        parser.error(f"missing model directory: {args.model_dir}")

    if not args.validate_only:
        existing = [name for name in ("reference.json", "reference-metrics.yaml") if (args.output / name).exists()]
        if existing:
            parser.error(f"output directory already has {', '.join(existing)}: {args.output}")

    args.pins = {name: pins[name] for name in datasets}
    args.datasets = datasets

    return args


def open_matcher(graph: Path) -> ort.InferenceSession:
    session = onnx_baseline.open_session(graph)

    names = [value.name for value in session.get_inputs()]
    if names != list(calibration.INPUT_SHAPES):
        raise ValueError(f"{graph} takes {names}, expected {list(calibration.INPUT_SHAPES)}")

    return session


def matcher(session: ort.InferenceSession) -> accuracy.MatchIndices:
    def match_indices(image0: accuracy.ImageFeatures, image1: accuracy.ImageFeatures) -> np.ndarray:
        inputs = calibration.matcher_inputs(image0, image1)
        # The ONNX takes channels-first tensors and writes assignment[i, j] at [0, j, 0, i].
        feeds = {name: np.ascontiguousarray(value.transpose(0, 3, 1, 2)) for name, value in inputs.items()}
        (assignment,) = session.run(None, feeds)
        if assignment.shape != (1, KEYPOINTS, 1, KEYPOINTS) or not np.isfinite(assignment).all():
            raise ValueError(f"expected a finite [1, {KEYPOINTS}, 1, {KEYPOINTS}] assignment, got {assignment.shape}")

        return calibration.matches(assignment.reshape(KEYPOINTS, KEYPOINTS).T)

    return match_indices


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    graph = args.model_dir / "model.onnx"
    session = open_matcher(graph)
    match_indices = matcher(session)

    dataset_reports: dict[str, dict] = {}
    references: list[dict] = []
    for name, dataset_dir in args.datasets.items():
        pin = args.pins[name]
        limit = pin.get("samples")
        root, pairs, available = accuracy.load_dataset(dataset_dir, limit)
        split = calibration.split_of(root)
        if split != pin["variant"]:
            raise ValueError(f"expected {pin['variant']} pairs in {root}, found {split}")

        selected = pairs[:1] if args.validate_only else pairs
        metrics, mean_matches = accuracy.evaluate(root, selected, match_indices)
        if args.validate_only:
            continue

        expected = limit if limit is not None else available
        selection = [f"{pair.name0} {pair.name1}" for pair in pairs]
        if not selection or len(selection) != expected or len(set(selection)) != expected or expected > available:
            raise ValueError(f"{name}: expected {expected} unique pairs, got {len(set(selection))} in {len(selection)}")

        dataset_reports[name] = {
            "declared_dataset": pin,
            "available_samples": available,
            "evaluated_samples": len(pairs),
            "image_ids_sha256": hashlib.sha256(json.dumps(selection).encode()).hexdigest(),
        }
        conditions = (
            f"FP32 ONNX Runtime, {len(pairs)} samples, {KEYPOINTS} stored SuperPoint Open keypoints per image "
            f"{DECODES[pin['id']]}; mutual matches above {calibration.MATCH_THRESHOLD}, {mean_matches:.1f} per pair; "
            f"RANSAC at {accuracy.RANSAC_PIXELS:g} px of the {SIZE} input; {len(pairs)} of {available} usable pairs"
        )
        references.append(
            {
                "origin": "baseline",
                "script": "scripts/baseline_accuracy.py",
                "dataset": {"id": pin["id"], "split": split},
                "conditions": conditions,
                "metrics": metrics,
            }
        )

    if args.validate_only:
        return 0

    versions = {"numpy": version("numpy"), "onnxruntime": ort.__version__}
    for package in ("opencv-python-headless",):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue

    report = {
        "model": args.model_id,
        "graphs": onnx_baseline.graph_sources({graph: session}),
        "versions": versions,
        "datasets": dataset_reports,
        "reference_metrics": references,
    }
    onnx_baseline.write_results(args.output, report)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

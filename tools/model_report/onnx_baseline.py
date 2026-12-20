"""Run converted graphs on the host and prepare aggregate reference scores for review."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import onnxruntime as ort
import yaml

from . import accuracy_value_error, log


def parse_args(script: str, description: str, argv: list[str] | None) -> argparse.Namespace:
    """Resolve a single evaluation dataset and its sample count from the model's declaration."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, required=True, help="directory produced by convert.py")
    parser.add_argument("--dataset", required=True, help="NAME=DIRECTORY for the extracted accuracy dataset")
    parser.add_argument("--output", type=Path, required=True, help="directory for reference scores")
    parser.add_argument("--validate-only", action="store_true", help="run one selected sample without writing scores")
    args = parser.parse_args(argv)

    directory = Path(script).resolve().parents[1]
    args.model_id = directory.name
    accuracy = yaml.safe_load((directory / "model.yaml").read_text())["accuracy"]
    (args.pin,) = accuracy["datasets"]
    args.limit = args.pin.get("samples", accuracy.get("samples"))

    expected = f"{args.pin['id']}-{args.pin['variant']}"
    name, _, path = args.dataset.partition("=")
    if name != expected or not path:
        parser.error(f"--dataset must be {expected}=<directory>")

    args.dataset_dir = Path(path)
    if not args.dataset_dir.is_dir():
        parser.error(f"missing dataset directory: {path}")

    if not args.validate_only:
        for filename in ("reference.json", "reference-metrics.yaml"):
            target = args.output / filename
            if target.exists():
                parser.error(f"{target} already exists. Choose a fresh --output directory.")

    return args


def coco_records(ground_truth, image_ids: list[int], *, validate_only: bool) -> list[dict]:
    """Validate one image from the same draw used for scoring, or load the full draw in order."""
    selected = image_ids[:1] if validate_only else image_ids
    records = ground_truth.loadImgs(selected)
    loaded = [record["id"] for record in records]

    if not selected or loaded != selected:
        raise ValueError(f"expected {len(selected)} COCO images in selection order, loaded {len(loaded)}")

    return records


def open_session(graph: Path) -> ort.InferenceSession:
    """Prefer CUDA for FP32 and refuse a silent session fallback when CUDA was requested."""
    if not graph.is_file():
        raise FileNotFoundError(f"missing converted graph: {graph}")

    if "CUDAExecutionProvider" in ort.get_available_providers():
        # Keep FP32 inputs at full precision in matrix products and convolutions.
        ort.preload_dlls()
        provider = "CUDAExecutionProvider"
        session = ort.InferenceSession(str(graph), providers=[(provider, {"use_tf32": "0"})])
    else:
        provider = "CPUExecutionProvider"
        session = ort.InferenceSession(str(graph), providers=[provider])

    active = session.get_providers()
    if active[0] != provider:
        raise RuntimeError(f"{graph.name}: expected {provider}, got {active}")

    session.disable_fallback()
    log(f"{graph.name}: {provider}, FP32")

    return session


def graph_sources(graphs: dict[Path, ort.InferenceSession]) -> dict[str, dict[str, str]]:
    """Identify the exact converted files and the provider that ran each one."""
    sources = {}
    for graph, session in graphs.items():
        digest = hashlib.sha256()
        with graph.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)

        sources[graph.name] = {"sha256": digest.hexdigest(), "provider": session.get_providers()[0]}

    return sources


def save(
    args: argparse.Namespace,
    graphs: dict[Path, ort.InferenceSession],
    image_ids: list[int],
    available: int,
    metrics: dict[str, float],
    conditions: str,
) -> None:
    """Save reproducibility details and a candidate reference_metrics entry, never per-image predictions."""
    expected = args.limit if args.limit is not None else available
    unique = len(set(image_ids))
    if not image_ids or len(image_ids) != expected or unique != expected:
        raise ValueError(f"expected {expected} unique images, got {unique} distinct IDs in {len(image_ids)} rows")

    for name, value in metrics.items():
        if error := accuracy_value_error(name, value):
            raise ValueError(error)

    reference = {
        "origin": "baseline",
        "script": "scripts/baseline_accuracy.py",
        "dataset": {"id": args.pin["id"], "split": args.pin["variant"]},
        "conditions": f"FP32 ONNX Runtime, {len(image_ids)} images, {conditions}",
        "metrics": metrics,
    }

    selection = json.dumps(image_ids).encode()
    versions = {
        "numpy": version("numpy"),
        "faster-coco-eval": version("faster-coco-eval"),
        "onnxruntime": ort.__version__,
    }
    report = {
        "model": args.model_id,
        "graphs": graph_sources(graphs),
        "versions": versions,
        "declared_dataset": args.pin,
        "available_samples": available,
        "evaluated_samples": len(image_ids),
        "image_ids_sha256": hashlib.sha256(selection).hexdigest(),
        "reference_metrics": [reference],
    }

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "reference.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    proposal = yaml.safe_dump({"reference_metrics": [reference]}, sort_keys=False)
    (args.output / "reference-metrics.yaml").write_text(proposal)

    summary = {name: round(value, 4) for name, value in metrics.items()}
    print(json.dumps(summary))

"""Run native Neat inference and score nuScenes mini_val with the official detection evaluator.

This checkpoint trained on trainval, including mini: these are deployment-regression
scores, not held-out accuracy. Local reports are accuracy.json and the official
metrics_summary.json; nuScenes catalog metrics and dataset registration are pending.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from calibration import CLASSES, prepare_scene, scene_manifest, selected_cases, write_fixture
from performance import deployment, parse_mpks, sha256, stop_process, validate_runner

CLASS_RANGE = {name: limit for name, limit in zip(CLASSES, [50, 50, 50, 50, 50, 30, 40, 40, 40, 30], strict=True)}
DEFAULT_ATTRIBUTE = dict(
    car="vehicle.parked",
    truck="vehicle.parked",
    construction_vehicle="vehicle.parked",
    bus="vehicle.moving",
    trailer="vehicle.parked",
    barrier="",
    motorcycle="cycle.without_rider",
    bicycle="cycle.without_rider",
    pedestrian="pedestrian.moving",
    traffic_cone="",
)


def worker_message(process, log) -> dict:
    for line in process.stdout:
        if line.startswith("{"):
            return json.loads(line)
        log.write(line)
    raise RuntimeError("The native worker stopped before its completion message; see device.log")


def global_boxes(case: dict, detections: list[dict]) -> list[dict]:
    """Convert the checkpoint-era bottom-centered boxes to official global gravity-centered nuScenes boxes."""
    from nuscenes.utils.data_classes import Box
    from pyquaternion import Quaternion

    calibration, pose = case["lidar"]["calibration"], case["lidar"]["pose"]
    output = []
    for detection in detections:
        value = np.asarray(detection["box"], float).copy()
        label = detection["label"]
        if value.shape != (9,) or not np.isfinite(value).all() or not 0 <= label < len(CLASSES):
            raise ValueError("Invalid native detection shape, value or class")
        if not np.isfinite(detection["score"]) or not 0 <= detection["score"] <= 1:
            raise ValueError("Invalid native detection score")
        value[2] += value[5] / 2
        name = CLASSES[label]
        box = Box(
            value[:3],
            value[3:6],
            Quaternion(axis=[0, 0, 1], radians=-value[6] - np.pi / 2),
            velocity=(*value[7:9], 0),
            score=detection["score"],
        )
        box.rotate(Quaternion(calibration["rotation"]))
        box.translate(np.array(calibration["translation"]))
        if np.linalg.norm(box.center[:2]) > CLASS_RANGE[name]:
            continue
        box.rotate(Quaternion(pose["rotation"]))
        box.translate(np.array(pose["translation"]))
        attribute = DEFAULT_ATTRIBUTE[name]
        if np.linalg.norm(box.velocity[:2]) > 0.2:
            if name in {"car", "truck", "construction_vehicle", "bus", "trailer"}:
                attribute = "vehicle.moving"
            elif name in {"bicycle", "motorcycle"}:
                attribute = "cycle.with_rider"
        elif name == "pedestrian":
            attribute = "pedestrian.standing"
        elif name == "bus":
            attribute = "vehicle.stopped"
        output.append(
            dict(
                sample_token=case["token"],
                translation=box.center.tolist(),
                size=box.wlh.tolist(),
                rotation=box.orientation.elements.tolist(),
                velocity=box.velocity[:2].tolist(),
                detection_name=name,
                detection_score=float(box.score),
                attribute_name=attribute,
            )
        )
    return output


def evaluate(dataset: Path, prediction_file: Path, output: Path, tokens: set[str]) -> dict:
    from nuscenes import NuScenes
    from nuscenes.eval.common.data_classes import EvalBoxes
    from nuscenes.eval.detection.config import config_factory
    from nuscenes.eval.detection.evaluate import DetectionEval

    class CameraTables(NuScenes):
        """Official table queries without the unused map-raster initialization."""

        def __init__(self):
            self.version, self.dataroot, self.verbose = "v1.0-mini", str(dataset), False
            self.table_names = [
                "category",
                "attribute",
                "visibility",
                "instance",
                "sensor",
                "calibrated_sensor",
                "ego_pose",
                "log",
                "scene",
                "sample",
                "sample_data",
                "sample_annotation",
                "map",
            ]
            for name in self.table_names:
                setattr(self, name, json.loads((Path(self.table_root) / f"{name}.json").read_text()))
            self.__make_reverse_index__(False)

    with contextlib.redirect_stdout(sys.stderr):
        evaluator = DetectionEval(
            CameraTables(),
            config_factory("detection_cvpr_2019"),
            str(prediction_file),
            "mini_val",
            str(output),
            verbose=False,
        )
        # The constructor validates the complete official split first. A --limit
        # changes only the scored sample set, using the same boxes and metric code.
        if tokens != set(evaluator.sample_tokens):
            for name in ("gt_boxes", "pred_boxes"):
                full = getattr(evaluator, name)
                subset = EvalBoxes()
                for token in sorted(tokens):
                    subset.add_boxes(token, full[token])
                setattr(evaluator, name, subset)
            evaluator.sample_tokens = sorted(tokens)
        evaluator.main(render_curves=False)
    return json.loads((output / "metrics_summary.json").read_text())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", action="append", required=True)
    parser.add_argument("--resources", type=Path, required=True)
    parser.add_argument(
        "--dataset", required=True, help="nuscenes-mini-val=<directory with original camera images/tables>"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    dataset_id, directory = args.dataset.split("=", 1)
    if dataset_id != "nuscenes-mini-val":
        parser.error("This local recipe scores nuscenes-mini-val")
    dataset = Path(directory).resolve()
    manifest = scene_manifest(dataset)
    cases = selected_cases(manifest["cases"], args.limit)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    validate_runner(args.runner)
    config = deployment(parse_mpks(args.mpk), args.resources.resolve(), output)
    predictions = {case["token"]: [] for case in manifest["cases"]}
    started = time.monotonic()
    with (
        tempfile.TemporaryDirectory(prefix="fixture-", dir=output) as temporary,
        (output / "device.log").open("w") as log,
    ):
        process = subprocess.Popen(
            [str(args.runner.resolve()), "--deployment", str(config), "--stream"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
        )
        try:
            if worker_message(process, log) != {"event": "ready"}:
                raise RuntimeError("The native pipeline did not start")
            with (output / "native-results.jsonl").open("w") as saved:
                for index, case in enumerate(cases, 1):
                    fixture = write_fixture(Path(temporary), case["token"], prepare_scene(case))
                    result_file = Path(temporary) / "result.json"
                    fixture["result_file"] = str(result_file)
                    process.stdin.write(json.dumps(fixture) + "\n")
                    process.stdin.flush()
                    message = worker_message(process, log)
                    if message != {"event": "completed", "token": case["token"]}:
                        raise RuntimeError(f"Unexpected native result notice: {message}")
                    result = json.loads(result_file.read_text())
                    if result["token"] != case["token"]:
                        raise ValueError("Native result and input tokens differ")
                    predictions[case["token"]] = global_boxes(case, result["detections"])
                    saved.write(json.dumps(result) + "\n")
                    print(f"{index}/{len(cases)} scenes", file=sys.stderr, flush=True)
            process.stdin.close()
            if process.wait(timeout=30) != 0:
                raise RuntimeError(f"Native inference failed; see {output / 'device.log'}")
        finally:
            stop_process(process)
            if not process.stdin.closed:
                process.stdin.close()
            process.stdout.close()
    elapsed = time.monotonic() - started
    prediction_file = output / "predictions.json"
    prediction_file.write_text(
        json.dumps(
            {
                "meta": dict(use_camera=True, use_lidar=False, use_radar=False, use_map=False, use_external=False),
                "results": predictions,
            }
        )
    )
    summary = evaluate(dataset, prediction_file, output, {c["token"] for c in cases})
    metrics = {"nuscenes_map": summary["mean_ap"], "nuscenes_nds": summary["nd_score"]}
    report = {
        "dataset": dataset_id,
        "split": "mini_val",
        "metrics": metrics,
        "evaluated_samples": len(cases),
        "available_samples": len(manifest["cases"]),
        "evaluated_tokens": [c["token"] for c in cases],
        "details": {
            "inference_seconds": elapsed,
            "runner_sha256": sha256(args.runner),
            "held_out_accuracy": False,
            "scope": "deployment regression; source checkpoint trained on trainval including mini",
            "catalog_onboarding": "pending source/dataset pins and nuScenes metric registration",
        },
    }
    (output / "accuracy.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: round(v, 6) for k, v in metrics.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

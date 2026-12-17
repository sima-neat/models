"""Native camera preprocessing, scene indexing and FP32 host math shared by validation and accuracy."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

CAMERAS = ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]
CLASSES = [
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
]
FEATURE_HW = [(232, 400), (116, 200), (58, 100), (29, 50)]


def transform(record: dict) -> np.ndarray:
    q = np.asarray(record["rotation"], np.float64)
    if not np.isfinite(q).all() or np.linalg.norm(q) == 0:
        raise ValueError("Invalid calibration quaternion")
    w, x, y, z = q / np.linalg.norm(q)
    result = np.eye(4)
    result[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    result[:3, 3] = record["translation"]
    return result


def scene_manifest(dataset: Path, version: str = "v1.0-mini", split: str = "mini_val") -> dict:
    """Use an existing camera manifest or index the user's local nuScenes tables without downloads."""
    if dataset.is_file():
        result = json.loads(dataset.read_text())
        if result.get("camera_order") != CAMERAS or not result.get("cases"):
            raise ValueError("Expected a six-camera DETR3D manifest")
        return result
    from nuscenes.utils.splits import create_splits_scenes

    selected_scenes = set(create_splits_scenes()[split])
    names = ["scene", "sample", "sample_data", "calibrated_sensor", "ego_pose", "sensor"]
    tables = {name: json.loads((dataset / version / f"{name}.json").read_text()) for name in names}
    lookup = {name: {v["token"]: v for v in rows} for name, rows in tables.items()}
    channels = {}
    for data in tables["sample_data"]:
        if data["is_key_frame"]:
            calibration = lookup["calibrated_sensor"][data["calibrated_sensor_token"]]
            name = lookup["sensor"][calibration["sensor_token"]]["channel"]
            channels.setdefault(data["sample_token"], {})[name] = data

    def sensor(token, name):
        data = channels[token][name]
        value = {
            "name": name,
            "calibration": lookup["calibrated_sensor"][data["calibrated_sensor_token"]],
            "pose": lookup["ego_pose"][data["ego_pose_token"]],
        }
        if name != "LIDAR_TOP":
            value["file"] = str((dataset / data["filename"]).resolve())
        return value

    samples = sorted(
        (s for s in tables["sample"] if lookup["scene"][s["scene_token"]]["name"] in selected_scenes),
        key=lambda s: (lookup["scene"][s["scene_token"]]["name"], s["timestamp"]),
    )
    cases = [
        {
            "token": s["token"],
            "scene": lookup["scene"][s["scene_token"]]["name"],
            "timestamp": s["timestamp"],
            "lidar": sensor(s["token"], "LIDAR_TOP"),
            "cameras": [sensor(s["token"], c) for c in CAMERAS],
        }
        for s in samples
    ]
    if not cases:
        raise ValueError(f"No scenes in {dataset}, {version}, {split}")
    return {
        "schema_version": 1,
        "camera_order": CAMERAS,
        "cases": cases,
        "dataset": str(dataset.resolve()),
        "version": version,
        "split": split,
    }


def selected_cases(cases: list[dict], count: int | None) -> list[dict]:
    if count is None:
        return cases
    if not 1 <= count <= len(cases):
        raise ValueError(f"Cannot select {count} scenes from {len(cases)} available scenes")
    return random.Random(0).sample(cases, count)


def prepare_scene(case: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import cv2

    if [v["name"] for v in case["cameras"]] != CAMERAS:
        raise ValueError("Camera order differs from the original ONNX")
    world_from_lidar = transform(case["lidar"]["pose"]) @ transform(case["lidar"]["calibration"])
    images, projections = [], []
    for camera in case["cameras"]:
        image = cv2.imread(camera["file"])
        if image is None or image.shape != (900, 1600, 3):
            raise ValueError(f"Expected a native 900x1600 camera JPEG: {camera['file']}")
        normalized = image.astype(np.float32)
        cv2.subtract(normalized, np.array([[103.53, 116.28, 123.675]], np.float64), normalized)
        cv2.multiply(normalized, np.array([[1 / 57.375, 1 / 57.12, 1 / 58.395]], np.float64), normalized)
        padded = np.zeros((928, 1600, 3), np.float32)
        padded[:900] = normalized
        images.append(padded)
        intrinsic = np.eye(4)
        intrinsic[:3, :3] = camera["calibration"]["camera_intrinsic"]
        projections.append(
            intrinsic @ np.linalg.inv(transform(camera["pose"]) @ transform(camera["calibration"])) @ world_from_lidar
        )
    return np.stack(images), np.asarray(projections, np.float32)[None], np.array([928, 1600], np.float32)


def write_fixture(directory: Path, token: str, values: tuple[np.ndarray, ...]) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    job = {"token": token}
    for name, value in zip(["images", "lidar2img", "image_hw"], values, strict=True):
        path = (directory / f"{name}.bin").resolve()
        np.asarray(value, np.float32).tofile(path)
        job[name] = {"file": str(path), "shape": list(value.shape), "dtype": "float32"}
    return job


def reference_logits(references: np.ndarray) -> np.ndarray:
    x = np.clip(references, 0, 1)
    return np.log(np.maximum(x, 1e-5) / np.maximum(1 - x, 1e-5))


def geometry(references: np.ndarray, matrices: np.ndarray, image_hw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xyz = references * np.array([102.4, 102.4, 8], np.float32) + np.array([-51.2, -51.2, -5], np.float32)
    points = np.concatenate((xyz, np.ones_like(xyz[..., :1])), -1)
    projected = (matrices[:, :, None] @ points[:, None, :, :, None]).squeeze(-1)
    depth = projected[..., 2:3]
    grid = (projected[..., :2] / np.maximum(depth, 1e-5) / image_hw[::-1] - 0.5) * 2
    mask = (depth > 1e-5) & (grid[..., :1] > -1) & (grid[..., :1] < 1)
    mask &= (grid[..., 1:] > -1) & (grid[..., 1:] < 1)
    return grid.reshape(6, 1, 900, 2), mask.reshape(6, 900, 1)


def refine(regression: np.ndarray, logits: np.ndarray) -> np.ndarray:
    value = regression[..., [0, 1, 4]] + logits
    return 1 / (1 + np.exp(-value))


def assemble(regression: np.ndarray, references: np.ndarray) -> np.ndarray:
    boxes = regression.copy()
    boxes[..., [0, 1, 4]] = references * np.array([102.4, 102.4, 8], np.float32) + np.array(
        [-51.2, -51.2, -5], np.float32
    )
    return boxes


def sample_and_reduce(
    features: list[np.ndarray], grid: np.ndarray, mask: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """FP32 validation path; the DevKit instead uses the native public A65 GridSample kernel."""
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper

    combined = np.zeros((900, 256), np.float32)
    sampled = []
    for feature in features:
        f = np.ascontiguousarray(feature.transpose(0, 3, 1, 2))
        g = grid.reshape(6, 900, 1, 2)
        inputs = [
            helper.make_tensor_value_info("features", TensorProto.FLOAT, list(f.shape)),
            helper.make_tensor_value_info("grid", TensorProto.FLOAT, list(g.shape)),
        ]
        output = helper.make_tensor_value_info("out", TensorProto.FLOAT, [6, 256, 900, 1])
        node = helper.make_node(
            "GridSample", ["features", "grid"], ["out"], align_corners=0, mode="bilinear", padding_mode="zeros"
        )
        model = helper.make_model(
            helper.make_graph([node], "sampling_reference", inputs, [output]),
            opset_imports=[helper.make_opsetid("", 17)],
        )
        model.ir_version = min(onnx.IR_VERSION, 10)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
        value = session.run(None, {"features": f, "grid": g})[0]
        sampled.append(np.nan_to_num(value[..., 0].transpose(0, 2, 1)))
    weights = weights.reshape(900, 6, 4)
    for camera in range(6):
        partial = sampled[0][camera] * (weights[:, camera, 0, None] * mask[camera])
        for level in range(1, 4):
            partial += sampled[level][camera] * (weights[:, camera, level, None] * mask[camera])
        combined += partial
    return combined[None]

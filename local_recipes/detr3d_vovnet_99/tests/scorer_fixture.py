"""Synthetic nuScenes table fixture: two scenes, one car in each, with no sensor files."""

import json
from pathlib import Path


def write_fixture(root: Path) -> tuple[Path, Path]:
    tables = {
        name: []
        for name in [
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
    }
    identity = {"rotation": [1, 0, 0, 0], "translation": [0, 0, 0]}
    tables["category"] = [{"token": "car", "name": "vehicle.car", "description": "synthetic car"}]
    tables["sensor"] = [{"token": "sensor", "channel": "LIDAR_TOP", "modality": "lidar"}]
    tables["calibrated_sensor"] = [
        {"token": "calibration", "sensor_token": "sensor", **identity, "camera_intrinsic": []}
    ]
    tables["log"] = [
        {
            "token": "log",
            "logfile": "synthetic",
            "vehicle": "synthetic",
            "date_captured": "",
            "location": "boston-seaport",
        }
    ]
    tables["map"] = [{"token": "map", "category": "semantic_prior", "filename": "unused.png", "log_tokens": ["log"]}]
    results = {}
    for index, name in enumerate(["scene-0103", "scene-0916"]):
        token = f"sample{index}"
        tables["scene"].append(
            {
                "token": f"scene{index}",
                "name": name,
                "log_token": "log",
                "nbr_samples": 1,
                "first_sample_token": token,
                "last_sample_token": token,
            }
        )
        tables["sample"].append(
            {"token": token, "timestamp": index * 1000000, "scene_token": f"scene{index}", "prev": "", "next": ""}
        )
        tables["ego_pose"].append({"token": f"pose{index}", "timestamp": index * 1000000, **identity})
        tables["sample_data"].append(
            {
                "token": f"data{index}",
                "sample_token": token,
                "ego_pose_token": f"pose{index}",
                "calibrated_sensor_token": "calibration",
                "timestamp": index * 1000000,
                "is_key_frame": True,
                "filename": "unused.bin",
                "fileformat": "pcd",
                "width": 0,
                "height": 0,
                "next": "",
                "prev": "",
            }
        )
        tables["instance"].append(
            {
                "token": f"instance{index}",
                "category_token": "car",
                "nbr_annotations": 1,
                "first_annotation_token": f"ann{index}",
                "last_annotation_token": f"ann{index}",
            }
        )
        tables["sample_annotation"].append(
            {
                "token": f"ann{index}",
                "sample_token": token,
                "instance_token": f"instance{index}",
                "attribute_tokens": [],
                "visibility_token": "",
                "translation": [1, 2, 1],
                "size": [2, 4, 2],
                "rotation": [1, 0, 0, 0],
                "num_lidar_pts": 10,
                "num_radar_pts": 0,
                "prev": "",
                "next": "",
            }
        )
        results[token] = (
            []
            if index
            else [
                {
                    "sample_token": token,
                    "translation": [1, 2, 1],
                    "size": [2, 4, 2],
                    "rotation": [1, 0, 0, 0],
                    "velocity": [0, 0],
                    "detection_name": "car",
                    "detection_score": 0.9,
                    "attribute_name": "",
                }
            ]
        )
    dataset = root / "data"
    directory = dataset / "v1.0-mini"
    directory.mkdir(parents=True)
    for name, value in tables.items():
        (directory / f"{name}.json").write_text(json.dumps(value))
    predictions = root / "predictions.json"
    predictions.write_text(json.dumps({"meta": {}, "results": results}))
    return dataset, predictions

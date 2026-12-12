from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_performance_runs_the_packages_recorded_requests(performance: dict[str, Any]) -> None:
    assert "recorded LIBERO requests" in performance["workload"]


def _write_request(fixtures: Path, sample_id: str, value: int) -> None:
    request = fixtures / sample_id / "request"
    request.mkdir(parents=True)
    for index, camera in enumerate(("observation.images.image", "observation.images.image2"), start=1):
        np.save(request / f"{camera}.npy", np.full((256, 256, 3), value + index, np.uint8))
    np.save(request / "state.npy", np.full(8, value, np.float32))
    (request / "instruction.txt").write_text(f"task {value}", encoding="utf-8")
    np.save(fixtures / sample_id / "noise.npy", np.full((50, 32), value, np.float32))


def test_recorded_requests_read_each_fixture_in_its_listed_order(
    load_script: Callable[[str], ModuleType], tmp_path: Path
) -> None:
    fixtures = tmp_path / "fixtures"
    _write_request(fixtures, "s01", 1)
    _write_request(fixtures, "s00", 0)
    (fixtures / "fixtures.json").write_text(json.dumps({"samples": [{"id": "s01"}, {"id": "s00"}]}))

    requests = load_script("performance").recorded_requests(tmp_path)

    assert [request["instruction"] for request in requests] == ["task 1", "task 0"]
    assert [int(image[0, 0, 0]) for image in requests[0]["images"]] == [2, 3]
    assert requests[1]["noise"].shape == (50, 32)


def test_recorded_requests_need_at_least_one(load_script: Callable[[str], ModuleType], tmp_path: Path) -> None:
    (tmp_path / "fixtures").mkdir()
    (tmp_path / "fixtures" / "fixtures.json").write_text(json.dumps({"samples": []}))

    with pytest.raises(SystemExit, match="lists no recorded request"):
        load_script("performance").recorded_requests(tmp_path)

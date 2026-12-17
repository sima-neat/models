from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
from model_registry.model_tests import measured_shortfalls

CONTRACT = {
    "cameras": [{"source_height": 6, "source_width": 10}],
    "state": {"size": 4},
    "actions": {"size": 4, "horizon": 3, "stop": {"lane": 3}},
    "normalization": {
        "state": {"min": [-2.0, -2.0, -1.0, -3.0], "max": [5.0, 3.0, 1.0, 3.0]},
        "action": {"min": [0.0, -0.5, -1.5, 0.0], "max": [3.0, 0.5, 1.5, 1.0]},
    },
}


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_performance_runs_generated_requests(performance: dict[str, Any]) -> None:
    assert "generated flights" in performance["workload"]


def test_generated_flights_take_the_contracts_sizes_and_ranges(load_script: Callable[[str], ModuleType]) -> None:
    script = load_script("performance")

    flights = script.generated_flights(CONTRACT)

    assert [len(flight) for flight in flights] == [script.REQUESTS_PER_FLIGHT] * script.FLIGHTS
    for request in (request for flight in flights for request in flight):
        assert request["frame"].shape == (6, 10, 3) and request["frame"].dtype == np.uint8
        assert request["state"].dtype == np.float32
        assert np.all(request["state"] >= CONTRACT["normalization"]["state"]["min"])
        assert np.all(request["state"] <= CONTRACT["normalization"]["state"]["max"])
        assert request["noise"].shape == (3, 4) and request["noise"].dtype == np.float32


def test_only_later_requests_of_a_flight_carry_one_straight_segment_that_never_stops(
    load_script: Callable[[str], ModuleType],
) -> None:
    flights = load_script("performance").generated_flights(CONTRACT)

    for flight in flights:
        assert flight[0]["history"] is None
        for request in flight[1:]:
            history = request["history"]
            assert history.shape == (3, 4) and history.dtype == np.float32
            assert np.all(history == history[0])
            assert np.all(history[:, 3] == 0.0)


def test_generated_flights_are_the_same_on_every_run(load_script: Callable[[str], ModuleType]) -> None:
    script = load_script("performance")

    first, second = script.generated_flights(CONTRACT), script.generated_flights(CONTRACT)

    for one, other in zip((r for f in first for r in f), (r for f in second for r in f), strict=True):
        assert np.array_equal(one["frame"], other["frame"]) and np.array_equal(one["state"], other["state"])

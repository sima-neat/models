from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

CHUNK = np.arange(350, dtype=np.float32).reshape(50, 7) / 100


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []


def test_accuracy_scores_every_suite(accuracy: dict[str, Any]) -> None:
    metrics = accuracy["datasets"]["libero-lerobot"]["metrics"]

    assert set(metrics) == {"libero_success_rate", "libero_spatial_success_rate", "libero_object_success_rate",
                            "libero_goal_success_rate", "libero_10_success_rate"}


class StandInPolicy:
    """Records each request it gets and answers with `chunk`."""

    def __init__(self, chunk: np.ndarray = CHUNK) -> None:
        self.chunk = chunk
        self.requests = []

    def run(self, request):
        self.requests.append(request)
        return SimpleNamespace(actions=[SimpleNamespace(to_numpy=lambda: self.chunk)])


@pytest.fixture
def script(load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    module = load_script("accuracy")
    # pyneat.ActionRequest is a plain holder of the request's fields.
    monkeypatch.setitem(sys.modules, "pyneat", SimpleNamespace(ActionRequest=SimpleNamespace))
    return module


def _manifest() -> dict[str, Any]:
    tasks = [{"suite": suite, "task": task} for suite in ("libero_spatial", "libero_10") for task in (0, 1)]
    return {"episodes_per_task": 3, "seed_base": 1000, "tasks": tasks}


def test_episodes_list_each_tasks_episodes_in_the_manifests_order(script: ModuleType) -> None:
    episodes = script.episodes(_manifest())

    assert episodes[:4] == [("libero_spatial", 0, 0), ("libero_spatial", 0, 1), ("libero_spatial", 0, 2),
                            ("libero_spatial", 1, 0)]
    assert len(episodes) == 12 and episodes[-1] == ("libero_10", 1, 2)


def test_hello_names_the_manifest_the_drawn_episodes_and_the_checkpoints_settings(script: ModuleType) -> None:
    manifest = json.dumps(_manifest()).encode()

    hello = script.hello([("libero_10", 1, 2)], manifest)

    assert hello == {"benchmark": "libero", "episodes": [["libero_10", 1, 2]], "action_steps": 10,
                     "image_size": [256, 256], "manifest_sha256": hashlib.sha256(manifest).hexdigest()}


def test_request_noise_depends_only_on_the_episodes_seed_and_the_requests_index(script: ModuleType) -> None:
    noise = script.request_noise(1003, 7)

    assert noise.shape == (50, 32) and noise.dtype == np.float32
    np.testing.assert_array_equal(noise, script.request_noise(1003, 7))
    assert not np.array_equal(noise, script.request_noise(1003, 8))
    assert not np.array_equal(noise, script.request_noise(1004, 7))


def test_answer_feeds_the_agent_view_first_the_state_the_instruction_and_the_requests_noise(
    script: ModuleType,
) -> None:
    agent_view, wrist = np.zeros((256, 256, 3), np.uint8), np.ones((256, 256, 3), np.uint8)
    state = np.arange(8, dtype=np.float32)
    request = SimpleNamespace(
        episode={"suite": "libero_goal", "task": 2, "episode": 3, "seed": 1003}, index=4, text="open the drawer",
        arrays={"observation.images.image": agent_view, "observation.images.image2": wrist,
                "observation.state": state},
    )
    policy = StandInPolicy()

    reply = script.answer(policy, request)

    sent = policy.requests[0]
    np.testing.assert_array_equal(sent.images[0], agent_view)
    np.testing.assert_array_equal(sent.images[1], wrist)
    np.testing.assert_array_equal(sent.state[0], state)
    np.testing.assert_array_equal(sent.noise[0], script.request_noise(1003, 4))
    assert sent.instruction == "open the drawer"
    np.testing.assert_array_equal(reply["actions"], CHUNK)


@pytest.mark.parametrize(
    "chunk, error",
    [
        (np.zeros((50, 6), np.float32), r"expected \(50, 7\)"),
        (np.full((50, 7), np.inf, np.float32), "not finite"),
    ],
)
def test_act_rejects_actions_it_cannot_return(script: ModuleType, chunk: np.ndarray, error: str) -> None:
    images = [np.zeros((256, 256, 3), np.uint8)] * 2

    with pytest.raises(ValueError, match=error):
        script.act(StandInPolicy(chunk), images, np.zeros(8, np.float32), "", np.zeros((50, 32), np.float32))


def _record(suite: str, task: int, episode: int, success: bool | None, attempts: int = 1) -> dict[str, Any]:
    return {"suite": suite, "task": task, "episode": episode, "seed": 1000 + episode, "success": success,
            "steps": 100, "requests": 10, "attempts": attempts, "error": None if success is not None else "crashed"}


def test_drawn_records_keep_the_drawn_order(script: ModuleType) -> None:
    records = [_record("libero_10", 0, 1, True), _record("libero_10", 0, 0, False)]

    kept = script.drawn_records([("libero_10", 0, 0), ("libero_10", 0, 1)], records)

    assert [record["episode"] for record in kept] == [0, 1]


@pytest.mark.parametrize(
    "records, error",
    [
        ([_record("libero_10", 0, 0, True)], r"1 of 2 episodes have no result: \('libero_10', 0, 1\): no record"),
        ([_record("libero_10", 0, 0, True), _record("libero_10", 0, 1, None, attempts=2)], "crashed"),
    ],
)
def test_drawn_records_fail_a_run_with_an_episode_without_result(script: ModuleType, records, error) -> None:
    with pytest.raises(SystemExit, match=error):
        script.drawn_records([("libero_10", 0, 0), ("libero_10", 0, 1)], records)


def test_write_report_writes_the_report_and_the_records_and_returns_both_for_the_host(
    script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "pyneat", SimpleNamespace(__version__="0.0.0", build_info=dict))
    records = [_record("libero_10", 0, 0, True), _record("libero_10", 0, 1, False)]
    run = SimpleNamespace(records=records, devkit={"requests": 20},
                          host={"host": "lerobot_libero", "copies": 4, "versions": {"lerobot": "0.7.0"}})

    files = script.write_report(run, [("libero_10", 0, 1), ("libero_10", 0, 0)], 400, tmp_path, 0.0)

    assert sorted(files) == ["episodes.jsonl", "model-report.json"]
    assert files == {name: (tmp_path / name).read_bytes() for name in files}
    assert [json.loads(line)["episode"] for line in files["episodes.jsonl"].splitlines()] == [1, 0]
    dataset = json.loads(files["model-report.json"])["datasets"]["libero-lerobot"]
    assert dataset["metrics"]["libero_success_rate"] == 0.5
    assert (dataset["evaluated_samples"], dataset["available_samples"]) == (2, 400)
    assert dataset["details"]["simulator_host"] == {"host": "lerobot_libero", "copies": 4,
                                                    "versions": {"lerobot": "0.7.0"}}


def test_success_rates_score_all_episodes_and_each_suite_present(script: ModuleType) -> None:
    records = [_record("libero_spatial", 0, 0, True), _record("libero_spatial", 0, 1, True),
               _record("libero_10", 0, 0, False), _record("libero_10", 0, 1, True)]

    metrics = script.success_rates(records)

    assert metrics == {"libero_success_rate": 0.75, "libero_spatial_success_rate": 1.0, "libero_10_success_rate": 0.5}


def test_fed_images_turn_the_images_back_or_swap_the_cameras(script: ModuleType) -> None:
    agent_view = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    wrist = agent_view + 100

    assert script.fed_images([agent_view, wrist], "as_run") == [agent_view, wrist]
    np.testing.assert_array_equal(script.fed_images([agent_view, wrist], "images_not_turned")[0],
                                  agent_view[::-1, ::-1])
    assert script.fed_images([agent_view, wrist], "cameras_swapped") == [wrist, agent_view]


def test_feeding_proof_scores_each_feed_against_the_saved_fp32_actions(script: ModuleType, tmp_path: Path) -> None:
    images = {"observation.images.image": np.zeros((4, 4, 3), np.uint8),
              "observation.images.image2": np.ones((4, 4, 3), np.uint8)}
    np.savez(tmp_path / "000000.npz", **images, **{"observation.state": np.zeros(8, np.float32)}, text="lift it",
             noise=np.zeros((50, 32), np.float32), actions=CHUNK)

    cosines = script.feeding_proof(StandInPolicy(), tmp_path)

    assert set(cosines) == {"as_run", "images_not_turned", "cameras_swapped"}
    assert cosines["as_run"] == {"median": 1.0, "mean": 1.0, "min": 1.0, "share_at_least_0.999": 1.0}


def test_feeding_proof_needs_saved_requests(script: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="holds no saved requests"):
        script.feeding_proof(StandInPolicy(), tmp_path)

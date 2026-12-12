"""Tests for the simulator host's broker and the LIBERO host, with stand-in simulator copies and a stand-in DevKit;
the parts that need LeRobot or PyTorch skip where they are not installed."""

from __future__ import annotations

import hashlib
import json
import re
import socket
import threading

import numpy as np
import pytest
from model_inputs import closed_loop
from simulator_hosts import broker
from simulator_hosts.lerobot_libero import manifest as libero_manifest
from simulator_hosts.lerobot_libero import serve, simulation

TOKEN = "run-token"
EPISODES = [{"suite": "libero_goal", "task": task, "episode": episode, "seed": 1000 + episode}
            for task in (0, 1) for episode in (0, 1, 2)]


def _plan(hello):
    if hello.get("benchmark") != "stand-in":
        raise broker.Rejected("benchmark must be stand-in")
    return broker.Plan(units=[EPISODES[:3], EPISODES[3:]], settings={"action_steps": 2})


def _stand_in_unit(failures=None):
    """A simulator copy's unit runner: three policy calls per episode; `failures` counts episodes that raise."""
    failures = failures if failures is not None else {}

    def run_unit(episodes, settings, client):
        for episode in episodes:
            record = {name: episode[name] for name in ("suite", "task", "episode", "seed")}
            try:
                if failures.get(episode["episode"], 0) > 0:
                    failures[episode["episode"]] -= 1
                    raise RuntimeError("simulator crashed")
                for index in range(3):
                    client.ask(episode, index, "put the bowl on the plate",
                               {"observation.state": np.full(8, episode["episode"], np.float32)})
                record.update(success=episode["episode"] % 2 == 0, steps=30, requests=3, simulator_seconds=0.3)
            except RuntimeError as error:
                record.update(success=None, steps=None, requests=0, error=str(error))
            client.record(record)

    return run_unit


def _start(tmp_path, copies, run_unit, **waits):
    devkit_listener = socket.create_server(("127.0.0.1", 0))
    copy_listener = socket.create_server(("127.0.0.1", 0))
    host = broker.Broker(TOKEN, _plan, {"copies": copies}, tmp_path / "host", **waits)
    host.copy_port = copy_listener.getsockname()[1]
    threading.Thread(target=host.serve_devkit, args=(devkit_listener,), daemon=True).start()
    threading.Thread(target=host.serve_copies, args=(copy_listener,), daemon=True).start()
    for _ in range(copies):
        threading.Thread(target=broker.run_copy, args=(copy_listener.getsockname()[1], run_unit), daemon=True).start()
    return host, devkit_listener.getsockname()[:2]


def _devkit(address, results, token=TOKEN, benchmark="stand-in", policy=None):
    """A stand-in DevKit: answers each request with 50 rows that hold the state's first value."""

    def answer(request):
        return {"actions": np.full((50, 7), request.arrays["observation.state"][0], np.float32)}

    def run():
        try:
            results["run"] = closed_loop.answer_requests(address, token, {"benchmark": benchmark}, policy or answer)
        except SystemExit as error:
            results["exit"] = str(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


def test_forwarder_executes_the_first_action_steps_rows_of_each_chunk():
    chunks = [np.arange(50 * 7, dtype=np.float32).reshape(50, 7) + 1000 * call for call in range(3)]
    asked = []

    def ask(index, arrays, text):
        asked.append((index, text))
        return {"actions": chunks[index]}

    forwarder = simulation.Forwarder(ask, action_steps=10, action_size=7)

    executed = [forwarder.next_action({}, "open the drawer") for _ in range(25)]

    assert asked == [(0, "open the drawer"), (1, "open the drawer"), (2, "open the drawer")]
    np.testing.assert_array_equal(np.stack(executed[:10]), chunks[0][:10])
    np.testing.assert_array_equal(np.stack(executed[10:20]), chunks[1][:10])
    np.testing.assert_array_equal(np.stack(executed[20:]), chunks[2][:5])
    assert forwarder.requests == 3


@pytest.mark.parametrize(
    "actions, error",
    [
        (np.zeros((9, 7), np.float32), "at least 10 rows of 7"),
        (np.zeros((50, 8), np.float32), "at least 10 rows of 7"),
        (np.full((50, 7), np.nan, np.float32), "not finite"),
    ],
)
def test_forwarder_rejects_a_chunk_it_cannot_execute(actions, error):
    forwarder = simulation.Forwarder(lambda *_: {"actions": actions}, action_steps=10, action_size=7)

    with pytest.raises(ValueError, match=error):
        forwarder.next_action({}, "")


def test_broker_runs_every_drawn_episode_and_returns_the_records_and_evidence(tmp_path, capfd):
    host, address = _start(tmp_path, copies=2, run_unit=_stand_in_unit())
    results = {}
    devkit = _devkit(address, results)

    code = host.run()
    devkit.join(10)

    assert code == broker.EXIT_OK
    records = results["run"].records
    assert [(record["task"], record["episode"]) for record in records] == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1),
                                                                         (1, 2)]
    assert [record["success"] for record in records] == [True, False, True, True, False, True]
    assert set(records[0]) == set(broker.RECORD_FIELDS) and records[0]["attempts"] == 1
    assert results["run"].devkit["requests"] == 18
    summary = json.loads((tmp_path / "host" / "summary.json").read_text())
    assert (summary["copies"], summary["requests"], summary["successes"], summary["errored"]) == (2, 18, 4, 0)
    assert summary["simulator_ms_per_step"]["p50"] == 10.0
    assert set(summary["per_request"][0]) == {"episode", "index", "waited_ms", "round_trip_ms", "devkit_ms",
                                              "queue_and_network_ms"}
    assert len((tmp_path / "host" / "episodes.jsonl").read_text().splitlines()) == 6
    # Neither end logs or reports the other's address: a run's log and report may be public.
    logged = "".join(capfd.readouterr())
    assert "ready" in logged and "accepted" in logged
    for text in (logged, json.dumps(summary), json.dumps(results["run"].host)):
        assert address[0] not in text and f":{address[1]}" not in text


def test_broker_runs_an_errored_episode_once_more_from_its_start(tmp_path):
    host, address = _start(tmp_path, copies=1, run_unit=_stand_in_unit(failures={1: 1}))
    results = {}
    devkit = _devkit(address, results)

    code = host.run()
    devkit.join(10)

    assert code == broker.EXIT_OK
    episode_1 = [record for record in results["run"].records if (record["task"], record["episode"]) == (0, 1)]
    assert episode_1 == [{**episode_1[0], "attempts": 2, "error": None}]


def test_broker_records_an_episode_that_fails_twice_and_exits_with_episode_errors(tmp_path):
    host, address = _start(tmp_path, copies=1, run_unit=_stand_in_unit(failures={2: 2}))
    results = {}
    devkit = _devkit(address, results)

    code = host.run()
    devkit.join(10)

    assert code == broker.EXIT_EPISODES
    failed = [record for record in results["run"].records if record["error"]]
    assert [(record["task"], record["episode"], record["attempts"]) for record in failed] == [(0, 2, 2)]


def test_broker_turns_a_devkit_error_into_an_errored_episode(tmp_path):
    failed = []

    def policy(request):
        if (request.episode["task"], request.episode["episode"]) == (1, 0) and not failed:
            failed.append(request.id)
            raise RuntimeError("model timed out")
        return {"actions": np.zeros((50, 7), np.float32)}

    host, address = _start(tmp_path, copies=1, run_unit=_stand_in_unit())
    results = {}
    devkit = _devkit(address, results, policy=policy)

    code = host.run()
    devkit.join(10)

    assert code == broker.EXIT_OK
    assert [record["attempts"] for record in results["run"].records] == [1, 1, 1, 2, 1, 1]


def test_broker_gives_an_exited_copys_episodes_to_another_copy(tmp_path):
    dying_copy_has_a_unit = threading.Event()
    stand_in = _stand_in_unit()

    def dying_unit(episodes, settings, client):
        dying_copy_has_a_unit.set()
        client.connection.close()  # the copy dies before its first episode ends
        raise SystemExit

    def waiting_unit(episodes, settings, client):
        dying_copy_has_a_unit.wait(10)  # so that each copy takes one of the two units
        stand_in(episodes, settings, client)

    host, address = _start(tmp_path, copies=0, run_unit=None)
    port = host.copy_port
    results = {}
    devkit = _devkit(address, results)
    threading.Thread(target=broker.run_copy, args=(port, waiting_unit), daemon=True).start()
    threading.Thread(target=lambda: _quietly(broker.run_copy, port, dying_unit), daemon=True).start()

    code = host.run()
    devkit.join(10)

    assert code == broker.EXIT_OK
    assert sorted(record["attempts"] for record in results["run"].records) == [1, 1, 1, 2, 2, 2]


@pytest.mark.parametrize(
    "token, benchmark, reason",
    [("other", "stand-in", "the token does not match"), (TOKEN, "libero", "benchmark must be stand-in")],
)
def test_broker_rejects_a_hello_with_its_reason(tmp_path, token, benchmark, reason):
    host, address = _start(tmp_path, copies=0, run_unit=None)
    results = {}

    _devkit(address, results, token=token, benchmark=benchmark).join(10)

    assert reason in results["exit"]


def test_broker_rejects_a_second_run_while_one_is_in_progress(tmp_path):
    host, address = _start(tmp_path, copies=0, run_unit=None)
    first, second = {}, {}
    _devkit(address, first).join(0.5)

    _devkit(address, second).join(10)

    assert "serving another run" in second["exit"]


def test_broker_exits_when_no_devkit_comes(tmp_path):
    host, _ = _start(tmp_path, copies=0, run_unit=None, first_wait_s=0.5)

    code = host.run()

    assert code == broker.EXIT_DEVKIT
    assert json.loads((tmp_path / "host" / "summary.json").read_text())["failure"].startswith("no DevKit")


def _manifest():
    tasks = [{"suite": suite, "task": task, "name": f"{suite}_{task}", "instruction": "pick it up", "max_steps": steps,
              "bddl_sha256": "0" * 64, "init_states_sha256": "1" * 64}
             for suite, steps in (("libero_spatial", 280), ("libero_10", 520)) for task in (0, 1)]
    return {"benchmark": "libero", "protocol": "lerobot", "lerobot": "0.7.0", "episodes_per_task": 10,
            "seed_base": 1000, "image_size": [256, 256], "assets_sha256": "2" * 64, "tasks": tasks}


def _hello(**changes):
    sha256 = hashlib.sha256(libero_manifest.manifest_bytes(_manifest())).hexdigest()
    hello = {"benchmark": "libero", "manifest_sha256": sha256, "action_steps": 10, "image_size": [256, 256],
             "episodes": [["libero_spatial", 0, 3], ["libero_10", 1, 9], ["libero_spatial", 0, 4]]}
    return {**hello, **changes}


def test_check_hello_groups_each_tasks_episodes_with_the_longest_suite_first():
    plan = serve.check_hello(_manifest(), _hello())

    assert plan.units == [
        [{"suite": "libero_10", "task": 1, "episode": 9, "seed": 1009}],
        [{"suite": "libero_spatial", "task": 0, "episode": 3, "seed": 1003},
         {"suite": "libero_spatial", "task": 0, "episode": 4, "seed": 1004}],
    ]
    assert plan.settings == {"action_steps": 10, "image_size": [256, 256]}


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"benchmark": "robocasa"}, "this host runs libero"),
        ({"manifest_sha256": "f" * 64}, "differs from this host's"),
        ({"action_steps": 0}, "action_steps 0"),
        ({"action_steps": True}, "action_steps True"),
        ({"image_size": [360, 360]}, "renders the cameras at [256, 256]"),
        ({"episodes": []}, "episodes must be distinct"),
        ({"episodes": [["libero_spatial", 0, 10]]}, "unknown: [('libero_spatial', 0, 10)]"),
        ({"episodes": [["libero_spatial", 0, 1], ["libero_spatial", 0, 1]]}, "episodes must be distinct"),
    ],
)
def test_check_hello_rejects_what_the_host_cannot_run(changes, reason):
    with pytest.raises(broker.Rejected, match=re.escape(reason)):
        serve.check_hello(_manifest(), _hello(**changes))


def test_manifest_episodes_list_every_task_episode_with_its_seed_in_order():
    episodes = libero_manifest.episodes(_manifest())

    assert len(episodes) == 40
    assert episodes[0] == {"suite": "libero_spatial", "task": 0, "episode": 0, "seed": 1000, "max_steps": 280}
    assert episodes[-1] == {"suite": "libero_10", "task": 1, "episode": 9, "seed": 1009, "max_steps": 520}


def test_check_hello_takes_the_render_size_from_the_manifest():
    hello = _hello()
    del hello["image_size"]

    assert serve.check_hello(_manifest(), hello).settings["image_size"] == [256, 256]


def test_assets_digest_covers_each_files_name_and_bytes(tmp_path):
    (tmp_path / "scenes").mkdir()
    (tmp_path / "scenes" / "table.xml").write_text("<mujoco/>")
    (tmp_path / "bowl.stl").write_bytes(b"solid")
    digest = libero_manifest.assets_digest(tmp_path)

    (tmp_path / "bowl.stl").write_bytes(b"solid!")
    changed = libero_manifest.assets_digest(tmp_path)
    (tmp_path / "bowl.stl").write_bytes(b"solid")
    (tmp_path / "bowl.stl").rename(tmp_path / "cup.stl")

    assert len({digest, changed, libero_manifest.assets_digest(tmp_path)}) == 3


def test_manifest_bytes_do_not_depend_on_key_order():
    manifest = _manifest()

    reordered = dict(reversed(list(manifest.items())))

    assert libero_manifest.manifest_bytes(reordered) == libero_manifest.manifest_bytes(manifest)


def test_constraints_pin_every_package_once_with_an_exact_version():
    pins = serve._pins(serve.CONSTRAINTS.read_text())

    assert {"lerobot", "hf-libero", "mujoco", "robosuite", "torch"} <= set(pins)
    assert all(version and "*" not in version for version in pins.values())


def test_installed_mismatches_name_each_package_that_differs_and_ignore_a_local_label():
    installed = {"torch": "2.15.0+cpu", "mujoco": "3.3.6", "thop": "0.1.1-2209072238"}

    mismatches = serve.installed_mismatches(
        {"torch": "2.15.0", "mujoco": "3.3.7", "lerobot": "0.7.0", "thop": "0.1.1.post2209072238"}, installed.get
    )

    assert mismatches == ["mujoco: installed 3.3.6, pinned 3.3.7", "lerobot: installed nothing, pinned 0.7.0"]


def test_physical_cores_counts_at_least_one():
    assert serve.physical_cores() >= 1


def test_success_and_steps_follows_lerobot_evals_rule():
    torch = pytest.importorskip("torch")
    done = torch.tensor([[False, False, True, True, True]])
    success_after_done = torch.tensor([[False, False, False, False, True]])
    success_at_done = torch.tensor([[False, False, True, False, False]])

    assert simulation.success_and_steps(done, success_at_done) == (True, 3)
    assert simulation.success_and_steps(done, success_after_done) == (False, 3)


def test_observation_arrays_give_back_the_cameras_uint8_pixels():
    torch = pytest.importorskip("torch")
    pixels = np.random.default_rng(0).integers(0, 256, (2, 4, 3), dtype=np.uint8)
    image = torch.from_numpy(pixels).permute(2, 0, 1)[None].float() / 255.0
    observation = {"observation.images.image": image, "observation.images.image2": image.flip(-1),
                   "observation.state": torch.arange(8.0)[None], "task": ["open the drawer"]}

    arrays, text = simulation.observation_arrays(observation)

    np.testing.assert_array_equal(arrays["observation.images.image"], pixels)
    np.testing.assert_array_equal(arrays["observation.images.image2"], pixels[:, ::-1])
    assert arrays["observation.state"].dtype == np.float32 and text == "open the drawer"


def _quietly(function, *args):
    try:
        function(*args)
    except (SystemExit, OSError):
        pass

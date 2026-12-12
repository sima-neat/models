"""Tests for the simulator host's broker and the LIBERO hosts, with stand-in simulator copies and a stand-in DevKit;
the parts that need LeRobot, PyTorch or Isaac-GR00T skip where they are not installed."""

from __future__ import annotations

import hashlib
import json
import re
import socket
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from model_inputs import closed_loop
from simulator_hosts import broker
from simulator_hosts.gr00t_libero import manifest as gr00t_manifest
from simulator_hosts.gr00t_libero import serve as gr00t_serve
from simulator_hosts.gr00t_libero import shim as gr00t_shim
from simulator_hosts.gr00t_libero import simulation as gr00t_simulation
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


def _start(tmp_path, copies, run_unit, plan=_plan, **waits):
    devkit_listener = socket.create_server(("127.0.0.1", 0))
    copy_listener = socket.create_server(("127.0.0.1", 0))
    host = broker.Broker(TOKEN, plan, {"copies": copies}, tmp_path / "host", **waits)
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
    # Only the episode the copy was running is charged; its unit's other episodes run once, elsewhere.
    assert sorted(record["attempts"] for record in results["run"].records) == [1, 1, 1, 1, 1, 2]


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
    _devkit(address, first)
    assert _wait_for(lambda: host.sessions)  # the first run is accepted

    _devkit(address, second).join(10)

    assert "serving another run" in second.get("exit", "")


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
    assert plan.episode_limit_s == 520 * serve.SLOW_STEP_S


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
        ({"episodes": [[["libero_spatial"], 0, 1]]}, "episodes must be a list of [suite, task, episode]"),
        ({"episodes": [3]}, "episodes must be a list of [suite, task, episode]"),
        ({"episodes": [["libero_spatial", 0.0, 1]]}, "episodes must be a list of [suite, task, episode]"),
        ({"episodes": "libero_spatial"}, "episodes must be a list of [suite, task, episode]"),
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


def test_an_installed_host_keeps_the_files_beside_its_code():
    tomllib = pytest.importorskip("tomllib")
    root = Path(__file__).resolve().parents[1]
    package_data = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]
    beside = {path.relative_to(root / "tools" / "simulator_hosts").as_posix()
              for path in (root / "tools" / "simulator_hosts").rglob("*")
              if path.is_file() and path.suffix not in (".py", ".pyc")}

    assert set(package_data["simulator_hosts"]) == beside


@pytest.mark.parametrize(
    "imported, mismatches",
    [("5.1.0", []), ("4.13.0", ["cv2: imports 4.13.0, pinned opencv-python 5.1.0"]),
     (None, ["cv2: imports nothing, pinned opencv-python 5.1.0"])],
)
def test_cv2_mismatch_checks_the_module_both_opencv_pins_install(imported, mismatches):
    pins = {"opencv-python": "5.1.0.95", "opencv-python-headless": "4.13.0.92"}

    assert serve.cv2_mismatch(pins, imported) == mismatches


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


# ---------------------------------------------------------------------- failure paths


def _wait_for(condition, timeout_s=10.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


def _closed(connection):
    try:
        return connection.recv(1) == b""
    except ConnectionResetError:
        return True


def _raw_devkit(address, session="raw-session", resume=False):
    """A DevKit connection driven frame by frame: the hello is sent and the accept read."""
    connection = socket.create_connection(address)
    closed_loop.send_frame(connection, {"op": "hello", "benchmark": "stand-in", "protocol": closed_loop.PROTOCOL,
                                        "token": TOKEN, "session": session, "resume": resume})
    accepted, _ = closed_loop.receive_frame(connection)
    assert accepted["op"] == "accept"
    return connection


def _reply(connection, request_id):
    closed_loop.send_frame(connection, {"op": "reply", "id": request_id, "ms": 1.0},
                           {"actions": np.zeros((50, 7), np.float32)})


def _answer_until_done(connection):
    while True:
        header, _ = closed_loop.receive_frame(connection)
        if header["op"] == "done":
            closed_loop.send_frame(connection, {"op": "bye"})
            return header["records"]
        _reply(connection, header["id"])


def test_broker_sends_unanswered_requests_again_and_ignores_a_stale_answer_after_a_resume(tmp_path):
    host, address = _start(tmp_path, copies=1, run_unit=_stand_in_unit())
    first = _raw_devkit(address)
    request, _ = closed_loop.receive_frame(first)
    _reply(first, request["id"])
    unanswered, _ = closed_loop.receive_frame(first)
    first.close()  # the connection drops with a request unanswered
    records = {}

    def resume():
        second = _raw_devkit(address, resume=True)
        _reply(second, request["id"])  # a duplicate of an answer the host already has
        again, _ = closed_loop.receive_frame(second)
        records["sent_again"] = again["id"]
        _reply(second, again["id"])
        records["done"] = _answer_until_done(second)

    devkit = threading.Thread(target=resume, daemon=True)
    devkit.start()
    code = host.run()
    devkit.join(10)

    assert code == broker.EXIT_OK
    assert records["sent_again"] == unanswered["id"] and len(records["done"]) == 6
    assert [session["resume"] for session in host.sessions] == [False, True]


def test_broker_fails_the_run_when_the_devkit_does_not_come_back(tmp_path):
    host, address = _start(tmp_path, copies=1, run_unit=_stand_in_unit(), rejoin_wait_s=0.3)
    connection = _raw_devkit(address)
    closed_loop.receive_frame(connection)
    connection.close()

    assert host.run() == broker.EXIT_DEVKIT
    assert "did not come back within" in json.loads((tmp_path / "host" / "summary.json").read_text())["failure"]


def test_broker_fails_the_run_when_the_devkit_does_not_answer(tmp_path):
    host, address = _start(tmp_path, copies=1, run_unit=_stand_in_unit(), reply_wait_s=0.3)
    connection = _raw_devkit(address)
    closed_loop.receive_frame(connection)  # and never answer

    assert host.run() == broker.EXIT_DEVKIT
    assert "no DevKit answer to request 0" in json.loads((tmp_path / "host" / "summary.json").read_text())["failure"]
    connection.close()


def _dying_unit(episodes, settings, client):
    client.connection.close()  # the copy dies inside its unit
    raise SystemExit


def test_broker_fails_the_run_when_every_copy_exited(tmp_path):
    host, address = _start(tmp_path, copies=0, run_unit=None)
    results = {}
    devkit = _devkit(address, results)
    threading.Thread(target=lambda: _quietly(broker.run_copy, host.copy_port, _dying_unit), daemon=True).start()

    code = host.run()

    assert code == broker.EXIT_EPISODES and devkit.is_alive()  # the DevKit learns it when the host process exits
    assert "every simulator copy exited" in json.loads((tmp_path / "host" / "summary.json").read_text())["failure"]


def test_broker_keeps_an_idle_copy_for_an_episode_that_errors_at_the_end_of_the_run(tmp_path):
    first_unit_done = threading.Event()
    stand_in = _stand_in_unit()

    def finishing_unit(episodes, settings, client):
        stand_in(episodes, settings, client)
        first_unit_done.set()

    def last_unit(episodes, settings, client):
        first_unit_done.wait(10)  # the other copy is idle: the queue is empty when this one dies
        _dying_unit(episodes, settings, client)

    host, address = _start(tmp_path, copies=0, run_unit=None)
    results = {}
    devkit = _devkit(address, results)
    threading.Thread(target=lambda: _quietly(broker.run_copy, host.copy_port, last_unit), daemon=True).start()
    assert _wait_for(lambda: any(state["unit"] for state in list(host.copies.values())))
    threading.Thread(target=broker.run_copy, args=(host.copy_port, finishing_unit), daemon=True).start()

    code = host.run()
    devkit.join(10)

    assert code == broker.EXIT_OK
    assert sorted(record["attempts"] for record in results["run"].records) == [1, 1, 1, 1, 1, 2]


def test_broker_gives_a_hung_episode_to_another_copy_after_the_episode_limit(tmp_path):
    hung = threading.Event()
    stand_in = _stand_in_unit()

    def hanging_unit(episodes, settings, client):
        if not hung.is_set():
            hung.set()
            time.sleep(30)  # inside the simulator, without a word to the broker
        stand_in(episodes, settings, client)

    def limited_plan(hello):
        return broker.Plan(units=[EPISODES[:3], EPISODES[3:]], settings={"action_steps": 2}, episode_limit_s=0.5)

    host, address = _start(tmp_path, copies=0, run_unit=None, plan=limited_plan)
    results = {}
    devkit = _devkit(address, results)
    threading.Thread(target=lambda: _quietly(broker.run_copy, host.copy_port, hanging_unit), daemon=True).start()
    assert _wait_for(hung.is_set)
    threading.Thread(target=broker.run_copy, args=(host.copy_port, stand_in), daemon=True).start()

    code = host.run()
    devkit.join(10)

    assert code == broker.EXIT_OK
    retried = [record for record in results["run"].records if record["attempts"] == 2]
    assert len(retried) == 1 and len(results["run"].records) == 6


def test_broker_resumes_while_a_send_is_blocked_on_a_dead_path(tmp_path):
    def large_request_unit(episodes, settings, client):
        for episode in episodes:
            client.ask(episode, 0, "lift it", {"observation.state": np.zeros(8 << 20, np.float32)})  # 32 MiB
            client.record({**episode, "success": True, "steps": 1, "requests": 1})

    host, address = _start(tmp_path, copies=1, run_unit=large_request_unit)
    silent = _raw_devkit(address)  # reads nothing more: the host's send fills the buffers and blocks
    assert _wait_for(lambda: host.pending and host.pending[0].sent_at)
    records = {}

    def resume():
        records["done"] = _answer_until_done(_raw_devkit(address, resume=True))

    devkit = threading.Thread(target=resume, daemon=True)
    devkit.start()
    code = host.run()
    devkit.join(10)
    silent.close()

    assert code == broker.EXIT_OK and len(records["done"]) == 6


def test_broker_refuses_a_hello_with_arrays_and_a_connection_that_stays_silent(tmp_path, monkeypatch):
    monkeypatch.setattr(broker, "HANDSHAKE_TIMEOUT_S", 0.3)
    host, address = _start(tmp_path, copies=0, run_unit=None)
    with_arrays = socket.create_connection(address)
    closed_loop.send_frame(with_arrays, {"op": "hello", "token": TOKEN}, {"x": np.zeros(4, np.uint8)})
    silent = socket.create_connection(address)
    silent.settimeout(5)
    with_arrays.settimeout(5)

    assert _closed(with_arrays) and _closed(silent)  # without an answer
    assert host.session is None


def test_broker_closes_connections_beyond_its_handshake_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(broker, "MAX_HANDSHAKES", 2)
    host, address = _start(tmp_path, copies=0, run_unit=None)
    waiting = [socket.create_connection(address) for _ in range(2)]
    assert _wait_for(lambda: host.handshakes._value == 0)
    extra = socket.create_connection(address)
    extra.settimeout(5)

    assert _closed(extra)
    for connection in waiting:
        connection.close()


def test_broker_rejects_a_malformed_hello_with_a_reason(tmp_path):
    def fragile_plan(hello):
        return broker.Plan(units=[[{"suite": key[0]} for key in hello["episodes"]]], settings={})

    host, address = _start(tmp_path, copies=0, run_unit=None, plan=fragile_plan)
    results = {}

    _devkit(address, results).join(10)  # its hello has no episodes

    assert "malformed hello: KeyError" in results.get("exit", "")


# ---------------------------------------------------------------------- the Isaac-GR00T LIBERO host


def _gr00t_observation(batch=1, steps=1):
    """A nested observation as NVIDIA's Gr00tSimPolicyWrapper hands its policy, with distinct values per key."""
    rng = np.random.default_rng(0)
    video = {name: rng.integers(0, 256, (batch, steps, 4, 4, 3), dtype=np.uint8) for name in gr00t_shim.CAMERAS}
    state = {name: np.full((batch, steps, size), index, np.float32)
             for index, (name, size) in enumerate(gr00t_shim.STATES.items())}
    language = {gr00t_shim.INSTRUCTION: [["put the bowl on the plate"]] * batch}
    return {"video": video, "state": state, "language": language}


def test_gr00t_request_arrays_keep_nvidias_names_without_the_batch_and_time_axes():
    observation = _gr00t_observation()

    arrays, text = gr00t_shim.request_arrays(observation)

    assert text == "put the bowl on the plate"
    assert list(arrays) == ["video.image", "video.wrist_image", "state.x", "state.y", "state.z", "state.roll",
                            "state.pitch", "state.yaw", "state.gripper"]
    np.testing.assert_array_equal(arrays["video.image"], observation["video"]["image"][0, 0])
    np.testing.assert_array_equal(arrays["video.wrist_image"], observation["video"]["wrist_image"][0, 0])
    assert [float(arrays[f"state.{name}"][0]) for name in ("x", "yaw")] == [0.0, 5.0]
    assert arrays["state.gripper"].shape == (2,) and arrays["state.yaw"].dtype == np.float32


def _changed(change):
    observation = _gr00t_observation()
    change(observation)
    return observation


@pytest.mark.parametrize(
    "observation, error",
    [
        (_gr00t_observation(batch=2), "image has shape (2, 1, 4, 4, 3): expected a batch of 1 with 1 time step"),
        (_gr00t_observation(steps=2), "image has shape (1, 2, 4, 4, 3): expected a batch of 1"),
        (_changed(lambda o: o["video"].pop("wrist_image")), "the observation has no 'wrist_image'"),
        (_changed(lambda o: o["video"].update(image=o["video"]["image"].astype(np.float32))),
         "video.image is float32 (1, 1, 4, 4, 3): expected uint8"),
        (_changed(lambda o: o["state"].update(gripper=np.zeros((1, 1, 1), np.float32))),
         "state.gripper has shape (1, 1, 1): expected (1, 1, 2)"),
        (_changed(lambda o: o["language"].update({gr00t_shim.INSTRUCTION: [["lift", "it"]]})),
         "expected one instruction of one step"),
    ],
)
def test_gr00t_request_arrays_reject_what_one_request_cannot_carry(observation, error):
    with pytest.raises(ValueError, match=re.escape(error)):
        gr00t_shim.request_arrays(observation)


def test_gr00t_action_chunk_splits_the_first_16_rows_into_nvidias_action_keys():
    actions = np.arange(18 * 7, dtype=np.float32).reshape(18, 7)

    chunk = gr00t_shim.action_chunk(actions)

    assert list(chunk) == ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]
    assert all(value.shape == (1, 16, 1) and value.dtype == np.float32 for value in chunk.values())
    np.testing.assert_array_equal(chunk["x"][0, :, 0], actions[:16, 0])
    np.testing.assert_array_equal(chunk["gripper"][0, :, 0], actions[:16, 6])


@pytest.mark.parametrize(
    "actions, error",
    [
        (np.zeros((15, 7), np.float32), "at least 16 rows of 7"),
        (np.zeros((16, 8), np.float32), "at least 16 rows of 7"),
        (np.zeros(16 * 7, np.float32), "at least 16 rows of 7"),
        (np.full((16, 7), np.inf, np.float32), "not finite"),
    ],
)
def test_gr00t_action_chunk_rejects_a_chunk_the_client_cannot_execute(actions, error):
    with pytest.raises(ValueError, match=error):
        gr00t_shim.action_chunk(actions)


def _forwarding_shim(asked, wait=None, **options):
    def ask(episode, index, text, arrays):
        asked.append((episode["episode"], index, text, sorted(arrays)))
        if wait is not None:
            wait.wait(10)
        return {"actions": np.zeros((16, 7), np.float32)}

    return gr00t_shim.Shim(ask, **options)


def test_gr00t_shim_numbers_each_episodes_requests_from_zero():
    asked = []
    shim = _forwarding_shim(asked)
    arrays, text = gr00t_shim.request_arrays(_gr00t_observation())

    shim.begin({"suite": "libero_spatial", "task": 0, "episode": 3, "seed": 1003})
    first = [shim.forward(arrays, text) for _ in range(2)]
    requests, _ = shim.end()
    shim.begin({"suite": "libero_spatial", "task": 0, "episode": 4, "seed": 1004})
    shim.forward(arrays, text)

    assert requests == 2 and set(first[0]) == set(gr00t_shim.ACTIONS)
    assert [entry[:3] for entry in asked] == [(3, 0, text), (3, 1, text), (4, 0, text)]
    assert asked[0][3] == sorted(arrays)


def test_gr00t_shim_refuses_a_policy_call_outside_an_episode():
    shim = _forwarding_shim([])

    with pytest.raises(RuntimeError, match="outside an episode"):
        shim.forward(*gr00t_shim.request_arrays(_gr00t_observation()))


def _waiting_signal(shim):
    """An event set when the shim starts waiting for an answer, as end() and begin() do."""
    waiting = threading.Event()
    wait_for = shim.state.wait_for

    def signalling(*arguments, **options):
        waiting.set()
        return wait_for(*arguments, **options)

    shim.state.wait_for = signalling
    return waiting


def test_gr00t_shim_ends_an_episode_only_after_its_forward_has_an_answer():
    """NVIDIA's client gives up on a request after 15 s; the copy then waits for the DevKit's answer before it
    records the episode and starts the next, so no answer reaches the wrong episode."""
    answer = threading.Event()
    shim = _forwarding_shim([], wait=answer)
    waiting = _waiting_signal(shim)
    shim.begin({"suite": "libero_spatial", "task": 0, "episode": 0, "seed": 1000})
    waiting.clear()
    threading.Thread(target=shim.forward, args=gr00t_shim.request_arrays(_gr00t_observation()), daemon=True).start()
    assert _wait_for(lambda: shim.forwarding)
    ended = []
    ending = threading.Thread(target=lambda: ended.append(shim.end()), daemon=True)

    ending.start()
    assert waiting.wait(10)
    unanswered = not ended
    answer.set()
    ending.join(10)

    assert unanswered and ended[0][0] == 1


def test_gr00t_shim_claims_a_call_before_nvidias_wrapper_runs_so_a_given_up_call_keeps_its_episode():
    """NVIDIA's client gives up on a call the server has received but not yet forwarded: the claim made when the
    call arrived holds the episode open, the late answer goes nowhere, and the next episode starts at index 0
    with its own observation."""
    asked, checked = [], threading.Event()
    shim = _forwarding_shim(asked)
    waiting = _waiting_signal(shim)
    observation = _gr00t_observation()

    class Wrapper:  # NVIDIA's wrapper, still checking the observation when the client gives up
        def get_action(self, observation, options=None):
            checked.wait(10)
            return shim.forward(*gr00t_shim.request_arrays(observation)), {}

    served = gr00t_shim.claiming(shim, Wrapper())
    shim.begin({"suite": "libero_spatial", "task": 0, "episode": 0, "seed": 1000})
    late = []
    threading.Thread(target=lambda: late.append(served.get_action(observation)), daemon=True).start()
    assert _wait_for(lambda: shim.forwarding)
    ended = []
    ending = threading.Thread(target=lambda: ended.append(shim.end()), daemon=True)
    ending.start()
    assert waiting.wait(10)
    unanswered = not ended
    checked.set()
    ending.join(10)
    shim.begin({"suite": "libero_spatial", "task": 0, "episode": 1, "seed": 1001})
    observation["language"][gr00t_shim.INSTRUCTION] = [["the next episode"]]
    served.get_action(observation)

    assert unanswered and ended[0][0] == 1 and _wait_for(lambda: late)
    assert [entry[:3] for entry in asked] == [(0, 0, "put the bowl on the plate"), (1, 0, "the next episode")]


def test_gr00t_shim_refuses_to_start_an_episode_when_its_server_has_stopped():
    shim = _forwarding_shim([])
    shim.thread = threading.Thread(target=lambda: None)
    shim.thread.start()
    shim.thread.join()

    with pytest.raises(RuntimeError, match="server's thread has stopped"):
        shim.begin({"suite": "libero_spatial", "task": 0, "episode": 0, "seed": 1000})


def test_gr00t_shim_gives_up_on_a_forward_that_never_ends():
    shim = _forwarding_shim([], wait=threading.Event(), forward_wait_s=0.2)
    shim.begin({"suite": "libero_spatial", "task": 0, "episode": 0, "seed": 1000})
    threading.Thread(target=shim.forward, args=gr00t_shim.request_arrays(_gr00t_observation()), daemon=True).start()
    assert _wait_for(lambda: shim.forwarding)

    with pytest.raises(RuntimeError, match="still unanswered after 0 s"):
        shim.end()


def test_gr00t_shim_serves_nvidias_client_through_nvidias_server():
    pytest.importorskip("gr00t")
    server_client = pytest.importorskip("gr00t.policy.server_client")
    asked = []
    shim = _forwarding_shim(asked)
    port = shim.start()
    client = server_client.PolicyClient(host="127.0.0.1", port=port)
    flat = {f"video.{name}": np.zeros((1, 1, 256, 256, 3), np.uint8) for name in gr00t_shim.CAMERAS}
    flat.update({f"state.{name}": np.zeros((1, 1, size), np.float32) for name, size in gr00t_shim.STATES.items()})
    flat[gr00t_shim.INSTRUCTION] = ("put the bowl on the plate",)

    shim.begin({"suite": "libero_spatial", "task": 0, "episode": 0, "seed": 1000})
    modality = client.get_modality_config()
    action, _ = client.get_action(flat)

    assert len(modality["action"].delta_indices) == gr00t_shim.ACTION_HORIZON
    assert {name: value.shape for name, value in action.items()} == {
        f"action.{name}": (1, 16, 1) for name in gr00t_shim.ACTIONS}
    assert [entry[:3] for entry in asked] == [(0, 0, "put the bowl on the plate")]


def _gr00t_manifest():
    tasks = [{"suite": "libero_spatial", "task": task, "name": f"task_{task}", "env_name": f"libero_sim/task_{task}",
              "instruction": "pick it up", "bddl_sha256": "0" * 64, "seeds": [1000, 1001, 1002]} for task in (0, 1)]
    return {"benchmark": "libero", "protocol": "isaac-gr00t", "isaac_gr00t": gr00t_serve.ISAAC_GR00T_COMMIT,
            "libero": gr00t_serve.LIBERO_COMMIT, "max_episode_steps": 720, "action_steps": 8, "action_horizon": 16,
            "terminate_on_success": True, "image_size": [256, 256], "episodes_per_task": 3, "assets_sha256": "2" * 64,
            "tasks": tasks}


def _gr00t_hello(**changes):
    sha256 = hashlib.sha256(gr00t_manifest.manifest_bytes(_gr00t_manifest())).hexdigest()
    hello = {"benchmark": "libero", "manifest_sha256": sha256, "action_steps": 8, "action_horizon": 16,
             "image_size": [256, 256], "episodes": [["libero_spatial", 1, 2], ["libero_spatial", 0, 1]]}
    return {**hello, **changes}


def test_gr00t_check_hello_gives_each_drawn_episode_its_own_unit_in_the_manifests_order():
    plan = gr00t_serve.check_hello(_gr00t_manifest(), _gr00t_hello())

    assert plan.units == [[{"suite": "libero_spatial", "task": 0, "episode": 1, "seed": 1001}],
                          [{"suite": "libero_spatial", "task": 1, "episode": 2, "seed": 1002}]]
    assert plan.settings == {"action_steps": 8, "max_episode_steps": 720,
                             "env_names": {"libero_spatial/0": "libero_sim/task_0",
                                           "libero_spatial/1": "libero_sim/task_1"}}
    assert plan.episode_limit_s == 720 * gr00t_serve.SLOW_STEP_S


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"benchmark": "robocasa"}, "this host runs libero"),
        ({"manifest_sha256": "f" * 64}, "differs from this host's"),
        ({"action_steps": 10}, "action_steps 10: NVIDIA's evaluation of these checkpoints uses 8"),
        ({"action_horizon": 50}, "action_horizon 50"),
        ({"action_horizon": None}, "action_horizon None"),
        ({"image_size": [224, 224]}, "renders the cameras at [256, 256]"),
        ({"episodes": []}, "episodes must be distinct"),
        ({"episodes": [["libero_spatial", 0, 3]]}, "unknown: [('libero_spatial', 0, 3)]"),
        ({"episodes": [["libero_spatial", 0, 1], ["libero_spatial", 0, 1]]}, "episodes must be distinct"),
        ({"episodes": [["libero_spatial", 0, True]]}, "episodes must be a list of [suite, task, episode]"),
    ],
)
def test_gr00t_check_hello_rejects_what_the_host_cannot_run(changes, reason):
    with pytest.raises(broker.Rejected, match=re.escape(reason)):
        gr00t_serve.check_hello(_gr00t_manifest(), _gr00t_hello(**changes))


def test_gr00t_manifest_tasks_record_the_file_the_registered_environment_loads_and_each_episodes_seed(tmp_path):
    for name in ("spatial.bddl", "ninety.bddl", "object.bddl"):
        (tmp_path / name).write_text(name)
    suites = {"libero_spatial": ["bowl_on_plate"], "libero_object": ["soup_in_basket"]}
    # Isaac-GR00T registers libero_90 last: a task name it shares runs libero_90's file.
    registered = {"libero_sim/bowl_on_plate": {"task_bddl_file": str(tmp_path / "ninety.bddl"),
                                               "task_description": "put the bowl on the plate"},
                  "libero_sim/soup_in_basket": {"task_bddl_file": str(tmp_path / "object.bddl"),
                                                "task_description": "put the soup in the basket"}}

    tasks = gr00t_manifest.manifest_tasks(suites, registered)

    assert [(task["suite"], task["task"], task["env_name"]) for task in tasks] == [
        ("libero_spatial", 0, "libero_sim/bowl_on_plate"), ("libero_object", 0, "libero_sim/soup_in_basket")]
    assert tasks[0]["bddl_sha256"] == hashlib.sha256(b"ninety.bddl").hexdigest()
    assert tasks[0]["instruction"] == "put the bowl on the plate"
    assert tasks[1]["seeds"] == list(range(1000, 1000 + gr00t_manifest.EPISODES_PER_TASK))


def test_gr00t_manifest_episodes_list_every_tasks_seeded_episodes_in_order():
    episodes = gr00t_manifest.episodes(_gr00t_manifest())

    assert len(episodes) == 6
    assert episodes[0] == {"suite": "libero_spatial", "task": 0, "episode": 0, "seed": 1000}
    assert episodes[-1] == {"suite": "libero_spatial", "task": 1, "episode": 2, "seed": 1002}


def test_gr00t_manifest_bytes_do_not_depend_on_key_order_and_the_dataset_carries_liberos_licence(tmp_path):
    manifest = _gr00t_manifest()
    licence = tmp_path / "LICENSE"
    licence.write_text("MIT License")

    gr00t_manifest.write_dataset(tmp_path / "dataset", dict(reversed(list(manifest.items()))), licence)

    assert (tmp_path / "dataset" / "manifest.json").read_bytes() == gr00t_manifest.manifest_bytes(manifest)
    assert (tmp_path / "dataset" / "LICENSE").read_text() == "MIT License"


def test_gr00t_assets_digest_covers_each_files_name_and_bytes(tmp_path):
    (tmp_path / "bowl.stl").write_bytes(b"solid")
    digest = gr00t_manifest.assets_digest(tmp_path)

    (tmp_path / "bowl.stl").rename(tmp_path / "cup.stl")

    assert gr00t_manifest.assets_digest(tmp_path) != digest


def _git_answers(head=gr00t_serve.ISAAC_GR00T_COMMIT, changed="", libero=gr00t_serve.LIBERO_COMMIT, libero_changed=""):
    def git(folder, *arguments):
        if arguments[0] == "status":
            return libero_changed if folder.name == "LIBERO" else changed
        return libero if folder.name == "LIBERO" else head

    return git


@pytest.mark.parametrize(
    "git, which, mismatches",
    [
        (_git_answers(), "/usr/bin/ffmpeg", []),
        (_git_answers(head="0" * 40), "/usr/bin/ffmpeg",
         [f"Isaac-GR00T: at {'0' * 40}, pinned {gr00t_serve.ISAAC_GR00T_COMMIT}"]),
        (_git_answers(changed=" M gr00t/eval/rollout_policy.py"), "/usr/bin/ffmpeg",
         ["Isaac-GR00T: tracked files differ from the commit: [' M gr00t/eval/rollout_policy.py']"]),
        (_git_answers(libero=""), "/usr/bin/ffmpeg", [f"LIBERO: at no commit, pinned {gr00t_serve.LIBERO_COMMIT}"]),
        (_git_answers(libero_changed=" M libero/libero/bddl_files/libero_spatial/a.bddl"), "/usr/bin/ffmpeg",
         ["LIBERO: tracked files differ from the commit: [' M libero/libero/bddl_files/libero_spatial/a.bddl']"]),
        (_git_answers(), None, ["ffmpeg: not found; NVIDIA's client records each episode's video with it"]),
    ],
)
def test_gr00t_installation_mismatches_name_what_differs_from_the_clone_setup_makes(git, which, mismatches):
    assert gr00t_serve.installation_mismatches(Path("/isaac"), git, lambda program: which) == mismatches


def test_gr00t_installation_mismatches_need_an_importable_gr00t():
    assert gr00t_serve.installation_mismatches(None, None, None) == [
        "gr00t: not importable; source env.sh of the folder setup.sh installed"]


def test_gr00t_setup_clones_the_commits_serve_checks():
    setup = (Path(gr00t_serve.__file__).parent / "setup.sh").read_text()

    assert f"ISAAC_GR00T_COMMIT={gr00t_serve.ISAAC_GR00T_COMMIT}\n" in setup
    assert f"LIBERO_COMMIT={gr00t_serve.LIBERO_COMMIT}\n" in setup


def test_gr00t_setup_names_the_gl_package_when_no_nvidia_utils_package_is_installed(tmp_path):
    setup = (Path(gr00t_serve.__file__).parent / "setup.sh").read_text()
    flavour = setup[setup.index('FLAVOUR="$('):setup.index("\n", setup.index("head -n 1"))]
    (tmp_path / "dpkg-query").write_text("#!/bin/sh\necho 'dpkg-query: no packages found' >&2\nexit 1\n")
    (tmp_path / "dpkg-query").chmod(0o755)

    script = f"set -euo pipefail; BRANCH=615; {flavour}; echo \"gl=libnvidia-gl-$BRANCH$FLAVOUR\""
    shell = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                           env={"PATH": f"{tmp_path}:/usr/bin:/bin"}, check=False)

    assert (shell.returncode, shell.stdout) == (0, "gl=libnvidia-gl-615\n")


def test_gr00t_setup_installs_uv_only_from_a_pinned_wheel():
    setup = (Path(gr00t_serve.__file__).parent / "setup.sh").read_text()

    assert "--require-hashes" in setup and "--only-binary :all:" in setup
    hashes = setup[setup.index("UV_HASHES=(") + len("UV_HASHES=("):].split(")", 1)[0].split()
    assert hashes and all(re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes)


def test_gr00t_installed_pins_every_package_once_with_an_exact_version():
    pins = gr00t_serve._pins(gr00t_serve.INSTALLED.read_text())
    lines = [line for line in gr00t_serve.INSTALLED.read_text().splitlines() if not line.startswith("#")]

    assert {"mujoco", "robosuite", "torch", "pyzmq", "msgpack-numpy", "gymnasium", "packaging", "numpy"} <= set(pins)
    assert len(pins) == len(lines) and all(version and "*" not in version for version in pins.values())
    constraints = gr00t_serve._pins((Path(gr00t_serve.__file__).parent / "constraints.txt").read_text())
    assert {name: pins.get(name) for name in constraints} == constraints


def test_gr00t_constraints_pin_what_nvidias_script_installs_without_a_version():
    setup_libero_unpinned = {"pydantic", "av", "tyro", "pandas", "dm-tree", "zmq", "mujoco"}

    constraints = gr00t_serve._pins((Path(gr00t_serve.__file__).parent / "constraints.txt").read_text())

    assert set(constraints) == setup_libero_unpinned


def _stand_in_evaluate(shim, calls=None, failure=None):
    """NVIDIA's run_gr00t_sim_policy as a copy calls it: two policy calls through the copy's shim, then the result of
    one episode of 30 steps, or `failure`."""

    def evaluate(**arguments):
        if calls is not None:
            calls.append(arguments)
        for _ in range(2):
            shim().forward(*gr00t_shim.request_arrays(_gr00t_observation()))
        if failure:
            raise failure
        return arguments["env_name"], [True], {"episode_lengths": [30], "episode_rewards": [1.0]}

    return evaluate


def _ask_and_answer(episode, index, text, arrays):
    return {"actions": np.zeros((16, 7), np.float32)}


def test_gr00t_run_episode_calls_nvidias_function_with_the_episodes_seed_and_records_it(tmp_path):
    calls = []
    shim = gr00t_shim.Shim(_ask_and_answer)
    shim.port = 5555
    episode = {"suite": "libero_spatial", "task": 1, "episode": 2, "seed": 1002}
    settings = gr00t_serve.check_hello(_gr00t_manifest(), _gr00t_hello()).settings

    record = gr00t_simulation.run_episode(_stand_in_evaluate(lambda: shim, calls), shim, episode, settings, tmp_path)

    assert calls == [{"env_name": "libero_sim/task_1", "n_episodes": 1, "max_episode_steps": 720,
                      "policy_client_host": "127.0.0.1", "policy_client_port": 5555, "n_envs": 1,
                      "n_action_steps": 8, "video_dir": str(tmp_path / "libero_spatial" / "task01-episode02"),
                      "seed": 1002}]
    assert {name: record[name] for name in ("suite", "task", "episode", "seed", "success", "steps", "requests")} == {
        **episode, "success": True, "steps": 30, "requests": 2}
    assert "error" not in record and record["wall_seconds"] >= record["simulator_seconds"] >= 0


def test_gr00t_run_episode_records_the_error_of_a_call_that_fails(tmp_path):
    shim = gr00t_shim.Shim(_ask_and_answer)
    settings = gr00t_serve.check_hello(_gr00t_manifest(), _gr00t_hello()).settings
    failure = RuntimeError("Resource temporarily unavailable")

    record = gr00t_simulation.run_episode(_stand_in_evaluate(lambda: shim, failure=failure), shim,
                                          {"suite": "libero_spatial", "task": 0, "episode": 1, "seed": 1001},
                                          settings, tmp_path)

    assert (record["success"], record["steps"], record["requests"]) == (None, None, 2)
    assert record["error"] == "RuntimeError: Resource temporarily unavailable"


def test_gr00t_episode_errors_name_nvidias_timeout_and_carry_no_path_of_the_simulator_machine():
    class Again(Exception):  # ZeroMQ's zmq.error.Again, which NVIDIA's client raises after 15 s
        pass

    missing = FileNotFoundError(2, "No such file", "/home/someone/install/Isaac-GR00T/gr00t/eval/x.bddl")

    assert gr00t_simulation.error_text(Again("Resource temporarily unavailable")) == (
        "NVIDIA's client gave up after waiting 15 s for the policy server's answer")
    assert gr00t_simulation.error_text(missing) == "FileNotFoundError: [Errno 2] No such file: '<...>/x.bddl'"
    assert gr00t_simulation.without_paths("Video saved to:  /srv/runs/host/videos/libero_spatial/task00\n") == (
        "Video saved to:  <...>/task00\n")


def test_gr00t_run_episode_keeps_nvidias_prints_in_the_copy_log_without_paths(tmp_path, capsys):
    def evaluate(**arguments):
        print("Video saved to: ", arguments["video_dir"])
        return "libero_sim/task", [True], {"episode_lengths": [30]}

    shim = _forwarding_shim([])
    shim.port = 1
    episode = {"suite": "libero_spatial", "task": 0, "episode": 0, "seed": 1000}
    settings = {"env_names": {"libero_spatial/0": "libero_sim/task"}, "max_episode_steps": 720, "action_steps": 8}

    gr00t_simulation.run_episode(evaluate, shim, episode, settings, tmp_path)

    assert capsys.readouterr().out == "Video saved to:  <...>/task00-episode00\n"


def test_gr00t_success_and_steps_take_the_one_episode_of_nvidias_result():
    assert gr00t_simulation.success_and_steps(("env", [np.True_], {"episode_lengths": [123]})) == (True, 123)
    with pytest.raises(ValueError, match="2 results and 2 lengths: expected one episode"):
        gr00t_simulation.success_and_steps(("env", [True, False], {"episode_lengths": [1, 2]}))


def test_gr00t_video_folder_keeps_an_earlier_attempts_video(tmp_path):
    episode = {"suite": "libero_spatial", "task": 3, "episode": 7, "seed": 1007}

    first = gr00t_simulation.video_folder(tmp_path, episode)
    second = gr00t_simulation.video_folder(tmp_path, episode)

    assert first == tmp_path / "libero_spatial" / "task03-episode07"
    assert second == tmp_path / "libero_spatial" / "task03-episode07-attempt2" and second.is_dir()


def test_gr00t_copies_start_no_episode_before_the_devkits_hello_is_accepted(tmp_path, monkeypatch):
    """NVIDIA's client gives up on a request after 15 s, so no copy may start an episode while the DevKit is not
    there yet: the broker hands out units only after it accepted the DevKit's hello."""
    monkeypatch.setattr(gr00t_shim.Shim, "start", lambda self: 0)
    accepted_at_start = []

    class StandInCopy(gr00t_simulation.Copy):
        def __call__(self, episodes, settings, client):
            accepted_at_start.append(host.session is not None)
            super().__call__(episodes, settings, client)

    copies = [StandInCopy(tmp_path / "videos") for _ in range(2)]
    for copy in copies:
        copy.evaluate = _stand_in_evaluate(lambda copy=copy: copy.shim)
    host, address = _start(tmp_path, copies=0, run_unit=None,
                           plan=lambda hello: gr00t_serve.check_hello(_gr00t_manifest(), hello))
    for copy in copies:
        threading.Thread(target=broker.run_copy, args=(host.copy_port, copy), daemon=True).start()
    assert _wait_for(lambda: host.copies_connected == 2)
    time.sleep(0.3)
    started_before_hello = list(accepted_at_start)
    results = {}

    def devkit():
        results["run"] = closed_loop.answer_requests(
            address, TOKEN, _gr00t_hello(), lambda request: {"actions": np.full((16, 7), request.index, np.float32)})

    thread = threading.Thread(target=devkit, daemon=True)
    thread.start()
    code = host.run()
    thread.join(10)

    assert started_before_hello == [] and accepted_at_start == [True, True]
    assert code == broker.EXIT_OK
    assert [(record["task"], record["episode"], record["success"], record["steps"], record["requests"])
            for record in results["run"].records] == [(0, 1, True, 30, 2), (1, 2, True, 30, 2)]
    summary = json.loads((tmp_path / "host" / "summary.json").read_text())
    assert summary["requests"] == 4 and summary["simulator_ms_per_step"] is not None


def test_gr00t_copy_calls_nvidias_evaluation_with_the_arguments_it_takes():
    pytest.importorskip("gr00t")
    import inspect

    from gr00t.eval.rollout_policy import run_gr00t_sim_policy

    parameters = inspect.signature(run_gr00t_sim_policy).parameters

    assert {"env_name", "n_episodes", "max_episode_steps", "policy_client_host", "policy_client_port", "n_envs",
            "n_action_steps", "video_dir", "seed"} <= set(parameters)

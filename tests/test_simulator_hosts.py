"""Tests for the simulator host's broker and the LIBERO host, with stand-in simulator copies and a stand-in DevKit;
the parts that need LeRobot or PyTorch skip where they are not installed."""

from __future__ import annotations

import hashlib
import json
import re
import socket
import struct
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from model_inputs import closed_loop, subset
from simulator_hosts import broker, installation, stand_in_policy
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


@pytest.fixture(autouse=True)
def _quick_redial(monkeypatch):
    monkeypatch.setattr(broker, "DIAL_INTERVAL_S", 0.02)


def _free_address():
    with socket.create_server(("127.0.0.1", 0)) as probe:
        return probe.getsockname()[:2]


def _start(tmp_path, copies, run_unit, plan=_plan, token=TOKEN, **waits):
    """A host that connects to a DevKit at the returned address, which the test serves."""
    address = _free_address()
    copy_listener = socket.create_server(("127.0.0.1", 0))
    host = broker.Broker(token, plan, {"copies": copies}, tmp_path / "host", **waits)
    host.copy_port = copy_listener.getsockname()[1]
    threading.Thread(target=host.connect_devkit, args=(address,), daemon=True).start()
    threading.Thread(target=host.serve_copies, args=(copy_listener,), daemon=True).start()
    for _ in range(copies):
        threading.Thread(target=broker.run_copy, args=(copy_listener.getsockname()[1], run_unit), daemon=True).start()
    return host, address


def _report(run):
    return {"episodes.jsonl": b"".join(json.dumps(record).encode() + b"\n" for record in run.records),
            "model-report.json": b"{}\n"}


def _devkit(address, results, token=TOKEN, benchmark="stand-in", policy=None, report=_report):
    """A stand-in DevKit: answers each request with 50 rows that hold the state's first value."""

    def answer(request):
        return {"actions": np.full((50, 7), request.arrays["observation.state"][0], np.float32)}

    def run():
        try:
            results["run"] = closed_loop.answer_requests(address, token, {"benchmark": benchmark}, policy or answer,
                                                         report, connect_wait_s=10, rejoin_wait_s=10)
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
    # The DevKit's report lands beside the host's evidence, so the GPU machine's files hold the whole result.
    assert summary["devkit_report"] == ["episodes.jsonl", "model-report.json"]
    assert (tmp_path / "host" / "devkit" / "episodes.jsonl").read_text().splitlines()[0] == json.dumps(records[0])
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
    "host_token, token, benchmark, reason",
    [
        (TOKEN, "other", "stand-in", "the token does not match this host's"),
        (TOKEN, "", "stand-in", "this host has a token but the DevKit sent none"),
        ("", TOKEN, "stand-in", "the DevKit sent a token but this host has none"),
        (TOKEN, TOKEN, "libero", "benchmark must be stand-in"),
    ],
)
def test_broker_rejects_a_hello_with_its_reason_on_both_ends(tmp_path, host_token, token, benchmark, reason):
    host, address = _start(tmp_path, copies=0, run_unit=None, token=host_token)
    results = {}
    devkit = _devkit(address, results, token=token, benchmark=benchmark)

    code = host.run()
    devkit.join(10)

    assert code == broker.EXIT_DEVKIT
    assert reason in results["exit"]
    assert reason in json.loads((tmp_path / "host" / "summary.json").read_text())["failure"]


def test_broker_runs_without_a_token_on_either_end(tmp_path):
    host, address = _start(tmp_path, copies=1, run_unit=_stand_in_unit(), token="")
    results = {}
    devkit = _devkit(address, results, token="")

    code = host.run()
    devkit.join(10)

    assert code == broker.EXIT_OK and len(results["run"].records) == 6


def test_broker_rejects_a_devkit_that_started_another_run(tmp_path):
    host, address = _start(tmp_path, copies=1, run_unit=_stand_in_unit())
    devkit = _DevKit(address)
    first = devkit.join()
    closed_loop.receive_frame(first)
    first.close()  # the DevKit's script restarted: its next hello names another session
    second = devkit.join(session="another-session", accepted=False)
    rejected, _ = closed_loop.receive_frame(second)

    assert host.run() == broker.EXIT_DEVKIT
    assert rejected == {"op": "reject", "reason": "this host is serving another run"}


def test_broker_exits_when_no_devkit_comes(tmp_path):
    host, _ = _start(tmp_path, copies=0, run_unit=None, first_wait_s=0.5)

    code = host.run()

    assert code == broker.EXIT_DEVKIT
    assert json.loads((tmp_path / "host" / "summary.json").read_text())["failure"].startswith("no DevKit run started")


@pytest.mark.parametrize(
    "report, failure",
    [
        (lambda run: {}, "no report received from the DevKit: its bye held no files"),
        (lambda run: {"../model-report.json": b"{}"}, "a file this host does not write: '../model-report.json'"),
        (lambda run: {"results/model-report.json": b"{}"}, "does not write: 'results/model-report.json'"),
    ],
)
def test_broker_fails_a_run_without_a_report_it_can_keep(tmp_path, report, failure):
    host, address = _start(tmp_path, copies=1, run_unit=_stand_in_unit())
    results = {}
    devkit = _devkit(address, results, report=report)

    code = host.run()
    devkit.join(10)

    assert code == broker.EXIT_DEVKIT
    assert failure in json.loads((tmp_path / "host" / "summary.json").read_text())["failure"]
    assert not (tmp_path / "host" / "devkit").exists() and not (tmp_path / "host" / "model-report.json").exists()


def test_broker_passes_on_why_the_devkit_wrote_no_report(tmp_path):
    def report(run):
        raise SystemExit("the policy could not be scored")

    host, address = _start(tmp_path, copies=1, run_unit=_stand_in_unit())
    results = {}
    devkit = _devkit(address, results, report=report)

    code = host.run()
    devkit.join(10)

    assert code == broker.EXIT_DEVKIT and results["exit"] == "the policy could not be scored"
    assert json.loads((tmp_path / "host" / "summary.json").read_text())["failure"] == (
        "no report received from the DevKit: the policy could not be scored")


def test_broker_keeps_the_episode_exit_code_when_errored_episodes_left_no_report(tmp_path):
    def report(run):
        raise SystemExit("1 of 6 episodes have no result")

    host, address = _start(tmp_path, copies=1, run_unit=_stand_in_unit(failures={2: 2}))
    results = {}
    devkit = _devkit(address, results, report=report)

    code = host.run()
    devkit.join(10)

    assert code == broker.EXIT_EPISODES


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
    pins = installation.pins(serve.CONSTRAINTS.read_text())

    assert {"lerobot", "hf-libero", "mujoco", "robosuite", "torch"} <= set(pins)
    assert all(version and "*" not in version for version in pins.values())


def test_installed_mismatches_name_each_package_that_differs_and_ignore_a_local_label():
    installed = {"torch": "2.15.0+cpu", "mujoco": "3.3.6", "thop": "0.1.1-2209072238"}

    mismatches = installation.installed_mismatches(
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


def _setup_statement(start: str, end: str) -> str:
    """The statement of setup.sh that begins with `start`, up to the end of the line that holds `end`."""
    setup = (Path(serve.__file__).parent / "setup.sh").read_text()
    first = setup.index(start)
    return setup[first:setup.index("\n", setup.index(end, first) + len(end))]


def _run_with_failing(program: str, script: str, folder: Path) -> subprocess.CompletedProcess:
    (folder / program).write_text(f"#!/bin/sh\necho '{program}: no packages found' >&2\nexit 1\n")
    (folder / program).chmod(0o755)
    return subprocess.run(["bash", "-c", f"set -euo pipefail; {script}"], capture_output=True, text=True,
                          env={"PATH": f"{folder}:/usr/bin:/bin"}, check=False)


def test_setup_names_the_gl_package_when_no_nvidia_utils_package_is_installed(tmp_path):
    flavour = _setup_statement('FLAVOUR="$(', "head -n 1")

    shell = _run_with_failing("dpkg-query", f'BRANCH=615; {flavour}; echo "gl=libnvidia-gl-$BRANCH$FLAVOUR"', tmp_path)

    assert (shell.returncode, shell.stdout) == (0, "gl=libnvidia-gl-615\n")


def test_setup_names_the_driver_when_the_archive_has_no_gl_package(tmp_path):
    version = _setup_statement('gl_version="$(', "exit}")

    shell = _run_with_failing("apt-cache", f'BRANCH=615; FLAVOUR=; DRIVER=615.1; {version}; echo "v=$gl_version"',
                              tmp_path)

    assert (shell.returncode, shell.stdout) == (0, "v=\n")


@pytest.mark.parametrize("imported, reinstalls", [("5.1.0", False), ("4.13.0", True), ("", True)])
def test_setup_gives_back_opencv_pythons_cv2_when_another_owns_it(tmp_path, imported, reinstalls):
    reinstall = _setup_statement('OPENCV="$(', "\nfi")
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "python").write_text(
        f"#!/bin/sh\nif [ \"$1\" = -c ]; then [ -n '{imported}' ] && echo '{imported}' && exit 0; exit 1; fi\n"
        f"echo \"$*\" > {tmp_path}/pip\n")
    (tmp_path / "bin" / "python").chmod(0o755)
    (tmp_path / "constraints.txt").write_text("opencv-python-headless==4.13.0.92\nopencv-python==5.1.0.95\n")

    shell = subprocess.run(["bash", "-c", f"set -euo pipefail; HERE={tmp_path}; VENV={tmp_path}; {reinstall}"],
                           capture_output=True, text=True, check=False)

    assert shell.returncode == 0, shell.stderr
    assert (tmp_path / "pip").exists() == reinstalls
    if reinstalls:
        assert (tmp_path / "pip").read_text().split()[-1] == "opencv-python==5.1.0.95"
    assert serve.cv2_mismatch(installation.pins((tmp_path / "constraints.txt").read_text()), "5.1.0") == []


@pytest.mark.parametrize("files, downloaded, downloads", [
    (3, "rev-b", False), (2, "rev-b", True), (3, "rev-a", True), (3, None, True),
])
def test_setup_downloads_the_assets_again_for_a_changed_revision(tmp_path, files, downloaded, downloads):
    condition = _setup_statement('ASSETS_DOWNLOADED="$ROOT', "then")
    assets = tmp_path / "assets"
    assets.mkdir()
    for index in range(files):
        (assets / f"{index}.xml").write_text("")
    if downloaded:
        (tmp_path / "libero-assets.revision").write_text(f"{downloaded}\n")

    shell = subprocess.run(
        ["bash", "-c", f"set -euo pipefail; ROOT={tmp_path}; ASSETS={assets}; ASSET_FILES=3; ASSETS_REVISION=rev-b; "
                       f"{condition} echo download; fi"],
        capture_output=True, text=True, check=False)

    assert (shell.returncode, shell.stdout) == (0, "download\n" if downloads else "")


def test_physical_cores_counts_at_least_one():
    assert installation.physical_cores() >= 1


def test_pins_key_each_package_by_its_normalized_name_and_skip_comments():
    assert installation.pins("# a comment\nhf_libero==0.1.6\n\nPyYAML==6.0.4\nzope.interface == 7.1 \n") == {
        "hf-libero": "0.1.6", "pyyaml": "6.0.4", "zope-interface": "7.1"}


def test_installed_version_names_an_installed_package_and_none_for_a_missing_one():
    assert installation.installed_version("pytest") == pytest.__version__
    assert installation.installed_version("no-such-package-installed-here") is None


def test_an_episodes_error_carries_no_path_of_the_simulator_machine():
    missing = FileNotFoundError(2, "No such file", "/home/someone/install/venv/lib/libero/assets/scene.xml")
    devkit = RuntimeError("DevKit: ValueError: no input at /tmp/run/model/deployment for camera image")

    assert simulation.error_text(missing) == "FileNotFoundError: [Errno 2] No such file: '<...>/scene.xml'"
    assert simulation.error_text(devkit) == (
        "RuntimeError: DevKit: ValueError: no input at <...>/deployment for camera image")
    assert simulation.error_text(ValueError("actions of shape (3, 7)")) == "ValueError: actions of shape (3, 7)"
    assert simulation.without_paths("a/b and 1/2 s stay; ./run/x too") == "a/b and 1/2 s stay; ./run/x too"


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


class _DevKit:
    """A DevKit's end driven frame by frame: it listens at the address, and each `join` takes the host's next
    connection, sends the hello, and reads the accept."""

    def __init__(self, address):
        self.listener = socket.create_server(address)
        self.listener.settimeout(10)
        self.joined = 0

    def join(self, session="raw-session", accepted=True, resume=None):
        connection, _ = self.listener.accept()
        connection.settimeout(10)
        resume = self.joined > 0 if resume is None else resume
        closed_loop.send_frame(connection, {"op": "hello", "benchmark": "stand-in", "protocol": closed_loop.PROTOCOL,
                                            "token": TOKEN, "session": session, "resume": resume})
        self.joined += 1
        if accepted:
            answer, _ = closed_loop.receive_frame(connection)
            assert answer["op"] == "accept"
        return connection

    def close(self):
        self.listener.close()


def _reply(connection, request_id):
    closed_loop.send_frame(connection, {"op": "reply", "id": request_id, "ms": 1.0},
                           {"actions": np.zeros((50, 7), np.float32)})


def _answer_until_done(connection):
    while True:
        header, _ = closed_loop.receive_frame(connection)
        if header["op"] == "done":
            closed_loop.send_frame(connection, {"op": "bye"}, {"model-report.json": np.frombuffer(b"{}", np.uint8)})
            return header["records"]
        _reply(connection, header["id"])


def test_broker_sends_unanswered_requests_again_and_ignores_a_stale_answer_after_a_resume(tmp_path):
    host, address = _start(tmp_path, copies=1, run_unit=_stand_in_unit())
    devkit = _DevKit(address)
    first = devkit.join()
    request, _ = closed_loop.receive_frame(first)
    _reply(first, request["id"])
    unanswered, _ = closed_loop.receive_frame(first)
    first.close()  # the connection drops with a request unanswered
    records = {}

    def resume():
        second = devkit.join()  # the host connects again
        _reply(second, request["id"])  # a duplicate of an answer the host already has
        again, _ = closed_loop.receive_frame(second)
        records["sent_again"] = again["id"]
        _reply(second, again["id"])
        records["done"] = _answer_until_done(second)

    thread = threading.Thread(target=resume, daemon=True)
    thread.start()
    code = host.run()
    thread.join(10)

    assert code == broker.EXIT_OK
    assert records["sent_again"] == unanswered["id"] and len(records["done"]) == 6
    assert [session["resume"] for session in host.sessions] == [False, True]


def test_broker_admits_the_same_run_again_when_its_first_accept_was_lost(tmp_path):
    host, address = _start(tmp_path, copies=1, run_unit=_stand_in_unit())
    devkit = _DevKit(address)
    devkit.join(accepted=False).close()  # gone before the accept arrived: the DevKit still counts no session
    records = {}

    def again():
        records["done"] = _answer_until_done(devkit.join(resume=False))

    thread = threading.Thread(target=again, daemon=True)
    thread.start()
    code = host.run()
    thread.join(10)

    assert code == broker.EXIT_OK and len(records["done"]) == 6
    assert [session["resume"] for session in host.sessions][-1] is False


def test_broker_fails_the_run_when_the_devkit_does_not_come_back(tmp_path):
    host, address = _start(tmp_path, copies=1, run_unit=_stand_in_unit(), rejoin_wait_s=0.3)
    devkit = _DevKit(address)
    connection = devkit.join()
    closed_loop.receive_frame(connection)
    devkit.close()  # the port stops answering
    connection.close()

    assert host.run() == broker.EXIT_DEVKIT
    assert "could not reach the DevKit again within" in json.loads(
        (tmp_path / "host" / "summary.json").read_text())["failure"]


def test_broker_stops_connecting_again_after_its_redials_without_an_answer(tmp_path):
    host, address = _start(tmp_path, copies=1, run_unit=_stand_in_unit())
    devkit = _DevKit(address)

    def drop_every_session():
        for _ in range(broker.REDIALS + 1):
            connection = devkit.join()
            closed_loop.receive_frame(connection)  # a request, never answered
            connection.close()

    threading.Thread(target=drop_every_session, daemon=True).start()

    assert host.run() == broker.EXIT_DEVKIT
    assert json.loads((tmp_path / "host" / "summary.json").read_text())["failure"] == (
        f"lost the DevKit {broker.REDIALS + 1} times in a row without an answer")


def test_broker_fails_the_run_when_the_devkit_does_not_answer(tmp_path):
    host, address = _start(tmp_path, copies=1, run_unit=_stand_in_unit(), reply_wait_s=0.3)
    connection = _DevKit(address).join()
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


def test_broker_connects_again_while_a_send_is_blocked_on_a_dead_path(tmp_path):
    def large_request_unit(episodes, settings, client):
        for episode in episodes:
            client.ask(episode, 0, "lift it", {"observation.state": np.zeros(8 << 20, np.float32)})  # 32 MiB
            client.record({**episode, "success": True, "steps": 1, "requests": 1})

    host, address = _start(tmp_path, copies=1, run_unit=large_request_unit)
    devkit = _DevKit(address)
    silent = devkit.join()  # reads nothing more: the host's send fills the buffers and blocks
    assert _wait_for(lambda: host.pending and host.pending[0].sent_at)
    silent.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    silent.close()  # the path breaks: the host's reader sees a reset while its sender is still blocked
    records = {}

    def resume():
        records["done"] = _answer_until_done(devkit.join())

    thread = threading.Thread(target=resume, daemon=True)
    thread.start()
    code = host.run()
    thread.join(10)

    assert code == broker.EXIT_OK and len(records["done"]) == 6


def test_broker_fails_on_a_port_that_answers_outside_the_protocol(tmp_path):
    host, address = _start(tmp_path, copies=0, run_unit=None)
    listener = socket.create_server(address)
    connection, _ = listener.accept()
    closed_loop.send_frame(connection, {"op": "hello", "token": TOKEN}, {"x": np.zeros(4, np.uint8)})

    assert host.run() == broker.EXIT_DEVKIT
    assert "answered outside the protocol" in json.loads((tmp_path / "host" / "summary.json").read_text())["failure"]
    assert host.session is None
    connection.close()


def test_broker_connects_again_when_the_devkit_stays_silent_in_the_handshake(tmp_path, monkeypatch):
    monkeypatch.setattr(broker, "HANDSHAKE_TIMEOUT_S", 0.3)
    host, address = _start(tmp_path, copies=1, run_unit=_stand_in_unit())
    listener = socket.create_server(address)
    silent, _ = listener.accept()  # sends no hello: the host gives up on it and connects again
    listener.close()
    records = {}

    def devkit():
        records["done"] = _answer_until_done(_DevKit(address).join())

    thread = threading.Thread(target=devkit, daemon=True)
    thread.start()
    code = host.run()
    thread.join(10)
    silent.close()

    assert code == broker.EXIT_OK and len(records["done"]) == 6


def test_broker_rejects_a_malformed_hello_with_a_reason(tmp_path):
    def fragile_plan(hello):
        return broker.Plan(units=[[{"suite": key[0]} for key in hello["episodes"]]], settings={})

    host, address = _start(tmp_path, copies=0, run_unit=None, plan=fragile_plan)
    results = {}

    devkit = _devkit(address, results)  # its hello has no episodes
    assert host.run() == broker.EXIT_DEVKIT
    devkit.join(10)

    assert "malformed hello: KeyError" in results.get("exit", "")


# ---------------------------------------------------------------------- the stand-in policy


def test_stand_in_policy_runs_a_libero_host_with_zero_actions_and_delivers_its_report(tmp_path, monkeypatch):
    manifest = _manifest()
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "manifest.json").write_bytes(libero_manifest.manifest_bytes(manifest))
    asked = []

    def zero_checking_unit(episodes, settings, client):
        for episode in episodes:
            answer = client.ask(episode, 0, "pick it up", {"observation.state": np.zeros(8, np.float32)})
            asked.append((settings["action_steps"], answer["actions"].shape, float(np.abs(answer["actions"]).sum())))
            client.record({**episode, "success": False, "steps": 280, "requests": 1})

    host, address = _start(tmp_path, copies=2, run_unit=zero_checking_unit,
                           plan=lambda hello: serve.check_hello(manifest, hello))
    monkeypatch.setenv("POLICY_HOST", address[0])
    monkeypatch.setenv("POLICY_PORT", str(address[1]))
    monkeypatch.setenv("SIMULATOR_HOST_TOKEN", TOKEN)
    devkit = threading.Thread(target=stand_in_policy.main, daemon=True,
                              args=(["--dataset", str(dataset), "--output", str(tmp_path / "devkit"), "--limit", "5"],))
    devkit.start()

    code = host.run()
    devkit.join(10)

    assert code == broker.EXIT_OK and not devkit.is_alive()
    assert asked == [(10, (50, 7), 0.0)] * 5
    report = json.loads((tmp_path / "host" / "devkit" / "stand-in-report.json").read_text())
    assert (report["episodes"], report["available_episodes"], report["with_result"]) == (5, 40, 5)
    assert report["request_arrays"] == {"observation.state": ["float32", [8]]}
    assert (tmp_path / "host" / "devkit" / "stand-in-report.json").read_bytes() == (
        tmp_path / "devkit" / "stand-in-report.json").read_bytes()
    drawn = [tuple(key) for key in subset.sample(stand_in_policy.episodes(manifest), 5)]
    hosted = [(record["suite"], record["task"], record["episode"])
              for record in map(json.loads, (tmp_path / "host" / "devkit" / "episodes.jsonl").read_text().splitlines())]
    assert sorted(hosted) == sorted(drawn)


def test_stand_in_policy_sends_the_hello_a_libero_policy_sends():
    manifest = libero_manifest.manifest_bytes(_manifest())

    hello = stand_in_policy.hello([("libero_10", 1, 9)], manifest, 10)

    assert hello == {"benchmark": "libero", "episodes": [["libero_10", 1, 9]], "action_steps": 10,
                     "image_size": [256, 256], "manifest_sha256": hashlib.sha256(manifest).hexdigest()}
    assert serve.check_hello(_manifest(), hello).settings == {"action_steps": 10, "image_size": [256, 256]}

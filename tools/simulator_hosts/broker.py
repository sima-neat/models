"""Run a closed-loop benchmark's drawn episodes in a host's simulator copies for the one DevKit it connects to.

The broker is what every simulator host shares. It connects to the DevKit at POLICY_HOST:POLICY_PORT, again after a
dropped connection, and accepts its run (model_inputs.closed_loop is the other end). It hands units of episodes to
the host's simulator copies, forwards every policy call of every copy to the DevKit in one first-in first-out
stream, runs an episode that errored once more from its start, sends the records back when each drawn episode has
one, and saves the report the DevKit answers with under `devkit/` in the output folder, so the GPU machine holds
every result of the run. A host supplies what belongs to its benchmark: `check_hello`, which validates the DevKit's
hello and turns the drawn episodes into units, and the copy process that runs a unit with `run_copy`.

Copies talk to the broker over a loopback socket in the same frames: `next` returns a `unit` or `stop`, `request`
returns the DevKit's `reply` or `error`, and `record` stores one episode's result.
"""

from __future__ import annotations

import hmac
import json
import re
import socket
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from model_inputs.closed_loop import PROTOCOL, ProtocolError, receive_frame, send_frame

EXIT_OK = 0
EXIT_INSTALL = 2
EXIT_DEVKIT = 3
EXIT_EPISODES = 4
# An episode that errors, for example because its simulator copy died, runs once more from its start: the same
# seed and initial state, so the rerun is an episode of the same protocol, not a different one.
ATTEMPTS = 2
# What each episode record holds, in the DevKit's copy and in episodes.jsonl.
RECORD_FIELDS = ("suite", "task", "episode", "seed", "success", "steps", "requests", "attempts", "error")
# The whole handshake, from a connection to its hello: the DevKit sends the hello at once, so 30 s covers a slow path.
HANDSHAKE_TIMEOUT_S = 30.0
# A hello lists the drawn episodes and the policy's settings, a few KiB even for every episode of a benchmark, and
# carries no arrays: the host reads no more than this before it checks the token.
HELLO_MAX_BYTES = 64 << 10
# Between two attempts to reach the DevKit's port, while it starts or after a drop.
DIAL_INTERVAL_S = 1.0
# Enough for a tunnel or a network path that drops and comes back a few times in a row; a DevKit that drops the
# connection more often without answering anything in between is broken, and connecting again only delays the failure.
REDIALS = 3
# The DevKit's report files, one name each: no folder, so that a file cannot land outside devkit/.
REPORT_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*")


class Rejected(Exception):
    """A hello this host will not run; the message is the reason the DevKit receives."""


@dataclass(frozen=True)
class Plan:
    """The work a hello asks for: units of episodes in the order copies take them, and the settings each copy needs."""

    units: list[list[dict[str, Any]]]
    settings: dict[str, Any]
    # The longest an episode may run, from its start to its record, before its copy counts as hung: the episode then
    # errors and runs once more. None: no limit.
    episode_limit_s: float | None = None


@dataclass
class _Call:
    """One frame for the DevKit that waits for its answer: a copy's request, or the final `done`."""

    header: dict[str, Any]
    arrays: Mapping[str, np.ndarray]
    asked_at: float = field(default_factory=time.monotonic)
    sent_at: float = 0.0
    answer: tuple[dict[str, Any], dict[str, np.ndarray]] | None = None
    failure: str | None = None
    finished: threading.Event = field(default_factory=threading.Event)


class Broker:
    def __init__(
        self,
        token: str,
        check_hello: Callable[[dict[str, Any]], Plan],
        accept: Mapping[str, Any],
        output: Path,
        *,
        # A DevKit job may wait for the board and load the model before its port answers.
        first_wait_s: float = 1800.0,
        # After a drop the host connects again for this long; the DevKit waits for it twice as long.
        rejoin_wait_s: float = 60.0,
        # One answer takes well under a second; two minutes means the DevKit is stuck, not slow.
        reply_wait_s: float = 120.0,
    ) -> None:
        self.token = token
        self.check_hello = check_hello
        self.accept = dict(accept)
        self.output = Path(output)
        self.first_wait_s, self.rejoin_wait_s, self.reply_wait_s = first_wait_s, rejoin_wait_s, reply_wait_s
        self.lock = threading.Condition()
        self.send_lock = threading.Lock()
        self.started = time.monotonic()
        self.session: str | None = None
        self.plan: Plan | None = None
        self.units: deque[list[dict[str, Any]]] = deque()
        self.records: dict[tuple, dict[str, Any]] = {}
        self.devkit: socket.socket | None = None
        self.down_since: float | None = None
        self.pending: deque[_Call] = deque()
        self.next_id = 0
        self.attempts: dict[tuple, int] = {}
        self.copies_connected = 0
        self.copies_seen = 0
        self.failure: tuple[int, str] | None = None
        self.delivered = False
        # Connections lost since the DevKit last answered a request: the budget of connecting again is per outage.
        self.drops = 0
        self.sessions: list[dict[str, Any]] = []
        self.timings: list[dict[str, Any]] = []
        # Each connected copy's unit in progress: its socket, episodes, the ones recorded, and when the current began.
        self.copies: dict[int, dict[str, Any]] = {}

    # ------------------------------------------------------------------ the DevKit
    def connect_devkit(self, address: tuple[str, int]) -> None:
        """Connect to the DevKit's policy at `address`, and again whenever the connection drops, until the run ends.

        `_check_deadlines` bounds the attempts: `first_wait_s` for the first connection and `rejoin_wait_s` after a
        drop. A connection that closes before the hello, such as one to a DevKit that is still starting, is tried
        again; a hello this host rejects ends the run, because the same DevKit would send the same hello again.
        """
        while True:
            with self.lock:
                while self.devkit is not None and not self.failure and not self.delivered:
                    self.lock.wait(1.0)
                if self.failure or self.delivered:
                    return
            try:
                connection = socket.create_connection(address, timeout=HANDSHAKE_TIMEOUT_S)
            except OSError:  # not listening yet, or not again yet; the address stays out of the logs
                time.sleep(DIAL_INTERVAL_S)
                continue
            if not self._join(connection):
                time.sleep(DIAL_INTERVAL_S)

    def _join(self, connection: socket.socket) -> bool:
        """Read the DevKit's hello on a new connection, accept it or end the run with the reason, and read the
        answers until the connection drops. False when the connection closed before its hello."""
        try:
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            connection.settimeout(HANDSHAKE_TIMEOUT_S)
            hello, _ = receive_frame(connection, HELLO_MAX_BYTES, 0)
        except ProtocolError as error:
            self._fail(EXIT_DEVKIT, f"the DevKit's port answered outside the protocol: {error}")
            connection.close()
            return True
        except (OSError, ConnectionError) as error:
            _log(f"the DevKit closed the connection before its hello: {error}")
            connection.close()
            return False
        reason = self._admit(hello)
        if reason:
            _log(f"the DevKit rejected: {reason}")
            _send_quietly(connection, {"op": "reject", "reason": reason})
            connection.close()
            self._fail(EXIT_DEVKIT, f"the DevKit's run was rejected: {reason}")
            return True
        connection.settimeout(None)
        with self.send_lock:
            try:
                send_frame(connection, {"op": "accept", **self.accept, "episodes": self._total()})
            except OSError as error:
                _log(f"the DevKit left during the handshake: {error}")
                connection.close()
                return False
            with self.lock:
                self.devkit, self.down_since = connection, None
                self.sessions.append({"resume": bool(hello.get("resume")), "at_s": self._elapsed()})
                resend = list(self.pending)
                self.lock.notify_all()
            try:
                for call in resend:  # a resumed session gets the unanswered frames again, in their order
                    call.sent_at = time.monotonic()
                    send_frame(connection, call.header, call.arrays)
            except OSError as error:  # the reader below notices the drop and connects again
                _log(f"sending again to the DevKit failed: {error}")
        _log(f"the DevKit ready (session {len(self.sessions)}, {len(resend)} frames sent again)")
        self._read_answers(connection)
        return True

    def _fail(self, code: int, reason: str) -> None:
        with self.lock:
            self.failure = self.failure or (code, reason)
            self.lock.notify_all()

    def _admit(self, hello: dict[str, Any]) -> str | None:
        if hello.get("op") != "hello":
            return f"expected hello, got {hello.get('op')!r}"
        if hello.get("protocol") != PROTOCOL:
            return f"protocol {hello.get('protocol')!r} is not this host's {PROTOCOL}"
        token = str(hello.get("token") or "")
        if not hmac.compare_digest(token.encode(), self.token.encode()):  # no token on either end: no check
            return ("the token does not match this host's" if token and self.token else
                    "the DevKit sent a token but this host has none" if token else
                    "this host has a token but the DevKit sent none")
        with self.lock:
            if self.session is not None:  # a DevKit run draws its session once, so the session alone names the run;
                # its resume flag may be false when the first accept was lost before the DevKit read it
                return None if hello.get("session") == self.session else "this host is serving another run"
            try:
                plan = self.check_hello(hello)
            except Rejected as error:
                return str(error)
            except Exception as error:  # a malformed hello gets a reason, not a silent close
                return f"malformed hello: {type(error).__name__}: {error}"
            self.session, self.plan = str(hello.get("session")), plan
            self.units.extend(plan.units)
            self.lock.notify_all()
        _log(f"run accepted: {self._total()} episodes in {len(plan.units)} units, settings {plan.settings}")
        return None

    def _read_answers(self, connection: socket.socket) -> None:
        try:
            while True:
                header, arrays = receive_frame(connection)
                answered_at = time.monotonic()
                with self.lock:
                    if _stale(header, self.pending[0] if self.pending else None, self.next_id):
                        continue  # answered already: a duplicate the DevKit sent before a resume
                    if not self.pending:
                        raise ProtocolError(f"unexpected {header.get('op')!r} with nothing pending")
                    call = self.pending[0]
                    expected = "bye" if call.header["op"] == "done" else "reply or error"
                    matches = header.get("op") == "bye" if call.header["op"] == "done" else (
                        header.get("op") in ("reply", "error") and header.get("id") == call.header["id"])
                    if not matches:
                        raise ProtocolError(f"expected {expected} for {call.header.get('id')}, got {header}")
                    self.pending.popleft()
                if header.get("op") == "error":
                    call.failure = f"DevKit: {header.get('message')}"
                else:
                    call.answer = (header, arrays)
                if header.get("op") == "reply":
                    self._time(call, header, answered_at)
                    self.drops = 0
                self.delivered = header.get("op") == "bye"
                call.finished.set()
                if self.delivered:
                    break
        except (OSError, ConnectionError, ValueError) as error:
            _log(f"DevKit connection lost: {error}")
            _shut_down(connection)  # wakes a send blocked on a dead path, so that it gives the send lock back
            with self.lock:
                self.drops += 1
                if self.drops > REDIALS:
                    self.failure = self.failure or (
                        EXIT_DEVKIT, f"lost the DevKit {self.drops} times in a row without an answer")
                if self.devkit is connection:
                    self.devkit, self.down_since = None, time.monotonic()
                self.lock.notify_all()
        connection.close()

    def _call(self, header: dict[str, Any], arrays: Mapping[str, np.ndarray]) -> _Call:
        """Queue one frame for the DevKit, send it when connected, and wait for its answer or the run's failure."""
        call = _Call(header, arrays)
        with self.send_lock:
            with self.lock:
                if header["op"] == "request":
                    header["id"] = self.next_id
                    self.next_id += 1
                self.pending.append(call)
                connection = self.devkit
            if connection is not None:
                call.sent_at = time.monotonic()
                try:
                    send_frame(connection, header, arrays)
                except OSError as error:  # the reader notices the drop; a resumed session sends this frame again
                    _log(f"send to the DevKit failed: {error}")
        while not call.finished.wait(0.5):
            with self.lock:
                self._check_deadlines()
                if self.failure:
                    call.failure = self.failure[1]
                    break
        return call

    # ------------------------------------------------------------------ the copies
    def serve_copies(self, listener: socket.socket) -> None:
        while True:
            connection, _ = listener.accept()
            with self.lock:
                self.copies_connected += 1
                self.copies_seen += 1
            threading.Thread(target=self._serve_copy, args=(connection,), daemon=True).start()

    def _serve_copy(self, connection: socket.socket) -> None:
        state: dict[str, Any] = {"connection": connection, "unit": [], "reported": set(), "since": 0.0, "hung": False}
        with self.lock:
            self.copies[id(state)] = state
        try:
            while True:
                header, arrays = receive_frame(connection)
                operation = header.get("op")
                if operation == "next":
                    unit = self._next_unit()
                    with self.lock:
                        state.update(unit=unit, reported=set(), since=time.monotonic())
                    if unit:
                        send_frame(connection, {"op": "unit", "episodes": unit, "settings": self.plan.settings})
                    else:
                        send_frame(connection, {"op": "stop"})
                elif operation == "request":
                    call = self._call({"op": "request", "episode": header["episode"], "index": header["index"],
                                       "text": header.get("text", "")}, arrays)
                    if call.answer is not None:
                        send_frame(connection, {"op": "reply"}, call.answer[1])
                    else:
                        send_frame(connection, {"op": "error", "message": call.failure})
                elif operation == "record":
                    self._record(header["record"])
                    with self.lock:
                        state["reported"].add(_key(header["record"]))
                        state["since"] = time.monotonic()
                    send_frame(connection, {"op": "ok"})
                else:
                    raise ProtocolError(f"unknown copy operation {operation!r}")
        except (OSError, ConnectionError, ValueError) as error:
            _log(f"simulator copy left ({error})")
        finally:
            connection.close()
            with self.lock:
                self.copies_connected -= 1
                del self.copies[id(state)]
                lost = [episode for episode in state["unit"] if _key(episode) not in state["reported"]]
                if lost[1:]:  # episodes the copy had not started go back to the queue, without an attempt
                    self.units.appendleft(lost[1:])
                self.lock.notify_all()
            if lost:  # the copy died, or hung, inside its unit: the episode it was running errored
                limit = self.plan.episode_limit_s if self.plan else None
                error = f"the episode ran longer than {limit:.0f} s" if state["hung"] else \
                    "the simulator copy exited during the episode"
                self._record({**lost[0], "success": None, "steps": None, "requests": 0, "error": error})

    def _next_unit(self) -> list[dict[str, Any]]:
        """The next unit, or [] to stop. An idle copy waits while records are outstanding: an episode that errors at
        the end of the run then still has a copy to run it again."""
        with self.lock:
            while not self.failure and not self._complete() and (self.plan is None or not self.units):
                self.lock.wait(1.0)
            return self.units.popleft() if self.units and not self.failure else []

    def _record(self, record: dict[str, Any]) -> None:
        with self.lock:
            attempts = self.attempts.get(_key(record), 1)
            if record.get("error") and attempts < ATTEMPTS:
                _log(f"episode {_key(record)} errored ({record['error']}); running it again from its start")
                self.attempts[_key(record)] = attempts + 1
                self.units.appendleft([{name: record[name] for name in ("suite", "task", "episode", "seed")}])
            else:
                self.records[_key(record)] = {**record, "attempts": attempts}
            self.lock.notify_all()

    # ------------------------------------------------------------------ the run
    def run(self) -> int:
        """Wait until every drawn episode has a record, deliver them, save the DevKit's report, write the evidence,
        and return the exit code."""
        with self.lock:
            while not self._complete() and not self.failure:
                self._check_deadlines()
                self.lock.wait(1.0)
        bye, report, problem = None, [], None
        if not self.failure:
            with self.lock:
                records = [{name: record.get(name) for name in RECORD_FIELDS} for record in self._ordered_records()]
            done = self._call({"op": "done", "records": records}, {})
            if done.answer is None:
                self.failure = (EXIT_DEVKIT, f"the records did not reach the DevKit: {done.failure}")
            else:
                bye = done.answer[0]
                report, problem = self._save_report(bye, done.answer[1])
        with self.lock:
            errored = [_key(record) for record in self.records.values() if record.get("error")]
        if problem and not self.failure and not errored:  # an errored episode explains a missing report
            self.failure = (EXIT_DEVKIT, problem)
        self._write_evidence(bye, report)
        if self.failure:
            _log(f"run failed: {self.failure[1]}")
            return self.failure[0]
        if errored:
            _log(f"{len(errored)} episodes errored on every attempt: {errored}")
            return EXIT_EPISODES
        return EXIT_OK

    def _save_report(self, bye: dict[str, Any], files: dict[str, np.ndarray]) -> tuple[list[str], str | None]:
        """Write the report files the DevKit sent in `bye` under devkit/ in the output folder: their names, and the
        reason when there is no report to keep. A name with a folder in it refuses the whole report."""
        if not files:
            return [], f"no report received from the DevKit: {bye.get('report_error') or 'its bye held no files'}"
        refused = [name for name in files if not REPORT_NAME.fullmatch(name) or files[name].dtype != np.uint8]
        if refused:
            return [], f"the DevKit's report holds a file this host does not write: {refused[0]!r}"
        folder = self.output / "devkit"
        folder.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            (folder / name).write_bytes(data.tobytes())
        _log(f"saved the DevKit's report: {', '.join(sorted(files))}")
        return sorted(files), None

    def _check_deadlines(self) -> None:
        now = time.monotonic()
        if self.devkit is None and self.down_since is None and now - self.started > self.first_wait_s:
            self.failure = (EXIT_DEVKIT, f"no DevKit run started in {self.first_wait_s:.0f} s")
        elif self.down_since is not None and now - self.down_since > self.rejoin_wait_s:
            self.failure = (EXIT_DEVKIT, f"could not reach the DevKit again within {self.rejoin_wait_s:.0f} s")
        elif self.devkit is not None and self.pending and self.pending[0].sent_at and \
                now - self.pending[0].sent_at > self.reply_wait_s:
            self.failure = (EXIT_DEVKIT, f"no DevKit answer to request {self.pending[0].header.get('id')} "
                                         f"in {self.reply_wait_s:.0f} s")
        elif self.plan is not None and self.copies_seen and not self.copies_connected and not self._complete():
            self.failure = (EXIT_EPISODES, "every simulator copy exited before the run finished")
        if self.failure:
            self.lock.notify_all()
            return
        limit = self.plan.episode_limit_s if self.plan else None
        for state in self.copies.values():
            running = [episode for episode in state["unit"] if _key(episode) not in state["reported"]]
            if limit and running and not state["hung"] and now - state["since"] > limit:
                state["hung"] = True
                _log(f"episode {_key(running[0])} ran longer than {limit:.0f} s; dropping its simulator copy")
                _shut_down(state["connection"])

    def _complete(self) -> bool:
        return self.plan is not None and len(self.records) == self._total()

    def _total(self) -> int:
        return sum(len(unit) for unit in self.plan.units) if self.plan else 0

    def _ordered_records(self) -> list[dict[str, Any]]:
        order = [_key(episode) for unit in self.plan.units for episode in unit]
        return [self.records[key] for key in sorted(self.records, key=order.index)]

    def _time(self, call: _Call, header: dict[str, Any], answered_at: float) -> None:
        round_trip_ms = (answered_at - call.sent_at) * 1e3
        devkit_ms = float(header.get("ms", 0.0))
        self.timings.append({
            "episode": call.header["episode"], "index": call.header["index"],
            "waited_ms": round((call.sent_at - call.asked_at) * 1e3, 1),
            "round_trip_ms": round(round_trip_ms, 1), "devkit_ms": round(devkit_ms, 1),
            # Time behind the other copies' requests plus the network, both ways.
            "queue_and_network_ms": round(max(0.0, round_trip_ms - devkit_ms), 1),
        })

    def _write_evidence(self, bye: dict[str, Any] | None, report: list[str]) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        with self.lock:  # copies may still record after a failure
            records = self._ordered_records() if self.plan else []
            timings, sessions = list(self.timings), list(self.sessions)
        (self.output / "episodes.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
        per_step = [record["simulator_seconds"] * 1e3 / record["steps"] for record in records
                    if record.get("steps") and record.get("simulator_seconds") is not None]
        summary = {
            "copies": self.copies_seen,
            "settings": self.plan.settings if self.plan else None,
            "episodes": self._total(),
            "recorded": len(records),
            "successes": sum(bool(record.get("success")) for record in records),
            "errored": sum(bool(record.get("error")) for record in records),
            "failure": self.failure[1] if self.failure else None,
            "wall_s": round(self._elapsed(), 1),
            "devkit_sessions": sessions,
            "devkit_bye": bye,
            "devkit_report": report,
            "requests": len(timings),
            "round_trip_ms": _percentiles([timing["round_trip_ms"] for timing in timings]),
            "devkit_ms": _percentiles([timing["devkit_ms"] for timing in timings]),
            "queue_and_network_ms": _percentiles([timing["queue_and_network_ms"] for timing in timings]),
            "simulator_ms_per_step": _percentiles(per_step),
            "per_request": timings,
        }
        (self.output / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")

    def _elapsed(self) -> float:
        return time.monotonic() - self.started


class BrokerClient:
    """A simulator copy's connection to its broker."""

    def __init__(self, port: int) -> None:
        self.connection = socket.create_connection(("127.0.0.1", port))
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def next_unit(self) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
        header, _ = self._exchange({"op": "next"})
        return (header["episodes"], header["settings"]) if header["op"] == "unit" else None

    def ask(self, episode: Mapping[str, Any], index: int, text: str,
            arrays: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """The DevKit's answer to one policy call. Raises RuntimeError with the DevKit's or broker's reason."""
        episode = {name: episode[name] for name in ("suite", "task", "episode", "seed")}
        header, answer = self._exchange({"op": "request", "episode": episode, "index": index, "text": text}, arrays)
        if header["op"] != "reply":
            raise RuntimeError(header.get("message"))
        return answer

    def record(self, record: Mapping[str, Any]) -> None:
        self._exchange({"op": "record", "record": dict(record)})

    def _exchange(self, header: dict[str, Any], arrays: Mapping[str, np.ndarray] | None = None):
        send_frame(self.connection, header, arrays)
        return receive_frame(self.connection)


def run_copy(port: int, run_unit: Callable[[list[dict[str, Any]], dict[str, Any], BrokerClient], None]) -> None:
    """Take units from the broker on the loopback `port` and run each until the broker says stop.

    `run_unit(episodes, settings, client)` runs the unit's episodes in order and calls `client.record` once per
    episode, with the error in the record when one failed.
    """
    client = BrokerClient(port)
    while unit := client.next_unit():
        run_unit(*unit, client)


def _key(episode: Mapping[str, Any]) -> tuple:
    return episode["suite"], episode["task"], episode["episode"]


def _percentiles(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=float)
    return {"p50": round(float(np.percentile(array, 50)), 2), "p90": round(float(np.percentile(array, 90)), 2),
            "max": round(float(array.max()), 2)}


def _stale(header: dict[str, Any], head: _Call | None, next_id: int) -> bool:
    """Whether an answer is for a request answered before: its id is below the oldest unanswered request's."""
    answer_id = header.get("id")
    if header.get("op") not in ("reply", "error") or not isinstance(answer_id, int) or isinstance(answer_id, bool):
        return False
    if head is None or head.header["op"] == "done":
        return 0 <= answer_id < next_id
    return 0 <= answer_id < head.header["id"]


def _shut_down(connection: socket.socket) -> None:
    """End a connection for both sides, waking a thread blocked on it."""
    try:
        connection.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def _send_quietly(connection: socket.socket, header: dict[str, Any]) -> None:
    try:
        send_frame(connection, header)
    except OSError:
        pass


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)

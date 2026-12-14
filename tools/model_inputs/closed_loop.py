"""Answer a simulator host's requests with the policy on a DevKit, for an accuracy run whose benchmark is a closed loop.

A closed-loop benchmark, such as LIBERO, scores a robot policy by the tasks it completes in a simulator. The
simulator and the benchmark's own evaluation loop run on a GPU machine, the simulator host, from
`tools/simulator_hosts`; the policy runs on the DevKit in the model's `accuracy.py`. The DevKit serves TCP on the
address in POLICY_HOST and POLICY_PORT, which both machines read, and the host connects to it, so the DevKit opens no
connection. The DevKit loads its model before it listens, so a port that answers means a policy that is ready. The
connection is plain TCP without a login: run it on a private network or through a tunnel, and set POLICY_HOST to the
address on that network, because the DevKit binds exactly that address and never all interfaces. When
SIMULATOR_HOST_TOKEN is set on either machine, both must hold the same token, which proves that both ends belong to
the same run; it is no password, because the DevKit sends it to the host that connects. Logs and reports call the
machine "the simulator host" and never carry an address, because a run's log may be public.

One connection carries the whole run. Once the host connects, the DevKit sends `hello` with the episodes it drew and
the policy's settings; the host answers `accept` or `reject`, then sends one `request` per policy call of every
episode, from all its simulator copies, and the DevKit answers each with `reply` or `error`, strictly in arrival
order. At the end the host sends `done` with one record per episode; the DevKit writes its report and answers `bye`
with its own timing and the report's files, which the host saves beside its own evidence. A connection that closes
before the host's first frame, or whose first frame is not `accept` or `reject`, such as a check that the port
answers, is ignored. After a dropped connection the host connects again; the DevKit sends `hello` with the same
session and `resume`, and the host sends the unanswered requests again in their order.

A frame is a 4-byte big-endian header length, a UTF-8 JSON header, then the arrays the header lists under `arrays`
(`[{"name", "dtype", "shape"}]`) as C-order little-endian bytes, in that order. In `bye`, each array is one file of
the report: its name is the file's name and its bytes are the file's, as uint8.
"""

from __future__ import annotations

import json
import math
import os
import select
import socket
import struct
import sys
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

PROTOCOL = 1
# The DevKit's address, the same on both machines: the DevKit serves on it and the host connects to it.
HOST_VARIABLE = "POLICY_HOST"
PORT_VARIABLE = "POLICY_PORT"
TOKEN_VARIABLE = "SIMULATOR_HOST_TOKEN"
# Addresses that bind every interface, which a server without a login must not do.
WILDCARD_HOSTS = {"", "0.0.0.0", "::", "*"}
# A header holds at most the episode list and records of one run, far below this.
MAX_HEADER_BYTES = 1 << 20
# A request holds a few camera images and a report a few files, far below this; a larger length is a broken or
# foreign peer.
MAX_PAYLOAD_BYTES = 64 << 20
DTYPES = {"bool", "uint8", "int32", "int64", "float16", "float32", "float64"}
# The host may still be starting when the DevKit is ready.
CONNECT_WAIT_S = 900.0
# After a dropped connection the host connects again for a minute, so the DevKit waits twice as long.
REJOIN_WAIT_S = 120.0
# From a connection to the host's accept: the host answers a hello at once, so 30 s covers a slow path, and a peer
# that sends nothing stops holding the DevKit.
HANDSHAKE_TIMEOUT_S = 30.0
# The same for a connection that arrives while the host is connected: the DevKit answers no request meanwhile, so a
# silent peer may hold it only briefly.
RECONNECT_HANDSHAKE_TIMEOUT_S = 5.0
# A host that stays silent this long without closing the connection, such as a hung host or a dead tunnel, counts as
# a lost connection. The host sends a request at least every few seconds while it runs episodes.
IDLE_LIMIT_S = 600.0


class ProtocolError(ConnectionError):
    """A peer sent a frame this protocol does not allow."""


@dataclass(frozen=True)
class Request:
    """One policy call: what the simulator observed in one episode, at its `index`-th call from 0."""

    id: int
    episode: dict[str, Any]
    index: int
    text: str
    arrays: dict[str, np.ndarray]


@dataclass(frozen=True)
class Run:
    """What a finished run returns: one record per episode, the host's `accept`, and the DevKit's own timing."""

    records: list[dict[str, Any]]
    host: dict[str, Any]
    devkit: dict[str, Any]


def send_frame(connection: socket.socket, header: Mapping[str, Any], arrays: Mapping[str, Any] | None = None) -> None:
    listed, payload = [], []
    for name, value in (arrays or {}).items():
        array = np.ascontiguousarray(value)
        array = array.astype(array.dtype.newbyteorder("<"), copy=False)
        if array.dtype.name not in DTYPES:
            raise ValueError(f"array {name!r} has dtype {array.dtype.name}: expected one of {sorted(DTYPES)}")
        listed.append({"name": name, "dtype": array.dtype.name, "shape": list(array.shape)})
        payload.append(array.tobytes())
    body = json.dumps({**header, "arrays": listed}, separators=(",", ":")).encode()
    if len(body) > MAX_HEADER_BYTES:
        raise ValueError(f"frame header of {len(body)} bytes is above {MAX_HEADER_BYTES}")
    connection.sendall(struct.pack(">I", len(body)) + body + b"".join(payload))


def receive_frame(
    connection: socket.socket, max_header_bytes: int = MAX_HEADER_BYTES, max_payload_bytes: int = MAX_PAYLOAD_BYTES
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """One frame. Raises ProtocolError for a frame outside the protocol or above the given sizes."""
    (length,) = struct.unpack(">I", _receive_exactly(connection, 4))
    if length > max_header_bytes:
        raise ProtocolError(f"frame header of {length} bytes is above {max_header_bytes}")
    try:
        header = json.loads(_receive_exactly(connection, length))
        if not isinstance(header, dict) or not isinstance(header.get("arrays"), list):
            raise TypeError("expected a JSON object with a list of arrays")
        listed = header.pop("arrays")
        layouts = [
            (str(entry["name"]), _dtype(entry["dtype"]), tuple(_size(size) for size in entry["shape"]))
            for entry in listed
        ]
    except (ValueError, KeyError, TypeError) as error:
        raise ProtocolError(f"malformed frame header: {error}") from error
    sizes = [dtype.itemsize * math.prod(shape) for _, dtype, shape in layouts]  # Python integers do not overflow
    if sum(sizes) > max_payload_bytes:
        raise ProtocolError(f"frame payload of {sum(sizes)} bytes is above {max_payload_bytes}")
    arrays = {
        name: np.frombuffer(_receive_exactly(connection, size), dtype).reshape(shape)
        for (name, dtype, shape), size in zip(layouts, sizes, strict=True)
    }
    return header, arrays


def address_from_environment(environment: Mapping[str, str] = os.environ) -> tuple[tuple[str, int], str]:
    """The DevKit's address from POLICY_HOST and POLICY_PORT, and the run's token from SIMULATOR_HOST_TOKEN, empty
    when it is unset. Both machines read the same three."""
    host, port = environment.get(HOST_VARIABLE, "").strip("[]"), environment.get(PORT_VARIABLE, "")
    if not host or not port:
        raise SystemExit(
            f"{HOST_VARIABLE} and {PORT_VARIABLE} must be set: this accuracy runs its benchmark on a simulator host "
            f"from tools/simulator_hosts, which connects to the DevKit at that address"
        )
    if host in WILDCARD_HOSTS:
        raise SystemExit(f"{HOST_VARIABLE} names every interface: set the DevKit's address on the network the "
                         f"simulator host reaches it through")
    if not port.isdigit() or not 0 < int(port) < 65536:
        raise SystemExit(f"{PORT_VARIABLE} is not a port number")  # the value stays out of the log
    return (host, int(port)), environment.get(TOKEN_VARIABLE, "")


def answer_requests(
    address: tuple[str, int],
    token: str,
    hello: Mapping[str, Any],
    answer: Callable[[Request], Mapping[str, np.ndarray]],
    report: Callable[[Run], Mapping[str, bytes]],
    *,
    connect_wait_s: float = CONNECT_WAIT_S,
    rejoin_wait_s: float = REJOIN_WAIT_S,
    idle_limit_s: float = IDLE_LIMIT_S,
) -> Run:
    """Serve on `address` until the simulator host connects, send `hello`, answer each request with `answer` in
    arrival order, and at `done` call `report`, which writes the DevKit's report and returns its files by name.

    `hello` holds the benchmark's fields, such as the drawn episodes; the protocol, token, session and resume flag
    are added here. An exception `answer` raises becomes that request's `error` reply, and the host decides what
    the episode then records. The files `report` returns travel to the host in `bye`; when `report` raises, `bye`
    carries the reason instead, and the exception propagates. A connection that drops, or on which the host sends
    nothing for `idle_limit_s`, is replaced by the host's next one within `rejoin_wait_s`; the caller keeps the
    model loaded across them.

    Raises:
        SystemExit: no host connects within `connect_wait_s`, it rejects the run, or it does not come back.
    """
    timing: dict[str, Any] = {"requests": 0, "errors": 0, "answer_ms": [], "first_request": None, "sessions": 0}
    link = _Link(address, {"op": "hello", **hello, "protocol": PROTOCOL, "token": token}, timing, idle_limit_s)
    _log("ready for the simulator host")
    deadline, waiting_for = time.monotonic() + connect_wait_s, f"no simulator host connected in {connect_wait_s:.0f} s"
    bye: tuple[dict[str, Any], dict[str, np.ndarray], BaseException | None] | None = None
    try:
        while True:
            if link.connection is None:
                link.wait_for_host(deadline, waiting_for)
            try:
                header, arrays = link.next_frame()
                if header.get("op") == "done":
                    run = Run(records=list(header["records"]), host=link.accepted, devkit=_devkit_timing(timing))
                    bye = bye or _bye(report, run, timing)  # a `done` sent again after a drop gets the same bye
                    send_frame(link.connection, bye[0], bye[1])
                    break
                if header.get("op") != "request":
                    raise ProtocolError(f"expected request or done, got {header.get('op')!r}")
                _answer(link.connection, header, arrays, answer, timing)
            except (OSError, ConnectionError) as error:
                if isinstance(error, TimeoutError):
                    error = ConnectionError(f"the host sent nothing for {idle_limit_s:.0f} s")
                _log(f"connection to the simulator host lost after {timing['requests']} requests ({error}); "
                     f"waiting for it to connect again")
                link.drop()
                deadline = time.monotonic() + rejoin_wait_s
                waiting_for = f"the simulator host did not come back within {rejoin_wait_s:.0f} s"
    finally:
        link.close()
    if bye[2] is not None:  # outside the handler above: a report that failed is no lost connection
        raise bye[2]
    return run


class _Link:
    """The DevKit's listener and its one connection to the simulator host."""

    def __init__(self, address: tuple[str, int], hello: dict[str, Any], timing: dict[str, Any],
                 idle_limit_s: float) -> None:
        family = socket.AF_INET6 if ":" in address[0] else socket.AF_INET
        # Exactly this address, never every interface: the connection has no login.
        self.listener = socket.create_server(address, family=family, backlog=4)
        self.hello = {**hello, "session": uuid.uuid4().hex}
        self.timing, self.idle_limit_s = timing, idle_limit_s
        self.connection: socket.socket | None = None
        self.accepted: dict[str, Any] = {}

    def wait_for_host(self, deadline: float, waiting_for: str) -> None:
        """Take the first connection whose peer accepts the hello, ignoring the ones that do not.

        Raises:
            SystemExit: `deadline` passed first, with `waiting_for` as the reason, or the host rejected the run.
        """
        while self.connection is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SystemExit(waiting_for)
            self.listener.settimeout(remaining)
            try:
                candidate, _ = self.listener.accept()  # its address stays out of the logs, which may be public
            except TimeoutError:
                continue
            self._handshake(candidate, HANDSHAKE_TIMEOUT_S)

    def next_frame(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """The host's next frame. A new connection that the host accepts meanwhile replaces the current one: the
        host connected again after losing it, and this side may not have seen it close."""
        deadline = time.monotonic() + self.idle_limit_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            ready, _, _ = select.select([self.connection, self.listener], [], [], remaining)
            if self.connection in ready:
                return receive_frame(self.connection)
            if self.listener in ready:
                self.listener.settimeout(RECONNECT_HANDSHAKE_TIMEOUT_S)
                try:
                    candidate, _ = self.listener.accept()
                except TimeoutError:
                    continue
                if self._handshake(candidate, RECONNECT_HANDSHAKE_TIMEOUT_S):
                    deadline = time.monotonic() + self.idle_limit_s

    def _handshake(self, candidate: socket.socket, timeout_s: float) -> bool:
        """Send the hello on a new connection and keep it when the host accepts; ignore a peer that closes or
        answers outside the protocol, such as a check that the port answers.

        Raises:
            SystemExit: the host rejected the run.
        """
        hello = {**self.hello, "resume": self.timing["sessions"] > 0}
        try:
            candidate.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            candidate.settimeout(timeout_s)
            send_frame(candidate, hello)
            accepted, _ = receive_frame(candidate, MAX_HEADER_BYTES, 0)
        except (OSError, ConnectionError) as error:
            _log(f"ignored a connection that sent no accept ({error})")
            candidate.close()
            return False
        if accepted.get("op") == "reject":
            candidate.close()
            raise SystemExit(f"the simulator host rejected the run: {accepted.get('reason')}")
        if accepted.get("op") != "accept":
            _log(f"ignored a connection whose first frame was {accepted.get('op')!r}, not accept")
            candidate.close()
            return False
        candidate.settimeout(self.idle_limit_s)
        if self.connection is not None:
            self.connection.close()
        self.connection, self.accepted = candidate, accepted
        self.timing["sessions"] += 1
        _log(f"the simulator host accepted session {hello['session']} ({self.timing['sessions']})")
        return True

    def drop(self) -> None:
        if self.connection is not None:
            self.connection.close()
        self.connection = None

    def close(self) -> None:
        self.drop()
        self.listener.close()


def _answer(connection: socket.socket, header: dict[str, Any], arrays: dict[str, np.ndarray],
            answer: Callable[[Request], Mapping[str, np.ndarray]], timing: dict[str, Any]) -> None:
    request = Request(id=int(header["id"]), episode=dict(header["episode"]), index=int(header["index"]),
                      text=str(header.get("text", "")), arrays=arrays)
    started = time.perf_counter()
    timing["first_request"] = timing["first_request"] or started
    try:
        outputs = dict(answer(request))
    except Exception as error:  # the policy's failure belongs to this episode, not to the connection
        timing["errors"] += 1
        _log(f"request {request.id} of {request.episode}: {type(error).__name__}: {error}")
        send_frame(connection, {"op": "error", "id": request.id, "message": f"{type(error).__name__}: {error}"})
        return
    milliseconds = (time.perf_counter() - started) * 1e3
    timing["requests"] += 1
    timing["answer_ms"].append(milliseconds)
    send_frame(connection, {"op": "reply", "id": request.id, "ms": round(milliseconds, 3)}, outputs)


def _bye(report: Callable[[Run], Mapping[str, bytes]], run: Run,
         timing: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray], BaseException | None]:
    """The `bye` frame: the DevKit's timing and its report's files, or the reason it wrote none."""
    try:
        files = {name: np.frombuffer(bytes(data), np.uint8) for name, data in report(run).items()}
    except (Exception, SystemExit) as error:  # SystemExit included: a run without a report still tells the host why
        _log(f"no report: {error}")
        return {"op": "bye", **_devkit_timing(timing), "report_error": str(error) or type(error).__name__}, {}, error
    return {"op": "bye", **_devkit_timing(timing)}, files, None


def _devkit_timing(timing: dict[str, Any]) -> dict[str, Any]:
    answered = np.asarray(timing["answer_ms"] or [0.0])
    wall_s = time.perf_counter() - timing["first_request"] if timing["first_request"] else 0.0
    return {
        "requests": timing["requests"],
        "errors": timing["errors"],
        "sessions": timing["sessions"],
        "answer_ms_p50": round(float(np.percentile(answered, 50)), 2),
        "answer_ms_p90": round(float(np.percentile(answered, 90)), 2),
        "answer_ms_max": round(float(answered.max()), 2),
        "busy_fraction": round(float(answered.sum()) / 1e3 / wall_s, 4) if wall_s > 0 else None,
    }


def _receive_exactly(connection: socket.socket, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        chunk = connection.recv(min(1 << 20, size - len(data)))
        if not chunk:
            raise ConnectionError("peer closed the connection")
        data += chunk
    return bytes(data)


def _size(value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"array dimension {value!r} is not a non-negative integer")
    return value


def _dtype(name: str) -> np.dtype:
    if name not in DTYPES:
        raise ValueError(f"dtype {name!r} is not one of {sorted(DTYPES)}")
    return np.dtype(name).newbyteorder("<")


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)

"""Answer a simulator host's requests with the policy on a DevKit, for an accuracy run whose benchmark is a closed loop.

A closed-loop benchmark, such as LIBERO, scores a robot policy by the tasks it completes in a simulator. The
simulator and the benchmark's own evaluation loop run on a GPU machine, the simulator host, from
`tools/simulator_hosts`; the policy runs on the DevKit in the model's `accuracy.py`. The DevKit dials out to the host
named by SIMULATOR_HOST_ENDPOINT, so it accepts no connection, and both ends prove the run is theirs with
SIMULATOR_HOST_TOKEN. The connection is plain TCP: run it on a private network or through a tunnel. Logs and reports
call the machine "the simulator host" and never carry its address, because a run's log may be public.

One connection carries the whole run. The DevKit sends `hello` with the episodes it drew and the policy's settings;
the host answers `accept` or `reject`, then sends one `request` per policy call of every episode, from all its
simulator copies, and the DevKit answers each with `reply` or `error`, strictly in arrival order. At the end the host
sends `done` with one record per episode, and the DevKit answers `bye` with its own timing. After a dropped
connection the DevKit dials again with the same session and `resume`, and the host sends the unanswered requests
again in their order.

A frame is a 4-byte big-endian header length, a UTF-8 JSON header, then the arrays the header lists under `arrays`
(`[{"name", "dtype", "shape"}]`) as C-order little-endian bytes, in that order.
"""

from __future__ import annotations

import json
import math
import os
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
ENDPOINT_VARIABLE = "SIMULATOR_HOST_ENDPOINT"
TOKEN_VARIABLE = "SIMULATOR_HOST_TOKEN"
# A header holds at most the episode list and records of one run, far below this.
MAX_HEADER_BYTES = 1 << 20
# A request holds a few camera images, far below this; a larger length is a broken or foreign peer.
MAX_PAYLOAD_BYTES = 64 << 20
DTYPES = {"bool", "uint8", "int32", "int64", "float16", "float32", "float64"}
# The host may still be starting when the DevKit job begins.
CONNECT_WAIT_S = 900.0
# After a dropped connection the host keeps the run for a minute, so a new dial must come sooner.
REDIAL_WAIT_S = 30.0
# Enough for a tunnel or a network path that drops and comes back a few times in a row; a host that drops the
# connection more often without answering anything in between is broken, and waiting longer only delays the failure.
REDIALS = 3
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


def host_from_environment(environment: Mapping[str, str] = os.environ) -> tuple[tuple[str, int], str]:
    """The simulator host's address and the run's token, from SIMULATOR_HOST_ENDPOINT and SIMULATOR_HOST_TOKEN."""
    endpoint = environment.get(ENDPOINT_VARIABLE, "")
    token = environment.get(TOKEN_VARIABLE, "")
    if not endpoint:
        raise SystemExit(
            f"{ENDPOINT_VARIABLE} is not set: this accuracy runs its benchmark on a simulator host started from "
            f"tools/simulator_hosts; set it to <simulator-host>:<port> and {TOKEN_VARIABLE} to the host's token"
        )
    host, _, port = endpoint.rpartition(":")
    if not host or not port.isdigit() or not 0 < int(port) < 65536:
        raise SystemExit(f"{ENDPOINT_VARIABLE} is not <simulator-host>:<port>")  # the value stays out of the log
    if not token:
        raise SystemExit(f"{TOKEN_VARIABLE} is not set: expected the token the simulator host was started with")
    return (host.strip("[]"), int(port)), token


def answer_requests(
    address: tuple[str, int],
    token: str,
    hello: Mapping[str, Any],
    answer: Callable[[Request], Mapping[str, np.ndarray]],
    *,
    connect_wait_s: float = CONNECT_WAIT_S,
    redials: int = REDIALS,
    idle_limit_s: float = IDLE_LIMIT_S,
) -> Run:
    """Dial the simulator host, send `hello`, answer each request with `answer` in arrival order until `done`.

    `hello` holds the benchmark's fields, such as the drawn episodes; the protocol, token, session and resume flag
    are added here. An exception `answer` raises becomes that request's `error` reply, and the host decides what
    the episode then records. A dropped connection, or one on which the host sends nothing for `idle_limit_s`, is
    dialled again, up to `redials` times in a row without an answered request between them; the caller keeps the
    model loaded across them.

    Raises:
        SystemExit: the host is unreachable, rejects the run, or is lost for good.
    """
    session = uuid.uuid4().hex
    # "drops" counts the connections lost since the last answered request: the re-dial budget is per outage.
    timing: dict[str, Any] = {"requests": 0, "errors": 0, "answer_ms": [], "first_request": None, "sessions": 0,
                              "drops": 0}
    wait_s = connect_wait_s
    while True:
        connection = _dial(address, wait_s, idle_limit_s)
        timing["sessions"] += 1
        try:
            send_frame(connection, {"op": "hello", **hello, "protocol": PROTOCOL, "token": token,
                                    "session": session, "resume": timing["sessions"] > 1})
            accepted, _ = receive_frame(connection)
            if accepted.get("op") == "reject":
                raise SystemExit(f"the simulator host rejected the run: {accepted.get('reason')}")
            if accepted.get("op") != "accept":
                raise ProtocolError(f"expected accept or reject, got {accepted.get('op')!r}")
            _log(f"the simulator host accepted session {session} ({timing['sessions']})")
            records = _serve(connection, answer, timing)
            return Run(records=records, host=accepted, devkit=_devkit_timing(timing))
        except (OSError, ConnectionError) as error:
            if isinstance(error, TimeoutError):
                error = ConnectionError(f"the host sent nothing for {idle_limit_s:.0f} s")
            timing["drops"] += 1
            if timing["drops"] > redials:
                raise SystemExit(f"lost the simulator host: {error}") from error
            _log(f"connection to the simulator host lost after {timing['requests']} requests ({error}); dialling again")
            wait_s = REDIAL_WAIT_S
        finally:
            connection.close()


def _serve(connection: socket.socket, answer: Callable[[Request], Mapping[str, np.ndarray]],
           timing: dict[str, Any]) -> list[dict[str, Any]]:
    while True:
        header, arrays = receive_frame(connection)
        operation = header.get("op")
        if operation == "done":
            send_frame(connection, {"op": "bye", **_devkit_timing(timing)})
            return list(header["records"])
        if operation != "request":
            raise ProtocolError(f"expected request or done, got {operation!r}")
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
            continue
        milliseconds = (time.perf_counter() - started) * 1e3
        timing["requests"] += 1
        timing["drops"] = 0
        timing["answer_ms"].append(milliseconds)
        send_frame(connection, {"op": "reply", "id": request.id, "ms": round(milliseconds, 3)}, outputs)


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


def _dial(address: tuple[str, int], wait_s: float, idle_limit_s: float) -> socket.socket:
    deadline = time.monotonic() + wait_s
    while True:
        try:
            connection = socket.create_connection(address, timeout=30)
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            connection.settimeout(idle_limit_s)
            return connection
        except OSError as error:
            if time.monotonic() >= deadline:
                raise SystemExit(f"cannot reach the simulator host in {wait_s:.0f} s: {error}") from error
            time.sleep(min(5.0, max(0.1, deadline - time.monotonic())))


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

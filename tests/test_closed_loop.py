"""Tests for the DevKit end of a closed-loop accuracy run: the frame format, the handshake, and the answer loop,
against a stand-in simulator host and a stand-in policy."""

from __future__ import annotations

import socket
import threading
from collections.abc import Callable

import numpy as np
import pytest
from model_inputs import closed_loop

TOKEN = "run-token"
EPISODE = {"suite": "libero_goal", "task": 3, "episode": 7, "seed": 1007}


def _listener() -> tuple[socket.socket, tuple[str, int]]:
    listener = socket.create_server(("127.0.0.1", 0))
    return listener, listener.getsockname()[:2]


def _host(
    listener: socket.socket, script: Callable[[socket.socket, dict], bool], hellos: list[dict]
) -> threading.Thread:
    """A stand-in simulator host: accept each dial and hand it with its hello to `script` until `script` is done."""

    def run() -> None:
        while True:
            connection, _ = listener.accept()
            with connection:
                hello, _ = closed_loop.receive_frame(connection)
                hellos.append(hello)
                if script(connection, hello):
                    return

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


def _request(connection: socket.socket, request_id: int, value: float) -> None:
    closed_loop.send_frame(
        connection,
        {"op": "request", "id": request_id, "episode": EPISODE, "index": request_id, "text": "open the drawer"},
        {"observation.state": np.full(8, value, np.float32)},
    )


def _echo_policy(request: closed_loop.Request) -> dict[str, np.ndarray]:
    return {"actions": np.full((50, 7), request.arrays["observation.state"][0], np.float32)}


@pytest.mark.parametrize(
    "arrays",
    [
        {},
        {"image": np.arange(12, dtype=np.uint8).reshape(2, 2, 3), "state": np.linspace(0, 1, 8, dtype=np.float32)},
        {"big_endian": np.arange(4, dtype=">f4"), "empty": np.zeros((0, 7), np.float32)},
    ],
)
def test_frame_round_trip_keeps_names_dtypes_shapes_and_values(arrays):
    left, right = socket.socketpair()

    closed_loop.send_frame(left, {"op": "request", "id": 1}, arrays)
    header, received = closed_loop.receive_frame(right)

    assert header == {"op": "request", "id": 1}
    assert list(received) == list(arrays)
    for name, array in arrays.items():
        assert received[name].dtype == array.dtype.newbyteorder("<")
        np.testing.assert_array_equal(received[name], array)


def _framed(body: bytes) -> bytes:
    return len(body).to_bytes(4, "big") + body


@pytest.mark.parametrize(
    "frame, error",
    [
        ((closed_loop.MAX_HEADER_BYTES + 1).to_bytes(4, "big"), "header of"),
        (_framed(b"{}"), "malformed"),
        (_framed(b"not json"), "malformed"),
        (_framed(b'{"arrays":[{"name":"x","dtype":"object","shape":[1]}]}'), "malformed"),
        (_framed(b'{"arrays":[{"name":"x","dtype":"uint8","shape":[99999999]}]}'), "payload of"),
        (_framed(b'{"arrays":[{"name":"x","dtype":"uint8","shape":[4294967296,4294967296]}]}'), "payload of"),
        (_framed(b"[]"), "malformed"),
        (_framed(b'"text"'), "malformed"),
        (_framed(b'{"arrays":{}}'), "malformed"),
        (_framed(b'{"arrays":[{"name":"x","dtype":"uint8","shape":[-1]}]}'), "malformed"),
        (_framed(b'{"arrays":[{"name":"x","dtype":"uint8","shape":[1.5]}]}'), "malformed"),
        (_framed(b'{"arrays":[7]}'), "malformed"),
    ],
)
def test_receive_frame_rejects_a_broken_or_oversized_frame(frame, error):
    left, right = socket.socketpair()
    left.sendall(frame)

    with pytest.raises(closed_loop.ProtocolError, match=error):
        closed_loop.receive_frame(right)


def test_receive_frame_applies_the_callers_limits():
    left, right = socket.socketpair()
    closed_loop.send_frame(left, {"op": "hello"}, {"x": np.zeros(1, np.uint8)})

    with pytest.raises(closed_loop.ProtocolError, match="payload of 1 bytes is above 0"):
        closed_loop.receive_frame(right, max_payload_bytes=0)
    left, right = socket.socketpair()
    closed_loop.send_frame(left, {"op": "hello", "pad": "x" * 100})
    with pytest.raises(closed_loop.ProtocolError, match="is above 64"):
        closed_loop.receive_frame(right, max_header_bytes=64)


def test_send_frame_rejects_an_unsupported_dtype():
    left, _ = socket.socketpair()

    with pytest.raises(ValueError, match="dtype complex64"):
        closed_loop.send_frame(left, {"op": "reply"}, {"x": np.zeros(1, np.complex64)})


@pytest.mark.parametrize(
    "environment, error",
    [
        ({}, "SIMULATOR_HOST_ENDPOINT is not set"),
        ({"SIMULATOR_HOST_ENDPOINT": "simhost"}, "is not <simulator-host>:<port>$"),
        ({"SIMULATOR_HOST_ENDPOINT": "simhost:0"}, "is not <simulator-host>:<port>$"),
        ({"SIMULATOR_HOST_ENDPOINT": "simhost:4000"}, "SIMULATOR_HOST_TOKEN is not set"),
    ],
)
def test_host_from_environment_names_what_is_missing(environment, error):
    with pytest.raises(SystemExit, match=error):
        closed_loop.host_from_environment(environment)


def test_host_from_environment_reads_address_and_token():
    environment = {"SIMULATOR_HOST_ENDPOINT": "[::1]:4000", "SIMULATOR_HOST_TOKEN": TOKEN}

    address, token = closed_loop.host_from_environment(environment)

    assert (address, token) == (("::1", 4000), TOKEN)


def test_answer_requests_answers_in_arrival_order_and_returns_the_records():
    listener, address = _listener()
    hellos, replies = [], []

    def script(connection, hello):
        closed_loop.send_frame(connection, {"op": "accept", "copies": 3})
        for request_id in range(6):  # three copies' requests, interleaved as they arrive
            _request(connection, request_id, float(request_id))
        for _ in range(6):
            replies.append(closed_loop.receive_frame(connection))
        closed_loop.send_frame(connection, {"op": "done", "records": [{"episode": 7, "success": True}]})
        replies.append(closed_loop.receive_frame(connection))
        return True

    host = _host(listener, script, hellos)
    run = closed_loop.answer_requests(address, TOKEN, {"benchmark": "libero", "episodes": [[1, 2, 3]]}, _echo_policy)
    host.join(10)

    assert hellos[0]["protocol"] == closed_loop.PROTOCOL
    assert (hellos[0]["token"], hellos[0]["resume"], hellos[0]["episodes"]) == (TOKEN, False, [[1, 2, 3]])
    assert [header["id"] for header, _ in replies[:6]] == list(range(6))
    assert [float(arrays["actions"][0, 0]) for _, arrays in replies[:6]] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert replies[6][0]["op"] == "bye" and replies[6][0]["requests"] == 6
    assert run.records == [{"episode": 7, "success": True}]
    assert run.host["copies"] == 3


def test_answer_requests_turns_a_policy_failure_into_an_error_reply_and_continues():
    listener, address = _listener()
    replies = []

    def failing_policy(request):
        if request.id == 0:
            raise RuntimeError("model timed out")
        return _echo_policy(request)

    def script(connection, hello):
        closed_loop.send_frame(connection, {"op": "accept"})
        _request(connection, 0, 1.0)
        _request(connection, 1, 2.0)
        replies.extend(closed_loop.receive_frame(connection)[0] for _ in range(2))
        closed_loop.send_frame(connection, {"op": "done", "records": []})
        closed_loop.receive_frame(connection)
        return True

    host = _host(listener, script, [])
    run = closed_loop.answer_requests(address, TOKEN, {}, failing_policy)
    host.join(10)

    assert replies[0] == {"op": "error", "id": 0, "message": "RuntimeError: model timed out"}
    assert replies[1]["op"] == "reply" and replies[1]["id"] == 1
    assert run.devkit["errors"] == 1 and run.devkit["requests"] == 1


def test_answer_requests_resumes_the_same_session_after_a_drop():
    listener, address = _listener()
    hellos, answered = [], []

    def policy(request):
        answered.append(request.id)
        return _echo_policy(request)

    def script(connection, hello):
        closed_loop.send_frame(connection, {"op": "accept"})
        if not hello["resume"]:
            _request(connection, 0, 1.0)
            closed_loop.receive_frame(connection)
            _request(connection, 1, 2.0)
            return False  # the connection drops before request 1's reply arrives
        _request(connection, 1, 2.0)  # the host sends the unanswered request again
        closed_loop.receive_frame(connection)
        closed_loop.send_frame(connection, {"op": "done", "records": [{"episode": 7, "success": False}]})
        closed_loop.receive_frame(connection)
        return True

    host = _host(listener, script, hellos)
    run = closed_loop.answer_requests(address, TOKEN, {}, policy)
    host.join(10)

    assert [hello["resume"] for hello in hellos] == [False, True]
    assert hellos[0]["session"] == hellos[1]["session"]
    assert answered.count(0) == 1 and answered[-1] == 1
    assert run.records == [{"episode": 7, "success": False}] and run.devkit["sessions"] == 2


def test_answer_requests_dials_again_when_the_host_goes_silent():
    listener, address = _listener()
    hellos, held = [], []

    def script(connection, hello):
        closed_loop.send_frame(connection, {"op": "accept"})
        if not hello["resume"]:
            held.append(connection.dup())  # a hung host: the connection stays open and nothing arrives
            return False
        closed_loop.send_frame(connection, {"op": "done", "records": [{"episode": 7, "success": True}]})
        closed_loop.receive_frame(connection)
        return True

    host = _host(listener, script, hellos)
    run = closed_loop.answer_requests(address, TOKEN, {}, _echo_policy, idle_limit_s=0.3)
    host.join(10)
    held[0].close()

    assert [hello["resume"] for hello in hellos] == [False, True]
    assert run.records == [{"episode": 7, "success": True}] and run.devkit["sessions"] == 2


def test_answer_requests_stops_on_a_reject_with_the_reason():
    listener, address = _listener()

    def script(connection, hello):
        closed_loop.send_frame(connection, {"op": "reject", "reason": "wrong token"})
        return True

    _host(listener, script, [])

    with pytest.raises(SystemExit, match="rejected the run: wrong token"):
        closed_loop.answer_requests(address, "other", {}, _echo_policy)


def test_answer_requests_gives_up_after_its_redials():
    listener, address = _listener()

    def script(connection, hello):
        closed_loop.send_frame(connection, {"op": "accept"})
        return False  # every session drops at once

    _host(listener, script, [])

    with pytest.raises(SystemExit, match="lost the simulator host"):
        closed_loop.answer_requests(address, TOKEN, {}, _echo_policy, redials=2)


def test_answer_requests_reports_an_unreachable_host():
    listener, address = _listener()
    listener.close()

    with pytest.raises(SystemExit, match="cannot reach the simulator host") as stopped:
        closed_loop.answer_requests(address, TOKEN, {}, _echo_policy, connect_wait_s=0.2)
    assert address[0] not in str(stopped.value) and str(address[1]) not in str(stopped.value)

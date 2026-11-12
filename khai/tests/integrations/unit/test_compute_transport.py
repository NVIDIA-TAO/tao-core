# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict JSON-RPC envelopes; WebSocket framing is delegated to the library."""

import json

import pytest

from khai.core.errors import ValidationError
from khai.integrations.compute.channel import (
    RpcMessage,
    RpcProtocolError,
    decode_message,
    encode_message,
    rpc_error,
    rpc_request,
    rpc_result,
)
from khai.integrations.compute.transport import MAX_FRAME_BYTES, reconnect_delay, validate_timeout


@pytest.mark.parametrize("payload", ['{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}', "{", b"{}"])
def test_malformed_json_has_safe_parse_error(payload):
    with pytest.raises(RpcProtocolError) as caught:
        decode_message(payload)
    assert caught.value.rpc_code == -32700
    assert caught.value.__context__ is None


@pytest.mark.parametrize(
    "value",
    [
        [],
        {},
        {"jsonrpc": "2.0", "id": None, "method": "worker.submit", "params": {}},
        {"jsonrpc": "1.0", "id": 1, "result": {}},
        {"jsonrpc": "2.0", "id": True, "result": {}},
        {"jsonrpc": "2.0", "id": 1, "result": {}, "error": {}},
        {"jsonrpc": "2.0", "id": 1, "error": {"code": True, "message": "error"}},
        {"jsonrpc": "2.0", "id": 1},
        {"jsonrpc": "2.0", "id": 1, "method": "worker.submit", "params": "not-object"},
        {"jsonrpc": "2.0", "id": 1, "method": "worker.submit", "result": {}},
    ],
)
def test_invalid_envelope_is_not_a_domain_result(value):
    with pytest.raises(RpcProtocolError) as error:
        decode_message(json.dumps(value))
    assert error.value.rpc_code == -32600


@pytest.mark.parametrize(
    "message",
    [
        rpc_request("worker.register", {"worker_id": "w"}, "register"),
        rpc_result("job-1", {"state": "accepted"}),
        rpc_error("job-1", -32602, "Invalid parameters"),
        rpc_error(None, -32700, "Parse error"),
        rpc_error(
            "register", -32001, "Busy", data={"code": "worker_connection_limit", "retryable": True}
        ),
        RpcMessage({"jsonrpc": "2.0", "method": "notice", "params": {}}),
    ],
)
def test_jsonrpc_roundtrip(message):
    assert decode_message(encode_message(message)) == message


def test_outgoing_and_incoming_byte_limits():
    with pytest.raises(ValidationError) as error:
        encode_message(rpc_result("j", {"text": "x" * MAX_FRAME_BYTES}))
    assert error.value.code == "worker_frame_too_large"
    with pytest.raises(RpcProtocolError):
        decode_message(" " * (MAX_FRAME_BYTES + 1))


@pytest.mark.parametrize("value", [0, -1, True, float("inf"), float("nan")])
def test_deadlines_are_finite_positive(value):
    with pytest.raises(ValidationError):
        validate_timeout(value)


def test_reconnect_backoff_remains_capped_during_long_outages():
    assert [reconnect_delay(n, 1) for n in range(1, 8)] == [1, 2, 4, 8, 16, 30, 30]
    assert reconnect_delay(10**6, 1) == 30

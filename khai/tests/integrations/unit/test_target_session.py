# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An interrupted or malformed transfer must never release a private command or publish outputs."""

import asyncio
import base64
import hashlib
import json
from dataclasses import replace

import pytest

from khai.core.contracts.targets import MAX_BATCH_BYTES, MAX_FILE_BYTES, WIRE_SCHEMA
from khai.core.errors import KhaiError, ProviderError, ValidationError
from khai.integrations.compute.target_session import (
    _CHUNK,
    TargetFrame,
    TargetTransfer,
    worker_exchange,
)

_MESSAGE = {
    "schema": WIRE_SCHEMA, "job_id": "0" * 32, "image": "test/worker@sha256:" + "a" * 64,
    "device": None, "timeout_seconds": 30, "interpreter": "python", "script": "private = 123",
    "argv": [], "inputs": [], "artifacts": [],
}
_RESULT = {
    "exit_code": 0, "stdout": "hello", "stderr": "", "stopped": None,
    "stdout_bytes": 5, "stderr_bytes": 0, "truncated": False,
}


def _item(name, data):
    return {"name": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _frame(transfer, stream, **kwargs):
    return TargetFrame(request_id="test", digest=transfer.digest, stream=stream, **kwargs)


def _result(**changes):
    info = {
        **_RESULT, "job_id": _MESSAGE["job_id"], "schema": WIRE_SCHEMA, "cleanup": "confirmed",
        "artifacts": [], **changes,
    }
    return base64.b64encode(json.dumps(info, sort_keys=True, separators=(",", ":")).encode()).decode()


def test_digest_binds_command_files_and_random_nonce_without_revealing_source(tmp_path):
    transfer = TargetTransfer(_MESSAGE, {}, tmp_path)
    assert transfer.digest != TargetTransfer(_MESSAGE, {}, tmp_path).digest
    reply = transfer.answer(_frame(transfer, "command"))
    data = base64.b64decode(reply.data, validate=True)
    assert hashlib.sha256(data).hexdigest() == transfer.digest
    assert json.loads(data)["message"] == _MESSAGE
    assert reply.data not in repr(reply) and _MESSAGE["script"] not in repr(transfer)
    with pytest.raises(ValidationError):
        transfer.answer(_frame(transfer, "command"))
    with pytest.raises(ProviderError):
        transfer.finish()


def test_exact_quota_supported_without_buffering_entire_batch(tmp_path):
    manifest = [dict(_item(str(i), b""), size=MAX_FILE_BYTES) for i in range(2)]
    assert sum(row["size"] for row in manifest) == MAX_BATCH_BYTES
    files = {row["name"]: tmp_path / row["name"] for row in manifest}
    TargetTransfer(dict(_MESSAGE, inputs=manifest), files, tmp_path)
    for rows in ([dict(manifest[0], size=MAX_FILE_BYTES + 1)], [*manifest, _item("2", b"x")]):
        with pytest.raises(ValidationError):
            TargetTransfer(dict(_MESSAGE, inputs=rows), {item["name"]: tmp_path for item in rows}, tmp_path)
    with pytest.raises(ValidationError):
        TargetTransfer(dict(_MESSAGE, inputs=manifest), {}, tmp_path)
    with pytest.raises(ValidationError):
        TargetTransfer(dict(_MESSAGE, device=0), {}, tmp_path)
    with pytest.raises(ValidationError):
        TargetFrame(request_id="test", digest="a"*64, stream="artifact", data="a"*(_CHUNK * 4 // 3 + 1))


@pytest.mark.parametrize("changes", [
    {"schema": "other"}, {"job_id": "1"*32}, {"cleanup": "uncertain"}, {"stdout": "a" * 8401},
    {"stdout_bytes": -1}, {"stderr_bytes": False}, {"stopped": "unexpected"}, {"stdout": 1},
    {"exit_code": None}, {"unexpected": "field"}, {"error": "private /path"},
    {"artifacts": [_item("../out", b"x")]}, {"artifacts": [_item("unapproved", b"x")]},
])
def test_incomplete_unapproved_or_untrusted_result_fails_closed(tmp_path, changes):
    transfer = TargetTransfer(_MESSAGE, {}, tmp_path)
    transfer.answer(_frame(transfer, "command"))
    with pytest.raises(ValidationError):
        transfer.answer(_frame(transfer, "result", data=_result(**changes)))
    with pytest.raises(ProviderError):
        transfer.finish()


@pytest.mark.parametrize("change", ["ordering", "digest", "offset", "index", "content", "length", "link"])
def test_artifact_requires_ordered_verified_chunks_and_private_staging(tmp_path, change):
    name = "nested/out"
    transfer = TargetTransfer(dict(_MESSAGE, artifacts=[name]), {}, tmp_path)
    transfer.answer(_frame(transfer, "command"))
    ack = _frame(transfer, "result", data=_result(artifacts=[_item(name, b"x")]))
    if change != "ordering":
        transfer.answer(ack)
    frame = _frame(transfer, "artifact", data=base64.b64encode(b"x").decode())
    if change == "link":
        (tmp_path / "nested").symlink_to(tmp_path)
    if change in ("offset", "index"):
        frame = replace(frame, **{change: 1})
    if change == "digest":
        frame = replace(frame, digest="0"*64)
    if change in ("content", "length"):
        frame = replace(frame, data="eQ==" if change == "content" else "")
    with pytest.raises(ValidationError):
        transfer.answer(frame)
    with pytest.raises(ProviderError):
        transfer.finish()
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("failure", ["header", "input", "source", "cancelled", "lost", "mismatch"])
def test_worker_never_completes_after_corruption_cancellation_or_lost_reply(tmp_path, failure):
    message = dict(_MESSAGE, inputs=[_item("model", b"original")])
    source = tmp_path / "source"
    source.write_bytes(b"modified" if failure == "source" else b"original")
    transfer = TargetTransfer(message, {"model": source}, tmp_path)
    calls = []

    async def ask(request):
        calls.append(request.stream)
        reply = transfer.answer(request)
        if failure == "header" and request.stream == "command":
            return replace(reply, data="eA==")
        if failure == "input" and request.stream == "input":
            return replace(reply, data=base64.b64encode(b"corrupt!").decode())
        if failure == "lost":
            raise ConnectionError("private diagnostics")
        if failure == "mismatch":
            return replace(reply, request_id="another")
        return reply

    async def run():
        exchange = worker_exchange(ask)
        with pytest.raises(KhaiError) as failure_info:
            await asyncio.to_thread(
                exchange.stage, transfer.digest, tmp_path, cancelled=lambda: failure == "cancelled",
            )
        assert "private" not in str(failure_info.value)

    asyncio.run(run())
    assert calls.count("command") == int(failure != "cancelled")
    with pytest.raises(ProviderError):
        transfer.finish()


@pytest.mark.parametrize("case", ["missing", "link", "failed", "cancelled", "error", "lost"])
def test_worker_emits_no_files_after_failed_run_or_unsafe_output(tmp_path, case):
    message = dict(_MESSAGE, artifacts=["output"])
    transfer = TargetTransfer(message, {}, tmp_path)
    transfer.answer(_frame(transfer, "command"))
    if case == "link":
        (tmp_path / "output").symlink_to(tmp_path)
    result = dict(_RESULT)
    if case == "failed":
        result["exit_code"] = 1
    if case == "cancelled":
        result.update(exit_code=None, stopped="cancelled")
    if case == "error":
        result.update(exit_code=None, error="target_setup_failed")

    async def ask(request):
        assert request.stream == "result"
        if case == "lost":
            raise ConnectionError
        return transfer.answer(request)

    async def run():
        exchange = worker_exchange(ask)
        await asyncio.to_thread(exchange.publish, transfer.digest, message, result, tmp_path)

    if case == "lost":
        with pytest.raises(ProviderError):
            asyncio.run(run())
        with pytest.raises(ProviderError):
            transfer.finish()
        return
    asyncio.run(run())
    if case in ("missing", "link"):
        result["error"] = "invalid_artifact"
    assert transfer.finish() == {**result, "cleanup": "confirmed", "artifacts": []}

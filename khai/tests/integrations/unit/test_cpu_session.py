# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Session payload integrity, concurrency, stop and release regression tests."""

import asyncio
import base64
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.errors import ProviderError, ValidationError
from khai.core.interfaces.sandbox import MAX_SESSION_ARGV_BYTES, MAX_SESSION_SCRIPT_BYTES, MAX_SNAPSHOT_BYTES
from khai.integrations.compute.cpu_jobs import (
    decode_cpu_command,
    session_command,
    session_requests,
    validate_cpu_job,
)
from khai.integrations.compute.cpu_session import SessionFrame, SessionReply, SessionTransfer, transfer
from khai.integrations.sandbox.cpu import CpuSession

CPU = WorkerRegistration(
    worker_id="worker", target_id="cpu", instance_id="instance", runtime="openshell",
    scope=AccessScope(user_id="user", workspace_id="workspace"),
)
IMAGE = "approved@sha256:" + "a" * 64


def _session(**changes):
    values = dict(
        workspace=b"{}", inputs=b"[]", interpreter="bash", script="private" * 5000, argv=(),
        timeout_seconds=30,
    )
    return session_requests(CPU, IMAGE, "one", **{**values, **changes})


def test_private_command_and_both_snapshots_are_bound_by_one_ticket():
    project, job, ticket, raw = _session()
    assert all("private" not in str(value) for value in (project, job, ticket))
    decoded = decode_cpu_command(ticket, validate_cpu_job(job.container, IMAGE))
    assert decoded.session and not decoded.argv and not decoded.stdin
    assert session_command(decoded, raw).stdin == b"private" * 5000
    assert "private" not in repr(session_command(decoded, raw))
    assert _session(inputs=b"[{}]")[1] != job and _session(workspace=b'{"a":null}')[1] != job
    with pytest.raises(ValidationError):
        session_command(decoded, raw + b" ")
    with pytest.raises(ValidationError):
        decode_cpu_command(ticket + b" ", hashlib.sha256(ticket + b" ").hexdigest())


@pytest.mark.parametrize("change", [
    {"workspace": b"x" * (MAX_SNAPSHOT_BYTES + 1)}, {"inputs": b""},
    {"interpreter": "argv", "argv": ("q" * MAX_SESSION_ARGV_BYTES,), "script": ""},
    {"script": "π" * (MAX_SESSION_SCRIPT_BYTES // 2 + 1)},
    {"script": "\x01" * MAX_SESSION_SCRIPT_BYTES},
])
def test_enforced_session_limits(change):
    with pytest.raises(ValidationError):
        _session(**change)


def _frame(stream, part=b"", **kw):
    return SessionFrame(
        request_id="id", digest="1" * 64, stream=stream, data=base64.b64encode(part).decode(),
        **{"offset": 0, **kw},
    )


def test_reject_unordered_or_partial_data_and_wrong_output_counts():
    outputs = []
    stream = SessionTransfer(b"cmd", b"{}", b"[]", lambda name, value: outputs.append((name, value)))
    with pytest.raises(ValidationError):
        stream.answer(_frame("stdout", b"before"))
    for name in ("command", "inputs", "workspace"):
        assert stream.answer(_frame(name)).complete
        with pytest.raises(ValidationError):
            stream.answer(_frame(name))
    stream.answer(_frame("stdout", b"ok"))
    with pytest.raises(ValidationError):
        stream.answer(_frame("commit", b"x", offset=5))
    with pytest.raises(ProviderError):
        stream.finish(2, 0)
    stream.answer(_frame("commit", b"{}",
                         checksum=hashlib.sha256(b"{}").hexdigest()))
    with pytest.raises(ValidationError):
        stream.answer(_frame("stderr", b"late"))
    assert outputs == [("stdout", b"ok")]
    with pytest.raises(ProviderError):
        stream.finish(0, 2)
    assert stream.finish(2, 0) == b"{}"


def test_reject_corrupt_and_invalid_uploads():
    stream = SessionTransfer(b"cmd", b"{}", b"[]", None)
    for name in ("command", "inputs", "workspace"):
        stream.answer(_frame(name))
    with pytest.raises(ValidationError):
        stream.answer(
            SessionFrame(request_id="q", digest="a" * 64, stream="stdout", offset=0, data="*")
        )
    with pytest.raises(ValidationError):
        stream.answer(_frame("commit", b"{}", checksum="a" * 64))
    with pytest.raises(ProviderError):
        stream.finish(0, 0)


def test_reject_truncated_intermediate_or_oversized_downloads():
    async def incomplete(frame):
        return SessionReply(request_id=frame.request_id, complete=False, data="YQ==")

    with pytest.raises(ValidationError):
        asyncio.run(transfer(incomplete, "a" * 64, "workspace", b""))
    with pytest.raises(ValidationError):
        SessionReply(request_id="id", complete=False, data="a" * 300000)


def _provider(tmp_path):
    return CpuSession(SimpleNamespace(workers=lambda: (CPU,)), tmp_path, IMAGE)


def test_uncertain_cleanup_quarantines_owner_and_removes_private_inputs(tmp_path):
    async def scenario():
        provider = _provider(tmp_path)
        await provider.prepare_inputs("a", b'[{"note":["YQ==",false]}]',
                                      project_ids=("a" * 64,), work_id="f" * 64)
        jobs = AsyncMock(side_effect=[
            ProviderError("cleanup_uncertain", "unconfirmed"),
            ({"cleanup": "confirmed", "exit_code": 0}, b"{}"),
        ])
        provider._jobs.run_session = jobs
        with pytest.raises(ProviderError) as error:
            await provider.run("a", "bash", "echo hello", 15)
        assert error.value.code == "cleanup_uncertain" and not provider.has_inputs("a")
        with pytest.raises(ProviderError) as error:
            await provider.run_argv("a", ("true",), 15)
        assert error.value.code == "sandbox_quarantined"
        with pytest.raises(ProviderError, match="Reconcile"):
            await provider.release_inputs("a")
        with pytest.raises(ProviderError) as error:
            await provider.append_inputs(
                "a", b'[{"a":["YQ==",false]}]', project_ids=("a" * 64,), work_id="f" * 64,
            )
        assert error.value.code == "sandbox_quarantined" and not provider.has_inputs("a")
        assert (await provider.run_argv("b", ("true",), 15))["exit_code"] == 0
        assert jobs.await_count == 2
        await provider.close()

    asyncio.run(scenario())


def test_waiting_owner_cancellation_and_detach_cannot_restore_old_state(tmp_path):
    async def scenario():
        provider = _provider(tmp_path)
        started, complete, signal = asyncio.Event(), asyncio.Event(), asyncio.Event()
        workspaces = []

        async def launch(*args, **kw):
            workspaces.append(kw["workspace"])
            started.set()
            await complete.wait()
            return {"cleanup": "confirmed", "exit_code": 0}, b'{"secret":null}'

        provider._jobs.run_session = launch
        active = asyncio.create_task(provider.run("first", "bash", "echo hi", 6))
        await started.wait()
        queued = asyncio.create_task(provider.run_process("other", "bash", "exit", 6, None, signal))
        await asyncio.sleep(0)
        signal.set()
        assert (await queued)["stopped"] == "cancelled"
        detach = asyncio.create_task(provider.release_inputs("first"))
        await asyncio.sleep(0)
        assert not detach.done()
        complete.set()
        await asyncio.gather(active, detach)
        await provider.run("first", "bash", "true", 6)
        assert workspaces == [b"{}", b"{}"]
        await provider.close()
        with pytest.raises(ProviderError, match="unavailable"):
            await provider.run("first", "bash", "true", 6)

    asyncio.run(scenario())


def test_append_keeps_original_indexes_and_scratch_for_worker_and_provenance(tmp_path):
    async def scenario():
        provider = _provider(tmp_path)
        provider._MAX_OWNERS = 1
        scratch = b'{"answer":["NDI=",false]}'
        provider._jobs.run_session = AsyncMock(return_value=({"cleanup": "confirmed"}, scratch))
        first = {"note": ["YQ==", False]}
        second = {"src/run.sh": ["Yg==", True]}
        third = {"note": ["Yw==", False]}
        await provider.prepare_inputs(
            "a", json.dumps([first]).encode(), project_ids=("1" * 64,), work_id="f" * 64,
        )
        await provider.run("a", "python", "pass", 5)
        original = provider.describe("a")
        assert await provider.append_inputs(
            "a", json.dumps([second, third]).encode(), project_ids=("2" * 64, "3" * 64), work_id="f" * 64,
        ) == (1, 2)
        assert not provider.has_inputs("b")
        description = provider.describe("a")
        assert description["work_id"] == original["work_id"]
        assert description["project_ids"] == ["1" * 64, "2" * 64, "3" * 64]
        fingerprints = description["inputs_at_grant"]
        assert fingerprints[:1] == original["inputs_at_grant"]
        assert [record["index"] for record in fingerprints] == [0, 1, 2]
        assert fingerprints[2]["sha256"] == hashlib.sha256(b'{"note":["Yw==",false]}').hexdigest()
        await provider.run("a", "python", "pass", 5)
        sent = provider._jobs.run_session.await_args.kwargs
        assert sent["workspace"] == scratch
        assert json.loads(sent["inputs"]) == [first, second, third]
        await provider.release_inputs("a")
        await provider.run("a", "python", "pass", 5)
        sent = provider._jobs.run_session.await_args.kwargs
        assert (sent["workspace"], sent["inputs"]) == (b"{}", b"[]")
        await provider.close()

    asyncio.run(scenario())


def test_append_after_started_job_keeps_its_pending_workspace_and_serializes_new_grants(tmp_path):
    async def scenario():
        provider = _provider(tmp_path)
        started, finish = asyncio.Event(), asyncio.Event()
        scratch = b'{"result":["NDI=",false]}'
        sent = []

        async def launch(*args, **kw):
            sent.append(kw)
            started.set()
            await finish.wait()
            return {"cleanup": "confirmed"}, scratch

        provider._jobs.run_session = launch
        job = asyncio.create_task(provider.run("a", "bash", "true", 5))
        await started.wait()
        incoming = [
            asyncio.create_task(provider.append_inputs(
                "a", json.dumps([{key: ["", False]}]).encode(), project_ids=(key * 64,), work_id="f" * 64,
            ))
            for key in ("a", "b", "c")
        ]
        await asyncio.sleep(0)
        assert not any(task.done() for task in incoming)
        incoming[1].cancel()
        finish.set()
        await job
        first, cancelled, second = await asyncio.gather(*incoming, return_exceptions=True)
        assert (first, second) == ((0,), (1,))
        assert isinstance(cancelled, asyncio.CancelledError)
        await provider.run("a", "bash", "true", 5)
        assert sent[0]["inputs"] == b"[]"
        assert sent[1]["workspace"] == scratch
        assert json.loads(sent[1]["inputs"]) == [{"a": ["", False]}, {"c": ["", False]}]
        await provider.close()
        with pytest.raises(ProviderError) as failure:
            await provider.append_inputs(
                "a", b'[{"note":["YQ==",false]}]', project_ids=("a" * 64,), work_id="f" * 64,
            )
        assert failure.value.code == "sandbox_unavailable" and not provider.has_inputs("a")

    asyncio.run(scenario())


@pytest.mark.parametrize("reason", ["duplicate", "work", "roots", "entries", "bytes", "invalid"])
def test_append_rejections_never_publish_partial_inputs(tmp_path, reason):
    async def scenario():
        provider = _provider(tmp_path)
        old = {"dir/file": ["", False]}
        new = {"a": ["", False]}
        keys, work = ("2" * 64,), "f" * 64
        if reason == "duplicate":
            keys = ("2" * 64, "1" * 64)
        elif reason == "work":
            work = "e" * 64
        elif reason == "roots":
            keys = tuple(char * 64 for char in "23456789")
        elif reason == "entries":
            # Both batches fit individually. Two distinct implicit directories push the total over.
            new = {f"dir/{i}": ["", False] for i in range(4094)}
        elif reason == "bytes":
            encoded = base64.b64encode(b"x" * (1024 * 1024)).decode()
            old = new = {str(i): [encoded, False] for i in range(3)}
        payload = json.dumps([new] * len(keys)).encode() if reason != "invalid" else b"invalid"
        raw = json.dumps([old]).encode()
        assert await provider.append_inputs("a", raw, project_ids=("1" * 64,), work_id="f" * 64) == (0,)
        published = provider.describe("a")
        with pytest.raises(ValidationError) as failure:
            await provider.append_inputs("a", payload, project_ids=keys, work_id=work)
        assert failure.value.code == "invalid_host_inputs"
        assert provider.describe("a") == published
        provider._jobs.run_session = AsyncMock(return_value=({"cleanup": "confirmed"}, b"{}"))
        await provider.run("a", "python", "pass", 5)
        assert provider._jobs.run_session.await_args.kwargs["inputs"] == raw
        await provider.close()

    asyncio.run(scenario())

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end controller tests with real pipes, journal and worker protocol, without SSH or CUDA."""

import asyncio
import hashlib
import json
import os
import sys

import pytest

from khai.core.errors import ValidationError
from khai.integrations.sandbox import targets
from khai.integrations.sandbox.target_transport import Worker

_OWNER = "c" * 64
_IMAGE = "registry.example/worker@sha256:" + "5" * 64
_JOB = {"target": "host_cpu", "script": "print(42)"}


def _root(tmp_path):
    root = tmp_path / "workers"
    root.mkdir(mode=0o700)
    entries = {
        k: {"image": _IMAGE, "host": "worker@" + k.replace("_", "-"), "device": device, "architecture": arch}
        for k, arch, device in (
            ("host_cpu", "x86_64", None),
            ("host_gpu", "x86_64", 1),
            ("edge_gpu", "aarch64", 0),
        )
    }
    for name in ("known_hosts", "identity", "targets.json"):
        path = root / name
        path.write_text(
            json.dumps({"schema": "khai.targets.v1", "targets": entries})
            if name == "targets.json"
            else "private-test-fixture"
        )
        path.chmod(0o600)
    return root


@pytest.fixture
def controller(tmp_path):
    return targets.TargetExecution(_root(tmp_path))


def _approve(controller, args, interpreter="python"):
    request = asyncio.run(controller.request(_OWNER, interpreter, args))
    assert request["state"] == "pending"
    controller.store.decide(request["approval_id"], True)
    return {**args, "approval_id": request["approval_id"]}


def _execute(controller, args, interpreter="python", owner=_OWNER):
    return asyncio.run(controller.execute(owner, interpreter, args, lambda _: None, asyncio.Event()))


# Python imports the production protocol and storage path handling. The test replaces only Docker.
_FIXTURE = """
import json, sys, select
from pathlib import Path
sys.path[:] = json.loads(sys.argv[1])
from khai.integrations.sandbox import target_worker
def simulate(request, root, channel):
    if request['interpreter'] == 'probe':
        info = {'architecture': sys.argv[2], 'cuda': request['device'] is not None}
        return {'exit_code': 0, 'stdout': json.dumps(info)}
    if request['script'] == 'disconnect':
        sys.exit(3)
    if request['script'] == 'wait':
        Path(sys.argv[3]).touch()
        assert select.select([channel], [], [], 5)[0]
        return {'exit_code': None, 'stopped':'cancelled'}
    if request['interpreter'] == 'argv':
        assert request['argv'] == ['tool', ';literal $HOME']
        assert request['device'] == 0
        data = (root / 'inputs/nested/refs.bin').read_bytes()
        (root / 'work/plugin.so').write_bytes(data[::-1])
        return {'exit_code': 0, 'stdout':'loaded'}
    if request['device'] == 1:
        (root / 'work/refs').write_bytes(bytes(range(256)) * 5000)
    return {'exit_code': 0, 'stdout':'42'}
target_worker.run_container = simulate
sys.exit(target_worker.main())
"""


def _fake(monkeypatch, tmp_path):
    def command(worker):
        return (
            sys.executable,
            "-I",
            "-B",
            "-c",
            _FIXTURE,
            json.dumps(sys.path),
            worker.architecture,
            str(tmp_path / "waiting"),
        )

    monkeypatch.setattr(Worker, "command", command)


def test_pipeline_across_three_targets_with_restarts(tmp_path, controller, monkeypatch):
    _fake(monkeypatch, tmp_path)
    status = asyncio.run(controller.describe(_OWNER))
    assert set(status) == {"host_cpu", "host_gpu", "edge_gpu"}
    assert all(s["available"] and s["approval_required"] for s in status.values())
    assert "identity" not in json.dumps(status)
    first = _execute(controller, _approve(controller, _JOB))
    assert first["stdout"] == "42" and first["exit_code"] == 0
    gpu = {"target": "host_gpu", "script": "references", "artifacts": ["refs"]}
    refs = _execute(controller, _approve(controller, gpu, "bash"), "bash")["artifacts"][0]
    payload = bytes(range(256)) * 5000
    assert refs["sha256"] == hashlib.sha256(payload).hexdigest()
    argv = {
        "target": "edge_gpu",
        "argv": ["tool", ";literal $HOME"],
        "inputs": {"nested/refs.bin": refs["artifact_id"]},
        "artifacts": ["plugin.so"],
    }
    grant = _approve(controller, argv, "argv")
    reopened = targets.TargetExecution(tmp_path / "workers")
    output = _execute(reopened, grant, "argv")
    assert output["runtime"] == {"architecture": "aarch64", "cuda": True}
    assert output["stdout"] == "loaded" and output["cleanup"] == "confirmed"
    artifact = output["artifacts"][0]["artifact_id"]
    assert reopened.store.resolve(_OWNER, artifact).read_bytes() == payload[::-1]
    latest = controller.store.history(_OWNER)[0]
    assert latest["job_id"] == output["job_id"] and latest["manifest"]["argv"] == argv["argv"]
    assert latest["manifest"]["inputs"][0]["sha256"] == refs["artifact_id"]
    assert latest["result"]["manifest_sha256"] == output["manifest_sha256"]
    assert "stdout" not in latest["result"]
    with pytest.raises(ValidationError):
        _execute(controller, grant, "argv")


@pytest.mark.parametrize(
    "delta",
    [
        {"argv": ["bash"]},
        {"script": ""},
        {"timeout_seconds": True},
        {"timeout_seconds": 601},
        {"target": "root@host"},
        {"environment": "scratch"},
        {"artifacts": ["../output"]},
        {"inputs": {"unknown": "f" * 64}},
        {"artifacts": ["a", "a/b"]},
        {"artifacts": ["x", "x"]},
        {"script": "€" * 100000},
        {"script": "\x00"},
    ],
)
def test_bad_commands_never_enter_journal(controller, delta):
    with pytest.raises(ValidationError):
        asyncio.run(controller.request(_OWNER, "python", {**_JOB, **delta}))
    assert controller.store.history(_OWNER) == []


def test_no_worker_contact_before_approval_or_after_substitution(tmp_path, controller, monkeypatch):
    monkeypatch.setattr(Worker, "command", lambda _: pytest.fail("unapproved worker access"))
    request = asyncio.run(controller.request(_OWNER, "python", _JOB))
    pending = {**_JOB, "approval_id": request["approval_id"]}
    for job in (_JOB, pending):
        with pytest.raises(ValidationError):
            _execute(controller, job)
    controller.store.decide(request["approval_id"], True)
    for delta in ({"script": "other"}, {"target": "host_gpu"}, {"timeout_seconds": 9}, {"artifacts": ["x"]}):
        with pytest.raises(ValidationError):
            _execute(controller, {**pending, **delta})
    with pytest.raises(ValidationError):
        _execute(controller, pending, "bash")
    with pytest.raises(ValidationError):
        _execute(controller, pending, owner="b" * 64)
    (tmp_path / "workers/known_hosts").write_text("changed SSH host key")
    with pytest.raises(ValidationError):
        _execute(controller, pending)
    assert controller.store.history(_OWNER) == []


def test_preflight_blocks_mismatched_architecture(controller, monkeypatch):
    async def fake(worker, message, *args):
        assert message["interpreter"] == "probe"
        return {"exit_code": 0, "cleanup": "confirmed", "stdout": '{"architecture":"different"}'}

    monkeypatch.setattr(targets, "transfer", fake)
    result = _execute(controller, _approve(controller, _JOB))
    assert result["error"] == "capability_mismatch" and result["exit_code"] is None


def test_lost_connection_quarantines_even_changed_job(controller, tmp_path, monkeypatch):
    _fake(monkeypatch, tmp_path)
    result = _execute(controller, _approve(controller, {**_JOB, "script": "disconnect"}))
    assert result["cleanup"] == "uncertain"
    second = _approve(controller, _JOB)
    with pytest.raises(ValidationError):
        _execute(controller, second)
    controller.store.reconcile(_OWNER, result["job_id"])
    assert _execute(controller, second)["exit_code"] == 0


def test_managed_cancellation_reaches_remote_worker(controller, tmp_path, monkeypatch):
    _fake(monkeypatch, tmp_path)
    job = _approve(controller, {**_JOB, "script": "wait"})

    async def run():
        stop = asyncio.Event()
        task = asyncio.create_task(controller.execute(_OWNER, "python", job, lambda _: None, stop))
        for _ in range(500):
            if (tmp_path / "waiting").exists() or task.done():
                break
            await asyncio.sleep(0.01)
        stop.set()
        return await task

    result = asyncio.run(run())
    assert (tmp_path / "waiting").exists()
    assert result["cleanup"] == "confirmed" and result["stopped"] == "cancelled"


@pytest.mark.parametrize(
    "field,value",
    [
        ("host", "-oProxyCommand=bad"),
        ("image", "image:latest"),
        ("device", True),
        ("architecture", "*"),
        ("device", None),
        ("extra", 1),
    ],
)
def test_untrusted_operator_configuration_fails_closed(tmp_path, field, value):
    root = _root(tmp_path)
    config = json.loads((root / "targets.json").read_text())
    config["targets"]["edge_gpu"][field] = value
    (root / "targets.json").write_text(json.dumps(config))
    with pytest.raises(ValidationError):
        targets.TargetExecution(root)


def test_ssh_authentication_and_protected_key(tmp_path):
    root = _root(tmp_path)
    argv = targets.workers(root)["edge_gpu"].command()
    assert "StrictHostKeyChecking=yes" in argv and "BatchMode=yes" in argv and "ForwardAgent=no" in argv
    assert "PreferredAuthentications=publickey" in argv and f"IdentityFile={root}/identity" in argv
    assert argv[-2:] == ("worker@edge-gpu", "python3 -I -m khai.integrations.sandbox.target_worker")
    os.chmod(root / "identity", 0o644)
    with pytest.raises(ValidationError):
        targets.TargetExecution(root)


@pytest.mark.parametrize("failed", ["timeout", "uncertain"])
def test_unconfirmed_preflight_stays_blocked(controller, monkeypatch, failed):
    async def fake(worker, message, *args):
        assert message["interpreter"] == "probe"
        if failed == "timeout":
            raise asyncio.TimeoutError()
        return {"cleanup": "uncertain", "exit_code": None, "error": "target_cleanup_failed"}

    monkeypatch.setattr(targets, "transfer", fake)
    job = _approve(controller, _JOB)
    result = _execute(controller, job)
    assert result["cleanup"] == "uncertain"
    assert controller.store.history(_OWNER)[0]["state"] == "unknown"
    with pytest.raises(ValidationError):
        _execute(controller, _approve(controller, _JOB))


@pytest.mark.parametrize("failure", ["digest", "job", "schema", "name", "length", "extra", "terminal"])
def test_invalid_remote_output_never_publishes_or_allows_replay(controller, monkeypatch, failure, tmp_path):
    """Emulate a broken session after approval, including valid framing with corrupt binary bytes."""
    wire = """
import hashlib, json, sys
request = json.loads(sys.stdin.buffer.readline())
data = b'expected'
entry = {'name':'report','size':len(data),'sha256':hashlib.sha256(data).hexdigest()}
result = {'schema':request['schema'], 'job_id':request['job_id'], 'artifacts':[entry],
          'exit_code':0, 'cleanup':'confirmed'}
failure = sys.argv[1]
if failure == 'digest':
    data = b'corrupt!'
elif failure == 'name':
    entry['name'] = '../unsafe'
elif failure == 'length':
    data = data[:-1]
elif failure == 'extra':
    data += b'X'
elif failure == 'terminal':
    result['exit_code'] = None
    result['artifacts'] = []
    data = b''
else:
    result[failure if failure == 'schema' else 'job_id'] = 'wrong'
print(json.dumps(result), flush=True)
sys.stdout.buffer.write(data)
"""

    async def probe(*args):
        return {"cleanup": "confirmed", "available": True, "runtime": {}}

    monkeypatch.setattr(controller, "_probe", probe)
    monkeypatch.setattr(Worker, "command", lambda _: (sys.executable, "-I", "-c", wire, failure))
    approved = _approve(controller, {**_JOB, "artifacts": ["report"]})
    result = _execute(controller, approved)
    assert result["cleanup"] == "uncertain"
    assert "artifacts" not in result
    assert not (tmp_path / "workers/unsafe").exists()
    with pytest.raises(ValueError):
        controller.store.resolve(_OWNER, hashlib.sha256(b"expected").hexdigest())
    with pytest.raises(ValidationError):
        _execute(controller, approved)

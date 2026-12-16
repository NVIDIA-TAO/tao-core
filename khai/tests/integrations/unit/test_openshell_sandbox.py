# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenShellSandbox: one OpenShell sandbox per owner, scripts on stdin, the start and end of their
output, and every way a script is stopped. A fake SDK client stands in for the OpenShell gateway;
the sandbox spec is checked against the real SDK when it is installed."""

import asyncio
import hashlib
import threading
import time
from types import SimpleNamespace
from unittest import mock

import pytest

from khai.core.errors import ProviderError, ValidationError
from khai.integrations.sandbox import openshell
from khai.integrations.sandbox.openshell import OpenShellSandbox, OpenShellSandboxSettings

# The module is disabled until the openshell SDK is an approved dependency; it builds each sandbox's
# spec from the SDK's types, so without the SDK there is nothing to test it against.
pytest.importorskip("openshell")


def chunk(stream, data):
    return SimpleNamespace(stream=stream, data=data)


def done(code):
    return SimpleNamespace(exit_code=code, stdout="", stderr="")


class FakeClient:
    """The SDK calls OpenShellSandbox makes. ``replies`` holds, per script, its items or an error."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.created, self.deleted, self.runs, self.kills = [], [], [], []
        self.listed, self.conditions = [], ()
        self.consumed = 0
        self.not_ready = None
        self.killed = threading.Event()
        self.closed = False

    def create(self, *, workspace, name, labels, spec):
        assert len(name) <= 19, "OpenShell refuses a sandbox name over 19 characters"
        self.created.append(SimpleNamespace(name=name, labels=dict(labels), workspace=workspace))

    def wait_ready(self, name, *, workspace, timeout_seconds):
        if self.not_ready is not None:
            raise self.not_ready

    def get(self, name, *, workspace):
        return SimpleNamespace(status=SimpleNamespace(conditions=self.conditions))

    def exec_stream(self, name, argv, **options):
        self.runs.append(SimpleNamespace(name=name, argv=list(argv), **options))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply

        def items():
            for item in reply() if callable(reply) else reply:
                self.consumed += 1
                yield item

        return items()

    def exec(self, name, argv, **options):
        self.kills.append(SimpleNamespace(name=name, argv=list(argv), **options))
        self.killed.set()
        return done(0)

    def delete(self, name, *, workspace, allow_missing):
        assert allow_missing
        self.deleted.append(name)

    def list_all(self, *, workspace, label_selector):
        assert label_selector == "app=khai-exec"
        return self.listed

    def close(self):
        self.closed = True


def sandbox_with(client, **settings):
    return OpenShellSandbox(OpenShellSandboxSettings(**settings), client_factory=lambda: client)


def eventually(predicate, seconds=5.0):
    deadline = time.monotonic() + seconds
    while not predicate():
        assert time.monotonic() < deadline, "timed out waiting"
        time.sleep(0.01)


def clock(*times):
    """The module's ``time``, its ``monotonic`` returning ``times`` in turn (asyncio's clock is untouched)."""
    return mock.patch.object(openshell, "time", SimpleNamespace(monotonic=iter(times).__next__))


def test_each_owner_gets_one_sandbox_kept_for_its_next_scripts():
    client = FakeClient(
        [chunk("stdout", b"3\n"), done(0)], [chunk("stdout", b"ok\n"), done(0)], [done(0)],
    )
    sandbox = sandbox_with(client)

    async def scenario():
        first = await sandbox.run("alice", "python", "print(1 + 2)", 30)
        second = await sandbox.run("alice", "bash", "echo ok", 30)
        await sandbox.run("bob", "bash", "true", 30)
        return first, second

    first, second = asyncio.run(scenario())

    assert first == {"exit_code": 0, "stopped": None, "stdout": "3\n", "stderr": "", "truncated": False}
    assert second["stdout"] == "ok\n"
    assert [run.name for run in client.runs] == [client.created[0].name] * 2 + [client.created[1].name]
    alice = client.created[0]
    assert alice.labels == {
        "app": "khai-exec",
        "gateway": sandbox._gateway,
        "owner": hashlib.sha256(b"alice").hexdigest()[:16],  # never the owner's own name
    }
    python, bash = client.runs[0], client.runs[1]
    assert python.argv[:2] == ["python3", "-"] and bash.argv[:3] == ["bash", "-s", "--"]
    assert python.argv[-1] != bash.argv[-1]  # each script has its own run id
    assert python.stdin == b"print(1 + 2)"
    assert (python.workdir, python.no_login_shell, python.timeout_seconds) == ("/sandbox", True, 30)


def test_only_the_start_and_end_of_a_long_output_come_back():
    client = FakeClient(
        [chunk("stdout", b"a" * 5000), chunk("stdout", b"b" * 5000), chunk("stderr", b"warn"), done(1)]
    )
    with mock.patch.object(openshell, "HEAD_BYTES", 10), mock.patch.object(openshell, "TAIL_BYTES", 10):
        result = asyncio.run(sandbox_with(client).run("alice", "bash", "noisy", 30))

    assert result["exit_code"] == 1
    assert result["stdout"] == "a" * 10 + "\n[... 9980 bytes left out ...]\n" + "b" * 10
    assert result["stderr"] == "warn"
    assert result["truncated"] is True


def test_a_script_past_its_timeout_is_stopped_and_killed():
    client = FakeClient([chunk("stdout", b"started\n"), done(124)])
    sandbox = sandbox_with(client)
    with clock(100.0, 105.0):
        result = asyncio.run(sandbox.run("alice", "python", "while True: pass", 5))

    assert (result["exit_code"], result["stopped"], result["stdout"]) == (124, "timeout", "started\n")
    kill = client.kills[0]
    assert kill.name == client.created[0].name
    assert kill.argv[:2] == ["bash", "-c"] and kill.argv[-1] == " ".join(client.runs[0].argv)


def test_a_scripts_own_exit_code_124_is_not_a_timeout():
    client = FakeClient([done(124)])
    with clock(100.0, 100.5):
        result = asyncio.run(sandbox_with(client).run("alice", "bash", "exit 124", 5))

    assert (result["exit_code"], result["stopped"]) == (124, None)
    assert client.kills == []


def test_a_script_that_prints_too_much_is_stopped_without_reading_the_rest():
    def endless():
        for _ in range(10_000):
            yield chunk("stdout", b"y" * 100)
        yield done(0)

    client = FakeClient(endless)
    with mock.patch.object(openshell, "MAX_OUTPUT_BYTES", 1000):
        result = asyncio.run(sandbox_with(client).run("alice", "bash", "yes", 30))

    assert (result["exit_code"], result["stopped"], result["truncated"]) == (None, "output_limit", True)
    assert client.consumed == 11  # reading stopped at the chunk that passed the limit
    assert client.kills[0].argv[-1] == " ".join(client.runs[0].argv)


def test_a_cancelled_script_is_killed():
    def until_killed():
        client.killed.wait(5)
        yield done(137)

    client = FakeClient(until_killed)
    sandbox = sandbox_with(client)

    async def scenario():
        task = asyncio.create_task(sandbox.run("alice", "bash", "sleep 600", 600))
        while not client.runs:
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await sandbox.close()

    asyncio.run(scenario())
    eventually(lambda: client.kills)
    assert client.kills[0].argv[-1] == " ".join(client.runs[0].argv)


def test_a_sandbox_that_fails_a_script_is_replaced_for_the_next_one():
    client = FakeClient(RuntimeError("stream reset"), [chunk("stdout", b"ok"), done(0)])
    sandbox = sandbox_with(client)

    async def scenario():
        with pytest.raises(ProviderError) as caught:
            await sandbox.run("alice", "bash", "echo ok", 30)
        assert caught.value.code == "sandbox_failed"
        assert "stream reset" in caught.value.info.message
        return await sandbox.run("alice", "bash", "echo ok", 30)

    assert asyncio.run(scenario())["stdout"] == "ok"
    first, second = (item.name for item in client.created)
    assert first != second and [run.name for run in client.runs] == [first, second]
    eventually(lambda: first in client.deleted)


def test_a_sandbox_that_never_gets_ready_is_deleted_and_says_why():
    client = FakeClient()
    client.not_ready = RuntimeError("sandbox entered error phase")
    condition = SimpleNamespace(reason="WorkspaceValidationFailed", message="WORKDIR is root-owned")
    client.conditions = (condition,)

    with pytest.raises(ProviderError) as caught:
        asyncio.run(sandbox_with(client).run("alice", "bash", "true", 30))

    assert caught.value.code == "sandbox_unavailable"
    assert "WorkspaceValidationFailed: WORKDIR is root-owned" in caught.value.info.message
    assert client.deleted == [client.created[0].name]


@pytest.mark.parametrize(
    ("interpreter", "script", "code"),
    [("ruby", "puts 1", "invalid_interpreter"), ("bash", "x" * (512 * 1024 + 1), "script_too_large")],
)
def test_a_bad_interpreter_or_an_oversized_script_is_refused_before_any_sandbox(interpreter, script, code):
    client = FakeClient()
    with pytest.raises(ValidationError) as caught:
        asyncio.run(sandbox_with(client).run("alice", interpreter, script, 30))
    assert caught.value.code == code
    assert client.created == []


def test_reap_deletes_only_the_sandboxes_another_gateway_left():
    client = FakeClient([done(0)])
    sandbox = sandbox_with(client)
    asyncio.run(sandbox.run("alice", "bash", "true", 30))
    mine = client.created[0].name
    client.listed = [
        SimpleNamespace(name=mine, labels={"app": "khai-exec", "gateway": sandbox._gateway}),
        SimpleNamespace(name="khai-exec-old", labels={"app": "khai-exec", "gateway": "earlier"}),
    ]

    assert sandbox.reap() == 1
    assert client.deleted == ["khai-exec-old"]


def test_close_deletes_its_sandboxes_and_closes_the_client():
    client = FakeClient([done(0)], [done(0)])
    sandbox = sandbox_with(client)

    async def scenario():
        await sandbox.run("alice", "bash", "true", 30)
        await sandbox.run("bob", "bash", "true", 30)
        await sandbox.close()

    asyncio.run(scenario())
    assert sorted(client.deleted) == sorted(item.name for item in client.created)
    assert client.closed


def test_a_writable_folder_is_mounted_read_write_and_the_policy_lets_the_sandbox_change_it():
    pytest.importorskip("openshell")
    from google.protobuf.json_format import MessageToDict

    spec = OpenShellSandbox(
        OpenShellSandboxSettings(read_only=("/data/plans",), writable=("/data/datasets",))
    )._spec()

    policy = spec.policy
    assert "/data/datasets" in policy.filesystem.read_write
    assert "/data/datasets" not in policy.filesystem.read_only
    assert MessageToDict(spec.template.driver_config)["docker"]["mounts"] == [
        {"type": "bind", "source": "/data/plans", "target": "/data/plans", "read_only": True},
        {"type": "bind", "source": "/data/datasets", "target": "/data/datasets", "read_only": False},
    ]


def test_the_spec_has_no_network_and_mounts_the_read_only_folders():
    pytest.importorskip("openshell")
    from google.protobuf.json_format import MessageToDict
    from openshell.sandbox import ExecChunk

    spec = OpenShellSandbox(
        OpenShellSandboxSettings(image="python:3.12-slim", read_only=("/data",), cpu="1", memory="2Gi")
    )._spec()

    assert spec.template.image == "python:3.12-slim"
    policy = spec.policy
    assert len(policy.network_policies) == 0  # no network policy: no egress
    assert list(policy.filesystem.read_write) == ["/tmp", "/dev/null", "/dev/shm"]
    assert "/usr" in policy.filesystem.read_only and policy.filesystem.read_only[-1] == "/data"
    assert policy.filesystem.include_workdir and policy.landlock.compatibility == "best_effort"
    assert MessageToDict(spec.template.resources) == {"limits": {"cpu": "1", "memory": "2Gi"}}
    assert MessageToDict(spec.template.driver_config) == {
        "docker": {"mounts": [{"type": "bind", "source": "/data", "target": "/data", "read_only": True}]}
    }
    assert not hasattr(ExecChunk(stream="stdout", data=b""), "exit_code")  # how _stream tells them apart

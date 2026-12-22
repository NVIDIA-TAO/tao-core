# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenShellSandbox: one OpenShell sandbox per owner, scripts on stdin, the start and end of their
output, and every way a script is stopped. A fake SDK client stands in for the OpenShell gateway;
the sandbox spec is checked against the real SDK when it is installed."""

import asyncio
import hashlib
import json
import os
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest import mock

import pytest

from khai.core.contracts.script_provenance import project_identity
from khai.core.errors import ProviderError, ValidationError
from khai.integrations.sandbox import openshell, session
from khai.integrations.sandbox import session_confine as confine
from khai.integrations.sandbox.session import OpenShellSandbox, OpenShellSandboxSettings
from khai.integrations.storage.local_datasets import DirectoryRef


def chunk(stream, data):
    return SimpleNamespace(stream=stream, data=data)


def done(code):
    return SimpleNamespace(exit_code=code, stdout="", stderr="")


class FakeClient:
    """The SDK calls OpenShellSandbox makes. ``replies`` holds, per script, its items or an error."""

    def __init__(self, *replies):
        self._endpoint = "127.0.0.1:17670"
        self.replies = list(replies)
        self.created, self.deleted, self.runs, self.probes = [], [], [], []
        self.confirmed = []
        self.delete_error = None
        self.consumed = 0
        self.not_ready = None
        self.killed = threading.Event()
        self.closed = False

    def health(self):
        return SimpleNamespace(status=1)

    def create(self, *, workspace, name, labels, spec):
        assert len(name) <= 19, "OpenShell refuses a sandbox name over 19 characters"
        self.created.append(SimpleNamespace(name=name, labels=dict(labels), workspace=workspace, id=name))
        return self.created[-1]

    def wait_ready(self, name, *, workspace, timeout_seconds):
        if self.not_ready is not None:
            raise self.not_ready

    def get(self, name, *, workspace):
        return next(ref for ref in self.created if ref.name == name)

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
        self.probes.append(SimpleNamespace(name=name, argv=list(argv), **options))
        return done(0)

    def delete(self, name, *, workspace, allow_missing):
        assert allow_missing
        self.deleted.append(name)

        self.killed.set()

    def wait_deleted(self, name, *, workspace, timeout_seconds, expected_sandbox_id):
        assert name == expected_sandbox_id
        if self.delete_error:
            raise self.delete_error
        self.confirmed.append(name)

    def close(self):
        self.closed = True


def sandbox_with(client, **settings):
    sandbox = OpenShellSandbox(OpenShellSandboxSettings(**settings), client_factory=lambda: client)
    # No SDK needed for the transport and lifecycle tests. Test the real protobuf policy separately.
    sandbox._spec = mock.Mock(return_value=object())
    return sandbox


def clock(*times):
    """The module's ``time``, its ``monotonic`` returning ``times`` in turn (asyncio's clock is untouched)."""
    return mock.patch.object(session, "time", SimpleNamespace(monotonic=iter(times).__next__))


def grant(path):
    info = path.stat()
    return DirectoryRef(str(path), info.st_dev, info.st_ino)


@pytest.mark.parametrize("split", [1, 2, 3])
def test_capture_decodes_contiguous_utf8_across_the_preview_boundary(split):
    preview = openshell.OutputCapture()
    text = "a" * (openshell.HEAD_BYTES - split) + "🚗end"
    data = text.encode()
    preview.add(data[:openshell.HEAD_BYTES])
    preview.add(data[openshell.HEAD_BYTES:])
    assert not preview.omitted and preview.text() == text and preview.size == len(data)


def test_inputs_are_probed_once_confined_per_owner_and_released_independently(tmp_path):
    inputs = (grant(tmp_path),)
    client = FakeClient([done(0)], [done(0)], [done(0)])
    sandbox = sandbox_with(client)

    async def scenario():
        await sandbox.prepare_inputs("alice", inputs)
        assert sandbox.has_inputs("alice") and not sandbox.has_inputs("bob")
        [observed] = sandbox.describe("alice")["inputs_at_grant"]
        identity = project_identity(*inputs[0])
        assert sandbox.describe("alice")["project_ids"] == [identity]
        assert str(tmp_path) not in str(sandbox.describe("alice"))
        assert not sandbox.describe("bob")["project_ids"]
        for field, value in (("path", str(tmp_path / "elsewhere")), ("device", -1), ("inode", -1)):
            assert project_identity(*inputs[0]._replace(**{field: value})) != identity
        assert observed["status"] == "complete" and observed["files"] == 0
        assert not sandbox.describe("bob")["inputs_at_grant"]
        (tmp_path / "new-file").write_text("changed after grant")
        assert sandbox.describe("alice")["inputs_at_grant"] == [observed]
        assert not client.runs and len(client.probes) == 2
        assert json.loads(client.probes[1].argv[4])["grants"] == [[*inputs[0], False]]
        with pytest.raises(ValidationError):
            await sandbox.prepare_inputs("alice", inputs)
        await sandbox.run("alice", "python", "read", 5)
        await sandbox.run("bob", "bash", "read", 5)
        with pytest.raises(ValidationError):
            await sandbox.prepare_inputs("bob", inputs)
        await sandbox.release_inputs("bob")
        await sandbox.release_inputs("alice")
        await sandbox.release_inputs("alice")
        assert not sandbox.has_inputs("alice") and client.confirmed == [client.created[0].name]
        assert not sandbox.describe("alice")["inputs_at_grant"]
        assert not sandbox.describe("alice")["project_ids"]
        await sandbox.run("alice", "bash", "new", 5)
        await sandbox.close()

    asyncio.run(scenario())
    assert sandbox._spec.call_args_list == [mock.call(inputs), mock.call(()), mock.call(())]
    assert [run.name for run in client.runs] == [ref.name for ref in client.created]
    assert [json.loads(run.argv[4])["grants"] for run in client.runs] == [[[*inputs[0], False]], [], []]


@pytest.mark.parametrize("endpoint", ["remote.example:443", "", "127.0.0.1:0", "127.0.0.1:123:456", None])
def test_inputs_require_an_identifiably_local_gateway(tmp_path, endpoint):
    client = FakeClient([done(0)])
    client._endpoint = endpoint
    sandbox = sandbox_with(client)
    with pytest.raises(ProviderError, match="local OpenShell"):
        asyncio.run(sandbox.prepare_inputs("alice", (grant(tmp_path),)))
    assert client.created == []
    asyncio.run(sandbox.run("alice", "bash", "true", 1))  # Remote scratch is unaffected.
    asyncio.run(sandbox.close())


def test_system_relative_and_overlapping_mounts_are_rejected_before_creation(tmp_path):
    client = FakeClient()
    sandbox = sandbox_with(client, writable=(str(tmp_path / "writes"),))
    for name in ("/", "relative", "/a/../b", "/sandbox/a", "/usr/lib", "/proc/1", "/dev/shm/x",
                 "/sys/fs", str(tmp_path), str(tmp_path / "writes" / "inside")):
        with pytest.raises(ValidationError, match="Unsafe"):
            asyncio.run(sandbox.prepare_inputs("alice", (DirectoryRef(name, 1, 2),)))
    data = tmp_path / "data"
    data.mkdir()
    with pytest.raises(ValidationError, match="overlapping"):
        asyncio.run(sandbox.prepare_inputs("alice", (grant(data), grant(data))))
    assert not client.created and not sandbox.has_inputs("alice")


@pytest.mark.parametrize("symlink", [True, False])
def test_replacing_a_host_directory_blocks_scripts_before_delivery(tmp_path, symlink):
    root = tmp_path / "input"
    root.mkdir()
    client = FakeClient()
    sandbox = sandbox_with(client)
    inputs = (grant(root),)
    asyncio.run(sandbox.prepare_inputs("alice", inputs))
    original = root.rename(tmp_path / "old")
    if symlink:
        root.symlink_to(original, target_is_directory=True)
    else:
        root.mkdir()
    with pytest.raises(ProviderError, match="input directory"):
        asyncio.run(sandbox.run("alice", "bash", "read", 1))
    assert not client.runs and not sandbox.has_inputs("alice")
    assert client.confirmed == [client.created[0].name]
    with pytest.raises(ProviderError, match="input directory"):
        asyncio.run(sandbox.prepare_inputs("bob", inputs))
    assert len(client.created) == 1
    asyncio.run(sandbox.close())


def test_failed_input_probe_is_reconciled_before_any_script(tmp_path):
    client = FakeClient()
    client.exec = mock.Mock(side_effect=[done(0), done(confine.FAILED)])
    sandbox = sandbox_with(client)
    with pytest.raises(ProviderError, match="runtime checks"):
        asyncio.run(sandbox.prepare_inputs("alice", (grant(tmp_path),)))
    assert not client.runs and not sandbox.has_inputs("alice")
    assert client.confirmed == [client.created[0].name]
    asyncio.run(sandbox.close())


def test_unreadable_input_identifies_the_flag_and_releases_the_owner_for_retry(tmp_path):
    first, second = tmp_path / "first", tmp_path / "private"
    first.mkdir()
    second.mkdir()
    inputs = (grant(first), grant(second))
    client = FakeClient()
    denied = done(confine.FAILED)
    denied.stderr = "KHAI_INPUT_PERMISSION_DENIED 2\n"
    client.exec = mock.Mock(side_effect=[done(0), denied, done(0), done(0)])
    sandbox = sandbox_with(client)

    async def scenario():
        try:
            with pytest.raises(ProviderError) as caught:
                await sandbox.prepare_inputs("alice", inputs)
            assert caught.value.code == "sandbox_input_permission_denied"
            message = str(caught.value)
            assert "--read-only folder #2" in message and "read and execute" in message
            assert str(tmp_path) not in message and denied.stderr.strip() not in message
            assert not client.runs and not sandbox.has_inputs("alice")
            assert client.confirmed == [client.created[0].name]
            await sandbox.prepare_inputs("alice", inputs)
            assert sandbox.has_inputs("alice")
        finally:
            await sandbox.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(("resource_probe", "code", "stderr"), [
    (True, confine.FAILED, "KHAI_INPUT_PERMISSION_DENIED 1"),
    (False, 1, "KHAI_INPUT_PERMISSION_DENIED 1"),
    (False, confine.FAILED, "KHAI_INPUT_PERMISSION_DENIED 2"),
    (False, confine.FAILED, "KHAI_INPUT_PERMISSION_DENIED 1\n/private/data"),
])
def test_unrelated_or_malformed_probe_failures_stay_generic(tmp_path, resource_probe, code, stderr):
    client = FakeClient()
    failure = done(code)
    failure.stderr = stderr
    client.exec = mock.Mock(side_effect=[failure] if resource_probe else [done(0), failure])
    sandbox = sandbox_with(client)
    with pytest.raises(ProviderError) as caught:
        asyncio.run(sandbox.prepare_inputs("alice", (grant(tmp_path),)))
    assert caught.value.code == "sandbox_policy_failed"
    assert "KHAI_INPUT" not in str(caught.value) and "/private" not in str(caught.value)
    assert client.confirmed == [client.created[0].name]
    asyncio.run(sandbox.close())


def test_cancelled_grant_joins_the_fingerprint_reader_before_releasing_owner(tmp_path, monkeypatch):
    from khai.integrations.storage import script_inputs

    client = FakeClient()
    sandbox = sandbox_with(client)
    scanning, stopping, release = threading.Event(), threading.Event(), threading.Event()

    def scan(refs, cancelled):
        scanning.set()
        assert cancelled.wait(5)
        stopping.set()
        assert release.wait(5)
        return []

    monkeypatch.setattr(script_inputs, "fingerprint_inputs", scan)

    async def scenario():
        preparing = asyncio.create_task(sandbox.prepare_inputs("alice", (grant(tmp_path),)))
        try:
            assert await asyncio.to_thread(scanning.wait, 5)
            preparing.cancel()
            assert await asyncio.to_thread(stopping.wait, 5)
            preparing.cancel()
            detach = asyncio.create_task(sandbox.release_inputs("alice"))
            await asyncio.sleep(0)
            assert not preparing.done() and not detach.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await preparing
        await detach
        assert not client.created and not sandbox.has_inputs("alice")
        await sandbox.close()

    asyncio.run(scenario())


def test_cancelled_preparation_waits_for_created_sandbox_to_be_removed(tmp_path):
    client = FakeClient()
    waiting, ready = threading.Event(), threading.Event()

    def wait(*args, **kwargs):
        waiting.set()
        assert ready.wait(5)

    client.wait_ready = wait
    sandbox = sandbox_with(client)

    async def scenario():
        preparing = asyncio.create_task(sandbox.prepare_inputs("alice", (grant(tmp_path),)))
        assert await asyncio.to_thread(waiting.wait, 5)
        assert not sandbox.has_inputs("alice")
        preparing.cancel()
        await asyncio.sleep(0)
        ready.set()
        with pytest.raises(asyncio.CancelledError):
            await preparing
        assert not sandbox.has_inputs("alice") and client.confirmed == [client.created[0].name]
        await sandbox.close()

    asyncio.run(scenario())
    assert not client.runs


def test_release_waits_for_the_current_script_and_quarantines_uncertain_cleanup(tmp_path):
    ready, running = threading.Event(), threading.Event()

    def script():
        running.set()
        assert ready.wait(5)
        yield done(0)

    client = FakeClient(script)
    client.delete_error = RuntimeError("unconfirmed")
    sandbox = sandbox_with(client)

    async def scenario():
        await sandbox.prepare_inputs("alice", (grant(tmp_path),))
        task = asyncio.create_task(sandbox.run("alice", "bash", "true", 1))
        assert await asyncio.to_thread(running.wait, 5)
        release = asyncio.create_task(sandbox.release_inputs("alice"))
        await asyncio.sleep(0)
        assert not release.done() and not client.deleted
        ready.set()
        await task
        with pytest.raises(ProviderError, match="unconfirmed"):
            await release
        assert not sandbox.has_inputs("alice")
        with pytest.raises(ProviderError, match="unconfirmed"):
            await sandbox.run("alice", "bash", "true", 1)
        client.delete_error = None
        await sandbox.close()

    asyncio.run(scenario())
    assert client.confirmed == [client.created[0].name]


def test_guest_launcher_rejects_a_writable_mount_even_with_the_right_identity(tmp_path):
    if not confine.supported():
        pytest.skip("requires Linux Landlock")
    command = sandbox_with(FakeClient())._command("bash", (grant(tmp_path),))
    result = subprocess.run(
        [sys.executable, *command[1:]], input=b"echo SHOULD_NOT_RUN", cwd=tmp_path, timeout=10,
        capture_output=True,
    )
    assert result.returncode == confine.FAILED and not result.stdout
    assert b"read-only input mount" in result.stderr


def test_supervisor_sets_input_paths_only_from_its_post_reset_grants(tmp_path, monkeypatch):
    command = sandbox_with(FakeClient())._command("bash", (grant(tmp_path),))
    monkeypatch.setattr(confine, "_supervise", lambda: os.environ.clear())
    narrow = mock.Mock()
    monkeypatch.setattr(confine, "narrow", narrow)
    with mock.patch.dict(os.environ, KHAI_INPUTS_JSON="untrusted"), mock.patch("os.execvp") as execute:
        confine.main(command[3:])
        assert json.loads(os.environ["KHAI_INPUTS_JSON"]) == [str(tmp_path)]
        assert narrow.call_args.kwargs["require_read_only_mounts"]
        execute.assert_called_once()


def test_input_session_loses_grants_on_interruption(tmp_path):
    client = FakeClient([done(124)], [done(0)])
    sandbox = sandbox_with(client)
    asyncio.run(sandbox.prepare_inputs("alice", (grant(tmp_path),)))
    with clock(0, 10, 11):
        result = asyncio.run(sandbox.run("alice", "bash", "sleep 10", 1))
    assert result["workspace_reset"] and not sandbox.has_inputs("alice")
    asyncio.run(sandbox.run("alice", "bash", "true", 1))
    assert json.loads(client.runs[-1].argv[4])["grants"] == []
    asyncio.run(sandbox.close())


def test_input_spec_binds_only_the_pinned_leaf_read_only(tmp_path):
    pytest.importorskip("openshell")
    from google.protobuf.json_format import MessageToDict

    path = str(tmp_path)
    spec = OpenShellSandbox(OpenShellSandboxSettings())._spec((grant(tmp_path),))
    assert not spec.policy.network_policies
    assert path in spec.policy.filesystem.read_only and path not in spec.policy.filesystem.read_write
    assert MessageToDict(spec.template.driver_config)["docker"]["mounts"] == [
        {"type": "bind", "source": path, "target": path, "read_only": True}
    ]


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

    assert first == {
        "exit_code": 0, "stopped": None, "stdout": "3\n", "stderr": "", "truncated": False,
        "duration_ms": first["duration_ms"], "workspace_reset": False, "cleanup": "confirmed",
        "stdout_bytes": 2, "stderr_bytes": 0,
    }
    assert second["stdout"] == "ok\n"
    assert [run.name for run in client.runs] == [client.created[0].name] * 2 + [client.created[1].name]
    alice = client.created[0]
    assert alice.labels == {
        "app": "khai-exec",
        "gateway": sandbox._gateway,
        "owner": hashlib.sha256(b"alice").hexdigest()[:16],  # never the owner's own name
    }
    python, bash = client.runs[0], client.runs[1]
    assert python.argv[-2:] == ["python3", "-"] and bash.argv[-3:] == ["bash", "-s", "--"]
    assert "print(1 + 2)" not in str(python.argv) and len(client.probes) == 4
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
    with clock(100.0, 105.0, 105.1):
        result = asyncio.run(sandbox.run("alice", "python", "while True: pass", 5))

    assert (result["exit_code"], result["stopped"], result["stdout"]) == (None, "timeout", "started\n")
    assert client.confirmed == client.deleted == [client.runs[0].name]
    assert result["workspace_reset"] and result["cleanup"] == "confirmed"


def test_a_scripts_own_exit_code_124_is_not_a_timeout():
    client = FakeClient([done(124)])
    with clock(100.0, 100.5, 100.6):
        result = asyncio.run(sandbox_with(client).run("alice", "bash", "exit 124", 5))

    assert (result["exit_code"], result["stopped"]) == (124, None)
    assert client.deleted == []


def test_a_script_that_prints_too_much_is_stopped_without_reading_the_rest():
    def endless():
        for _ in range(10_000):
            yield chunk("stdout", b"y" * 100)
        yield done(0)

    client = FakeClient(endless)
    with mock.patch.object(session, "MAX_OUTPUT_BYTES", 1000):
        result = asyncio.run(sandbox_with(client).run("alice", "bash", "yes", 30))

    assert (result["exit_code"], result["stopped"], result["truncated"]) == (None, "output_limit", True)
    assert client.consumed == 11  # reading stopped at the chunk that passed the limit
    assert client.confirmed == client.deleted == [client.runs[0].name]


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
    assert client.confirmed == client.deleted == [client.runs[0].name]


def test_cancellation_during_creation_and_shutdown_do_not_lose_the_sandbox():
    client = FakeClient()
    waiting, ready = threading.Event(), threading.Event()

    def wait(*args, **kwargs):
        waiting.set()
        assert ready.wait(5)

    client.wait_ready = wait
    sandbox = sandbox_with(client)

    async def scenario():
        task = asyncio.create_task(sandbox.run("alice", "bash", "sleep 60", 60))
        assert await asyncio.to_thread(waiting.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
        closing = asyncio.create_task(sandbox.close())
        await asyncio.sleep(0)
        task.cancel()
        ready.set()
        await closing
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert not client.runs and client.closed
    assert client.confirmed == client.deleted == [client.created[0].name]


def test_startup_with_lost_deletion_blocks_another_create_until_shutdown():
    client = FakeClient()
    client.not_ready = RuntimeError("not ready")
    client.delete_error = RuntimeError("unconfirmed")
    sandbox = sandbox_with(client)
    with pytest.raises(ProviderError) as first:
        asyncio.run(sandbox.run("alice", "bash", "true", 30))
    assert first.value.code == "cleanup_uncertain"
    with pytest.raises(ProviderError) as again:
        asyncio.run(sandbox.run("alice", "bash", "true", 30))
    assert again.value.code == "sandbox_quarantined" and len(client.created) == 1
    client.delete_error = None
    asyncio.run(sandbox.close())
    assert client.confirmed == [client.created[0].name]


def test_reserved_supervisor_error_is_never_reported_as_a_successful_execution():
    client = FakeClient([done(125)])
    sandbox = sandbox_with(client)
    with pytest.raises(ProviderError) as failure:
        asyncio.run(sandbox.run("alice", "python", "raise SystemExit(125)", 5))
    assert failure.value.code == "sandbox_failed"
    assert client.confirmed == [client.created[0].name]


def test_a_sandbox_that_fails_a_script_is_replaced_for_the_next_one():
    client = FakeClient(RuntimeError("stream reset"), [chunk("stdout", b"ok"), done(0)])
    sandbox = sandbox_with(client)

    async def scenario():
        with pytest.raises(ProviderError) as caught:
            await sandbox.run("alice", "bash", "echo ok", 30)
        assert caught.value.code == "sandbox_failed"
        assert "stream reset" not in caught.value.info.message
        return await sandbox.run("alice", "bash", "echo ok", 30)

    assert asyncio.run(scenario())["stdout"] == "ok"
    first, second = (item.name for item in client.created)
    assert first != second and [run.name for run in client.runs] == [first, second]
    assert client.confirmed == client.deleted == [first]


def test_a_sandbox_that_never_gets_ready_is_deleted_and_says_why():
    client = FakeClient()
    client.not_ready = RuntimeError("sandbox entered error phase")

    with pytest.raises(ProviderError) as caught:
        asyncio.run(sandbox_with(client).run("alice", "bash", "true", 30))

    assert caught.value.code == "sandbox_unavailable"
    assert "sandbox entered error phase" not in caught.value.info.message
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


def test_unconfirmed_deletion_quarantines_the_owner_and_closing_reconciles():
    client = FakeClient([done(124)])
    client.delete_error = RuntimeError("private diagnostic")
    sandbox = sandbox_with(client)
    with clock(0, 10, 11):
        result = asyncio.run(sandbox.run("alice", "bash", "sleep 10", 1))
    assert result["cleanup"] == "uncertain" and not result["workspace_reset"]
    with pytest.raises(ProviderError) as error:
        asyncio.run(sandbox.run("alice", "bash", "echo no", 5))
    assert error.value.code == "sandbox_quarantined" and len(client.runs) == 1
    client.delete_error = None
    asyncio.run(sandbox.close())
    assert client.confirmed == [client.created[0].name]


@pytest.mark.parametrize("changed", ["gateway", "owner", "id"])
def test_replaced_sandbox_never_receives_private_scripts_or_deletion(changed):
    client = FakeClient([done(0)])
    sandbox = sandbox_with(client)
    asyncio.run(sandbox.run("alice", "bash", "true", 30))
    if changed == "id":
        client.created[0].id = "replaced"
    else:
        client.created[0].labels[changed] = "another"
    with pytest.raises(ProviderError) as error:
        asyncio.run(sandbox.run("alice", "bash", "private script", 30))
    assert error.value.code == "cleanup_uncertain" and len(client.runs) == 1
    with pytest.raises(ProviderError, match="unconfirmed"):
        asyncio.run(sandbox.close())
    assert client.deleted == []


def test_probe_checks_both_limits_and_launcher_then_confirms_teardown():
    client = FakeClient()
    sandbox = sandbox_with(client)
    sandbox.preflight()
    assert len(client.probes) == 2 and client.confirmed == [client.created[0].name]
    assert sandbox._sandboxes == {}
    asyncio.run(sandbox.close())


def test_a_failed_resource_probe_exposes_no_scripts():
    client = FakeClient()
    client.exec = mock.Mock(return_value=done(1))
    sandbox = sandbox_with(client)
    with pytest.raises(ProviderError) as caught:
        sandbox.preflight()
    assert caught.value.code == "sandbox_policy_failed" and client.closed
    assert client.runs == [] and client.confirmed == [client.created[0].name]


def test_retained_sandbox_limit_preserves_existing_workspaces():
    client = FakeClient([done(0)], [done(0)])
    sandbox = sandbox_with(client, max_sandboxes=1)
    asyncio.run(sandbox.run("alice", "bash", "true", 30))
    with pytest.raises(ProviderError, match="limit"):
        asyncio.run(sandbox.run("bob", "bash", "true", 30))
    asyncio.run(sandbox.run("alice", "bash", "true", 30))
    assert len(client.created) == 1 and len(client.runs) == 2
    asyncio.run(sandbox.close())


def test_cancelling_during_output_limit_cleanup_drains_the_original_delete():
    client = FakeClient([chunk("stdout", b"excess")])
    sandbox = sandbox_with(client)
    ready = threading.Event()
    wait = client.wait_deleted

    def confirm(*args, **kwargs):
        assert ready.wait(5)
        wait(*args, **kwargs)

    client.wait_deleted = confirm

    async def scenario():
        task = asyncio.create_task(sandbox.run("alice", "bash", "yes", 10))
        assert await asyncio.to_thread(client.killed.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
        ready.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        await sandbox.close()

    with mock.patch.object(session, "MAX_OUTPUT_BYTES", 1):
        asyncio.run(scenario())
    assert client.confirmed == client.deleted == [client.created[0].name]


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


@pytest.mark.parametrize("confirmed", [True, False])
def test_stop_waits_for_open_shell_deletion_and_quarantines_missing_confirmation(confirmed):
    client = FakeClient()

    def running():
        yield chunk("stdout", b"running")
        assert client.killed.wait(10)

    client.replies.append(running)
    if not confirmed:
        client.delete_error = TimeoutError()
    sandbox = sandbox_with(client)

    async def scenario():
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()

        def output(name, data):
            assert (name, data) == ("stdout", b"running")
            loop.call_soon_threadsafe(stop.set)

        try:
            result = await sandbox.run_process("owner", "bash", "sleep 20", 30, output, stop)
            assert result["stopped"] == "cancelled" and result["exit_code"] is None
            assert result["cleanup"] == ("confirmed" if confirmed else "uncertain")
            assert result["workspace_reset"] is confirmed
            if not confirmed:
                with pytest.raises(ProviderError) as error:
                    await sandbox.run("owner", "bash", "echo forbidden", 10)
                assert error.value.code == "sandbox_quarantined"
            assert len(client.runs) == len(client.deleted) == 1
        finally:
            client.delete_error = None
            await sandbox.close()

    asyncio.run(scenario())


def test_stop_before_or_during_creation_does_not_submit_source():
    client = FakeClient()
    sandbox = sandbox_with(client)

    async def scenario():
        stop = asyncio.Event()
        stop.set()
        try:
            result = await sandbox.run_process("a", "bash", "forbidden", 5, None, stop)
            assert result["stopped"] == "cancelled" and not client.created
            stop.clear()
            loop = asyncio.get_running_loop()
            client.wait_ready = lambda *args, **kwargs: loop.call_soon_threadsafe(stop.set)
            result = await sandbox.run_process("b", "bash", "forbidden", 5, None, stop)
            assert result["stopped"] == "cancelled" and not client.runs
        finally:
            await sandbox.close()

    asyncio.run(scenario())

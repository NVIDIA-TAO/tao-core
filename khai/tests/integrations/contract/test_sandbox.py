# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the same real script and isolation checks on both supported providers."""

import asyncio
import os
import shlex

import pytest

from khai.core.errors import ProviderError
from khai.integrations.sandbox import session_confine as confine
from khai.integrations.sandbox.local_session import LocalSandbox, LocalSandboxSettings
from khai.integrations.sandbox.session import OpenShellSandbox, OpenShellSandboxSettings
from khai.integrations.storage.local_datasets import DirectoryRef, directory


def _sandbox(provider, tmp_path):
    if provider == "openshell":
        if os.environ.get("KHAI_TEST_OPENSHELL") != "1":
            pytest.skip("set KHAI_TEST_OPENSHELL=1 to create temporary sandboxes on the active gateway")
        sandbox = OpenShellSandbox(OpenShellSandboxSettings())
        sandbox.preflight()
    else:
        if not confine.supported():
            pytest.skip("the kernel cannot confine scripts")
        sandbox = LocalSandbox(LocalSandboxSettings(root=tmp_path / "exec"))
    return sandbox


@pytest.mark.parametrize("provider", ["local", "openshell"])
def test_confined_script_contract(provider, tmp_path, monkeypatch):
    sandbox = _sandbox(provider, tmp_path)
    monkeypatch.setenv("KHAI_TEST_SECRET", "a-private-value")

    async def scenario():
        try:
            result = await sandbox.run(
                "one", "python",
                "import os, socket\n"
                "assert 'KHAI_TEST_SECRET' not in os.environ\n"
                "try:\n"
                "    socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
                "except PermissionError:\n"
                "    open('count', 'w').write('2')\n"
                "else:\n"
                "    raise RuntimeError('network socket allowed')\n",
                10,
            )
            assert result["exit_code"] == 0 and result["cleanup"] == "confirmed"
            other = await sandbox.run("two", "bash", "test ! -e count", 10)
            assert other["exit_code"] == 0
            # A child retaining the output pipes must be stopped before returning the result.
            read = await sandbox.run("one", "bash", "cat count; sleep 60 & exit 7", 10)
            assert read["stdout"] == "2" and read["exit_code"] == 7 and read["cleanup"] == "confirmed"
            timed = await sandbox.run("one", "bash", "sleep 60", 1)
            assert timed["exit_code"] is None and timed["stopped"] == "timeout"
            assert timed["cleanup"] == "confirmed"
            if provider == "openshell":
                assert timed["workspace_reset"]
            noisy = await sandbox.run("two", "bash", "yes", 15)
            assert noisy["stopped"] == "output_limit" and noisy["truncated"]
            assert noisy["cleanup"] == "confirmed" and len(noisy["stdout"]) < 9000

            # Wait for a real stream event before cancelling, so this exercises the running command.
            if provider == "openshell":
                loop = asyncio.get_running_loop()
                started = asyncio.Event()
                client = sandbox._connect()
                stream = client.exec_stream

                def observe(*args, **kwargs):
                    for item in stream(*args, **kwargs):
                        if getattr(item, "data", b"").startswith(b"started"):
                            loop.call_soon_threadsafe(started.set)
                        yield item

                monkeypatch.setattr(client, "exec_stream", observe)
                task = asyncio.create_task(sandbox.run("one", "bash", "echo started; sleep 60", 30))
                await asyncio.wait_for(started.wait(), 30)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert not sandbox._sandboxes
        finally:
            await sandbox.close()

    asyncio.run(scenario())


@pytest.mark.skipif(os.environ.get("KHAI_TEST_OPENSHELL") != "1", reason="requires local OpenShell")
def test_input_without_directory_search_permission_fails_before_session_start(tmp_path):
    data = tmp_path / "private input"
    data.mkdir()
    with directory(data) as fd:
        ref = DirectoryRef.of(data, fd)
    sandbox = OpenShellSandbox(OpenShellSandboxSettings())

    async def scenario():
        # Deny search even when the sandbox and host happen to use the same UID.
        data.chmod(0o444)
        try:
            with pytest.raises(ProviderError) as caught:
                await sandbox.prepare_inputs("one", (ref,))
            assert caught.value.code == "sandbox_input_permission_denied"
            assert "--read-only folder #1" in str(caught.value) and str(data) not in str(caught.value)
            assert not sandbox.has_inputs("one") and data.stat().st_mode & 0o777 == 0o444
        finally:
            data.chmod(0o700)
            await sandbox.close()

    asyncio.run(scenario())


@pytest.mark.skipif(os.environ.get("KHAI_TEST_OPENSHELL") != "1", reason="requires local OpenShell")
def test_host_inputs_are_read_only_in_both_interpreters_and_private_to_one_session(tmp_path):
    data = tmp_path / "input folder"
    data.mkdir()
    rows = data / "rows"
    rows.write_text("123")
    # Make the disposable fixture writable, so ordinary file modes cannot mask a writable mount.
    data.chmod(0o777)
    rows.chmod(0o666)
    sibling = tmp_path / "unapproved"
    sibling.write_text("private")
    (data / "escape").symlink_to(sibling)
    with directory(data) as fd:
        ref = DirectoryRef.of(data, fd)
    sandbox = OpenShellSandbox(OpenShellSandboxSettings())

    async def scenario():
        try:
            await sandbox.prepare_inputs("one", (ref,))
            result = await sandbox.run("one", "python", f"""
import errno, json, os
from pathlib import Path
[root] = json.loads(os.environ["KHAI_INPUTS_JSON"])
assert root == {str(data)!r}
data = Path(root)
assert os.statvfs(data).f_flag & os.ST_RDONLY
assert not (data / "escape").exists() and not (data.parent / "unapproved").exists()
Path("copy").write_text((data / "rows").read_text())
for path in (data / "rows", data / "new"):
    try:
        path.write_text("changed")
    except OSError as error:
        assert error.errno in (errno.EROFS, errno.EACCES, errno.EPERM)
    else:
        raise AssertionError("write to read-only input succeeded")
""", 10)
            assert result["exit_code"] == 0 and result["cleanup"] == "confirmed", result
            path = shlex.quote(str(rows))
            bash = await sandbox.run("one", "bash", f'test "$(cat {path})" = "$(cat copy)" && cat copy', 10)
            assert bash["exit_code"] == 0 and bash["stdout"] == "123", bash
            other = await sandbox.run(
                "two", "bash", f'test -z "$KHAI_INPUTS_JSON" && test ! -e {path} && test ! -e copy', 10,
            )
            assert other["exit_code"] == 0, other
            await sandbox.release_inputs("one")
            assert not sandbox.has_inputs("one")
        finally:
            await sandbox.close()

    asyncio.run(scenario())
    assert rows.read_text() == "123" and not (data / "new").exists()


@pytest.mark.parametrize("provider", ["local", "openshell"])
def test_process_streams_output_and_stops_only_after_cleanup(provider, tmp_path, monkeypatch):
    sandbox = _sandbox(provider, tmp_path)

    async def scenario():
        loop = asyncio.get_running_loop()
        seen = {"stdout": bytearray(), "stderr": bytearray()}
        ready = asyncio.Event()

        def output(name, data):
            seen[name].extend(data)
            if all(seen.values()):
                loop.call_soon_threadsafe(ready.set)

        stop = asyncio.Event()
        try:
            # Stop while all execution slots are held. No command should be submitted later.
            capacity = asyncio.Semaphore(0)
            with monkeypatch.context() as patch:
                patch.setattr(sandbox, "_running", capacity)
                queued = asyncio.create_task(sandbox.run_process(
                    "one", "bash", "echo forbidden", 10, output, stop,
                ))
                await asyncio.sleep(0.05)
                assert not queued.done()
                stop.set()
                receipt = await asyncio.wait_for(queued, 2)
                assert receipt["stopped"] == "cancelled" and receipt["cleanup"] == "confirmed"
                assert not any(seen.values())
            stop.clear()
            finished = await sandbox.run_process(
                "one", "bash", "printf out; printf err >&2; exit 7", 10, output, stop,
            )
            assert finished["exit_code"] == 7 and finished["cleanup"] == "confirmed"
            assert seen == {"stdout": b"out", "stderr": b"err"}
            for stream in seen.values():
                stream.clear()
            ready.clear()

            task = asyncio.create_task(sandbox.run_process(
                "one", "python",
                "import sys, time\nprint('ready')\nprint('warning', file=sys.stderr)\ntime.sleep(60)",
                30, output, stop,
            ))
            await asyncio.wait_for(ready.wait(), 15)
            assert seen == {"stdout": b"ready\n", "stderr": b"warning\n"} and not task.done()
            stop.set()
            stopped = await asyncio.wait_for(task, 30)
            assert stopped["stopped"] == "cancelled" and stopped["cleanup"] == "confirmed"
            assert stopped["exit_code"] is None
            assert bool(stopped.get("workspace_reset")) == (provider == "openshell")
        finally:
            await sandbox.close()

    asyncio.run(scenario())

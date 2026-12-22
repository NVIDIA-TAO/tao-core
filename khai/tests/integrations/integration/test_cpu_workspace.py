# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenShell worker snapshots with real staging, confinement and scripts on a temporary filesystem."""

import asyncio
import base64
import hashlib
import json
import os
import subprocess
import time

import pytest

from khai.core.errors import ProviderError
from khai.integrations.compute.cpu_jobs import CPU_CREDENTIAL, session_requests
from khai.integrations.compute.workers.openshell import OpenShellRuntime
from khai.integrations.sandbox import session_confine as confine
from khai.tests.integrations.integration.test_cpu_channel import CPU, IMAGE
from khai.tests.integrations.integration.test_openshell_cpu import Service, stack, wire


class WorkspaceService(Service):
    """Replace only the OpenShell service and filesystem namespace for these CPU tests.

    Keep SDK request decoding and run the worker's staged helpers and confined command exactly
    as dispatched, translating the fixed /sandbox paths in launcher *rules* to this test's root.
    """

    def __init__(self, tmp_path):
        super().__init__()
        if not confine.supported():
            pytest.skip("requires Linux script confinement")
        self._root = tmp_path / "sandboxes"
        self._root.mkdir(parents=True, exist_ok=True)
        self.helpers = []

    def CreateSandbox(self, request, timeout):
        response = super().CreateSandbox(request, timeout)
        self.sandbox = self._root / response.sandbox.metadata.id
        self.sandbox.mkdir()
        return response

    def ExecSandbox(self, request, timeout):
        if self.probes < 2:
            yield from super().ExecSandbox(request, timeout)
            return
        assert request.sandbox == self.current.metadata.name
        assert request.workdir in ("/sandbox", "/sandbox/work") and request.no_login_shell
        assert not request.environment and len(request.stdin) <= 512 * 1024
        command = list(request.command)
        if request.workdir == "/sandbox/work":
            self.calls.append(request)
            assert command[:4] == ["python3", "-I", "-B", "-c"] and command[6] == "--"
            rules = json.loads(command[5])
            assert rules["supervise"] and rules["write"] == ["/sandbox/work", "/dev/null"]
            command[5] = command[5].replace("/sandbox/", str(self.sandbox) + "/")
            self.started.set()
        else:
            self.helpers.append(request)
            assert command[:5] == ["python3", "-I", "-S", "-B", "-c"]
        cwd = self.sandbox / request.workdir.removeprefix("/sandbox").lstrip("/")
        result = subprocess.run(
            command, input=request.stdin, cwd=cwd,
            capture_output=True, env={"PATH": os.environ["PATH"]}, timeout=min(15, timeout),
        )
        for stream, data in (("stdout", result.stdout), ("stderr", result.stderr)):
            for start in range(0, len(data), 62000):
                event = wire.ExecSandboxEvent()
                getattr(event, stream).data = data[start:start + 62000]
                yield event
        yield wire.ExecSandboxEvent(exit=wire.ExecSandboxExit(exit_code=result.returncode))


def _execute(root, service, messages, script="pass", *, workspace=b"{}", inputs=b"[]", corrupt=None):
    """Exercise the private protocol without a gateway, including its authorization digest."""
    project, job, ticket, command = session_requests(
        CPU, IMAGE, "script-owner", workspace=workspace, inputs=inputs,
        interpreter="python", script=script, argv=(), timeout_seconds=5,
    )

    def exchange(digest, stream, chunk):
        assert digest == hashlib.sha256(ticket).hexdigest()
        if stream in ("command", "workspace", "inputs"):
            assert not chunk
            data = {"command": command, "workspace": workspace, "inputs": inputs}[stream]
            return data + b"!" if corrupt == stream else data
        messages.setdefault(stream, bytearray()).extend(chunk)
        return b""

    runtime = OpenShellRuntime(image=IMAGE, state_dir=root, client=service.client)
    if corrupt != "unbound":
        runtime.bind_session(exchange)
    sandbox = runtime.create_container(project.container, "khai-project-123", {"khai.project": "123"})
    private = {CPU_CREDENTIAL: base64.b64encode(ticket).decode()}
    operation = runtime.create_exec(sandbox, job.container, private)
    try:
        (result,) = runtime.start_exec(operation)
        return json.loads(result)
    finally:
        runtime.stop_container(sandbox)


def _file(data: bytes, executable: bool = False) -> list:
    return [base64.b64encode(data).decode(), executable]


def test_private_snapshot_stream_retains_binary_modes_and_complete_output(tmp_path):
    service = WorkspaceService(tmp_path)
    messages = {}
    data = b"\xff\0" * 300000
    initial = {".metadata": _file(b"hidden"), "empty": None, "nested/run": _file(data, True)}
    result = _execute(tmp_path, service, messages, """
import sys
from pathlib import Path
assert Path('empty').is_dir() and Path('.metadata').read_bytes() == b'hidden'
assert Path('nested/run').stat().st_mode & 0o100
sys.stdout.buffer.write(Path('nested/run').read_bytes())
Path('result').write_bytes(b'partial')
print('diagnostic', file=sys.stderr)
sys.exit(3)
""", workspace=json.dumps(initial).encode())
    assert result["exit_code"] == 3 and result["truncated"]
    assert result["stdout_bytes"] == len(data) and messages["stdout"] == data
    assert messages["stderr"] == b"diagnostic\n"
    assert json.loads(messages["commit"]) == {**initial, "nested": None, "result": _file(b"partial")}
    assert len(service.helpers) == 4  # two workspace chunks, one inputs chunk and one export
    assert service.deleted == ["cpu-1"]


def test_input_snapshots_readable_in_order_immutable_and_excluded_from_workspace(tmp_path):
    service = WorkspaceService(tmp_path)
    messages = {}
    inputs = [{"project/main.py": _file(b"print(42)")}, {"name": _file(b"file2")}]
    result = _execute(tmp_path, service, messages, """
import errno, os, json
from pathlib import Path
one, two = map(Path, json.loads(os.environ['KHAI_INPUTS_JSON']))
script = one / 'project/main.py'
assert script.read_text() == 'print(42)' and (two / 'name').read_text() == 'file2'
for operation in (lambda: script.write_text('oops'), script.unlink, lambda: script.chmod(0o600),
                  lambda: Path('link').hardlink_to(script), lambda: (two / 'added').touch(),
                  lambda: Path('../outside').mkdir()):
    try:
        operation()
    except OSError as exc:
        assert exc.errno in (errno.EACCES, errno.EPERM, errno.EXDEV)
        continue
    raise AssertionError('escaped workspace')
Path('copy.py').write_text(script.read_text())
""", inputs=json.dumps(inputs).encode())
    assert result["exit_code"] == 0, result["stderr"]
    assert json.loads(messages["commit"]) == {"copy.py": _file(b"print(42)")}


@pytest.mark.parametrize("corrupt", ["unbound", "command", "workspace", "inputs"])
def test_no_dispatch_after_missing_exchange_or_changed_session_data(tmp_path, corrupt):
    service = WorkspaceService(tmp_path)
    messages = {}
    with pytest.raises(ProviderError, match="could not be confirmed"):
        _execute(tmp_path, service, messages, corrupt=corrupt)
    assert not service.calls and not messages and service.deleted == ["cpu-1"]


@pytest.mark.parametrize("workspace, inputs", [
    (b'{"../outside":null}', b"[]"),
    (b'{"/etc/passwd":null}', b"[]"),
    (b'{"a/../b":null}', b"[]"),
    (b'{"a//b":null}', b"[]"),
    (b'{"x":null,"x":null}', b"[]"),
    (b'{"x":["!!",false]}', b"[]"),
    (b'{"x":["AA==",1]}', b"[]"),
    (b"{}", b'[{"x":["AA==",false]}]'),
    (b"{}", b'[{"x":["/w==",false]}]'),
    (b"{}", b'[{"x":null}]'),
    (b"{}", json.dumps([{}] * 9).encode()),
])
def test_invalid_snapshot_never_reaches_user_command(tmp_path, workspace, inputs):
    service = WorkspaceService(tmp_path)
    messages = {}
    with pytest.raises(ProviderError, match="could not be confirmed"):
        _execute(tmp_path, service, messages, workspace=workspace, inputs=inputs)
    assert not service.calls and not messages and service.deleted == ["cpu-1"]


@pytest.mark.parametrize("script", [
    "import os; os.symlink('/etc/passwd','link')",
    "import os; open('file','w').close(); os.link('file','link')",
    "import os; os.mkfifo('pipe')",
    "open('sparse','wb').truncate(10 * 1024**2)",
    "open('encoded','wb').truncate(7 * 1024**2)",
    "raise SystemExit(124)",
    "raise SystemExit(125)",
])
def test_unsafe_exports_and_ambiguous_exit_never_commit(tmp_path, script):
    service = WorkspaceService(tmp_path)
    messages = {}
    with pytest.raises(ProviderError, match="could not be confirmed"):
        _execute(tmp_path, service, messages, script)
    assert len(service.calls) == 1 and "commit" not in messages
    assert service.deleted == ["cpu-1"]


@pytest.mark.parametrize("failure", ["input-corruption", "policy", "export-digest", "export-exit"])
def test_stage_and_capture_require_receipts_and_live_policy(tmp_path, failure):
    class Fault(WorkspaceService):
        def ExecSandbox(self, request, timeout):
            if self.probes < 2 or request.workdir.endswith("/work"):
                yield from super().ExecSandbox(request, timeout)
                return
            restore = bool(request.stdin)
            if restore and failure == "input-corruption":
                request.stdin = b"[]"  # same length as {}, no longer the permitted bytes
            for event in super().ExecSandbox(request, timeout):
                if not restore:
                    kind = event.WhichOneof("payload")
                    if failure == "export-exit" and kind == "exit":
                        return
                    if failure == "export-digest" and kind == "stdout":
                        event.stdout.data += b"!"
                yield event
            if failure == "policy" and "inputs" in request.command:
                self.admitted = False

    service = Fault(tmp_path)
    messages = {}
    with pytest.raises(ProviderError, match="could not be confirmed"):
        _execute(tmp_path, service, messages)
    assert len(service.calls) == int(failure.startswith("export-"))
    assert not messages and service.deleted == ["cpu-1"]


async def _exercise_session(root, client, image):
    async with stack(root, client, image=image, session=True) as (cpu, worker):
        # Compare like-for-like operations with an empty tree, including teardown.
        timings = []
        for _ in range(3):
            started = time.perf_counter()
            result = await cpu.run("timing", "python", "print(42)", 60)
            timings.append(round(1000 * (time.perf_counter() - started)))
            assert result["stdout"] == "42\n" and result["cleanup"] == "confirmed"
        service = "live" if client is None else "simulated"
        print(f"OpenShell ({service} service) first call {timings[0]} ms, repeat calls {timings[1:]} ms")
        await cpu.release_inputs("timing")
        inputs = json.dumps([{"check.py": _file(b"import sys; print(sys.argv[1])")}]).encode()
        await cpu.prepare_inputs("alpha", inputs, project_ids=("5" * 64,), work_id="7" * 64)
        result = await cpu.run("alpha", "python", """
import os, json
from pathlib import Path
base = Path(json.loads(os.environ["KHAI_INPUTS_JSON"])[0])
Path("check.py").write_bytes((base / "check.py").read_bytes())
Path("payload").write_bytes(b"\\xff" * 524288)
""", 60)
        assert result["cleanup"] == "confirmed" and result["exit_code"] == 0
        result = await cpu.run_argv("alpha", ("python3", "check.py", "$HOME"), 60)
        assert result["stdout"] == "$HOME\n"
        output = bytearray()
        read = """python3 -c 'import sys; sys.stdout.buffer.write(open("payload","rb").read())'"""
        result = await cpu.run_process(
            "alpha", "bash", read, 60,
            lambda stream, data: output.extend(data) if stream == "stdout" else None, asyncio.Event(),
        )
        assert result["truncated"] and output == b"\xff" * 524288
        clean = """test ! -e payload && test ! -e check.py && test "$KHAI_INPUTS_JSON" = '[]'"""
        assert (await cpu.run("beta", "bash", clean, 60))["exit_code"] == 0
        assert cpu.has_inputs("alpha")
        await cpu.release_inputs("alpha")
        assert not cpu.has_inputs("alpha")
        assert (await cpu.run("alpha", "bash", clean, 60))["exit_code"] == 0
        assert len(worker.journal.entries()) == 8
        await cpu.close()


def test_worker_session_isolation_reset_and_full_binary_channel(tmp_path):
    service = WorkspaceService(tmp_path)
    asyncio.run(_exercise_session(tmp_path, service.client, IMAGE))
    assert len(service.calls) == len(service.deleted) == 8
    assert len(set(service.deleted)) == 8


@pytest.mark.skipif(
    not os.getenv("KHAI_TEST_OPENSHELL_CPU_IMAGE"), reason="requires live OpenShell CPU image"
)
def test_live_session(tmp_path):
    """Qualify the installed OpenShell service, pinned image and unmodified SDK together."""
    asyncio.run(_exercise_session(tmp_path, None, os.environ["KHAI_TEST_OPENSHELL_CPU_IMAGE"]))


def test_managed_argv_streams_literal_arguments_through_the_worker(tmp_path):
    service = WorkspaceService(tmp_path)

    async def scenario():
        async with stack(tmp_path, service.client, session=True) as (cpu, _):
            streams = {"stdout": bytearray(), "stderr": bytearray()}
            program = "import sys; print(repr(sys.argv[1:])); print('diagnostic', file=sys.stderr)"
            args = ("$HOME", "a b", "", ";", "猫")
            result = await cpu.run_argv(
                "owner", ("python3", "-B", "-c", program, *args), 30,
                output=lambda stream, chunk: streams[stream].extend(chunk), stop=asyncio.Event(),
            )
            assert result["exit_code"] == 0 and result["cleanup"] == "confirmed"
            assert streams["stdout"].decode().strip() == repr(list(args))
            assert streams["stderr"] == b"diagnostic\n"
            assert len(service.calls) == 1 and service.deleted == ["cpu-1"]

    asyncio.run(scenario())


@pytest.mark.parametrize("reason", ["cancel", "cancel_argv", "lost", "timeout"])
def test_interrupted_session_drops_grant_only_after_verified_stop(tmp_path, reason):
    """The caller sees output as it arrives. An incomplete exit cannot publish a tree."""

    class Interrupted(WorkspaceService):
        def ExecSandbox(self, request, timeout):
            if request.workdir != "/sandbox/work":
                yield from super().ExecSandbox(request, timeout)
                return
            self.calls.append(request)
            yield wire.ExecSandboxEvent(stdout=wire.ExecSandboxStdout(data=b"partial"))
            if reason != "lost":
                assert self.stopped.wait(8)

    service = Interrupted(tmp_path)

    async def scenario():
        async with stack(tmp_path, service.client, session=True) as (cpu, _):
            await cpu.prepare_inputs(
                "owner", b'[{"a":["YQ==",false]}]', project_ids=("5" * 64,), work_id="7" * 64,
            )
            stop, output = asyncio.Event(), asyncio.Event()

            def collect(stream, data):
                assert stream == "stdout" and data == b"partial"
                output.set()

            if reason == "cancel_argv":
                command = cpu.run_argv("owner", ("true",), 20, output=collect, stop=stop)
            else:
                command = cpu.run_process(
                    "owner", "bash", "true", 3 if reason == "timeout" else 20, collect, stop,
                )
            task = asyncio.create_task(command)
            await asyncio.wait_for(output.wait(), 6)
            if reason == "lost":
                with pytest.raises(ProviderError) as failure:
                    await task
                assert failure.value.code == "cpu_execution_unknown"
            else:
                assert not task.done() and cpu.has_inputs("owner")
                if reason != "timeout":
                    stop.set()
                result = await task
                assert result["stopped"] == ("timeout" if reason == "timeout" else "cancelled")
                assert result["workspace_reset"] and result["cleanup"] == "confirmed"
            assert len(service.calls) == 1 and service.deleted == ["cpu-1"]
            assert not cpu.has_inputs("owner") and not cpu._listener._sessions
            await cpu.close()

    asyncio.run(asyncio.wait_for(scenario(), 15))

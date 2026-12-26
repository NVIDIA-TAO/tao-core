# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenShellSandbox: one OpenShell sandbox per owner, scripts on stdin, the start and end of their
output, and every way a script is stopped. No OpenShell gateway is asked: a fake SDK client stands in
for it, or one that runs the commands on this machine, under the launcher's real limits. The sandbox's
spec is made of the real SDK's types."""

import asyncio
import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from khai.core.errors import ProviderError, ValidationError
from khai.integrations.sandbox import confine, openshell
from khai.integrations.sandbox.openshell import OpenShellSandbox, OpenShellSandboxSettings

# The SDK is an optional extra (khai[sandbox], Python 3.11 or later). Each sandbox's spec is made of its
# types, so without it there is nothing to test.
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
        self.starting = None  # what happens while a sandbox gets ready
        self.killed = threading.Event()
        self.closed = False

    def create(self, *, workspace, name, labels, spec):
        assert len(name) <= 19, "OpenShell refuses a sandbox name over 19 characters"
        self.created.append(SimpleNamespace(name=name, labels=dict(labels), workspace=workspace))

    def wait_ready(self, name, *, workspace, timeout_seconds):
        if self.starting is not None:
            self.starting(name)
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
        wanted = dict(one.split("=") for one in label_selector.split(","))
        assert wanted["app"] == "khai-exec"
        return [one for one in self.listed if wanted.items() <= one.labels.items()]

    def close(self):
        self.closed = True


def sandbox_with(client, **settings):
    return OpenShellSandbox(OpenShellSandboxSettings(**settings), client_factory=lambda: client)


def command(run):
    """A script's own command, behind the launcher that starts it."""
    return run.argv[run.argv.index("--") + 1:]


def rules(run):
    """What the launcher of a script was told to open and close."""
    return json.loads(run.argv[run.argv.index("--") - 1])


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
        "site": "",
        "gateway": sandbox._gateway,
        "owner": hashlib.sha256(b"alice").hexdigest()[:16],  # never the owner's own name
    }
    python, bash = client.runs[0], client.runs[1]
    assert command(python)[:2] == ["python3", "-"] and command(bash)[:3] == ["bash", "-s", "--"]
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
    assert kill.argv[:2] == ["bash", "-c"] and kill.argv[-1] == " ".join(command(client.runs[0]))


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
    assert client.kills[0].argv[-1] == " ".join(command(client.runs[0]))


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
    assert client.kills[0].argv[-1] == " ".join(command(client.runs[0]))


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


def test_reap_deletes_only_the_sandboxes_that_an_earlier_gateway_of_the_same_site_left():
    client = FakeClient([done(0)])
    sandbox = sandbox_with(client, site="ours")
    asyncio.run(sandbox.run("alice", "bash", "true", 30))
    earlier = {"app": "khai-exec", "gateway": "earlier"}
    client.listed = [
        *client.created,
        SimpleNamespace(name="khai-exec-old", labels={**earlier, "site": "ours"}),
        SimpleNamespace(name="khai-exec-theirs", labels={**earlier, "site": "another gateway here"}),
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


def test_scripts_that_come_together_wait_for_one_sandbox():
    client = FakeClient([done(0)], [done(0)])
    client.starting = lambda name: time.sleep(0.2)
    sandbox = sandbox_with(client)

    async def scenario():
        await asyncio.gather(*(sandbox.run("alice", "bash", "true", 30) for _ in range(2)))

    asyncio.run(scenario())
    (made,) = client.created
    assert [run.name for run in client.runs] == [made.name] * 2


class Starting:
    """A client whose sandboxes get ready when the test says so, or never once they are deleted."""

    def __init__(self, *replies):
        self.client = FakeClient(*replies)
        self.client.starting = self.wait
        self.waiting, self.ready = threading.Event(), threading.Event()

    def wait(self, name):
        self.waiting.set()
        deadline = time.monotonic() + 10
        while not self.ready.is_set() and time.monotonic() < deadline:
            if name in self.client.deleted:
                raise RuntimeError("sandbox not found")
            time.sleep(0.01)

    async def cancelled(self, sandbox, script="true"):
        """A script is asked for, and cancelled while its sandbox is being made."""
        call = asyncio.ensure_future(sandbox.run("alice", "bash", script, 30))
        await asyncio.to_thread(self.waiting.wait, 10)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call


def test_a_sandbox_that_is_still_being_made_is_deleted_as_well():
    starting = Starting()
    client, sandbox = starting.client, sandbox_with(starting.client)

    async def scenario():
        await starting.cancelled(sandbox)
        started = time.monotonic()
        await sandbox.close()
        return time.monotonic() - started

    assert asyncio.run(scenario()) < 5
    (made,) = client.created
    assert set(client.deleted) == {made.name}
    assert client.closed and not client.runs


def test_a_sandbox_that_is_made_after_all_when_everything_is_closed_is_deleted():
    """OpenShell may make it after it was asked to delete it, since it did not have it yet."""
    client = FakeClient()
    asked, go_on = threading.Event(), threading.Event()
    create, close, waited, made_before = client.create, client.close, [], []

    def slow_create(**options):
        asked.set()
        go_on.wait(10)
        client.deleted.clear()
        create(**options)

    def last():
        made_before.extend(client.created)
        close()

    client.create, client.starting, client.close = slow_create, waited.append, last
    sandbox = sandbox_with(client)

    async def scenario():
        call = asyncio.ensure_future(sandbox.run("alice", "bash", "true", 30))
        await asyncio.to_thread(asked.wait, 10)
        closing = asyncio.ensure_future(sandbox.close())
        while not client.deleted:
            await asyncio.sleep(0.01)
        go_on.set()
        await closing
        with pytest.raises(ProviderError):
            await call

    asyncio.run(scenario())
    assert client.deleted == [client.created[0].name]
    assert made_before == client.created  # the connection stays open for as long as it is needed
    assert waited == [] and client.closed


def test_the_sandbox_of_a_cancelled_script_is_there_for_the_next_one():
    starting = Starting([done(0)])
    client, sandbox = starting.client, sandbox_with(starting.client)

    async def scenario():
        await starting.cancelled(sandbox)
        starting.ready.set()
        await sandbox.run("alice", "bash", "true", 30)

    asyncio.run(scenario())
    (made,) = client.created
    assert [run.name for run in client.runs] == [made.name] and client.deleted == []


# ---- a sandbox for one piece of work, and the files that come out of it ------------------------------------
def test_a_private_sandbox_has_only_the_folders_it_was_made_for():
    shared, own = FakeClient([done(0)]), FakeClient([done(0)])
    clients = [shared, own]
    settings = OpenShellSandboxSettings(
        read_only=("/data",), writable=("/derived",), closed=lambda: ["/step/inputs/test"], site="ours",
        cpu="4",
    )
    sandbox = OpenShellSandbox(settings, client_factory=lambda: clients.pop(0))

    async def scenario():
        await sandbox.run("alice", "bash", "true", 30)
        private = sandbox.private(["/step/inputs"])
        await private.run("alice", "bash", "true", 30)
        spec = private._spec()
        await private.close()
        return private.writable, spec

    writable, spec = asyncio.run(scenario())
    policy = spec.policy.filesystem
    assert writable == () and policy.read_only[-1] == "/step/inputs"
    assert "/data" not in policy.read_only and "/derived" not in policy.read_write
    (run,) = own.runs
    assert rules(run) == {
        "read": list(policy.read_only),
        "closed": ["/step/inputs/test"],
        "write": ["/sandbox", *policy.read_write],
        "memory_bytes": None,
    }
    # it is a sandbox of this gateway and of its site, so the next gateway deletes it when it is left
    assert own.created[0].labels == shared.created[0].labels
    assert own.deleted == [own.created[0].name] and own.closed
    assert shared.deleted == [] and not shared.closed


def test_without_an_openshell_gateway_a_script_says_so():
    def no_gateway():
        raise RuntimeError("gateway 'openshell' not found")

    sandbox = OpenShellSandbox(OpenShellSandboxSettings(), client_factory=no_gateway)
    with pytest.raises(ProviderError) as caught:
        asyncio.run(sandbox.run("alice", "bash", "true", 30))
    assert caught.value.code == "sandbox_unavailable"
    assert "gateway 'openshell' not found" in caught.value.info.message


def test_what_a_machine_lacks_for_its_sandboxes(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENSHELL_GATEWAY", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert openshell.missing().startswith("no OpenShell gateway was found: ")

    registered = tmp_path / "openshell" / "gateways" / "here"
    registered.mkdir(parents=True)
    (registered / "metadata.json").write_text(json.dumps({"gateway_endpoint": "http://127.0.0.1:1"}))
    (tmp_path / "openshell" / "active_gateway").write_text("here")
    assert openshell.missing() is None  # nothing listens there: the first script finds out

    with mock.patch.object(openshell.importlib.util, "find_spec", return_value=None):
        assert "khai[sandbox]" in openshell.missing()


def test_a_script_is_narrowed_to_the_folders_of_its_sandbox_without_what_is_closed_now():
    closed = []
    client = FakeClient([done(0)], [done(0)])
    sandbox = sandbox_with(
        client, read_only=("/data", "/plans"), writable=("/derived",), closed=lambda: closed
    )

    async def scenario():
        await sandbox.run("alice", "bash", "true", 30)
        closed.append("/data/pas/test")  # a plan was approved, and the sandbox is kept
        await sandbox.run("alice", "python", "pass", 30)

    asyncio.run(scenario())

    first, second = client.runs
    assert first.name == second.name
    assert first.argv[:3] == ["python3", "-I", "-c"] and first.argv[3] == Path(confine.__file__).read_text()
    policy = sandbox._spec().policy.filesystem
    assert rules(first) == {
        "read": list(policy.read_only),
        "closed": [],
        "write": ["/sandbox", *policy.read_write],
        "memory_bytes": None,  # the sandbox has a limit of its own
    }
    assert rules(second) == {**rules(first), "closed": ["/data/pas/test"]}


def test_what_is_closed_stays_closed_where_a_link_of_this_machine_leads_to_it(tmp_path):
    """A sandbox has the mounted folder, but not the links that lead to it on this machine."""
    (tmp_path / "disk" / "data" / "pas" / "test").mkdir(parents=True)
    (tmp_path / "home").symlink_to(tmp_path / "disk")
    real, linked = tmp_path / "disk" / "data", tmp_path / "home" / "data"

    def closed(mounted, named):
        client = FakeClient([done(0)])
        sandbox = sandbox_with(client, read_only=(str(mounted),), closed=lambda: [str(named)])
        asyncio.run(sandbox.run("alice", "bash", "true", 30))
        return rules(client.runs[0])["closed"]

    assert str(real / "pas" / "test") in closed(real, linked / "pas" / "test")
    assert str(linked / "pas" / "test") in closed(linked, real / "pas" / "test")
    assert closed(real, real / "pas" / "test") == [str(real / "pas" / "test")]


# ---- the launcher and the kill, for real -------------------------------------------------------------------
class ThisMachine(FakeClient):
    """Runs each command here instead of in a sandbox, as OpenShell does it: in a process group of its own,
    and without stopping it when nobody waits for it any more."""

    def __init__(self):
        super().__init__()
        self.processes = []

    def exec_stream(self, name, argv, *, workspace, stdin, timeout_seconds, no_login_shell, workdir, env):
        process = subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=workdir,
            env={**os.environ, **env}, start_new_session=True,
        )
        self.processes.append(process)

        def items():
            try:
                stdout, stderr = process.communicate(stdin, timeout_seconds)
            except subprocess.TimeoutExpired:
                yield done(openshell.TIMEOUT_EXIT_CODE)
                return
            yield from (chunk("stdout", stdout), chunk("stderr", stderr), done(process.returncode))

        return items()

    def exec(self, name, argv, *, workspace, timeout_seconds, no_login_shell):
        subprocess.run(argv, timeout=timeout_seconds, check=True)
        return super().exec(name, argv)


@pytest.fixture
def here(tmp_path, monkeypatch):
    """A client that runs scripts on this machine, in a working folder that takes the place of /sandbox."""
    if not confine.supported():
        pytest.skip("no Landlock: a script cannot be narrowed")
    (tmp_path / "sandbox").mkdir()
    monkeypatch.setattr(openshell, "WORKDIR", str(tmp_path / "sandbox"))
    # A sandbox has only what is mounted into it; this machine's /tmp holds the test's own folders.
    monkeypatch.setattr(openshell, "READ_WRITE", ("/dev/null", "/dev/shm"))
    monkeypatch.setattr(openshell, "SYSTEM_READ_ONLY", (*openshell.SYSTEM_READ_ONLY, "/lib64"))
    client = ThisMachine()
    yield client
    for process in client.processes:
        process.kill()
        process.communicate()


def test_a_script_reads_the_mounted_folders_but_not_what_is_closed_in_them(here, tmp_path):
    data, derived = tmp_path / "data", tmp_path / "derived"
    for name in ("train", "test"):
        (data / name).mkdir(parents=True)
        (data / name / "rows.json").write_text(f"the rows of {name}")
    derived.mkdir()
    closed = [str(data / "test")]
    sandbox = sandbox_with(
        here, read_only=(str(data),), writable=(str(derived),), closed=lambda: closed
    )

    def run(interpreter, script):
        return asyncio.run(sandbox.run("alice", interpreter, script, 30))

    shown = run("bash", f"cat {data}/*/rows.json; ls {data}/test; echo ok > note; echo ok > {derived}/copy")
    assert shown["stdout"] == "the rows of trainrows.json\n"
    assert shown["stderr"].count("Permission denied") == 1
    assert (derived / "copy").read_text() == "ok\n"
    python = run("python", f"print(open('note').read(), open('{data}/test/rows.json').read())")
    assert python["exit_code"] == 1 and "PermissionError" in python["stderr"]
    refused = run("bash", f"echo more >> {data}/train/rows.json")
    assert "Permission denied" in refused["stderr"]
    closed.clear()
    assert run("bash", f"cat {data}/test/rows.json")["stdout"] == "the rows of test"


def test_a_file_comes_out_of_a_sandbox_in_parts_as_a_script_could_read_it(here, tmp_path):
    key = tmp_path / "key.txt"
    key.write_text("secret")
    sandbox = sandbox_with(here).private([])

    def read(path, offset=0, size=1000):
        return asyncio.run(sandbox.read("alice", path, offset, size))

    asyncio.run(sandbox.run("alice", "bash", f"printf 'a\\0b\\377c' > rows; ln -s {key} answer", 30))
    assert read("rows") == b"a\0b\xffc"
    assert read("rows", 1, 3) == b"\0b\xff"
    assert read("rows", 5) == b""
    for path, why in (("answer", "Permission denied"), ("none", "No such file or directory")):
        with pytest.raises(ValidationError) as refused:
            read(path)
        assert refused.value.info.message == f"{path} cannot be read: {why}"


def test_a_file_that_cannot_be_asked_for_says_so():
    client = FakeClient([chunk("stderr", b"no Landlock: was not run\n"), done(125)])
    with pytest.raises(ProviderError) as failed:
        asyncio.run(sandbox_with(client).read("alice", "rows", 0, 10))
    assert failed.value.code == "sandbox_failed" and "no Landlock" in failed.value.info.message


@pytest.mark.parametrize("interpreter, script", [
    ("bash", "sleep 300 & echo $! > child; wait"),
    ("python", "import subprocess\np = subprocess.Popen(['sleep', '300'])\n"
               "print(p.pid, file=open('child', 'w'), flush=True)\np.wait()"),
])
def test_a_script_past_its_timeout_dies_with_all_that_it_has_started(here, interpreter, script):
    result = asyncio.run(sandbox_with(here).run("alice", interpreter, script, 2))
    assert (result["exit_code"], result["stopped"]) == (124, "timeout")
    assert here.processes[0].wait(5) == -9
    child = int((Path(openshell.WORKDIR) / "child").read_text())
    eventually(lambda: ended(child))


def test_a_script_that_is_cancelled_while_its_launcher_starts_is_killed_too(here, monkeypatch):
    monkeypatch.setattr(openshell, "_launcher", lambda: "import time; time.sleep(300)")
    sandbox = sandbox_with(here)

    async def scenario():
        task = asyncio.create_task(sandbox.run("alice", "bash", "true", 600))
        while not here.processes:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert here.processes[0].wait(5) == -9


def ended(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return True


# ---- what OpenShell is told about a sandbox ----------------------------------------------------------------
def test_a_writable_folder_is_mounted_read_write_and_the_policy_lets_the_sandbox_change_it():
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


@pytest.mark.parametrize("user, group, told", [(4321, 987, ("4321", "987")), (0, 0, ("", ""))])
def test_scripts_run_as_the_user_of_the_gateway(monkeypatch, user, group, told):
    """The gateway keeps many of its files for itself alone, and what a script writes in a mounted folder is
    the gateway's. OpenShell runs nothing as root: then the image says who it is."""
    monkeypatch.setattr(os, "getuid", lambda: user)
    monkeypatch.setattr(os, "getgid", lambda: group)
    process = OpenShellSandbox(OpenShellSandboxSettings())._spec().policy.process
    assert (process.run_as_user, process.run_as_group) == told


def test_the_spec_has_no_network_and_mounts_the_read_only_folders():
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

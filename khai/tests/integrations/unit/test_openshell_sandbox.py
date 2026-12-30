# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenShellSandbox: one OpenShell sandbox per owner, scripts on stdin, the start and end of their
output, and every way a script is stopped. No OpenShell gateway is asked: a fake SDK client stands in
for it, or one that runs the commands on this machine, under the launcher's real limits. The sandbox's
spec is made of the real SDK's types."""

import asyncio
import gc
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
from openshell_support import (
    FakeClient,
    OpenShellHere,
    ThisMachine,
    chunk,
    command,
    done,
    ended,
    eventually,
    rules,
    sandboxes_here,
)

from khai.core.contracts.jobs import BindMount
from khai.core.errors import ProviderError, ValidationError
from khai.integrations.sandbox import confine, openshell
from khai.integrations.sandbox.openshell import OpenShellSandbox, OpenShellSandboxSettings

# The SDK is an optional extra (khai[sandbox], Python 3.11 or later). Each sandbox's spec is made of its
# types, so without it there is nothing to test.
pytest.importorskip("openshell")


def sandbox_with(client, **settings):
    return OpenShellSandbox(OpenShellSandboxSettings(**settings), client_factory=lambda: client)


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


def test_reap_deletes_the_sandboxes_of_one_owner_until_openshell_has_none():
    """OpenShell takes some time to delete a sandbox, so who must know that it is gone asks again."""
    client = OpenShellHere()
    sandbox = sandbox_with(client, site="ours")
    for owner in ("alice", "bob"):
        client.add(f"of-{owner}", **sandbox._labels_of(owner))
    client.add("of-an-earlier-alice", **{**sandbox._labels_of("alice"), "gateway": "earlier"})

    client.slow = True
    assert (sandbox.reap("alice"), sandbox.reap("alice")) == (1, 1)
    client.slow = False
    assert (sandbox.reap("alice"), sandbox.reap("alice")) == (1, 0)
    assert set(client.sandboxes) == {"of-bob", "of-an-earlier-alice"}


def test_reap_says_when_openshell_does_not_answer():
    """Without an answer nobody knows what is left, so there is no number to return."""
    client = OpenShellHere()
    client.down = RuntimeError("connection refused")
    for owner in (None, "alice"):
        with pytest.raises(ProviderError) as failed:
            sandbox_with(client).reap(owner)
        assert failed.value.code == "sandbox_unavailable"
        assert "connection refused" in failed.value.info.message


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


def test_a_sandbox_that_is_still_being_made_is_deleted_as_well(caplog):
    starting = Starting()
    client = starting.client

    async def scenario():
        sandbox = sandbox_with(client)
        await starting.cancelled(sandbox)
        started = time.monotonic()
        await sandbox.close()
        return time.monotonic() - started

    assert asyncio.run(scenario()) < 5
    (made,) = client.created
    assert set(client.deleted) == {made.name}
    assert client.closed and not client.runs
    gc.collect()  # also what has made the sandbox
    assert "never retrieved" not in caplog.text  # nobody waits for it, so its failure is no news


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
    assert openshell.missing() is None  # nothing listens there, which is another question
    assert openshell.silent(0.5).startswith("OpenShell does not answer: ")

    with mock.patch.object(openshell.importlib.util, "find_spec", return_value=None):
        assert "khai[sandbox]" in openshell.missing()


def test_whether_openshell_answers(monkeypatch):
    client, asked = FakeClient(), []
    monkeypatch.setattr(openshell, "_active_gateway", lambda **options: asked.append(options) or client)
    assert openshell.silent(3) is None
    assert asked == [{"timeout": 3}] and client.closed
    client.health = lambda: SimpleNamespace(status=3)  # SERVICE_STATUS_UNHEALTHY
    assert openshell.silent() == "OpenShell does not answer: it says that it is unhealthy"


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

    assert closed(real, linked / "pas" / "test") == [str(real / "pas" / "test")]
    assert closed(linked, real / "pas" / "test") == [str(linked / "pas" / "test")]
    assert closed(real, real / "pas" / "test") == [str(real / "pas" / "test")]
    # a folder in something that is closed is closed as a whole, by whichever path it was mounted
    assert closed(linked / "pas", real) == [str(linked / "pas")]
    assert closed(real / "pas", tmp_path / "home" / "other") == []


def test_what_is_closed_to_one_script_is_closed_besides_what_is_closed_to_all():
    """A worker does not know which files are closed: whoever sends a script says it."""
    client = FakeClient([done(0)], [chunk("stdout", b"rows"), done(0)], [done(0)])
    sandbox = sandbox_with(
        client,
        mounts=(BindMount(source="/srv/pas", target="/data"),),
        read_only=("/plans",),
        closed=lambda: ["/plans/a"],
    )

    async def scenario():
        await sandbox.run("alice", "bash", "true", 30, ["/data/test", "/plans/a"])
        assert await sandbox.read("alice", "/data/train", 0, 4, ["/data/test"]) == b"rows"
        await sandbox.run("alice", "bash", "true", 30)

    asyncio.run(scenario())
    assert [rules(run)["closed"] for run in client.runs] == [
        ["/data/test", "/plans/a"], ["/data/test", "/plans/a"], ["/plans/a"],
    ]
    assert "/data" in rules(client.runs[0])["read"] and "/srv/pas" not in rules(client.runs[0])["read"]


# ---- the launcher and the kill, for real -------------------------------------------------------------------
@pytest.fixture
def here(tmp_path, monkeypatch):
    """A client that runs scripts on this machine, in a working folder that takes the place of /sandbox."""
    sandboxes_here(tmp_path / "sandbox", monkeypatch)
    client = ThisMachine()
    yield client
    client.end()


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


def test_a_script_has_its_working_folder_as_its_home(here, monkeypatch):
    """The image's own home belongs to somebody else, and many programs keep a cache in it."""
    monkeypatch.setenv("HOME", "/root")
    shown = asyncio.run(sandbox_with(here).run("alice", "bash", "mkdir ~/.cache && cd && pwd", 30))
    assert (shown["exit_code"], shown["stdout"]) == (0, openshell.WORKDIR + "\n")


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
    ("bash", "setsid sleep 300 & echo $! > child; wait"),
    ("python", "import subprocess\np = subprocess.Popen(['sleep', '300'])\n"
               "print(p.pid, file=open('child', 'w'), flush=True)\np.wait()"),
])
def test_a_script_past_its_timeout_dies_with_all_that_it_has_started(here, interpreter, script):
    result = asyncio.run(sandbox_with(here).run("alice", interpreter, script, 2))
    assert (result["exit_code"], result["stopped"]) == (124, "timeout")
    assert here.processes[0].wait(5) == 137  # its launcher has ended it, and then itself
    child = int((Path(openshell.WORKDIR) / "child").read_text())
    eventually(lambda: ended(child))


def test_a_script_whose_launcher_does_not_answer_is_killed_with_it(here):
    """The script has stopped its launcher, so that cannot do its work."""
    script = "echo $$ > pid; kill -STOP $PPID; sleep 300"
    result = asyncio.run(sandbox_with(here).run("alice", "bash", script, 1))
    assert (result["exit_code"], result["stopped"]) == (124, "timeout")
    assert here.processes[0].wait(5) == -9
    eventually(lambda: ended(int((Path(openshell.WORKDIR) / "pid").read_text())))


def test_a_launcher_gets_the_time_that_it_needs_to_end_a_script(here, monkeypatch):
    asked = "    def stop(*_: object) -> None:\n"
    source = openshell._launcher()
    assert asked in source
    slow = source.replace(asked, f"{asked}        import time; time.sleep(0.5)\n")
    monkeypatch.setattr(openshell, "_launcher", lambda: slow)

    def kill(name, argv, **options):  # it looks at the launcher alone, so that looking takes no time
        everything = "/proc/[0-9]*"
        assert argv[2] == openshell.KILL_RUN and everything in argv[2]
        argv[2] = argv[2].replace(everything, f"/proc/{here.processes[0].pid}")
        return ThisMachine.exec(here, name, argv, **options)

    monkeypatch.setattr(here, "exec", kill)
    script = "setsid sleep 300 & echo $! > child; wait"
    assert asyncio.run(sandbox_with(here).run("alice", "bash", script, 1))["stopped"] == "timeout"
    assert here.processes[0].wait(5) == 137
    eventually(lambda: ended(int((Path(openshell.WORKDIR) / "child").read_text())))


def test_only_the_launcher_of_a_script_is_taken_for_it():
    """What OpenShell itself starts a command with may end with the same words. It is no launcher, since it
    does not lead its process group, and that group may hold more than this script."""
    words = "bash -s -- 0123456789ab"
    outside = subprocess.Popen(
        ["bash", "-c", f"python3 -c 'import time; time.sleep(300)' -- {words} & echo $!; wait"],
        stdout=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        inner = int(outside.stdout.readline())
        named = Path(f"/proc/{inner}/cmdline")
        eventually(lambda: named.read_bytes().replace(b"\0", b" ").endswith(f" -- {words} ".encode()))
        subprocess.run(["bash", "-c", openshell.KILL_RUN, "kill_run", words], check=True, timeout=20)
        assert outside.poll() is None and not ended(inner)
    finally:
        ThisMachine.stop(outside)
        outside.communicate()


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
    assert here.processes[0].wait(5) == -15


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


def test_a_sandbox_gets_the_gpus_that_are_named_and_no_other():
    from google.protobuf.json_format import MessageToDict

    sandbox = OpenShellSandbox(OpenShellSandboxSettings(gpus=("1", "3")))
    spec = sandbox._spec()

    assert spec.resource_requirements.gpu.count == 2
    assert MessageToDict(spec.template.driver_config) == {
        "docker": {"cdi_devices": ["nvidia.com/gpu=1", "nvidia.com/gpu=3"]}
    }
    # CUDA needs more of the sandbox's own devices and processes than other programs do
    launched = json.loads(sandbox._narrowing([])[-2])
    assert {"/dev", "/proc"} <= set(launched["write"])
    # an image that asks for all GPUs gets none this way
    for made in (spec, OpenShellSandbox(OpenShellSandboxSettings())._spec()):
        assert dict(made.environment) == {"NVIDIA_VISIBLE_DEVICES": "void"}


def test_without_a_gpu_a_sandbox_asks_for_none():
    sandbox = OpenShellSandbox(OpenShellSandboxSettings())
    spec = sandbox._spec()
    assert not spec.HasField("resource_requirements") and not spec.template.HasField("driver_config")
    assert not {"/dev", "/proc"} & set(json.loads(sandbox._narrowing([])[-2])["write"])


def test_what_has_a_path_of_its_own_in_the_sandbox_is_mounted_there_only_to_read():
    from google.protobuf.json_format import MessageToDict

    spec = OpenShellSandbox(
        OpenShellSandboxSettings(
            mounts=(BindMount(source="/srv/jobs/a", target="/khai/jobs/a", read_only=False),), user=(4321, 7)
        )
    )._spec()

    assert MessageToDict(spec.template.driver_config)["docker"]["mounts"] == [
        {"type": "bind", "source": "/srv/jobs/a", "target": "/khai/jobs/a", "read_only": True}
    ]
    policy = spec.policy
    assert "/khai/jobs/a" in policy.filesystem.read_only
    assert "/khai/jobs/a" not in policy.filesystem.read_write
    assert (policy.process.run_as_user, policy.process.run_as_group) == ("4321", "7")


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

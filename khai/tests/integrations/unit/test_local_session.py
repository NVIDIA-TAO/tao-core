# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LocalSandbox: scripts run in place, each narrowed by session_confine.py first. These run real scripts
under real Landlock and seccomp limits, so they are skipped on a kernel without Landlock."""

import asyncio
import errno
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import pytest

from khai.core.errors import ProviderError, ValidationError
from khai.integrations.sandbox import local_session as local
from khai.integrations.sandbox import session_confine as confine
from khai.integrations.sandbox.local_session import LocalSandbox, LocalSandboxSettings

pytestmark = pytest.mark.skipif(not confine.supported(), reason="no Landlock: a script cannot be narrowed")


@pytest.fixture
def data(tmp_path):
    folder = tmp_path / "datasets"
    folder.mkdir()
    (folder / "rows.txt").write_text("a\nb\nc\n")
    return folder


@pytest.fixture
def sandbox(tmp_path, data):
    box = LocalSandbox(LocalSandboxSettings(read_only=(str(data),), root=tmp_path / "exec"))
    yield box
    asyncio.run(box.close())


def run(sandbox, script, interpreter="bash", owner="alice", timeout=30):
    return asyncio.run(sandbox.run(owner, interpreter, script, timeout))


def gone(pid: int) -> bool:
    """Whether ``pid`` ends within a few seconds (a zombie, killed but not yet reaped, has ended)."""
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
                return True
        except (OSError, IndexError):
            return True
        time.sleep(0.05)
    return False


def test_a_script_runs_in_its_owners_folder_and_its_files_are_there_for_the_next(sandbox):
    first = run(sandbox, "pwd; echo kept > notes.txt")
    second = run(sandbox, "import os; print(open('notes.txt').read().strip(), os.getcwd())", "python")
    folder = first["stdout"].strip()
    assert isinstance(first["duration_ms"], int) and first["duration_ms"] >= 0
    assert first == {
        "exit_code": 0, "stopped": None, "stdout": f"{folder}\n", "stderr": "", "truncated": False,
        "cleanup": "confirmed", "duration_ms": first["duration_ms"],
        "stdout_bytes": len(f"{folder}\n".encode()), "stderr_bytes": 0,
    }
    assert second["stdout"] == f"kept {folder}\n"


def test_a_script_reads_the_read_only_folders_and_cannot_change_them(sandbox, data):
    result = run(sandbox, f"wc -l < {data}/rows.txt; echo more >> {data}/rows.txt")
    assert result["stdout"] == "3\n"
    assert "Permission denied" in result["stderr"] and result["exit_code"] == 1
    assert (data / "rows.txt").read_text() == "a\nb\nc\n"


def test_a_script_reads_nothing_else_not_even_another_owners_folder(sandbox, tmp_path):
    (tmp_path / "secret.txt").write_text("key")
    mine = run(sandbox, "echo mine > mine.txt; pwd")["stdout"].strip()
    theirs = run(sandbox, f"cat {mine}/mine.txt; cat {tmp_path}/secret.txt; ls {tmp_path}", owner="bob")
    assert theirs["stdout"] == ""
    assert theirs["stderr"].count("Permission denied") == 3


def test_a_script_has_no_network_and_none_of_the_gateways_environment(sandbox, monkeypatch):
    monkeypatch.setenv("KHAI_TEST_API_KEY", "not-for-scripts")
    script = (
        "import os, socket\n"
        "print(sorted(name for name in os.environ if name.startswith('KHAI')))\n"
        "for family in (socket.AF_INET, socket.AF_INET6):\n"
        "    try:\n"
        "        socket.socket(family, socket.SOCK_STREAM)\n"
        "    except PermissionError:\n"
        "        print('refused')\n"
        "socket.socket(socket.AF_UNIX, socket.SOCK_STREAM).close()\n"
    )
    assert run(sandbox, script, "python")["stdout"] == "[]\nrefused\nrefused\n"


def test_a_script_past_its_timeout_is_stopped_with_every_process_it_started(sandbox):
    result = run(sandbox, "sleep 60 & echo $$ $!; sleep 60", timeout=1)
    pids = [int(pid) for pid in result["stdout"].split()]
    assert result["stopped"] == "timeout" and result["exit_code"] is None
    assert len(pids) == 2 and all(gone(pid) for pid in pids)
    assert result["cleanup"] == "confirmed"


def test_a_script_that_prints_too_much_is_stopped(sandbox):
    with mock.patch.object(local, "MAX_OUTPUT_BYTES", 100_000):
        result = run(sandbox, "sleep 60 & echo $! >&2; yes")
    assert result["stopped"] == "output_limit" and result["exit_code"] is None and result["truncated"]
    assert result["stdout"].startswith("y\ny\n") and "bytes left out" in result["stdout"]
    assert result["stdout_bytes"] > 100_000 and result["cleanup"] == "confirmed"
    assert gone(int(result["stderr"]))


async def script_pids(sandbox):
    for _ in range(200):
        for path in sandbox._settings.root.glob("*/*/pid"):
            if len(pids := path.read_text().split()) == 2:
                return list(map(int, pids))
        await asyncio.sleep(0.025)
    pytest.fail("Timed out waiting for script and child")


RUNNING = "sleep 60 & echo $$ $! > pid; wait"


def test_a_cancelled_call_kills_its_script(sandbox):
    async def cancel_while_running():
        call = asyncio.create_task(sandbox.run("alice", "bash", RUNNING, 30))
        pids = await script_pids(sandbox)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        return pids

    assert all(gone(pid) for pid in asyncio.run(cancel_while_running()))


def test_unknown_interpreters_and_overlong_scripts_are_refused(sandbox):
    with pytest.raises(ValidationError, match="ruby"):
        run(sandbox, "puts 1", "ruby")
    with pytest.raises(ValidationError, match="timeout"):
        run(sandbox, "never", timeout=0)
    with pytest.raises(ValidationError) as caught:
        run(sandbox, "#" * (local.MAX_SCRIPT_BYTES + 1))
    assert caught.value.code == "script_too_large"


def test_close_removes_unreadable_scratch_without_following_links(tmp_path, data):
    box = LocalSandbox(LocalSandboxSettings(root=tmp_path / "exec"))
    result = run(box, f"mkdir -p a/b && mkdir -m 000 a/b/private && ln -s '{data}' a/b/outside")
    assert result["exit_code"] == 0
    mode = data.stat().st_mode
    asyncio.run(box.close())
    assert not list((tmp_path / "exec").iterdir())
    assert data.stat().st_mode == mode and (data / "rows.txt").read_text() == "a\nb\nc\n"


def test_workflow_reaper_cannot_discard_leased_session_folders(tmp_path):
    """Upgrades may still find earlier session leases under the workflow scratch root."""
    from khai.integrations.sandbox import local as workflow

    root = tmp_path / "exec"
    session = LocalSandbox(LocalSandboxSettings(root=root))
    gateway = workflow.LocalSandbox(workflow.LocalSandboxSettings(root=root))
    try:
        assert run(session, "echo leased > note")["exit_code"] == 0
        assert gateway.reap() == 0
        assert run(session, "cat note")["stdout"] == "leased\n"
    finally:
        asyncio.run(gateway.close())
        asyncio.run(session.close())


def test_reap_preserves_live_gateways_and_unrecognized_folders(tmp_path):
    root = tmp_path / "exec"
    first, second, third = (LocalSandbox(LocalSandboxSettings(root=root)) for _ in range(3))
    try:
        run(first, "echo first > file")
        run(second, "echo second > file")
        stale = root / ("run-" + "a" * 32)
        stale.mkdir(mode=0o700)
        (stale / "owner").mkdir(mode=0)
        unrelated = root / "unrelated"
        unrelated.mkdir()
        assert third.reap() == 1
        assert not stale.exists() and unrelated.exists()
        assert run(first, "cat file")["stdout"] == "first\n"
        assert run(second, "cat file")["stdout"] == "second\n"
    finally:
        for box in (first, second, third):
            asyncio.run(box.close())
    assert list(root.iterdir()) == [unrelated]


def launch(rules, *command, cwd):
    return subprocess.run(
        [sys.executable, "-I", confine.__file__, json.dumps(rules), "--", *command],
        cwd=cwd, capture_output=True, text=True, timeout=30,
    )


def test_the_launcher_never_runs_a_command_it_could_not_narrow(tmp_path):
    broken = launch({"read": [], "write": []}, "touch", "ran", cwd=tmp_path)  # no memory_bytes
    assert broken.returncode == confine.FAILED and "was not run" in broken.stderr
    without_landlock = subprocess.run(
        [
            sys.executable, "-I", "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); import session_confine as confine; "
            "confine.landlock_abi = lambda: 0; "
            "confine.main(['confine.py', sys.argv[2], '--', 'touch', 'ran'])",
            str(Path(confine.__file__).parent),
            json.dumps({"read": ["/usr"], "write": [str(tmp_path)], "memory_bytes": 1 << 32}),
        ],
        cwd=tmp_path, capture_output=True, text=True, timeout=30,
    )
    assert without_landlock.returncode == confine.FAILED and "no Landlock" in without_landlock.stderr
    assert not (tmp_path / "ran").exists()


def test_the_launcher_limits_memory_and_keeps_its_limits_across_exec(tmp_path):
    system = ["/usr", "/bin", "/lib", "/lib64", "/proc"]
    rules = {"read": system, "write": [str(tmp_path)], "memory_bytes": 1 << 30}
    status = 'ulimit -v; while read -r l; do case $l in NoNewPrivs:*|Seccomp:*) echo "$l";; esac; done'
    result = launch(rules, "bash", "-c", f"{status} < /proc/self/status", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == [str((1 << 30) // 1024), "NoNewPrivs:", "1", "Seccomp:", "2"]


def test_a_script_changes_only_the_writable_folder_besides_its_own(tmp_path, data):
    derived = data / "derived"
    derived.mkdir()
    box = LocalSandbox(
        LocalSandboxSettings(read_only=(str(data),), writable=(str(derived),), root=tmp_path / "exec")
    )
    try:
        target = f"{derived}/copy"
        copy = f"mkdir {target} && cp {data}/rows.txt {target}/ && wc -l < {target}/rows.txt"
        made = run(box, copy, owner="a")
        refused = run(box, f"echo x > {data}/new.txt", owner="a")
        read = run(box, f"wc -l < {derived}/copy/rows.txt", owner="b")  # every owner shares the folder
    finally:
        asyncio.run(box.close())
    assert box.writable == (str(derived),)
    assert made["exit_code"] == 0 and made["stdout"] == "3\n"
    assert refused["exit_code"] == 1 and "Permission denied" in refused["stderr"]
    assert not (data / "new.txt").exists()
    assert (derived / "copy" / "rows.txt").read_text() == "a\nb\nc\n"
    assert read["stdout"] == "3\n"


def test_real_launcher_probe_and_failures():
    confine.check_launcher()
    with mock.patch.object(confine.subprocess, "run", return_value=subprocess.CompletedProcess([], 125)):
        with pytest.raises(OSError, match="probe failed"):
            confine.check_launcher()
    with mock.patch.object(confine, "landlock_abi", return_value=2):
        assert not confine.supported()


def test_process_cannot_connect_unix_sockets_read_gateway_args_or_signal_another_group(sandbox):
    script = f"""
import os, socket
for action in (
    lambda: os.kill({os.getpid()}, 0),
    lambda: open('/proc/{os.getpid()}/cmdline'),
    lambda: socket.socket(socket.AF_UNIX).connect('/tmp/unreachable'),
    lambda: os.setpgid(0, 0),
    lambda: os.setsid(),
):
    try:
        action()
    except PermissionError as error:
        print(error.errno)
"""
    result = run(sandbox, script, "python")
    assert result["exit_code"] == 0 and result["stdout"] == "13\n" * 5


@pytest.mark.parametrize("redirect", ["", ">/dev/null 2>&1"])
def test_successful_parent_exit_terminates_a_child_even_if_it_holds_a_pipe(sandbox, redirect):
    result = run(sandbox, f"sleep 60 {redirect} & echo $!; exit 7", timeout=4)
    assert result["exit_code"] == 7 and result["stopped"] is None
    assert result["cleanup"] == "confirmed" and gone(int(result["stdout"]))


def test_shutdown_joins_the_running_process_tree_before_removing_files(sandbox):
    async def shutdown():
        call = asyncio.create_task(sandbox.run("alice", "bash", RUNNING, 30))
        pids = await script_pids(sandbox)
        await sandbox.close()
        result = await call
        assert result["cleanup"] == "confirmed" and result["stopped"] == "shutdown"
        assert result["exit_code"] is None
        with pytest.raises(ProviderError, match="closing"):
            await sandbox.run("alice", "bash", "true", 5)
        return pids

    assert all(gone(pid) for pid in asyncio.run(shutdown()))
    assert not list(sandbox._settings.root.iterdir())


def test_cancellation_during_launch_preserves_process_ownership(sandbox, monkeypatch):
    spawn = asyncio.create_subprocess_exec

    async def cancel():
        starting = asyncio.Event()
        proceed = asyncio.Event()
        pids = []

        async def delayed(*args, **kwargs):
            starting.set()
            await proceed.wait()
            process = await spawn(*args, **kwargs)
            pids.append(process.pid)
            return process

        monkeypatch.setattr(asyncio, "create_subprocess_exec", delayed)
        call = asyncio.create_task(sandbox.run("alice", "bash", "echo executed > marker", 10))
        await asyncio.wait_for(starting.wait(), 5)
        call.cancel()
        await asyncio.sleep(0)
        call.cancel()  # Retain the lease through repeated cancellations during spawn.
        await asyncio.sleep(0)
        assert not call.done()
        proceed.set()
        with pytest.raises(asyncio.CancelledError):
            await call
        async with sandbox.workspace("alice") as folder:
            assert not (folder / "marker").exists()
        return pids

    pids = asyncio.run(cancel())
    assert len(pids) == 1 and gone(pids[0])


def test_missing_termination_confirmation_quarantines_the_workspace(sandbox):
    with mock.patch.object(local, "_terminate", return_value=False):
        result = run(sandbox, "echo already-ran >> count")
    assert result["cleanup"] == "uncertain"
    with pytest.raises(ProviderError) as error:
        run(sandbox, "echo already-ran >> count")
    assert error.value.code == "sandbox_quarantined"
    assert run(sandbox, "echo OK", owner="other")["stdout"] == "OK\n"
    asyncio.run(sandbox.close())
    assert LocalSandbox(sandbox._settings).reap() == 0
    assert next(sandbox._settings.root.glob("*/*/count")).read_text() == "already-ran\n"


def test_unsafe_scratch_roots_and_linked_grants_are_refused(tmp_path, data):
    root = tmp_path / "linked"
    root.symlink_to(data)
    with pytest.raises(OSError, match="private execution"):
        LocalSandbox(LocalSandboxSettings(root=root)).reap()
    root = tmp_path / "public"
    root.mkdir()
    root.chmod(0o755)
    with pytest.raises(OSError, match="private execution"):
        LocalSandbox(LocalSandboxSettings(root=root)).reap()
    folder = tmp_path / "real"
    linked = tmp_path / "linked"
    box = LocalSandbox(LocalSandboxSettings(root=folder, read_only=(str(linked),)))
    try:
        with pytest.raises(ProviderError):
            run(box, "echo never")
    finally:
        asyncio.run(box.close())


@pytest.mark.parametrize("field", [
    "memory_bytes", "cpu_seconds", "file_bytes", "max_running", "max_processes",
])
def test_invalid_resource_limits_are_rejected(field):
    with pytest.raises(ValidationError):
        LocalSandboxSettings(**{field: 0})


def test_rlimits_are_hard_and_per_process_not_claimed_as_aggregate_limits(tmp_path):
    box = LocalSandbox(LocalSandboxSettings(root=tmp_path / "exec", cpu_seconds=3, file_bytes=1024))
    try:
        script = """
import resource
print(resource.getrlimit(resource.RLIMIT_CPU))
print(resource.getrlimit(resource.RLIMIT_FSIZE))
open('big', 'wb', buffering=0).write(b'x' * 2048)
"""
        result = run(box, script, "python")
        assert result["stdout"] == "(3, 3)\n(1024, 1024)\n"
        assert run(box, "wc -c < big")["stdout"] == "1024\n"
        assert box.capabilities() == {
            "disk_quota": False, "aggregate_cpu": False, "aggregate_memory": False,
            "aggregate_processes": False, "process_tree_termination": False, "process_group_cleanup": True,
        }
    finally:
        asyncio.run(box.close())


def test_unavailable_cgroup_delegation_cannot_fall_back_to_per_process_limits(tmp_path):
    with pytest.raises(ProviderError) as caught:
        LocalSandbox(LocalSandboxSettings(cgroup_parent=tmp_path))
    assert caught.value.code == "sandbox_unavailable"
    assert not list(tmp_path.iterdir())


def test_a_configured_cgroup_enforces_aggregate_limits_and_cleans_up(tmp_path):
    parent = os.environ.get("KHAI_TEST_CGROUP_PARENT")
    if not parent:
        pytest.skip("set KHAI_TEST_CGROUP_PARENT to a delegated cgroup v2 subtree")
    settings = LocalSandboxSettings(cgroup_parent=Path(parent), max_processes=2, root=tmp_path / "exec")
    box = LocalSandbox(settings)
    try:
        assert box.capabilities()["process_tree_termination"]
        script = """
import subprocess
child = subprocess.Popen(['sleep', '60'])
try:
    subprocess.run(['true'])
except BlockingIOError:
    print(child.pid)
"""
        result = run(box, script, "python")
        assert result["exit_code"] == 0 and gone(int(result["stdout"]))
        assert result["cleanup"] == "confirmed"
    finally:
        asyncio.run(box.close())


def test_exclusive_owner_lease_and_gateway_slot_limit(tmp_path):
    box = LocalSandbox(LocalSandboxSettings(root=tmp_path / "exec", max_running=2))

    async def check():
        entered = asyncio.Queue()
        gates = {name: asyncio.Event() for name in ("a1", "a2", "b", "c")}

        async def controlled(command, owner, folder, interpreter, source, timeout):
            label = source.decode()
            await entered.put(label)
            await gates[label].wait()

        def launch(owner, label):
            return asyncio.create_task(box.run(owner, "bash", label, 10))

        with mock.patch.object(box, "_execute", controlled):
            first = launch("alice", "a1")
            assert await entered.get() == "a1"
            second, other = launch("alice", "a2"), launch("bob", "b")
            assert await entered.get() == "b"
            third = launch("charlie", "c")
            await asyncio.sleep(0.05)
            assert entered.empty()
            gates["b"].set()
            assert await entered.get() == "c"
            gates["a1"].set()
            assert await entered.get() == "a2"
            gates["c"].set()
            gates["a2"].set()
            await asyncio.gather(first, second, other, third)
        await box.close()

    asyncio.run(asyncio.wait_for(check(), 5))


def test_metadata_of_a_read_only_grant_cannot_change(sandbox, data):
    file = data / "rows.txt"
    before = file.stat()
    script = f"""
import os
for operation in (lambda: os.chmod('{file}', 0o777), lambda: os.utime('{file}')):
    try:
        operation()
    except PermissionError:
        print('denied')
"""
    assert run(sandbox, script, "python")["stdout"] == "denied\ndenied\n"
    assert file.stat().st_mode == before.st_mode and file.stat().st_mtime_ns == before.st_mtime_ns


@pytest.mark.parametrize("restrict", [False, True])
def test_supervised_remote_entrypoint_confines_child_and_stops_descendants(tmp_path, monkeypatch, restrict):
    monkeypatch.setenv("KHAI_TEST_KEY", "not-for-scripts")
    rules = {
        "read": confine.SYSTEM_READ, "write": [str(tmp_path), "/dev/null"],
        "memory_bytes": 1 << 30, "supervise": True,
    }
    source = Path(confine.__file__).read_text()
    if restrict:
        # Reproduce the SDK environment where the supervisor can signal only individual PIDs.
        source = """
import os, errno
def group_denied(*args):
    raise PermissionError(errno.EPERM, 'group signal refused')
def no_pidfd(*args):
    raise OSError(errno.ENOSYS, 'pidfd unavailable')
os.killpg = group_denied
os.pidfd_open = no_pidfd
""" + source
    command = [sys.executable, "-I", "-c", source, json.dumps(rules), "--", "bash", "-s", "--"]
    script = """
sleep 60 & echo $!
echo "$HOME" "$TMPDIR" "${KHAI_TEST_KEY-unset}"
cat /proc/1/cmdline
exit 7
"""
    result = subprocess.run(command, cwd=tmp_path, input=script, capture_output=True, text=True, timeout=10)
    assert result.returncode == 7
    child, environment = result.stdout.splitlines()
    assert environment == f"{tmp_path} {tmp_path} unset"
    assert "Permission denied" in result.stderr and gone(int(child))


def test_numeric_signal_fallback_rechecks_membership_and_confirms_cleanup():
    with (
        mock.patch.object(os, "pidfd_open", side_effect=PermissionError(errno.EPERM, "blocked")),
        mock.patch.object(os, "getpgid", return_value=999),
        mock.patch.object(os, "kill") as kill,
    ):
        assert not confine._signal_member(os.getpid(), 888)
        kill.assert_not_called()
    with (
        mock.patch.object(os, "killpg", side_effect=PermissionError),
        mock.patch.object(confine, "_kill_members", side_effect=[True, False]) as scan,
    ):
        assert confine.terminate_group(888)
        assert scan.call_count == 2


def test_supervisor_reserves_launcher_failure_when_cleanup_is_unconfirmed(tmp_path):
    rules = {
        "read": confine.SYSTEM_READ, "write": [str(tmp_path), "/dev/null"],
        "memory_bytes": 1 << 30, "supervise": True,
    }
    command = [
        sys.executable, "-I", "-c",
        "import sys; sys.path.insert(0, sys.argv[1]); import session_confine as confine; "
        "confine.terminate_group = lambda group: False; "
        "confine.main(['confine.py', sys.argv[2], '--', 'true'])",
        str(Path(confine.__file__).parent), json.dumps(rules),
    ]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, timeout=10)
    assert result.returncode == confine.FAILED


def test_process_stop_during_spawn_withholds_the_script_and_cleans_up(sandbox, monkeypatch):
    spawn = asyncio.create_subprocess_exec
    pids = []

    async def scenario():
        stop = asyncio.Event()

        async def delayed(*args, **kwargs):
            stop.set()
            process = await spawn(*args, **kwargs)
            pids.append(process.pid)
            return process

        monkeypatch.setattr(asyncio, "create_subprocess_exec", delayed)
        result = await sandbox.run_process("one", "bash", "touch forbidden", 10, None, stop)
        assert result["stopped"] == "cancelled" and result["cleanup"] == "confirmed"
        async with sandbox.workspace("one") as folder:
            assert not (folder / "forbidden").exists()

    asyncio.run(scenario())
    assert len(pids) == 1 and gone(pids[0])


def test_process_stop_kills_descendants_before_releasing_the_lease(sandbox):
    async def scenario():
        stop = asyncio.Event()
        task = asyncio.create_task(sandbox.run_process("alice", "bash", RUNNING, 30, None, stop))
        pids = await script_pids(sandbox)
        stop.set()
        result = await task
        assert result["stopped"] == "cancelled" and result["cleanup"] == "confirmed"
        assert result["exit_code"] is None
        return pids

    assert all(gone(pid) for pid in asyncio.run(scenario()))

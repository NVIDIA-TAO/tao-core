# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LocalSandbox: scripts run in place, each narrowed by confine.py first. These run real scripts
under real Landlock and seccomp limits, so they are skipped on a kernel without Landlock."""

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import pytest

from khai.core.errors import ValidationError
from khai.integrations.sandbox import confine, local
from khai.integrations.sandbox.local import LocalSandbox, LocalSandboxSettings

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
    assert first == {"exit_code": 0, "stopped": None, "stdout": f"{folder}\n", "stderr": "",
                     "truncated": False}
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


def test_a_script_that_prints_too_much_is_stopped(sandbox):
    with mock.patch.object(local, "MAX_OUTPUT_BYTES", 100_000):
        result = run(sandbox, "yes")
    assert result["stopped"] == "output_limit" and result["exit_code"] is None and result["truncated"]
    assert result["stdout"].startswith("y\ny\n") and "bytes left out" in result["stdout"]


def test_a_cancelled_call_kills_its_script(sandbox):
    async def cancel_while_running():
        call = asyncio.ensure_future(sandbox.run("alice", "bash", "echo $$ > pid; sleep 60", 30))
        folder = next((sandbox._settings.root).glob("*/*"), None)
        while folder is None or not (folder / "pid").exists() or not (folder / "pid").read_text():
            await asyncio.sleep(0.05)
            folder = next((sandbox._settings.root).glob("*/*"), None)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        return int((folder / "pid").read_text())

    pid = asyncio.run(cancel_while_running())
    assert gone(pid)


def test_unknown_interpreters_and_overlong_scripts_are_refused(sandbox):
    with pytest.raises(ValidationError, match="ruby"):
        run(sandbox, "puts 1", "ruby")
    with pytest.raises(ValidationError) as caught:
        run(sandbox, "#" * (local.MAX_SCRIPT_BYTES + 1))
    assert caught.value.code == "script_too_large"


def test_reap_deletes_what_earlier_gateways_left_and_close_what_this_one_made(tmp_path):
    root = tmp_path / "exec"
    (root / "earlier-run" / "owner").mkdir(parents=True)
    box = LocalSandbox(LocalSandboxSettings(root=root))
    run(box, "echo x > file")
    assert box.reap() == 1
    assert [path.name for path in root.iterdir()] == [box._run]
    asyncio.run(box.close())
    assert list(root.iterdir()) == []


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
            "import sys; sys.path.insert(0, sys.argv[1]); import confine; confine.landlock_abi = lambda: 0; "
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

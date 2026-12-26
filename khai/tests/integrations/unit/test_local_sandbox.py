# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LocalSandbox: scripts run in place, each narrowed by confine.py first. These run real scripts
under real Landlock and seccomp limits, so they are skipped on a kernel without Landlock."""

import asyncio
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from unittest import mock

import pytest

from khai.core.errors import ProviderError, ValidationError
from khai.core.interfaces.sandbox import MAX_READ_BYTES
from khai.integrations.sandbox import confine, local, openshell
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


# ---- what stays closed inside the folders that a script may read -------------------------------------------
def write(path, text="secret"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


@pytest.fixture
def closing(tmp_path, data):
    """Runs a script in a sandbox where these paths are closed, and gives the names of the files whose text it
    has read."""

    def run_with(*closed, read=(data,), before=None):
        """``before``: what happens after the script has been narrowed, before it reads anything."""
        settings = LocalSandboxSettings(
            read_only=tuple(map(str, read)), closed=lambda: list(map(str, closed)), root=tmp_path / "exec"
        )
        folder = tmp_path / "talk"  # how the test and the script wait for each other: it may write there
        folder.mkdir(exist_ok=True)
        box = LocalSandbox(replace(settings, writable=(str(folder),)))
        script = (
            f"touch {folder}/started; while [ ! -e {folder}/go ]; do sleep 0.02; done; "
            f"find {data} -type f -o -type l | sort | while read -r file; do "
            'cat "$file" > /dev/null 2>&1 && echo "${file##*/}"; done'
        )

        async def scenario():
            call = asyncio.ensure_future(box.run("alice", "bash", script, 30))
            while not (folder / "started").exists() and not call.done():
                await asyncio.sleep(0.02)
            if before is not None:
                before()
            (folder / "go").touch()
            result = await call
            await box.close()
            return result

        result = asyncio.run(scenario())
        for name in ("started", "go"):
            (folder / name).unlink()
        assert result["exit_code"] in (0, 1) and result["stderr"] == "", result
        return result["stdout"].split()

    return run_with


def test_a_script_reads_everything_but_what_is_closed(data, closing):
    """The usual layout of a user's data: the test set lies beside the sets that agents may look at."""
    for name in ("pas/train/train.json", "pas/test/test.json", "pas/test/images/1.jpg", "pas/about.md"):
        write(data / name)
    everything = ["about.md", "1.jpg", "test.json", "train.json", "rows.txt"]
    assert closing() == everything
    assert closing(data / "pas" / "test") == ["about.md", "train.json", "rows.txt"]
    assert closing(data / "pas" / "test" / "test.json") == ["about.md", "1.jpg", "train.json", "rows.txt"]
    both = data / "pas" / "test", data / "pas" / "train"
    assert closing(*both) == ["about.md", "rows.txt"]
    assert closing(both[0], both[0] / "images") == ["about.md", "train.json", "rows.txt"]
    assert closing(data) == closing(data.parent) == []


def test_what_is_closed_stays_closed_whatever_it_is_called(tmp_path, data, closing):
    """The one who closes a folder may name it by a link, and a script may take a link to it."""
    write(data / "sets" / "test" / "test.json")
    (data / "newest").symlink_to(data / "sets" / "test")
    (data / "short.json").symlink_to("sets/test/test.json")
    assert closing() == ["rows.txt", "test.json", "short.json"]
    assert closing(data / "newest") == ["rows.txt"]
    assert closing(data / "sets" / ".." / "newest") == ["rows.txt"]


def test_closing_a_folder_opens_nothing_outside_what_a_script_may_read(tmp_path, data, closing):
    """Beside a closed folder every other file is opened by itself. A link that leads out is not."""
    write(data / "test" / "test.json")
    write(tmp_path / "outside" / "key.txt")
    (data / "link").symlink_to(tmp_path / "outside")
    (data / "key").symlink_to(tmp_path / "outside" / "key.txt")
    assert closing(data / "test") == ["rows.txt"]


def test_what_is_closed_before_it_exists_is_closed_when_it_does(data, closing):
    """A script may still run when the step starts that scores the test set."""
    write(data / "plan" / "steps" / "train" / "log.txt")
    score = data / "plan" / "steps" / "best-on-test"
    read = closing(score, before=lambda: write(score / "result.json"))
    assert read == ["log.txt", "rows.txt"]


def test_closed_folders_elsewhere_change_nothing(tmp_path, data, closing):
    """Not even one whose name begins like that of an open one, or the other way round."""
    write(tmp_path / "other" / "test.json")
    write(data / "test-2" / "test-2.json")
    elsewhere = tmp_path / "other", "/no/such/folder", tmp_path / "datasets-2", data / "test"
    assert closing(*elsewhere) == ["rows.txt", "test-2.json"]


def test_a_script_may_list_what_is_closed(tmp_path, data):
    """An agent sees that the folder is there. It could not look around beside it otherwise."""
    write(data / "test" / "test.json")
    box = LocalSandbox(
        LocalSandboxSettings(
            read_only=(str(data),), closed=lambda: [str(data / "test")], root=tmp_path / "exec"
        )
    )
    result = run(box, f"ls {data} {data}/test; cat {data}/test/test.json")
    asyncio.run(box.close())
    assert result["stdout"].split() == [f"{data}:", "rows.txt", "test", f"{data}/test:", "test.json"]
    assert result["stderr"] == f"cat: {data}/test/test.json: Permission denied\n"


def test_no_script_runs_when_nobody_can_say_what_is_closed(tmp_path):
    def unknown():
        raise ProviderError("database_locked", "The plans cannot be read now")

    box = LocalSandbox(LocalSandboxSettings(closed=unknown, root=tmp_path / "exec"))
    with pytest.raises(ProviderError, match="cannot be read now"):
        run(box, "echo ran")


# ---- the limits of a script --------------------------------------------------------------------------------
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


@pytest.mark.parametrize("script", [
    "sleep 60 & echo $$ $!; sleep 60",
    "setsid sleep 60 & echo $$ $!; sleep 60",
    "echo $$ $PPID; kill -STOP $PPID; sleep 60",
], ids=["in its group", "in a session of its own", "with a launcher that does not answer"])
def test_a_script_past_its_timeout_is_stopped_with_every_process_it_started(sandbox, script):
    started = time.monotonic()
    result = run(sandbox, script, timeout=1)
    pids = [int(pid) for pid in result["stdout"].split()]
    assert result["stopped"] == "timeout" and result["exit_code"] is None
    assert len(pids) == 2 and all(gone(pid) for pid in pids)
    assert time.monotonic() - started < 10


def test_a_script_that_prints_too_much_is_stopped(sandbox):
    with mock.patch.object(local, "MAX_OUTPUT_BYTES", 100_000):
        result = run(sandbox, "yes")
    assert result["stopped"] == "output_limit" and result["exit_code"] is None and result["truncated"]
    assert result["stdout"].startswith("y\ny\n") and "bytes left out" in result["stdout"]


def test_a_cancelled_call_kills_its_script(sandbox):
    async def cancel_while_running():
        script = "setsid sleep 60 & echo $$ $! > pids; sleep 60"
        call = asyncio.ensure_future(sandbox.run("alice", "bash", script, 30))
        folder = next((sandbox._settings.root).glob("*/*"), None)
        while folder is None or not (folder / "pids").exists() or not (folder / "pids").read_text():
            await asyncio.sleep(0.05)
            folder = next((sandbox._settings.root).glob("*/*"), None)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        return [int(pid) for pid in (folder / "pids").read_text().split()]

    pids = asyncio.run(cancel_while_running())
    assert len(pids) == 2 and all(gone(pid) for pid in pids)


def test_closing_the_sandbox_stops_the_scripts_that_run(sandbox):
    async def close_while_running():
        script = "setsid sleep 60 & echo $$ $! > pids; sleep 60"
        call = asyncio.ensure_future(sandbox.run("alice", "bash", script, 30))
        while not (written := [file for file in sandbox._settings.root.glob("*/*/pids") if file.read_text()]):
            await asyncio.sleep(0.05)
        pids = [int(pid) for pid in written[0].read_text().split()]
        await sandbox.close()
        return pids, (await call)["exit_code"]

    started = time.monotonic()
    pids, code = asyncio.run(close_while_running())
    assert code == 137 and time.monotonic() - started < 20
    assert len(pids) == 2 and all(gone(pid) for pid in pids)
    assert list(sandbox._settings.root.iterdir()) == []


def test_unknown_interpreters_and_overlong_scripts_are_refused(sandbox):
    with pytest.raises(ValidationError, match="ruby"):
        run(sandbox, "puts 1", "ruby")
    with pytest.raises(ValidationError) as caught:
        run(sandbox, "#" * (openshell.MAX_SCRIPT_BYTES + 1))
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


# ---- a sandbox for one piece of work, and the files that come out of it ------------------------------------
@pytest.fixture
def inputs(tmp_path):
    folder = tmp_path / "step" / "inputs"
    write(folder / "gaps.json", "[3]")
    return folder


@pytest.fixture
def private(sandbox, inputs):
    box = sandbox.private([str(inputs)])
    yield box
    asyncio.run(box.close())


def read(sandbox, path, offset=0, size=MAX_READ_BYTES, owner="alice"):
    return asyncio.run(sandbox.read(owner, path, offset, size))


def test_a_private_sandbox_reads_only_the_folders_it_was_made_for(tmp_path, data, inputs):
    derived = data / "derived"
    derived.mkdir()
    settings = LocalSandboxSettings(
        read_only=(str(data),), writable=(str(derived),), closed=lambda: [str(inputs / "later")],
        root=tmp_path / "not" / "there yet",
    )
    shared = LocalSandbox(settings)
    box = shared.private([str(inputs)])
    write(inputs / "later" / "score.json", "0.9")
    script = f"cat {inputs}/gaps.json; cat {data}/rows.txt {inputs}/later/score.json; echo x > {derived}/new"
    result = run(box, script)
    assert result["stdout"] == "[3]" and result["stderr"].count("Permission denied") == 3
    assert box.writable == ()

    run(shared, "echo kept > notes.txt")
    asyncio.run(box.close())
    assert run(shared, "cat notes.txt")["stdout"] == "kept\n"  # the others go on
    assert len(list((settings.root / shared._run).iterdir())) == 1
    asyncio.run(shared.close())
    assert list(settings.root.iterdir()) == []


def test_a_private_sandbox_can_be_made_for_one_file_of_a_folder(tmp_path, data):
    """The one that a step names: the others beside it are not for its scripts."""
    model, other = write(data / "models" / "start.bin", "weights"), write(data / "models" / "other.bin", "no")
    closed = []
    settings = LocalSandboxSettings(closed=lambda: closed, root=tmp_path / "exec")
    box = LocalSandbox(settings).private([str(model)])
    result = run(box, f"cat {model} {other}")
    assert result["stdout"] == "weights" and result["stderr"].count("Permission denied") == 1
    closed.append(str(model.parent))
    result = run(box, f"cat {model}")
    assert result["stdout"] == "" and "Permission denied" in result["stderr"]
    asyncio.run(box.close())


def test_a_starting_gateway_deletes_the_private_sandboxes_of_the_one_before(tmp_path):
    settings = LocalSandboxSettings(root=tmp_path / "exec")
    before, now = LocalSandbox(settings), LocalSandbox(settings)
    left, mine = before.private([]), now.private([])
    run(left, "echo x > file")
    run(mine, "echo y > file")
    assert now.reap() == 1
    assert run(mine, "cat file")["stdout"] == "y\n"
    assert [path.name for path in settings.root.iterdir()] == [now._run]
    asyncio.run(now.close())


def test_a_private_sandbox_waits_for_no_script_of_the_gateway(sandbox, private):
    """Its user may have an event loop of its own, so nothing that waits is shared."""

    async def scenario():
        long = [asyncio.ensure_future(sandbox.run("alice", "bash", "sleep 60", 90)) for _ in range(6)]
        while len(sandbox._launchers) < local.MAX_RUNNING:
            await asyncio.sleep(0.02)
        result = await asyncio.to_thread(run, private, "echo mine")
        for call in long:
            call.cancel()
        await asyncio.gather(*long, return_exceptions=True)
        return result

    assert asyncio.run(scenario())["stdout"] == "mine\n"


def test_a_file_that_a_script_has_written_is_read_in_parts(private):
    run(private, "open('rows.bin', 'wb').write(bytes(range(256)) * 40)", "python")
    whole = bytes(range(256)) * 40
    assert read(private, "rows.bin") == whole
    assert read(private, "rows.bin", 250, 10) == whole[250:260]
    assert read(private, "rows.bin", len(whole) - 3, 10) == whole[-3:]
    assert read(private, "rows.bin", len(whole)) == b""


def test_only_what_a_script_can_read_comes_out(private, inputs, tmp_path):
    """A script could leave a link to a file of the gateway in the place of its answer."""
    key = write(tmp_path / "key.txt")
    os.mkfifo(inputs / "pipe")
    run(private, f"ln -s {key} answer.json; ln -s {inputs}/gaps.json input.json; mkdir folder")
    assert read(private, "input.json") == read(private, str(inputs / "gaps.json")) == b"[3]"
    for path, why in (
        ("answer.json", "Permission denied"),
        (str(key), "Permission denied"),
        ("no.json", "No such file or directory"),
        ("folder", "It is not a file"),
        (str(inputs / "pipe"), "It is not a file"),
    ):
        with pytest.raises(ValidationError) as refused:
            read(private, path)
        assert refused.value.code == "file_unreadable"
        assert refused.value.info.message == f"{path} cannot be read: {why}"


def test_a_part_that_is_too_large_is_refused(private):
    with pytest.raises(ValidationError) as refused:
        read(private, "rows.bin", 0, MAX_READ_BYTES + 1)
    assert refused.value.code == "invalid_read"


def launch(rules, *command, cwd):
    return subprocess.run(
        [sys.executable, "-I", confine.__file__, json.dumps(rules), "--", *command],
        cwd=cwd, capture_output=True, text=True, timeout=30,
    )


def test_the_launcher_never_runs_a_command_it_could_not_narrow(tmp_path):
    rules = {"read": ["/usr"], "closed": [], "write": [str(tmp_path)], "memory_bytes": 1 << 32}
    for missing in rules:
        broken = launch(
            {name: rule for name, rule in rules.items() if name != missing}, "touch", "ran", cwd=tmp_path
        )
        assert broken.returncode == confine.FAILED and "was not run" in broken.stderr, missing
    without_landlock = subprocess.run(
        [
            sys.executable, "-I", "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); import confine; confine.landlock_abi = lambda: 0; "
            "confine.main(['confine.py', sys.argv[2], '--', 'touch', 'ran'])",
            str(Path(confine.__file__).parent),
            json.dumps(rules),
        ],
        cwd=tmp_path, capture_output=True, text=True, timeout=30,
    )
    assert without_landlock.returncode == confine.FAILED and "no Landlock" in without_landlock.stderr
    assert not (tmp_path / "ran").exists()


SYSTEM = {"read": ["/usr", "/bin", "/lib", "/lib64", "/proc", "/etc"], "closed": [], "memory_bytes": None}


@pytest.mark.parametrize("leaves", [
    "sleep 300 & echo $! > left",  # it holds the output of the script open
    "sleep 300 > /dev/null 2>&1 & echo $! > left",
    "setsid bash -c 'echo $$ > left; exec sleep 300' > /dev/null 2>&1 &",
    "setsid bash -c 'sleep 300 & echo $! > left; wait' > /dev/null 2>&1 &",
], ids=["with the output", "without the output", "in its own session", "the child of another"])
def test_what_a_script_leaves_running_ends_with_it(tmp_path, leaves):
    """Nobody would count the time of a program in the background, and it may use a GPU."""
    script = f"{leaves}\nuntil [ -s left ]; do sleep 0.05; done; exit 3"
    rules = {**SYSTEM, "write": [str(tmp_path), "/dev/null"]}
    started = time.monotonic()
    ran = launch(rules, "bash", "-c", script, cwd=tmp_path)
    assert (ran.returncode, ran.stderr) == (3, "") and time.monotonic() - started < 20
    assert gone(int((tmp_path / "left").read_text()))


def test_a_launcher_that_is_asked_to_end_ends_all_that_its_command_has_started(tmp_path):
    script = "setsid sleep 300 & echo $$ $! > pids; wait"
    rules = {**SYSTEM, "write": [str(tmp_path), "/dev/null"]}
    launcher = subprocess.Popen(
        [sys.executable, "-I", confine.__file__, json.dumps(rules), "--", "bash", "-c", script], cwd=tmp_path
    )
    pids = tmp_path / "pids"
    deadline = time.monotonic() + 10
    while not (pids.is_file() and pids.read_text().endswith("\n")):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    launcher.terminate()
    assert launcher.wait(10) == 137
    assert all(gone(int(pid)) for pid in pids.read_text().split())


@pytest.mark.parametrize(("command", "code"), [
    (("true",), 0),
    (("bash", "-c", "exit 7"), 7),
    (("bash", "-c", "kill -KILL $$"), 137),
    (("bash", "-c", "(true &); sleep 0.5; exit 7"), 7),  # the launcher sees the end of another one first
    (("nothing-of-this-name",), confine.FAILED),
])
def test_the_launcher_ends_as_its_command_does(tmp_path, command, code):
    ran = launch({**SYSTEM, "write": [str(tmp_path)]}, *command, cwd=tmp_path)
    assert ran.returncode == code
    assert ("nothing-of-this-name could not start" in ran.stderr) == (code == confine.FAILED)


def test_the_launcher_limits_memory_and_keeps_its_limits_across_exec(tmp_path):
    system = ["/usr", "/bin", "/lib", "/lib64", "/proc"]
    rules = {"read": system, "closed": [], "write": [str(tmp_path)], "memory_bytes": 1 << 30}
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

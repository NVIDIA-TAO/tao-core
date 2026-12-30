# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stand-ins for the client of the OpenShell SDK. No OpenShell gateway is asked: ``FakeClient`` gives the
replies of a test, ``ThisMachine`` runs the commands on this machine, under the launcher's real limits, and
``OpenShellHere`` is a whole gateway of that kind, with the sandboxes that its clients made. A sandbox's spec
is made of the real SDK's types."""

import contextlib
import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from khai.integrations.sandbox import confine, openshell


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

    def health(self):
        return SimpleNamespace(status=1)  # SERVICE_STATUS_HEALTHY

    def close(self):
        self.closed = True


class ThisMachine(FakeClient):
    """Runs each command here instead of in a sandbox, as OpenShell does it: in a process group of its own,
    and without stopping it when nobody waits for it any more."""

    def __init__(self):
        super().__init__()
        self.processes = []

    def exec_stream(self, name, argv, *, workspace, stdin, timeout_seconds, no_login_shell, workdir, env):
        self.runs.append(SimpleNamespace(name=name, argv=list(argv), stdin=stdin))
        process = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=workdir,
            env={**os.environ, **env},
            start_new_session=True,
        )
        process.sandbox = name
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

    def end(self):
        for process in self.processes:
            self.stop(process)
            process.wait()

    @staticmethod
    def stop(process):
        """End a command with all that it has started, as the end of its sandbox does."""
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)


class OpenShellHere(ThisMachine):
    """One OpenShell gateway for all clients: it has the sandboxes that were made and are not deleted yet. A
    test can let it answer nothing (``down``), take its time to delete (``slow``), or put in it what somebody
    else has made (``add``)."""

    def __init__(self):
        super().__init__()
        self.sandboxes, self.specs = {}, {}  # by name: the labels of those that are there, and all specs
        self.down = None
        self.slow = False
        self.asked = 0

    def add(self, name, **labels):
        self.sandboxes[name] = {"app": "khai-exec", **labels}

    def of(self, label, value):
        return [name for name, labels in self.sandboxes.items() if labels.get(label) == value]

    def _answer(self):
        self.asked += 1
        if self.down is not None:
            raise self.down

    def create(self, *, workspace, name, labels, spec):
        self._answer()
        super().create(workspace=workspace, name=name, labels=labels, spec=spec)
        self.sandboxes[name], self.specs[name] = dict(labels), spec

    def exec_stream(self, name, argv, **options):
        self._answer()
        if name not in self.sandboxes:
            raise RuntimeError("sandbox not found")
        return super().exec_stream(name, argv, **options)

    def delete(self, name, *, workspace, allow_missing):
        self._answer()
        super().delete(name, workspace=workspace, allow_missing=allow_missing)
        if self.slow:
            return
        self.sandboxes.pop(name, None)
        for process in self.processes:
            if process.sandbox == name:
                self.stop(process)

    def list_all(self, *, workspace, label_selector):
        self._answer()
        self.listed = [
            SimpleNamespace(name=name, labels=labels) for name, labels in list(self.sandboxes.items())
        ]
        return super().list_all(workspace=workspace, label_selector=label_selector)


def sandboxes_here(folder, monkeypatch):
    """Let scripts run on this machine: ``folder`` takes the place of a sandbox's own working folder. Without
    Landlock the test is skipped."""
    if not confine.supported():
        pytest.skip("no Landlock: a script cannot be narrowed")
    folder.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(openshell, "WORKDIR", str(folder))
    # A sandbox has only what is mounted into it; this machine's /tmp holds the test's own folders.
    monkeypatch.setattr(openshell, "READ_WRITE", ("/dev/null", "/dev/shm"))
    monkeypatch.setattr(openshell, "SYSTEM_READ_ONLY", (*openshell.SYSTEM_READ_ONLY, "/lib64"))


def command(run):
    """A script's own command, behind the launcher that starts it."""
    return run.argv[run.argv.index("--") + 1 :]


def rules(run):
    """What the launcher of a script was told to open and close."""
    return json.loads(run.argv[run.argv.index("--") - 1])


def eventually(predicate, seconds=5.0):
    deadline = time.monotonic() + seconds
    while not predicate():
        assert time.monotonic() < deadline, "timed out waiting"
        time.sleep(0.01)


def ended(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return True

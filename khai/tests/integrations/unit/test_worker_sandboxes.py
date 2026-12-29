# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The sandboxes in which a worker runs the scripts of agents: from the first request to the proof that
nothing is left. An OpenShell gateway of the tests makes them, and runs their scripts on this machine under
the launcher's real limits."""

import asyncio
import ctypes
import json
import logging
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
from openshell_support import OpenShellHere, ended, eventually, rules, sandboxes_here

from khai.core.contracts.compute_projects import ProjectKey, ProjectSpec, project_handle
from khai.core.contracts.jobs import BindMount, ContainerSpec, ResourceRequirements
from khai.core.contracts.sandboxes import CodeRun, FilePart
from khai.core.contracts.scope import AccessScope
from khai.core.errors import KhaiError, ProviderError
from khai.integrations.compute.workers import sandboxes as module
from khai.integrations.compute.workers.sandboxes import WorkerSandboxes, unavailable
from khai.integrations.sandbox import openshell

pytest.importorskip("openshell")  # each sandbox's spec is made of the types of the SDK

IMAGE = "cv@sha256:" + "a" * 64


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    sandboxes_here(tmp_path / "sandbox", monkeypatch)
    monkeypatch.setattr(module, "PAUSE_SECONDS", 0.01)
    monkeypatch.setattr(module, "MAX_PAUSE_SECONDS", 0.05)
    monkeypatch.setattr(module, "COUNT_GPUS", "")  # there is no GPU in a test: its own tests are at the end
    gateway = OpenShellHere()
    yield gateway
    gateway.end()


def project(name="step", *, gpus=(), user=None, mounts=(), **resources):
    container = ContainerSpec(
        image=IMAGE,
        argv=("sleep", "infinity"),
        mounts=tuple(BindMount(source=str(path), target=str(path)) for path in mounts),
        resources=ResourceRequirements(gpu_devices=gpus, **resources),
        docker_options={} if user is None else {"user": user},
    )
    key = ProjectKey(
        scope=AccessScope(user_id="user", workspace_id="workspace"),
        target_id="target",
        plan_id="plan",
        project_id=name,
    )
    return ProjectSpec(key=key, container=container)


async def until(ask, seconds=10):
    deadline = time.monotonic() + seconds
    while not (answer := ask()):
        assert time.monotonic() < deadline, "timed out waiting"
        await asyncio.sleep(0.01)
    return answer


class Worker:
    """The sandboxes of one worker service, and what the host asks of them."""

    def __init__(self, folder, gateway):
        self.sandboxes = WorkerSandboxes(folder, lambda: gateway)

    async def open(self, spec):
        handle = project_handle(spec)
        await until(lambda: self.sandboxes.open(handle, spec.container))
        return handle

    async def run(self, handle, script, interpreter="bash", run_id="1", seconds=30, closed=()):
        code = CodeRun(
            run_id=run_id, interpreter=interpreter, script=script, timeout_seconds=seconds, closed=closed
        )
        result = self.sandboxes.run(handle, code)
        while not result.ended:
            await asyncio.sleep(0.01)
            result = self.sandboxes.result(handle, run_id)
        return result

    async def gone(self, handle):
        await until(lambda: self.sandboxes.gone(handle))


def play(folder, gateway, scenario):
    """Run ``scenario(worker)``, and end the worker."""

    async def whole():
        worker = Worker(folder, gateway)
        try:
            return await scenario(worker)
        finally:
            await worker.sandboxes.close()

    return asyncio.run(whole())


def refused(call, *arguments):
    with pytest.raises(KhaiError) as caught:
        call(*arguments)
    return caught.value.code


# ---- scripts -----------------------------------------------------------------------------------------------
def test_an_agents_scripts_run_in_the_sandbox_of_its_project(tmp_path, gateway):
    data = tmp_path / "data"
    data.mkdir()
    (data / "rows.json").write_text("the rows")

    async def scenario(worker):
        handle = await worker.open(project(mounts=[data]))
        shown = await worker.run(handle, f"cat {data}/rows.json; echo mine > note; echo x > {data}/more")
        kept = await worker.run(handle, "print(open('note').read(), end='')", "python", run_id="2")
        return shown, kept

    shown, kept = play(tmp_path, gateway, scenario)
    assert (shown.exit_code, shown.stopped, shown.stdout) == (1, None, "the rows")
    assert "Permission denied" in shown.stderr  # all of the Project's files are only to read
    assert (kept.exit_code, kept.stdout) == (0, "mine\n") and 0 < kept.seconds < 30
    assert len(gateway.created) == 1 and gateway.sandboxes == {}


def test_a_script_that_is_sent_again_runs_once(tmp_path, gateway):
    """The host sends it again when it did not hear the answer."""

    async def scenario(worker):
        handle = await worker.open(project())
        await worker.run(handle, "echo x >> count; cat count")
        again = await worker.run(handle, "echo x >> count; cat count")
        code = CodeRun(run_id="1", interpreter="bash", script="something else", timeout_seconds=30)
        return again, refused(worker.sandboxes.run, handle, code)

    again, other = play(tmp_path, gateway, scenario)
    assert again.stdout == "x\n" and other == "code_run_conflict"


def test_a_running_script_says_only_how_long_it_has_been_running(tmp_path, gateway):
    async def scenario(worker):
        handle = await worker.open(project())
        code = CodeRun(run_id="1", interpreter="bash", script="echo first; sleep 60", timeout_seconds=1)
        begun = worker.sandboxes.run(handle, code)
        await asyncio.sleep(0.2)
        running = worker.sandboxes.result(handle, "1")
        ended = await until(lambda: (r := worker.sandboxes.result(handle, "1")).ended and r)
        return begun, running, ended

    begun, running, last = play(tmp_path, gateway, scenario)
    assert (begun.ended, running.ended, running.stdout) == (False, False, "")
    assert begun.seconds < running.seconds < last.seconds
    assert (last.exit_code, last.stopped) == (124, "timeout") and last.seconds >= 1


def test_what_is_closed_to_a_script_is_closed_to_it_and_to_a_part_of_a_file(tmp_path, gateway):
    data = tmp_path / "data"
    data.mkdir()
    (data / "test.json").write_text("0123456789")

    async def scenario(worker):
        handle = await worker.open(project(mounts=[data]))
        closed = (str(data / "test.json"),)
        script = await worker.run(handle, f"cat {data}/test.json", closed=closed)
        part = await worker.sandboxes.read(handle, FilePart(path=f"{data}/test.json", offset=2, size=3))
        with pytest.raises(KhaiError) as caught:
            await worker.sandboxes.read(
                handle, FilePart(path=f"{data}/test.json", offset=0, size=3, closed=closed)
            )
        return script, part, caught.value.code

    script, part, code = play(tmp_path, gateway, scenario)
    assert script.exit_code == 1 and "Permission denied" in script.stderr
    assert part == b"234" and code == "file_unreadable"


def test_a_file_that_takes_too_long_to_read_is_given_up(tmp_path, gateway, monkeypatch):
    """The host waits 30 seconds for the answer to a command."""
    monkeypatch.setattr(module, "READ_SECONDS", 0.2)

    async def scenario(worker):
        handle = await worker.open(project())
        monkeypatch.setattr(openshell, "READ_FILE", "\nimport time\ntime.sleep(30)")
        with pytest.raises(KhaiError) as caught:
            await worker.sandboxes.read(handle, FilePart(path="rows", offset=0, size=1))
        return caught.value

    error = play(tmp_path, gateway, scenario)
    assert error.code == "sandbox_failed" and "within 0 seconds" in error.message


def test_a_script_that_could_not_run_says_why_whenever_it_is_asked_about(tmp_path, gateway):
    async def scenario(worker):
        handle = await worker.open(project())
        gateway.down = RuntimeError("stream reset")
        code = CodeRun(run_id="1", interpreter="bash", script="true", timeout_seconds=30)
        worker.sandboxes.run(handle, code)
        await asyncio.sleep(0.3)
        codes = [refused(worker.sandboxes.result, handle, "1") for _ in range(2)]
        gateway.down = None
        return codes, refused(worker.sandboxes.result, handle, "2")

    codes, unknown = play(tmp_path, gateway, scenario)
    assert codes == ["sandbox_failed"] * 2 and unknown == "code_run_not_found"


# ---- the sandbox -------------------------------------------------------------------------------------------
def test_a_sandbox_has_the_image_the_files_the_gpus_and_the_user_of_its_project(tmp_path, gateway):
    from google.protobuf.json_format import MessageToDict

    spec = project(gpus=("1", "3"), user="4321:7", mounts=[tmp_path], cpu_millis=2500, memory_bytes=3 << 30)

    async def scenario(worker):
        await worker.open(spec)

    play(tmp_path / "state", gateway, scenario)
    (made,) = gateway.specs.values()
    assert made.template.image == IMAGE
    assert (made.policy.process.run_as_user, made.policy.process.run_as_group) == ("4321", "7")
    assert MessageToDict(made.template.resources) == {"limits": {"cpu": "2500m", "memory": "3072Mi"}}
    docker = MessageToDict(made.template.driver_config)["docker"]
    assert docker["cdi_devices"] == ["nvidia.com/gpu=1", "nvidia.com/gpu=3"]
    assert docker["mounts"] == [
        {"type": "bind", "source": str(tmp_path), "target": str(tmp_path), "read_only": True}
    ]
    assert len(made.policy.network_policies) == 0


def test_a_sandbox_has_limits_even_when_its_project_names_none(tmp_path, gateway, monkeypatch):
    from google.protobuf.json_format import MessageToDict

    made = []
    for cpus in (4, 64, None):
        monkeypatch.setattr(module.os, "cpu_count", lambda cpus=cpus: cpus)
        play(tmp_path, gateway, lambda worker: worker.open(project()))
        made.append(MessageToDict(list(gateway.specs.values())[-1].template.resources)["limits"])
    assert made == [{"cpu": cpus, "memory": "32Gi"} for cpus in ("4", "8", "1")]


@pytest.mark.parametrize(
    "option, user",
    [("4321:7", (4321, 7)), ("4321", (4321, 4321)), ("0:0", None), ("0", None), (None, None)],
)
def test_who_runs_the_scripts(option, user):
    """OpenShell runs nothing as root: then the worker's own account does it."""
    assert module._user(option) == user


@pytest.mark.parametrize(
    "spec, code",
    [
        (project(user="ubuntu"), "invalid_sandbox_user"),
        (project(user="1000:users"), "invalid_sandbox_user"),
        (project(gpus=("all",)), "invalid_sandbox_gpus"),
        (project(gpus=("GPU-0a1b",)), "invalid_sandbox_gpus"),
    ],
)
def test_a_project_that_no_sandbox_can_follow_is_refused_at_once(tmp_path, gateway, spec, code):
    async def scenario(worker):
        return refused(worker.sandboxes.open, project_handle(spec), spec.container)

    assert play(tmp_path, gateway, scenario) == code
    assert gateway.created == []


def test_each_project_has_a_sandbox_of_its_own(tmp_path, gateway):
    async def scenario(worker):
        first, second = [await worker.open(project(name)) for name in ("first", "second")]
        await worker.run(first, "true")
        assert refused(worker.sandboxes.result, second, "1") == "code_run_not_found"
        await worker.gone(first)
        assert (await worker.run(second, "echo still there")).stdout == "still there\n"
        return [one.labels["owner"] for one in gateway.created]

    assert len(set(play(tmp_path, gateway, scenario))) == 2


def test_a_sandbox_that_cannot_be_used_says_why_until_its_project_ends(tmp_path, gateway):
    """The first script shows it, for example when the image has no bash."""
    gateway.not_ready = RuntimeError("image has no such file: bash")

    async def scenario(worker):
        spec = project()
        handle = project_handle(spec)
        assert worker.sandboxes.open(handle, spec.container) is False
        await asyncio.sleep(0.2)
        said = []
        for _ in range(2):
            with pytest.raises(KhaiError) as caught:
                worker.sandboxes.open(handle, spec.container)
            said.append(caught.value)
        await worker.gone(handle)
        return said

    first, second = play(tmp_path, gateway, scenario)
    assert first.code == second.code == "sandbox_unavailable"
    assert "image has no such file: bash" in first.message
    assert len(gateway.created) == 1 and gateway.sandboxes == {}


def test_no_script_runs_in_a_sandbox_that_is_not_ready(tmp_path, gateway):
    """Its first script has not shown yet that it is the right one."""
    code = CodeRun(run_id="1", interpreter="bash", script="echo x > ran", timeout_seconds=30)
    part = FilePart(path="ran", offset=0, size=1)

    async def scenario(worker):
        handle = project_handle(project())
        said = [refused(worker.sandboxes.run, handle, code)]
        gateway.starting = lambda name: time.sleep(0.3)
        assert worker.sandboxes.open(handle, project().container) is False
        said += [refused(worker.sandboxes.run, handle, code), refused(worker.sandboxes.result, handle, "1")]
        with pytest.raises(KhaiError) as caught:
            await worker.sandboxes.read(handle, part)
        await worker.open(project())
        return [*said, caught.value.code]

    assert play(tmp_path, gateway, scenario) == ["sandbox_not_open"] * 4
    assert not (tmp_path / "sandbox" / "ran").exists()


def test_openshell_has_a_limited_time_to_make_a_sandbox(tmp_path, gateway, monkeypatch):
    monkeypatch.setattr(module, "OPEN_SECONDS", 0.2)
    gateway.starting = lambda name: time.sleep(1)

    async def scenario(worker):
        spec = project()
        worker.sandboxes.open(project_handle(spec), spec.container)
        await asyncio.sleep(0.4)
        with pytest.raises(KhaiError) as caught:
            worker.sandboxes.open(project_handle(spec), spec.container)
        return caught.value

    error = play(tmp_path, gateway, scenario)
    assert error.code == "sandbox_unavailable" and "OpenShell made no sandbox within" in error.message


# ---- the end of a sandbox ----------------------------------------------------------------------------------
def test_a_sandbox_is_gone_only_when_openshell_has_none_any_more(tmp_path, gateway):
    """A script in it may still use a GPU, so the next Project must not have that GPU yet."""

    async def scenario(worker):
        handle = await worker.open(project())
        code = CodeRun(run_id="1", interpreter="bash", script="echo $$ > pid; sleep 300", timeout_seconds=300)
        worker.sandboxes.run(handle, code)
        pid = tmp_path / "sandbox" / "pid"
        await until(lambda: pid.is_file() and pid.read_text().strip())
        gateway.slow = True
        assert worker.sandboxes.gone(handle) is False
        await until(lambda: len(gateway.deleted) > 2)
        eventually(lambda: ended(int(pid.read_text())))  # its script ends at once, however slow OpenShell is
        said = [
            refused(call, handle, *more)
            for call, *more in (
                (worker.sandboxes.result, "1"),
                (worker.sandboxes.run, code),
                (worker.sandboxes.open, project().container),
            )
        ]
        assert worker.sandboxes.gone(handle) is False
        worker.sandboxes.forget(handle)  # too early
        gateway.slow = False
        await worker.gone(handle)
        assert gateway.sandboxes == {}
        worker.sandboxes.forget(handle)
        return said, worker.sandboxes._projects

    said, kept = play(tmp_path, gateway, scenario)
    assert said == ["sandbox_not_open"] * 3 and kept == {}


def test_a_deletion_that_fails_is_tried_again_and_told_once(tmp_path, gateway, caplog):
    async def scenario(worker):
        handle = await worker.open(project())
        gateway.down = RuntimeError("connection refused")
        assert worker.sandboxes.gone(handle) is False
        asked = gateway.asked
        await until(lambda: gateway.asked > asked + 5)
        assert worker.sandboxes.gone(handle) is False
        gateway.down = None
        await worker.gone(handle)

    play(tmp_path, gateway, scenario)
    assert gateway.sandboxes == {}
    assert caplog.text.count("Sandboxes of agents may be left; trying again") == 1


def test_a_project_that_never_opened_a_sandbox_has_none_once_the_earlier_ones_are_gone(tmp_path, gateway):
    """Its flag is saved before the sandbox is made, and the service may have ended in between."""

    async def scenario(worker):
        handle = project_handle(project())
        assert worker.sandboxes.gone(handle) is False
        worker.sandboxes.start()
        await worker.gone(handle)

    play(tmp_path, gateway, scenario)


def test_a_new_service_deletes_what_the_one_before_has_left(tmp_path, gateway):
    """Not what belongs to the gateway or to another worker of the same machine."""

    async def killed():
        worker = Worker(tmp_path / "ours", gateway)
        handle = await worker.open(project())
        return handle, worker

    async def scenario():
        handle, before = await killed()
        (left,) = gateway.sandboxes
        gateway.add("of-the-gateway", site="0123456789abcdef", gateway="1")
        other = Worker(tmp_path / "theirs", gateway)
        await other.open(project())
        after = Worker(tmp_path / "ours", gateway)
        gateway.down = RuntimeError("OpenShell starts later than this service")
        after.sandboxes.start()
        await asyncio.sleep(0.1)
        assert after.sandboxes.gone(handle) is False
        gateway.down = None
        await after.gone(handle)
        assert left not in gateway.sandboxes and len(gateway.sandboxes) == 2
        for one in (after, other, before):
            await one.sandboxes.close()

    asyncio.run(scenario())
    assert set(gateway.sandboxes) == {"of-the-gateway"}


def test_a_new_sandbox_waits_until_those_of_the_service_before_are_gone(tmp_path, gateway):
    """They may use the same GPUs."""

    async def scenario():
        before = Worker(tmp_path, gateway)
        await before.open(project())
        gateway.slow = True
        worker = Worker(tmp_path, gateway)
        spec = project("next", gpus=("0",))
        assert worker.sandboxes.open(project_handle(spec), spec.container) is False
        await until(lambda: len(gateway.deleted) > 3)
        assert len(gateway.created) == 1
        gateway.slow = False
        await worker.open(spec)
        assert len(gateway.created) == 2
        for one in (worker, before):
            await one.sandboxes.close()

    asyncio.run(scenario())


def test_a_project_that_ends_while_its_sandbox_waits_needs_none_any_more(tmp_path, gateway):
    async def scenario():
        before = Worker(tmp_path, gateway)
        await before.open(project())
        gateway.slow = True
        worker = Worker(tmp_path, gateway)
        spec = project("next")
        assert worker.sandboxes.open(project_handle(spec), spec.container) is False
        await until(lambda: len(gateway.deleted) > 3)
        await worker.gone(project_handle(spec))
        asked = gateway.asked
        await asyncio.sleep(0.2)
        assert gateway.asked <= asked + 1  # one question may have been on its way
        gateway.slow = False
        await asyncio.sleep(0.1)
        assert len(gateway.created) == 1
        for one in (worker, before):
            await one.sandboxes.close()

    asyncio.run(scenario())


def test_a_service_that_made_no_sandbox_ends_its_connection_too(tmp_path, gateway):
    async def scenario(worker):
        worker.sandboxes.start()
        await until(lambda: gateway.asked)

    play(tmp_path, gateway, scenario)
    assert gateway.closed


def test_the_end_of_the_service_deletes_its_sandboxes(tmp_path, gateway):
    async def scenario(worker):
        for name in ("first", "second"):
            await worker.open(project(name))
        assert len(gateway.sandboxes) == 2

    play(tmp_path, gateway, scenario)
    assert gateway.sandboxes == {} and gateway.closed


def test_the_end_of_the_service_does_not_wait_forever(tmp_path, gateway, monkeypatch):
    monkeypatch.setattr(module, "CLOSE_SECONDS", 0.3)
    monkeypatch.setattr(WorkerSandboxes.settle, "__defaults__", (0.3,))

    async def scenario():
        worker = Worker(tmp_path, gateway)
        await worker.open(project())
        gateway.down = RuntimeError("connection refused")
        started = time.monotonic()
        await worker.sandboxes.close()
        return time.monotonic() - started

    assert 0.3 <= asyncio.run(scenario()) < 5
    assert len(gateway.sandboxes) == 1  # the next service deletes it


# ---- the GPUs of a sandbox ---------------------------------------------------------------------------------
class Driver:
    """The library of the NVIDIA driver, as far as the first script asks it."""

    def __init__(self, count, failed=0):
        self.count, self.failed = count, failed

    def cuInit(self, flags):
        return self.failed

    def cuDeviceGetCount(self, found):
        found._obj.value = self.count
        return 0


COUNT_GPUS = module.COUNT_GPUS


def counted(wanted):
    """What the first script of a sandbox with ``wanted`` GPUs says; None when they are there."""
    try:
        exec(f"WANTED = {wanted}{COUNT_GPUS}", {})
    except SystemExit as ended:
        return ended.code
    return None


def test_the_first_script_counts_the_gpus_of_the_sandbox(monkeypatch):
    def library(driver):
        monkeypatch.setattr(ctypes, "CDLL", lambda name: driver)

    library(Driver(2))
    assert counted(2) is None
    assert counted(1) == "it has 2 GPUs, not 1"
    library(Driver(0))
    assert counted(1) == "it has 0 GPUs, not 1"
    library(Driver(1, failed=304))
    assert counted(1) == "CUDA does not start (error 304)"

    def none(name):
        raise OSError("libcuda.so.1: cannot open shared object file")

    monkeypatch.setattr(ctypes, "CDLL", none)
    assert counted(1).startswith("the NVIDIA driver is not there (libcuda.so.1")


def test_a_sandbox_without_its_gpus_is_not_used(tmp_path, gateway, monkeypatch):
    """CUDA would take none, or one that another step uses."""
    monkeypatch.setattr(module, "COUNT_GPUS", "\nimport sys\nsys.exit(f'it has 2 GPUs, not {WANTED}')")

    async def scenario(worker):
        with pytest.raises(KhaiError) as caught:
            await worker.open(project(gpus=("1",)))
        return caught.value

    error = play(tmp_path, gateway, scenario)
    assert error.code == "sandbox_unavailable"
    assert error.message == "The sandbox cannot be used: it has 2 GPUs, not 1"


GPUS_HERE = """
import ctypes
cuda, found = ctypes.CDLL("libcuda.so.1"), ctypes.c_int()
print(0 if cuda.cuInit(0) or cuda.cuDeviceGetCount(ctypes.byref(found)) else found.value)
"""


def gpus_here(folder):
    """How many GPUs CUDA sees on this machine. A process of its own asks, with ``folder`` as its home: CUDA
    stays in a process that has started it, and makes a folder for its cache at home."""
    ask, home = [sys.executable, "-c", GPUS_HERE], {**os.environ, "HOME": str(folder)}
    asked = subprocess.run(ask, env=home, capture_output=True, text=True, timeout=60)
    return int(asked.stdout or 0)


@pytest.mark.gpu
def test_cuda_starts_under_the_limits_of_a_script(tmp_path, gateway, monkeypatch):
    """On this machine's own GPUs. It only asks how many there are, and takes no memory of them."""
    there = gpus_here(tmp_path)
    if not there:
        pytest.skip("CUDA sees no GPU here")
    monkeypatch.setattr(module, "COUNT_GPUS", COUNT_GPUS)
    count = f"WANTED = {there}{COUNT_GPUS}\nprint('all of them')"

    async def scenario(worker):
        handle = await worker.open(project(gpus=tuple(str(number) for number in range(there))))
        by_itself = await worker.run(handle, count, "python")
        started = await worker.run(handle, f"python3 - <<'END'\n{count}\nEND", run_id="2")
        return by_itself, started

    for shown in play(tmp_path, gateway, scenario):
        assert (shown.exit_code, shown.stdout) == (0, "all of them\n"), shown.stderr


# ---- whether a worker can do it at all ---------------------------------------------------------------------
NIC, GPU = {"Source": "cdi", "ID": "example.com/nic=0"}, {"Source": "cdi", "ID": "nvidia.com/gpu=0"}
NEW_DOCKER = {"ServerVersion": "29.6.2", "DiscoveredDevices": [NIC, GPU]}


@pytest.fixture
def able(monkeypatch):
    """A machine that has all that the scripts of agents need, but for what a test takes away."""
    monkeypatch.setattr(module.confine, "landlock_abi", lambda: 3)
    monkeypatch.setattr(module.openshell, "missing", lambda: None)
    monkeypatch.setattr(module.openshell, "silent", lambda: None)
    monkeypatch.setattr(module, "ANSWER_PAUSE_SECONDS", 0.01)


def why(docker=NEW_DOCKER, seconds=0.0):
    return asyncio.run(unavailable(lambda: docker, seconds))


def test_a_worker_sees_by_itself_that_it_can_run_scripts(able, caplog):
    caplog.set_level(logging.INFO, logger="khai.integrations")
    assert why() is None and caplog.messages == []


def test_why_a_worker_runs_no_scripts(able, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    missing = "no OpenShell gateway was found: NotFound: /home/someone/.config/openshell"
    monkeypatch.setattr(module.openshell, "missing", lambda: missing)
    assert why() == "no OpenShell gateway was found"  # the host hears of no folder here
    assert missing in caplog.text
    monkeypatch.setattr(module.confine, "landlock_abi", lambda: 2)
    assert why() == "its Linux is too old for OpenShell, which needs 6.2 or later"


@pytest.mark.parametrize(
    "docker, said",
    [
        ({**NEW_DOCKER, "ServerVersion": "27.5.1"}, "its Docker is too old"),
        ({**NEW_DOCKER, "ServerVersion": "dev"}, "its Docker is too old"),
        ({}, "its Docker is too old"),
        ({"ServerVersion": "28.0.4"}, None),  # it does not list its devices yet
        ({"ServerVersion": "28.2.0"}, "its Docker has no CDI devices"),
        ({**NEW_DOCKER, "DiscoveredDevices": [NIC]}, "its Docker has no CDI devices"),
    ],
)
def test_the_docker_that_scripts_with_gpus_need(able, docker, said):
    found = why(docker)
    assert found is None if said is None else found.startswith(said)


def test_a_docker_that_does_not_answer_is_told(able):
    def info():
        raise ProviderError("docker_unavailable", "Cannot connect")

    assert asyncio.run(unavailable(info)) == "its Docker does not answer"


def test_openshell_may_start_after_the_worker(able, monkeypatch):
    answers = ["OpenShell does not answer: refused"] * 3 + [None]
    monkeypatch.setattr(module.openshell, "silent", lambda: answers.pop(0))
    assert why(seconds=30) is None and answers == []


def test_a_worker_does_not_wait_for_openshell_for_ever(able, monkeypatch):
    monkeypatch.setattr(module.openshell, "silent", lambda: "OpenShell does not answer: refused at 127.0.0.1")
    assert why(seconds=0.05) == "OpenShell does not answer"


def test_a_worker_that_is_stopped_waits_no_longer_for_openshell(able, monkeypatch):
    async def scenario():
        stop = asyncio.Event()
        asyncio.get_running_loop().call_later(0.05, stop.set)
        return await asyncio.wait_for(unavailable(lambda: NEW_DOCKER, 600, stop), 10)

    monkeypatch.setattr(module, "ANSWER_PAUSE_SECONDS", 300)
    monkeypatch.setattr(module.openshell, "silent", lambda: "OpenShell does not answer: refused")
    assert asyncio.run(scenario()) == "OpenShell does not answer"


def test_the_ends_of_scripts_are_logged_without_what_they_say(tmp_path, gateway, caplog):
    caplog.set_level(logging.INFO, logger="khai.integrations")

    async def scenario(worker):
        handle = await worker.open(project())
        await worker.run(handle, "echo the-answer; exit 3")

    play(tmp_path, gateway, scenario)
    (line,) = [line for line in caplog.messages if line.startswith("Script ")]
    assert line.startswith("Script 1 of plan/step ended after ") and line.endswith("s: exit code 3")
    assert "the-answer" not in caplog.text


def test_scripts_start_under_the_launcher(tmp_path, gateway):
    play(tmp_path, gateway, lambda worker: worker.open(project(mounts=[tmp_path])))
    (first,) = gateway.runs
    assert str(tmp_path) in rules(first)["read"] and json.dumps(rules(first))
    assert SimpleNamespace(**rules(first)).memory_bytes is None

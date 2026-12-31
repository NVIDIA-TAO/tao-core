# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Agent steps whose scripts run in a sandbox on a worker: the files and the GPUs that they get, what counts
as GPU time, and what happens when the worker or the gateway goes away in the middle.

The engine, the channel to the worker and the worker's service are KHAI's own (``container_support``). The
worker's OpenShell runs the scripts on this machine, under the launcher's real limits."""

import asyncio
import os
import re
import threading
import time
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import pytest
from agent_support import Agents
from container_support import IMAGE, Bench, Machine, all_ways, benches
from openshell_support import OpenShellHere, eventually, sandboxes_here
from script_support import call
from workflow_support import FAST, RTX, lock, until

from khai.core.contracts.sandboxes import MAX_CLOSED
from khai.core.contracts.tools import ToolCall
from khai.core.errors import ConflictError
from khai.core.workflow.names import Cause, RunState, StepState, StepType
from khai.harness.tools.dispatcher import DispatchContext, ToolDispatcher
from khai.harness.tools.registry import ToolContext, ToolRegistry
from khai.harness.tools.sandbox import sandbox_bindings
from khai.harness.workflow import containers
from khai.harness.workflow.objects import bare
from khai.harness.workflow.steps import ScriptCall, StepFailed, worker_sandbox
from khai.harness.workflow.store import StepKey
from khai.harness.workflow.workers import Placement
from khai.integrations.compute.workers import sandboxes
from khai.integrations.compute.workers.sandboxes import WorkerSandboxes
from khai.integrations.sandbox import openshell

pytest.importorskip("openshell")  # each sandbox's spec is made of the types of the SDK
from google.protobuf.json_format import MessageToDict  # noqa: E402  # it comes with the SDK

WAITS = "touch begun; sleep 100"


class OpenShellOfAWorker(OpenShellHere):
    """The commands and scripts of a sandbox find what is mounted into it by the paths that it has there."""

    def exec_stream(self, name, argv, *, stdin, **options):
        paths = {one["target"]: one["source"] for one in self.docker(name).get("mounts", ())}
        if not paths:
            return super().exec_stream(name, argv, stdin=stdin, **options)
        inner_first = "|".join(re.escape(path) for path in sorted(paths, key=len, reverse=True))
        mounted = re.compile(rf"(?:{inner_first})(?![\w.-])")
        here = lambda text: mounted.sub(lambda found: paths[found[0]], text)  # noqa: E731
        return super().exec_stream(
            name, [here(one) for one in argv], stdin=here(stdin.decode()).encode(), **options
        )

    def docker(self, name):
        """What the Docker driver of OpenShell is told about a sandbox."""
        return MessageToDict(self.specs[name].template.driver_config).get("docker", {})


class AgentBench(Bench):
    """A site with workers whose agents follow ``scripts``."""

    def __init__(self, folder, *machines, scripts=(), at_once=4, **options):
        self.agents = Agents(folder, *scripts, at_once=at_once)
        self.agents.store = self.FILE_STORE(folder / self.STATE / "objects")
        super().__init__(folder, *machines, **options)

    def runners(self):
        self.agent_steps = self.agents(self.containers)
        return {**super().runners(), StepType.AGENT: self.agent_steps}

    def _close_parts(self):
        self.agent_steps.close()
        super()._close_parts()

    def step(self, **options):
        """The step ``review``, whose scripts run on a worker."""
        return self.agents.step(**{"image": IMAGE, **options})

    def waits_for(self, words, step="review"):
        """Wait until the user is told that a step waits for this."""

        def says():
            [view] = [one for one in self.engine.status("run-1")["steps"] if one["step"] == step][-1:] or [{}]
            return words in (view.get("waiting_for") or "")

        until(says, f"{step} waits for {words}")

    def nothing_is_left(self):
        """Every container and sandbox is gone, and no try has files."""
        for machine in self.machines.values():
            until(lambda docker=machine.docker: not docker.open_containers(), "the containers are closed")
            assert machine.openshell is None or machine.openshell.sandboxes == {}
        assert not list(self.jobs.glob("run-*"))


@pytest.fixture
def shell(tmp_path, monkeypatch):
    """The OpenShell of a worker. Its GPUs are only numbers: ``test_worker_sandboxes`` starts CUDA."""
    sandboxes_here(tmp_path / "sandbox", monkeypatch)
    monkeypatch.setattr(openshell, "READ_WRITE", ("/dev/null",))  # the bench may be in /dev/shm
    monkeypatch.setattr(openshell, "CUDA_WRITE", ())
    monkeypatch.setattr(sandboxes, "COUNT_GPUS", "")
    monkeypatch.setattr(sandboxes, "PAUSE_SECONDS", 0.01)
    monkeypatch.setattr(sandboxes, "MAX_PAUSE_SECONDS", 0.05)
    monkeypatch.setattr(worker_sandbox, "PAUSE_SECONDS", 0.02)
    monkeypatch.setattr(containers, "SLICE_SECONDS", 0.1)
    shell = OpenShellOfAWorker()
    shell.folder = tmp_path / "sandbox"  # where its scripts work
    yield shell
    shell.end()


@pytest.fixture
def bench(tmp_path, shell):
    """Makes a gateway whose agents follow these scripts, with one worker that has two GPUs."""
    one = lambda: Machine("w1", RTX, RTX, openshell=shell)  # noqa: E731
    with benches(tmp_path / "bench", AgentBench, one) as make:
        yield lambda *scripts, machines=(), **options: make(*machines, scripts=scripts, **options)


def intake_tool(site, name="exec_python", **arguments):
    """Dispatch without creating a plan. The real worker channel carries the script."""
    gpu = partial(worker_sandbox.run_worker_script, site.containers, IMAGE, site.store)
    bindings = sandbox_bindings(None, gpu=gpu)
    dispatcher = ToolDispatcher(ToolRegistry(bindings))
    context = DispatchContext(
        allowed_tools=tuple(tool.ref for tool in bindings), tool_timeout_seconds=30,
        tool_context=ToolContext(owner="intake"),
    )
    return dispatcher.invoke(ToolCall(call_id="one", name=name, arguments=arguments), context)


def test_intake_runs_inline_on_only_the_named_worker_without_a_plan(bench, shell):
    target = Machine("w2", RTX, RTX, shared=False, openshell=shell)
    site = bench(machines=[Machine("w1", RTX), target])
    script = 'print("GPU π")\nprint("password=secret-value")'
    result = asyncio.run(intake_tool(site, worker="w2", device=1, script=script))
    assert result.ok, result.failure
    assert result.output["stdout"] == "GPU π\npassword=[redacted]\n"
    assert (result.output["worker"], result.output["device"]) == ("w2", 1)
    assert result.output["duration_ms"] >= 0
    assert not site.docker("w1").profiles
    [profile] = target.docker.profiles.values()
    assert profile.image == IMAGE and not profile.mounts
    assert profile.resources.gpu_devices == ("1",)
    assert profile.docker_options["network_mode"] == "none"
    [name] = shell.specs
    assert shell.docker(name)["cdi_devices"] == ["nvidia.com/gpu=1"]
    site.nothing_is_left()


def test_intake_skips_busy_devices_only_when_no_device_was_requested(bench, shell):
    site = bench()
    site.docker().busy_gpus = {"0"}
    for arguments in ({"worker": "missing"}, {"worker": "w1", "device": 2}, {"worker": "w1", "device": 0}):
        result = asyncio.run(intake_tool(site, script="print('never')", **arguments))
        assert not result.ok
    assert not shell.specs
    result = asyncio.run(intake_tool(site, "exec_bash", worker="w1", script="echo hello; exit 7"))
    assert result.ok, result.failure
    assert result.output["stdout"] == "hello\n" and result.output["exit_code"] == 7
    assert result.output["device"] == 1
    site.nothing_is_left()


def test_cancelling_an_intake_script_releases_its_gpu(bench, shell):
    site = bench()

    async def cancel():
        task = asyncio.create_task(intake_tool(site, "exec_bash", worker="w1", script=WAITS))
        await asyncio.to_thread(begun, shell)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel())
    site.nothing_is_left()


def test_intake_respects_plan_bookings_and_does_not_share_the_gpu(bench, shell):
    site = bench()
    key = StepKey("plan", "train", 0, 1)
    assert site.store.book(key, "w1", [0])
    result = asyncio.run(intake_tool(site, worker="w1", script="print(2 + 2)"))
    assert result.ok and result.output["device"] == 1
    assert site.store.booked() == {"w1": {0: key}}
    site.store.release(key)
    site.nothing_is_left()


def test_a_gateway_restart_cleans_up_an_unfinished_script_before_the_next_use(bench, shell):
    site = bench()
    call = ScriptCall(StepKey("lost", "script", 0, 1), Placement("w1", (0,)), IMAGE, 60)
    left = worker_sandbox.WorkerSandbox(site.containers, call, tuple, pytest.fail)
    left.open(None)
    assert shell.sandboxes
    site.restart()
    result = asyncio.run(intake_tool(site, worker="w1", device=0, script="print(7)"))
    assert result.ok, result.failure
    assert result.output["stdout"] == "7\n"
    site.nothing_is_left()


def answers(value=3):
    """An agent that runs one script and answers."""

    def script():
        yield from call("exec_bash", script="echo ready")
        yield from call("submit_result", out=value)

    return script


def waits():
    """An agent whose script does not come to an end."""
    yield from call("exec_bash", script=WAITS, timeout_seconds=600)


def begun(shell):
    """Wait until a script that does not end runs."""
    until((shell.folder / "begun").exists, "a script runs")
    (shell.folder / "begun").unlink()


# ---- the work ----------------------------------------------------------------------------------------------
@all_ways
def test_scripts_read_the_inputs_of_the_step_on_the_worker_and_its_files_come_back(bench, shell, storage):
    def works():
        task = site.agents.model.task()
        gaps, pool = task["inputs"]["gaps"]["file"], task["inputs"]["pool"]["folder"]
        rows, count = task["inputs"]["rows"]["file"], task["skill_files"]["scripts/count.py"]
        ran = yield from call(
            "exec_bash", script=f"cat {gaps} {pool}/rows.csv {rows}; python3 {count}; echo mine > made.csv"
        )
        assert ran["stdout"] == '{"groups":["blur"]}in the pool\nchosen before\n7\n' and ran["exit_code"] == 0
        yield from call("write_output", name="made", file="made.csv")
        yield from call("submit_result", out=3)

    machine = Machine("w1", RTX, RTX, shared=not storage, openshell=shell)
    site = bench(works, machines=[machine], storage=storage)
    (site.agents.skill / "scripts").mkdir()
    (site.agents.skill / "scripts" / "count.py").write_text("print(7)")
    pool, before = site.data / "pool", site.folder / "before.csv"
    pool.mkdir()
    (pool / "rows.csv").write_text("in the pool\n")
    before.write_text("chosen before\n")
    review = site.step(
        inputs={
            "gaps": {"groups": ["blur"]},
            "pool": str(pool),
            "rows": site.agents.store.put_file(before, "test.rows"),
        },
        folders=["pool"],
        outputs={"out": {"type": "integer"}, "made": {"format": "test.rows"}},
        tools=["exec_bash", "write_output", "submit_result"],
    )
    run = site.run(lock(review))
    assert run.state is RunState.ENDED, run.detail
    made = site.outputs("review")["made"]
    assert site.agents.store.path(bare(made)).read_text() == "mine\n"

    [name] = shell.specs  # one sandbox for all of its scripts, with what the container of the step has
    [profile] = machine.docker.profiles.values()
    assert shell.specs[name].template.image == profile.image == IMAGE
    assert shell.docker(name)["cdi_devices"] == ["nvidia.com/gpu=0"]
    assert profile.resources.gpu_devices == ("0",)
    assert {one["target"] for one in shell.docker(name)["mounts"]} == {one.target for one in profile.mounts}
    assert all(one["read_only"] for one in shell.docker(name)["mounts"])
    assert [run.name for run in shell.runs] == [name] * len(shell.runs)
    site.nothing_is_left()


@all_ways
def test_what_is_closed_to_agents_is_closed_to_scripts_on_a_worker(bench, shell, storage):
    """Over object storage it never gets there."""

    def looks():
        pool = site.agents.model.task()["inputs"]["pool"]["folder"]
        ran = yield from call("exec_bash", script=f"cat {pool}/test/rows.csv; cat {pool}/rows.csv")
        assert ran["stdout"] == "to mine\n"
        why = "No such file" if storage else "Permission denied"
        assert why in ran["stderr"]
        taken = yield "write_output", {"name": "made", "file": f"{pool}/test/rows.csv"}
        assert why in taken.failure.message
        yield from call("submit_result", out=3)

    machine = Machine("w1", RTX, shared=not storage, openshell=shell)
    site = bench(looks, machines=[machine], storage=storage)
    pool = site.data / "pool"
    (pool / "test").mkdir(parents=True)
    (pool / "rows.csv").write_text("to mine\n")
    (pool / "test" / "rows.csv").write_text("the test set\n")
    # a site can have many test sets, and a script hears only of those among its files
    site.agents.closed = [str(pool / "test"), *(f"/data/{number}" for number in range(MAX_CLOSED))]
    review = site.step(
        inputs={"pool": str(pool)},
        folders=["pool"],
        outputs={"out": {"type": "integer"}, "made": {"format": "test.rows", "required": False}},
        tools=["exec_bash", "write_output", "submit_result"],
    )
    run = site.run(lock(review))
    assert run.state is RunState.ENDED, run.detail
    assert b"the test set\n" not in site.bucket.objects.values()


def test_a_big_file_comes_from_the_worker_in_parts(bench, shell):
    """A message between the gateway and a worker holds only half a megabyte of it."""
    size = 1_300_000

    def writes():
        script = f"open('big.bin', 'wb').write((b'0123456789' * {size // 10}))"
        yield from call("exec_python", script=script)
        yield from call("write_output", name="made", file="big.bin")
        yield from call("submit_result", out=3)

    site = bench(writes)
    outputs = {"out": {"type": "integer"}, "made": {"format": "test.rows"}}
    tools = ["exec_python", "write_output", "submit_result"]
    assert site.run(lock(site.step(outputs=outputs, tools=tools))).state is RunState.ENDED
    made = site.agents.store.path(bare(site.outputs("review")["made"]))
    assert made.read_bytes() == b"0123456789" * (size // 10)


def test_a_file_is_asked_for_in_parts_that_fit_in_a_message(monkeypatch):
    class Held:
        """The container of a step, as far as its files go."""

        def __init__(self, data):
            self.data, self.asked = data, []

        def read_file(self, part):
            self.asked.append((part.offset, part.size, part.closed))
            return self.data[part.offset : part.offset + part.size]

    monkeypatch.setattr(worker_sandbox, "MAX_PART_BYTES", 4)
    held, closed = Held(b"0123456789"), ("/data/test",)
    sandbox = worker_sandbox.WorkerSandbox(SimpleNamespace(of=lambda call: held), None, lambda: closed, None)

    def read(offset, size):
        held.asked.clear()
        return asyncio.run(sandbox.read("the step", "rows", offset, size)), held.asked

    assert read(1, 6) == (b"123456", [(1, 4, closed), (5, 2, closed)])
    assert read(0, 100) == (b"0123456789", [(0, 4, closed), (4, 4, closed), (8, 4, closed)])
    assert read(20, 3) == (b"", [(20, 3, closed)])


def test_what_is_wrong_with_a_script_or_a_file_goes_back_to_the_agent(bench, shell):
    def errs():
        failed = yield from call("exec_bash", script="echo gone > note; exit 3")
        assert failed["exit_code"] == 3
        too_long = yield from call("exec_bash", script="sleep 100", timeout_seconds=1)
        assert too_long["stopped"] == "timeout"
        refused = yield "exec_bash", {"script": "echo " + "\u20ac" * 100_000}
        assert "The script is too large to send to a worker" in refused.failure.message
        missing = yield "write_output", {"name": "made", "file": "nothing.csv"}
        assert "nothing.csv" in missing.failure.message
        shell.down = RuntimeError("no route")
        broken = yield "exec_bash", {"script": "true"}
        assert "was reset: RuntimeError: no route" in broken.failure.message
        shell.down = None
        fresh = yield from call("exec_bash", script="echo a new sandbox")
        assert fresh["stdout"] == "a new sandbox\n"
        yield from call("submit_result", out=3)

    site = bench(errs)
    outputs = {"out": {"type": "integer"}, "made": {"format": "test.rows", "required": False}}
    tools = ["exec_bash", "write_output", "submit_result"]
    run = site.run(lock(site.step(outputs=outputs, tools=tools)))
    assert run.state is RunState.ENDED, run.detail
    assert len(shell.specs) == 2
    site.nothing_is_left()


# ---- GPUs --------------------------------------------------------------------------------------------------
def test_only_the_time_that_scripts_run_is_gpu_time(bench, shell):
    def works():
        for _ in range(3):
            yield from call("exec_bash", script="sleep 0.5")
        yield from call("submit_result", out=3)

    def thinks():
        time.sleep(0.5)
        yield from call("submit_result", out=3)

    site = bench(works, thinks)
    site.run(lock(site.step(gpus=2)))
    [tried] = site.store.tries("run-1")
    assert tried.gpus == (0, 1) and shell.docker(*shell.specs)["cdi_devices"] == [
        "nvidia.com/gpu=0",
        "nvidia.com/gpu=1",
    ]
    assert tried.gpu_seconds == 2 * tried.program_seconds > 3 and not tried.uncertain
    told = {one.name: one.description for one in site.agents.model.asked[0].requests[0].tools}
    assert "2 GPUs, no network" in told["exec_bash"]
    site.run(lock(site.step()), run_id="run-2", number=2)
    [tried] = site.store.tries("run-2")
    assert (tried.gpus, tried.program_seconds, tried.gpu_seconds) == ((0,), 0, 0)


def test_the_gpus_of_a_step_are_its_own_until_its_sandbox_is_gone(bench, shell):
    """Also while the agent thinks, and also when another plan asks."""
    may_answer = threading.Event()

    def thinks():
        yield from call("exec_bash", script="echo ready")
        assert may_answer.wait(20)
        yield from call("submit_result", out=3)

    site = bench(thinks, answers(4), machines=[Machine("w1", RTX, openshell=shell)])
    site.create(lock(site.step()))
    with site.background():
        until(lambda: shell.runs[1:], "its script runs")
        site.create(lock(site.step()), run_id="run-2", plan_id="plan-2")
        with site.background("run-2"):
            until(
                lambda: any(
                    one.get("waiting_for") == "a free GPU" for one in site.engine.status("run-2")["steps"]
                ),
                "the other plan waits",
            )
            assert len(shell.sandboxes) == 1
            may_answer.set()
    assert site.outputs("review", run_id="run-2") == {"out": 4}


def test_a_step_waits_for_a_gpu_that_another_program_uses(bench, shell):
    site = bench(answers())
    site.docker().busy_gpus = {"0", "1"}
    site.create(lock(site.step()))
    with site.background():
        site.waits_for("its GPUs on the worker w1, which a program outside KHAI uses")
        assert not shell.specs and not site.docker().open_containers()
        site.docker().busy_gpus = set()
    assert site.outputs("review") == {"out": 3}
    assert site.agents.model.scripts == []  # the agent began once, when its sandbox was there


def test_scripts_run_only_where_a_worker_has_sandboxes(bench, shell):
    site = bench(answers(), machines=[Machine("w1", RTX, RTX)])
    site.create(lock(site.step()))
    with site.background():
        site.waits_for("a worker that can run the scripts of its agent (w1: it did not say")
        able = Machine("w2", RTX, openshell=shell)
        site.machines["w2"] = able
        able.join(site)
    [tried] = site.store.tries("run-1")
    assert (tried.worker_id, tried.state) == ("w2", StepState.SUCCEEDED)
    assert site.docker("w1").profiles == {}


# ---- what goes wrong before the agent begins ---------------------------------------------------------------
def failure(site):
    """Why the run stands still."""
    [found] = site.store.run("run-1").detail["failures"]
    return found["cause"], found["message"]


def test_a_sandbox_that_cannot_be_made_is_a_problem_of_the_worker(bench, shell):
    site = bench(answers())
    shell.not_ready = RuntimeError("no such image")
    assert site.run(lock(site.step())).state is RunState.ATTENTION
    assert failure(site) == (
        "worker_not_ready",
        "Worker w1: No sandbox could be started: RuntimeError: no such image (sandbox_unavailable)",
    )
    assert not site.agents.model.asked  # the agent never began
    site.nothing_is_left()


def test_a_worker_has_a_limited_time_to_make_a_sandbox(bench, shell, monkeypatch):
    monkeypatch.setattr(containers, "MAKE_SANDBOX_SECONDS", 0.3)
    shell.starting = lambda name: eventually(lambda: name not in shell.sandboxes, 20)
    site = bench(answers())
    started = time.monotonic()
    site.run(lock(site.step()))
    assert failure(site) == ("worker_not_ready", "The worker w1 made no sandbox within 0 s")
    assert time.monotonic() - started < 10
    site.nothing_is_left()


def test_a_worker_with_a_full_disk_opens_nothing_for_an_agent(bench, shell):
    site = bench(answers(), site={"min_free_bytes": 1e18})
    site.run(lock(site.step()))
    cause, message = failure(site)
    assert cause == "worker_not_ready" and message.startswith("The disk of the worker w1 has ")
    assert not site.docker().profiles and not shell.specs


def test_without_a_language_model_nothing_is_opened_on_the_worker(bench, shell):
    site = bench()
    site.run(lock(site.step()))
    assert failure(site) == ("agent_failed", "This KHAI has no language model for the agent of a step")
    assert not site.docker().profiles and not shell.specs


@pytest.mark.parametrize(("user", "cause"), [("4711:4712", None), ("khai", "bad_request")])
def test_a_sandbox_runs_as_the_user_of_the_sites_containers(bench, shell, user, cause):
    """OpenShell takes numbers only."""
    site = bench(answers(), site={"user": user})
    run = site.run(lock(site.step()))
    if cause:
        assert failure(site)[0] == cause and "takes the user of a sandbox as a number" in failure(site)[1]
        return
    assert run.state is RunState.ENDED, run.detail
    [spec] = shell.specs.values()
    assert (spec.policy.process.run_as_user, spec.policy.process.run_as_group) == ("4711", "4712")


@all_ways
def test_scripts_run_as_whoever_can_read_the_files_of_the_step(bench, shell, storage):
    """That is this account where the worker has the gateway's folders, and else the worker's own."""
    machine = Machine("w1", RTX, shared=not storage, openshell=shell)
    site = bench(answers(), machines=[machine], storage=storage)
    assert site.run(lock(site.step())).state is RunState.ENDED
    [profile] = machine.docker.profiles.values()
    ours = f"{os.getuid()}:{os.getgid()}"
    assert profile.docker_options.get("user") == (None if storage else ours)


def test_a_gateway_of_root_leaves_the_user_of_a_sandbox_to_the_worker(monkeypatch):
    """OpenShell runs nothing as root."""
    monkeypatch.setattr(worker_sandbox.os, "getuid", lambda: 0)
    assert worker_sandbox._own_user() is None


def test_a_step_that_has_to_wait_after_all_keeps_nothing_open(bench, shell, monkeypatch):
    """Its container was there already. Until the next attempt it holds no GPU, and no files are left."""

    def not_now(container):
        raise ConflictError("host_contact_expired", "Reconnect the host before accepting work")

    monkeypatch.setattr(containers.Container, "open_sandbox", lambda self: self._ask(not_now))
    site = bench(answers(), options=replace(FAST, poll_seconds=0.02, avoid_seconds=60))
    site.create(lock(site.step()))
    with site.background():
        site.waits_for("the worker w1 to hear from the gateway again")
        assert len(site.docker().profiles) == 1
        site.nothing_is_left()
        site.engine.stop("run-1")


def test_an_agent_whose_sandbox_is_being_made_counts_among_those_that_work(bench, shell):
    may_start = threading.Event()
    shell.starting = lambda name: may_start.wait(20)
    site = bench(answers(1), answers(1), at_once=1)
    site.create(lock(*(site.step(id=name, settings={"for": name}) for name in ("first", "second"))))
    with site.background():
        until(lambda: shell.created, "the sandbox of the first is being made")
        site.waits_for("its sandbox on the worker w1", step="first")
        site.waits_for("one of the agents that work now to end", step="second")
        may_start.set()
    assert site.states() == {"first": "succeeded", "second": "succeeded"}
    site.nothing_is_left()


# ---- a stop ------------------------------------------------------------------------------------------------
@all_ways
def test_a_stop_ends_the_script_on_the_worker(bench, shell, storage):
    site = bench(waits, machines=[Machine("w1", RTX, shared=not storage, openshell=shell)], storage=storage)
    site.create(lock(site.step()))
    with site.background() as ended:
        begun(shell)
        site.engine.stop("run-1")
    assert ended[0].state is RunState.CANCELLED and site.states() == {"review": "cancelled"}
    site.nothing_is_left()
    assert all(one.poll() is not None for one in shell.processes)


def test_a_stop_does_not_wait_until_the_sandbox_is_ready(bench, shell):
    shell.starting = lambda name: eventually(lambda: name not in shell.sandboxes, 20)
    site = bench(answers())
    site.create(lock(site.step()))
    with site.background() as ended:
        site.waits_for("its sandbox on the worker w1")
        asked = time.monotonic()
        site.engine.stop("run-1")
    assert ended[0].state is RunState.CANCELLED and time.monotonic() - asked < 10
    assert not site.agents.model.asked
    site.nothing_is_left()


def test_a_stop_counts_also_when_the_sandbox_is_lost_at_that_moment(bench, shell):
    def loses():
        yield from call("exec_bash", script="echo ready")
        [one] = site.agent_steps._tries.values()
        site.engine.stop("run-1")
        one._give_up(StepFailed(Cause.WORKER_LOST, "The worker is gone"))
        one.stop()
        yield from call("submit_result", out=3)

    site = bench(loses)
    assert site.run(lock(site.step())).state is RunState.CANCELLED
    assert site.states() == {"review": "cancelled"}


# ---- the worker goes away ----------------------------------------------------------------------------------
@pytest.mark.parametrize("killed", [False, True], ids=["stopped", "killed"])
def test_a_worker_that_starts_again_has_lost_the_sandbox_and_the_step_begins_again(
    bench, shell, killed, monkeypatch
):
    monkeypatch.setattr(WorkerSandboxes.settle, "__defaults__", (0.2,))
    site = bench(waits, answers(4))
    machine = site.machines["w1"]
    site.create(lock(site.step(attempts=2, retry_on=["worker_lost"])))
    with site.background():
        begun(shell)
        shell.down = RuntimeError("the service is dead") if killed else None  # it can delete nothing any more
        machine.stop(killed=killed)
        assert len(shell.sandboxes) == killed
        shell.down = None
        machine.start()
    first, second = site.store.tries("run-1")
    assert first.error["cause"] == "worker_lost" and "lost the sandbox of the step" in first.error["message"]
    assert first.uncertain and first.program_seconds > 0  # nobody saw the end of its script
    assert (second.state, second.outputs) == (StepState.SUCCEEDED, {"out": 4})
    assert len(shell.specs) == 2
    site.nothing_is_left()


def test_a_worker_that_does_not_come_back_ends_the_agent_at_once(bench, shell):
    site = bench(waits)
    site.create(lock(site.step()))
    with site.background() as ended:
        begun(shell)
        site.machines["w1"].stop()
    assert ended[0].state is RunState.ATTENTION
    cause, message = failure(site)
    assert cause == "worker_lost" and message.startswith("The worker w1 lost the sandbox of the step: ")


def test_an_agent_whose_time_ends_while_its_worker_is_away_has_not_failed_itself(bench, shell):
    """The time of the agent is over before the gateway has given the worker up."""

    def goes_on():
        yield from call("exec_bash", script="echo ready")
        site.machines["w1"].stop()
        yield "exec_bash", {"script": "echo nobody hears it"}

    site = bench(goes_on)
    site.run(lock(site.step(limits={"seconds": 1})))
    assert failure(site) == ("worker_lost", "The worker w1 is not connected")


def test_a_connection_that_breaks_for_a_moment_costs_nothing(bench, shell):
    def works():
        ran = yield from call("exec_bash", script="touch begun; sleep 0.5; echo done")
        assert ran["stdout"] == "done\n"
        yield from call("submit_result", out=3)

    site = bench(works)
    site.create(lock(site.step()))
    with site.background():
        begun(shell)
        site.machines["w1"].disconnect()
    assert site.outputs("review") == {"out": 3}
    assert len(shell.specs) == 1


# ---- the gateway goes away ---------------------------------------------------------------------------------
@all_ways
def test_after_a_restart_of_the_gateway_the_step_begins_again_in_a_new_sandbox(bench, shell, storage):
    """The time that its scripts ran before still counts."""

    def again():
        yield from call("exec_bash", script="sleep 0.4")
        yield from call("submit_result", out=4)

    machine = Machine("w1", RTX, shared=not storage, openshell=shell)
    site = bench(waits, again, machines=[machine], storage=storage)
    site.create(lock(site.step()))
    with site.background():
        begun(shell)
        until(lambda: site.store.tries("run-1")[0].program_seconds > 0.3, "its time is saved")
        site.restart()
        [tried] = site.store.tries("run-1")
        assert tried.state is StepState.RUNNING
        before = tried.program_seconds
    site.engine.advance("run-1")
    [tried] = site.store.tries("run-1")
    assert (tried.state, tried.outputs) == (StepState.SUCCEEDED, {"out": 4})
    assert tried.program_seconds > before + 0.4 and tried.uncertain
    assert len(shell.specs) == 2
    site.nothing_is_left()


def test_a_gateway_that_closes_while_a_sandbox_is_made_leaves_nothing_behind(bench, shell):
    may_start = threading.Event()
    shell.starting = lambda name: may_start.wait(20)
    site = bench(answers(5), options=replace(FAST, poll_seconds=0.02, avoid_seconds=30))
    site.create(lock(site.step()))
    with site.background():
        site.waits_for("its sandbox on the worker w1")
        site.restart()
    [name] = shell.sandboxes  # the worker still makes it, for nobody
    may_start.set()
    started = time.monotonic()
    site.engine.advance("run-1")
    assert site.outputs("review") == {"out": 5}
    assert time.monotonic() - started < 15  # it does not wait for the GPU that its own container has
    assert len(shell.specs) == 2 and name not in shell.sandboxes
    site.nothing_is_left()


@pytest.mark.parametrize("error", [None, RuntimeError("no such image")], ids=["ready", "failed"])
def test_a_sandbox_that_comes_too_late_for_its_gateway_is_let_go(bench, shell, error):
    """Neither that nor its failure ends the step: the next gateway begins it again."""
    may_start = threading.Event()
    shell.starting = lambda name: may_start.wait(20)
    site = bench(answers(5))
    site.create(lock(site.step()))
    with site.background():
        site.waits_for("its sandbox on the worker w1")
        site.agent_steps.close()
        shell.not_ready = error
        may_start.set()
        until(lambda: not list(site.jobs.glob("run-*")), "its files are deleted, after everything else")
        site.nothing_is_left()
        time.sleep(0.3)  # a wrong end would be saved by now
        [tried] = site.store.tries("run-1")
        assert tried.state is StepState.RUNNING
        site.restart()
    shell.not_ready = None
    site.engine.advance("run-1")
    assert site.outputs("review") == {"out": 5} and len(shell.specs) == 2


def test_a_stop_after_a_restart_closes_what_the_step_had_open(bench, shell):
    site = bench(waits)
    site.create(lock(site.step()))
    with site.background():
        begun(shell)
        site.restart()
    site.engine.stop("run-1")
    assert site.engine.advance("run-1").state is RunState.CANCELLED
    site.nothing_is_left()

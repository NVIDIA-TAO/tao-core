# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``agent`` on a step card: a small AI agent that looks at the inputs of its step and gives the outputs.

    its files are laid out -> its sandbox is made -> it works within its limits -> its answer is checked
    -> its sandbox and its files are deleted

The loop of the agent runs here, in the gateway. Only its scripts run in the sandbox, which sees the inputs
of the step and nothing else. It is on this machine (``GatewaySandbox.private``), or on a worker when the card
asks for GPUs (``steps.worker_sandbox``). What the agent said, ran and got stays in the try's folder as its
log.

After a restart of the gateway a try starts again from the beginning. Nothing can happen twice: an agent
changes nothing outside its sandbox before its answer is taken.
"""

import asyncio
import json
import logging
import shutil
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple

from khai.core.contracts.llm import Message, Role, pending_tool_calls
from khai.core.contracts.tools import ToolCall, ToolResult
from khai.core.cv.validation import atomic_json
from khai.core.errors import KhaiError, ValidationError
from khai.core.interfaces.sandbox import CodeSandbox, GatewaySandbox, closed_in
from khai.core.workflow.names import CARDS_FILE, Cause, StepState
from khai.harness.agents.step_agent import AgentModel, StepAgent
from khai.harness.context.checkpoints import LoopCheckpoint
from khai.harness.masking import mask_secrets
from khai.harness.skills import SKILL_FILE, instructions_of
from khai.harness.tools.registry import ToolContext
from khai.harness.workflow.containers import try_name
from khai.harness.workflow.files import SharedFolders, SiteFolder, StepFiles
from khai.harness.workflow.site_containers import SiteContainers
from khai.harness.workflow.skills import SkillFolders
from khai.harness.workflow.steps import (
    LOG_FILE,
    PROGRESS_FILE,
    StepCall,
    StepDeferred,
    StepFailed,
    StepStatus,
)
from khai.harness.workflow.steps.agent_tools import StepTools, given_inputs
from khai.harness.workflow.steps.command import SKILL_FOLDER
from khai.harness.workflow.steps.exchange import Exchange
from khai.harness.workflow.steps.worker_sandbox import WorkerSandbox

_LOGGER = logging.getLogger(__name__)
AT_ONCE = 4  # agents that work at the same time; more wait for one to end
SANDBOX_WAIT_SECONDS = 60  # for the first, empty script in a new sandbox
CLOSE_SECONDS = 60.0  # how long the gateway waits for an agent when it closes
LOGGED_CHARS = 10_000  # of one result or one argument. A script is logged whole
RATE_LIMIT_STATUS = 429
OUT_OF_TIME = "run_timeout"  # the error of an agent whose time was over


class AgentSteps:
    """Runs the agent steps of all plans.

    ``containers``: those of the site, which also hold the sandboxes on workers. ``model``: the language model
    for the steps of a plan, by its id; None when there is none. ``sandbox``: where scripts run on the
    gateway's machine, asked when a step needs it; None: nowhere. ``closed``: what no agent may read.
    """

    def __init__(
        self,
        containers: SiteContainers,
        exchange: Exchange,
        skills: SkillFolders,
        model: Callable[[str], AgentModel | None],
        sandbox: Callable[[], GatewaySandbox | None] = lambda: None,
        closed: Callable[[], Sequence[str]] = tuple,
        at_once: int = AT_ONCE,
    ) -> None:
        site = containers.site
        self.containers, self.way = containers, SharedFolders(site.jobs)
        # its files have the same paths for the tools of an agent here and for its scripts, wherever they run
        self.folders = tuple(SiteFolder(one.source, PurePosixPath(one.source)) for one in site.folders)
        self.exchange, self.skills, self.model = exchange, skills, model
        self.sandbox, self.closed, self.at_once = sandbox, closed, at_once
        self._tries: dict[Any, _Try] = {}  # by their key, until the engine has their outputs
        self._lock, self._closing = threading.Lock(), False

    def start(self, call: StepCall) -> None:
        """Start the agent of a try, once its sandbox on a worker is there if it needs one."""
        with self._lock:
            if self._closing or call.key in self._tries:
                return
            if sum(not one.over for one in self._tries.values()) >= self.at_once:
                raise StepDeferred("one of the agents that work now to end")
            self._tries[call.key] = one = _Try(self, call)
        try:
            if call.placement is not None:
                one.open()
        except Exception:
            self._forget(call)
            if self._closing:  # the next gateway starts it again
                return
            raise
        with self._lock:
            if not self._closing:
                one.thread.start()
                return
        one.let_go()

    def poll(self, call: StepCall) -> StepStatus:
        """How the agent of a try is."""
        if self._closing:  # its end means nothing: the next gateway starts it again
            return StepStatus(StepState.RUNNING)
        one = self._tries.get(call.key)
        return StepStatus(StepState.WAITING) if one is None else one.status()

    def cancel(self, call: StepCall) -> StepStatus:
        """Stop the agent, and wait until its sandbox is deleted. One that has answered already keeps its
        answer for ``outputs``."""
        one = self._tries.get(call.key)
        if one is None:  # it never worked here, but a gateway that broke off may have left something
            _Try(self, call).let_go()
            return StepStatus(StepState.CANCELLED)
        one.stop()
        one.thread.join()
        status = one.status()
        if status.state is not StepState.SUCCEEDED:
            self._forget(call)
        return status

    def outputs(self, call: StepCall) -> Mapping[str, Any]:
        """What the agent gave."""
        return self._forget(call).outputs

    def close(self) -> None:
        """Stop every agent: the gateway closes. Their steps start again with the next one."""
        with self._lock:
            self._closing, tries = True, list(self._tries.values())
        for one in tries:
            one.stop()
        for one in tries:
            if one.thread.is_alive():
                one.thread.join(CLOSE_SECONDS)

    def _forget(self, call: StepCall) -> "_Try":
        with self._lock:
            return self._tries.pop(call.key)


class _Prepared(NamedTuple):
    """What an agent has to do, and with what."""

    files: StepFiles
    tools: StepTools
    instructions: str
    task: dict[str, Any]


class _Try:
    """One agent at work, in a thread with an event loop of its own."""

    def __init__(self, site: AgentSteps, call: StepCall) -> None:
        self.site, self.call, self.name = site, call, try_name(call)
        self.folder = site.way.jobs / self.name
        self.record = _Record(call)
        self.prepared: _Prepared | None = None
        self.sandbox: CodeSandbox | None = None
        self.waiting_for: str | None = "its files"
        self.outputs: Mapping[str, Any] | None = None
        self.error: StepFailed | None = None
        self._lost: StepFailed | None = None  # why its sandbox is of no use any more
        self._lock, self._stopped = threading.Lock(), False
        self._cancel: Callable[[], None] | None = None  # ends its work, once there is some
        self.thread = threading.Thread(target=self._run, name=f"khai-agent {call.key}", daemon=True)

    # ---- from outside ------------------------------------------------------------------------------------
    @property
    def over(self) -> bool:
        """Whether nothing of it runs any more. One whose sandbox is still being made has not begun."""
        return self.thread.ident is not None and not self.thread.is_alive()

    def open(self) -> None:
        """Lay out the files, and let the worker of the try make its sandbox. An image can take long to get
        there, so this comes before the time of the step begins to count."""
        try:
            self._model()  # without one the agent could not begin
            self.prepared = self._prepare()
            tools = self.prepared.tools
            self.sandbox = WorkerSandbox(
                self.site.containers,
                self.call,
                lambda: closed_in([(path, path) for path in tools.readable], self.site.closed()),
                self._give_up,
            )
            self.sandbox.open(self.prepared.files)
        except Exception:
            self.let_go()
            raise
        tools.sandbox, self.waiting_for = self.sandbox, None

    def let_go(self) -> None:
        """Delete what is left of a try whose agent does not work: its container and sandbox, its files."""
        if self.call.placement is not None:
            containers = self.site.containers
            containers.let_go(self.call, containers.of(self.call))
        self._delete()

    def status(self) -> StepStatus:
        """Where the try is now."""
        if self.thread.is_alive():
            return self._status(StepState.RUNNING, waiting_for=self.waiting_for)
        if self.error is None:
            return self._status(StepState.SUCCEEDED)
        cancelled = self.error.cause is Cause.CANCELLED
        return self._status(StepState.CANCELLED if cancelled else StepState.FAILED, error=self.error)

    def _status(self, state: StepState, **more: Any) -> StepStatus:
        """``state``, with the time that scripts have run on a worker. Only that time counts for GPUs."""
        if not isinstance(self.sandbox, WorkerSandbox):
            return StepStatus(state, **more)
        before = self.call.used_seconds  # until the gateway stopped, as it was seen last
        uncertain = self.sandbox.uncertain or before > 0
        return StepStatus(state, before + self.sandbox.seconds, uncertain, **more)

    def stop(self) -> None:
        """End the work of the agent. Its thread then deletes the sandbox and ends."""
        with self._lock:
            self._stopped = True
            if self._cancel is not None:
                self._cancel()

    # ---- in the thread -----------------------------------------------------------------------------------
    def _run(self) -> None:
        try:
            self.record.begin()
            self.outputs = asyncio.run(self._main())
        except StepFailed as error:
            self.error = error
        except Exception as error:  # a fault of KHAI itself must end the step, not leave it running for ever
            _LOGGER.exception("The agent of the step %s failed inside KHAI", self.call.key)
            self.error = StepFailed(
                Cause.PROGRAM_ERROR, f"KHAI failed to run the agent: {type(error).__name__}: {error}"
            )
        finally:
            self._delete()
        if self.error is not None:
            self.record.add(f"The step ended without an answer: {self.error.message}")

    def _delete(self) -> None:
        shutil.rmtree(self.folder, ignore_errors=True)

    async def _main(self) -> Mapping[str, Any]:
        """The agent's work, and then the end of its sandbox, however the work ended."""
        loop = asyncio.get_running_loop()
        work = loop.create_task(self._work())
        with self._lock:
            self._cancel = partial(loop.call_soon_threadsafe, work.cancel)
            if self._stopped:
                work.cancel()
        try:
            return await work
        except asyncio.CancelledError:
            if self._lost is not None and not self._stopped:
                raise self._lost from None
            raise StepFailed(Cause.CANCELLED, "The step was stopped") from None
        finally:
            with self._lock:  # the loop ends soon, and there is nothing left to stop
                self._cancel = None
            await self._close_sandbox()

    def _give_up(self, error: StepFailed) -> None:
        """End the work because of its sandbox. It is called in the event loop of the thread."""
        self._lost = error
        if self._cancel is not None:
            self._cancel()

    async def _work(self) -> Mapping[str, Any]:
        call, started = self.call, time.monotonic()
        model = self._model()
        _, tools, instructions, task = self.prepared or await asyncio.to_thread(self._prepare)
        if tools.scripts and tools.sandbox is None:
            self.waiting_for = "its sandbox"
            tools.sandbox = await self._made_sandbox(tools.readable)
        self.waiting_for = None
        limits, left = task["limits"], int(call.limit_seconds - (time.monotonic() - started))
        if left <= 0:
            raise StepFailed(Cause.TIMEOUT, "The time of the step was used up before its agent could start")
        cut_short = left < limits["seconds"]
        if cut_short:
            limits["seconds"] = left
        skill = self.site.skills.skill_of(call.step.uses)
        agent = StepAgent(model, skill, instructions, tools.bindings(), limits)
        try:
            await agent.run(task, ToolContext(owner=self.name, checkpoint=self.record.save))
        except KhaiError as error:
            if error.code == OUT_OF_TIME and call.placement is not None:
                self.site.containers.worker(call)  # a worker that has gone away is the reason then
            raise _failure(error, cut_short) from None
        return tools.outputs

    def _model(self) -> AgentModel:
        try:
            model = self.site.model(self.call.plan_id)
        except KhaiError as error:
            raise StepFailed(Cause.AGENT_FAILED, error.message, {"code": error.code}) from None
        if model is None:
            raise StepFailed(Cause.AGENT_FAILED, "This KHAI has no language model for the agent of a step")
        return model

    def _prepare(self) -> _Prepared:
        """Lay out the agent's files, and say what it has to do."""
        self._delete()  # what a gateway that broke off has left
        call, site, step = self.call, self.site, self.call.step
        files = StepFiles(self.name, PurePosixPath(site.way.jobs), site.folders, site.closed())
        given = given_inputs(call, site.exchange, files)
        skill = site.skills.skill_of(step.uses)
        own = site.skills.files(step.skill, skill)
        if SKILL_FILE not in own:
            raise StepFailed(Cause.BAD_REQUEST, f"The skill {skill} has no {SKILL_FILE} for its agent")
        try:
            instructions = instructions_of(own[SKILL_FILE])
        except ValidationError as error:
            raise StepFailed(Cause.BAD_REQUEST, error.message) from None
        more = {
            name: files.add(f"{SKILL_FOLDER}/{name}", path)
            for name, path in own.items()
            if name not in (SKILL_FILE, CARDS_FILE)
        }
        site.way.prepare(files)
        task = {
            "plan_id": call.plan_id,
            "step": step.name,
            "uses": step.uses,
            "round": call.key.round,
            "inputs": {name: one.shown() for name, one in given.items()},
            "settings": dict(call.settings),
            "outputs": {name: dict(rule) for name, rule in step.outputs.items()},
            "limits": dict(step.task["limits"]),
            **({"skill_files": more} if more else {}),
        }
        readable = site.way.readable(files)
        tools = StepTools(step, self.name, given, site.exchange, self.folder, readable, closed=site.closed)
        return _Prepared(files, tools, instructions, task)

    async def _made_sandbox(self, readable: Sequence[Path]) -> CodeSandbox:
        """A new sandbox that reads these files and folders, once it runs a first script."""
        maker = self.site.sandbox()
        if maker is None:
            raise StepFailed(
                Cause.WORKER_NOT_READY, "This gateway cannot run the scripts of agents now: it has no sandbox"
            )
        self.sandbox = maker.private([str(path) for path in readable])
        try:
            tried = await self.sandbox.run(self.name, "bash", "true", SANDBOX_WAIT_SECONDS)
        except KhaiError as error:
            raise StepFailed(Cause.WORKER_NOT_READY, f"The sandbox of the step: {error.message}") from None
        if tried["exit_code"] != 0:
            why = tried["stderr"].strip() or tried["stopped"]
            raise StepFailed(Cause.WORKER_NOT_READY, f"The sandbox of the step runs no scripts: {why}")
        return self.sandbox

    async def _close_sandbox(self) -> None:
        if self.sandbox is None:
            return
        try:
            await self.sandbox.close()
        except Exception:  # the answer counts all the same, and the next gateway deletes what is left
            _LOGGER.exception("The sandbox of the step %s could not be deleted", self.call.key)


class _Record:
    """What stays of an agent's work, in the folder of its try: its log, and how far it is."""

    def __init__(self, call: StepCall) -> None:
        self.log, self.progress = call.folder / LOG_FILE, call.folder / PROGRESS_FILE
        self.turns, self._logged, self._started = call.step.task["limits"]["model_turns"], 0, time.monotonic()

    def begin(self) -> None:
        """Forget what an earlier start of the same try has left."""
        for file in (self.log, self.progress):
            file.unlink(missing_ok=True)

    async def save(self, checkpoint: LoopCheckpoint) -> None:
        """Add what is new since the last time."""
        await asyncio.to_thread(self._save, checkpoint)

    def _save(self, checkpoint: LoopCheckpoint) -> None:
        for message in checkpoint.exchange[self._logged :]:
            self.add(_entry(message))
        self._logged = len(checkpoint.exchange)
        calls = ", ".join(call.name for call in pending_tool_calls(checkpoint.exchange))
        progress = {
            "t": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "phase": "agent",
            "step": checkpoint.model_turns,
            "of": self.turns,
            "message": f"runs {calls}" if calls else "thinks",
        }
        atomic_json(self.progress, progress)

    def add(self, text: str) -> None:
        """Add one entry to the log, its secrets masked."""
        seconds = time.monotonic() - self._started
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("a", encoding="utf-8") as log:
            log.write(f"[{seconds:.0f} s] {mask_secrets(text)}\n\n")


def _entry(message: Message) -> str:
    """One message of an agent's work as people read it."""
    if message.role is Role.TOOL:
        return _given(message.tool_result)
    if message.role is Role.ASSISTANT:
        said = [message.content.strip()] if message.content.strip() else []
        return "\n".join(["agent:", *said, *(_called(call) for call in message.tool_calls)])
    return f"KHAI: {message.content}"


def _called(call: ToolCall) -> str:
    """A call of the agent, its script as it wrote it."""
    if call.arguments is None:
        return f"> {call.name}, which cannot be read: {_cut(call.raw_arguments or '')}"
    arguments = call.to_dict()["arguments"]
    script = arguments.pop("script", None)
    rest = f" {_cut(json.dumps(arguments, ensure_ascii=False))}" if arguments else ""
    return f"> {call.name}{rest}" + ("" if script is None else f"\n{script}")


def _given(result: ToolResult) -> str:
    """What a tool gave: the output of a script as it was printed, anything else as JSON."""
    if not result.ok:
        return f"refused: {result.failure.message}"
    output = result.to_dict()["output"]
    if "exit_code" not in output:
        return f"result: {_cut(json.dumps(output, ensure_ascii=False))}"
    ended = output["stopped"] or f"exit code {output['exit_code']}"
    printed = [output["stdout"], f"stderr:\n{output['stderr']}" if output["stderr"] else ""]
    return "\n".join([f"script: {ended}", *(_cut(text.rstrip("\n")) for text in printed if text)])


def _cut(text: str) -> str:
    left_out = len(text) - LOGGED_CHARS
    return text if left_out <= 0 else f"{text[:LOGGED_CHARS]}… ({left_out} more characters)"


def _failure(error: KhaiError, cut_short: bool) -> StepFailed:
    """Why an agent gave no answer, as the engine knows it. ``cut_short``: the plan left it less time than its
    card."""
    code, details = error.code, {**error.info.to_dict()["details"], "code": error.code}
    if code == OUT_OF_TIME and cut_short:
        return StepFailed(Cause.TIMEOUT, "The time that the plan had left for the step was used up", details)
    if code == "provider_http_error" and details.get("status_code") == RATE_LIMIT_STATUS:
        return StepFailed(Cause.RATE_LIMITED, "The language model takes no more requests for now", details)
    return StepFailed(Cause.AGENT_FAILED, error.message, details)


__all__ = ["AT_ONCE", "AgentSteps"]

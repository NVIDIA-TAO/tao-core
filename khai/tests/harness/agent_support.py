# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Helpers for the tests of agent steps: a sandbox that runs scripts as they are, and agents whose model
follows a script (``script_support``)."""

import asyncio
import contextlib
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from script_support import Script, Scripted
from workflow_support import Workers, step

from khai.core.contracts.llm import AgentModelConfig, LLMRequest, LLMTurn, ModelCapabilities, ModelRef
from khai.core.errors import ProviderError, ValidationError
from khai.core.llm.retry import RetryPolicy
from khai.harness.agents.step_agent import AgentModel
from khai.harness.workflow.files import SiteFolder
from khai.harness.workflow.objects import ObjectStore
from khai.harness.workflow.site_containers import ContainerSite, SiteContainers
from khai.harness.workflow.skills import SkillFolders
from khai.harness.workflow.steps.agent import AgentSteps
from khai.harness.workflow.steps.exchange import Exchange

SKILL = """\
---
name: test-review
description: Look at the gaps and say how many rows to mine.
---

Count the groups. Choose one row for each.
"""
TOOLS = ("read_input", "exec_python", "exec_bash", "submit_result")
MODEL = AgentModelConfig(model=ModelRef(provider="test", name="model"), max_output_tokens=1_000)
CAPABILITIES = ModelCapabilities(max_context_tokens=100_000, max_output_tokens=4_000, supports_tools=True)


class ScriptSandbox:
    """A sandbox that keeps nobody from anything: a script runs in ``folder`` as the test does. The gateway's
    own one only makes ``private`` ones (``made``), one for each piece of work. ``error``: what goes wrong
    when a script should run. As a text it is what the launcher prints that cannot start the script."""

    writable: tuple[str, ...] = ()

    def __init__(self, folder: Path, read_only: Sequence[str] = ()) -> None:
        self.folder, self.read_only = folder, tuple(read_only)
        self.made: list[ScriptSandbox] = []
        self.scripts: list[tuple[str, str]] = []  # the owner and the script
        self.error: Exception | str | None = None
        self.running = self.closed = False

    def private(self, read_only: Sequence[str]) -> "ScriptSandbox":
        one = ScriptSandbox(self.folder / f"private-{len(self.made) + 1}", read_only)
        one.error = self.error
        self.made.append(one)
        return one

    async def run(self, owner: str, interpreter: str, script: str, timeout_seconds: int) -> Mapping[str, Any]:
        self.scripts.append((owner, script))
        if isinstance(self.error, str):
            return {"exit_code": 125, "stopped": None, "stdout": "", "stderr": self.error, "truncated": False}
        if self.error is not None:
            raise self.error
        if self.closed:
            raise ProviderError("sandbox_failed", "The sandbox is closed")
        self.folder.mkdir(parents=True, exist_ok=True)
        command = (sys.executable, "-") if interpreter == "python" else ("bash", "-s")
        pipe = asyncio.subprocess.PIPE
        process = await asyncio.create_subprocess_exec(
            *command, cwd=self.folder, stdin=pipe, stdout=pipe, stderr=pipe
        )
        self.running, stopped = True, None
        try:
            printed = await asyncio.wait_for(process.communicate(script.encode()), timeout_seconds)
        except asyncio.TimeoutError:
            stopped, printed = "timeout", (b"", b"")
        finally:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
            self.running = False
        stdout, stderr = (text.decode() for text in printed)
        code = None if stopped else process.returncode
        return {"exit_code": code, "stopped": stopped, "stdout": stdout, "stderr": stderr, "truncated": False}

    async def read(self, owner: str, path: str, offset: int, size: int) -> bytes:
        try:
            with (self.folder / path).open("rb") as file:
                file.seek(offset)
                return file.read(size)
        except OSError as error:
            raise ValidationError("file_unreadable", f"{path} cannot be read: {error.strerror}") from None

    async def close(self) -> None:
        self.closed = True


class _Next:
    """The model of one agent. It takes its script with the first request."""

    def __init__(self, models: "Models") -> None:
        self.models, self.scripted = models, None

    async def generate(self, request: LLMRequest) -> LLMTurn:
        if self.scripted is None:
            self.scripted = Scripted(self.models.scripts.pop(0)())
            self.models.asked.append(self.scripted)
        return await self.scripted.generate(request)


class Models:
    """The language model for the agents of steps. Each agent that asks it something gets the next of
    ``scripts``; ``asked`` keeps the model of every agent, and with it what it was asked. Without scripts
    there is no model. ``error``: why it cannot be used."""

    def __init__(self, *scripts: Callable[[], Script]) -> None:
        self.scripts, self.there = list(scripts), bool(scripts)
        self.asked: list[Scripted] = []
        self.error: Exception | None = None

    def __call__(self, plan_id: str) -> AgentModel | None:
        if self.error is not None:
            raise self.error
        if not self.there:
            return None
        return AgentModel(
            llm=_Next(self),
            config=MODEL,
            capabilities=CAPABILITIES,
            context_reserve_tokens=1_000,
            timeout_seconds=30.0,
            retries=RetryPolicy(max_retries=0),
        )

    def task(self, number: int = 1) -> dict[str, Any]:
        """The task that the agent of a try was given."""
        return json.loads(self.asked[number - 1].requests[0].messages[1].content)


class Agents:
    """What a gateway has for its agent steps. Called, it gives a new runner for them; ``containers`` are
    those of a site with workers."""

    def __init__(self, folder: Path, *scripts: Callable[[], Script], at_once: int = 4) -> None:
        self.folder, self.model, self.at_once = folder, Models(*scripts), at_once
        self.data, self.jobs = folder / "data", folder / "steps"
        self.skill = folder / "skills" / "test-review"
        self.skill.mkdir(parents=True)
        (self.skill / "SKILL.md").write_text(SKILL)
        self.data.mkdir()
        self.store = ObjectStore(folder / "objects")
        self.sandbox: ScriptSandbox | None = ScriptSandbox(folder / "sandboxes")
        self.closed: list[str] = []

    def __call__(self, containers: SiteContainers | None = None) -> AgentSteps:
        data = SiteFolder(self.data, PurePosixPath("/khai/data"))
        return AgentSteps(
            containers or SiteContainers(Workers(), ContainerSite(self.jobs, (data,))),
            Exchange(self.store),
            SkillFolders(self.folder / "skills"),
            self.model,
            lambda: self.sandbox,
            lambda: self.closed,
            self.at_once,
        )

    def step(
        self,
        id: str = "review",
        *,
        tools: Sequence[str] = TOOLS,
        limits: Mapping[str, int] | None = None,
        image: str | None = None,
        gpus: int = 1,
        **more: Any,
    ) -> Any:
        """The agent step ``review`` of a compiled file. ``image``: its scripts run on a worker, in a sandbox
        with this image and so many ``gpus``."""
        scripts = {"exec_python", "exec_bash"} & set(tools)
        limits = {"model_turns": 12, "tool_calls": 32, "seconds": 600, **(limits or {})}
        requirements = {"sandbox": "gateway"} if scripts else {}
        document = step(
            id,
            type="agent",
            task={"tools": list(tools), "limits": limits, **({"image": image} if image else {})},
            requirements={"sandbox": "gpu", "gpu": gpus} if image else requirements,
            **{"outputs": {"out": {"type": "integer", "min": 1, "max": 100}}, "timeout": 900, **more},
        )
        fingerprint = SkillFolders(self.folder / "skills").fingerprint("test-review")
        skill = {"version": "1.0.0", "fingerprint": fingerprint}
        return {**document, "uses": "test-review", "skill": skill}


__all__ = ["Agents", "CAPABILITIES", "MODEL", "Models", "ScriptSandbox"]

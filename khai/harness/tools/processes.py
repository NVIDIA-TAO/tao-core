# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live scripts scoped to one invocation. Named targets can run independently until teardown."""

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from khai.core.contracts.script_provenance import ScriptRecord
from khai.core.contracts.tools import ToolFailure, ToolFailureKind
from khai.core.errors import ConflictError, KhaiError
from khai.core.interfaces.sandbox import CodeSandbox, GpuSandbox, ScriptProvenanceStore
from khai.core.validation import digest
from khai.harness.tools.process_output import OutputJournal
from khai.harness.tools.registry import ToolContext, ToolHandler
from khai.harness.tools.script_policy import DEFAULT_TIMEOUT_SECONDS
from khai.harness.tools.script_provenance import recorded_script, script_intent

_REQUEST = {"type": "string", "minLength": 1, "maxLength": 96}
MANAGED_FIELDS = {
    "request_id": {
        **_REQUEST,
        "description": "Start a turn-scoped process. Reuse the same ID for the same attempt.",
    },
    "yield_ms": {
        "type": "integer", "minimum": 0, "maximum": 30000,
        "description": "Initial wait for managed output in ms (default 1000). Requires request_id.",
    },
}
PROCESS_SCHEMA = {
    "type": "object",
    "description": (
        "Pass process alone. Use {} to list this turn's processes, handle to read, or handle and "
        "a fresh stop_request_id to stop. Read through the final state and check cleanup."
    ),
    "additionalProperties": False,
    "properties": {
        "handle": {"type": "string", "pattern": "^[0-9]{20}-[0-9a-f]{32}$"},
        "cursor": {"type": "integer", "minimum": 0, "description": "Previous next_cursor, or zero."},
        "wait_ms": {"type": "integer", "minimum": 0, "maximum": 600_000},
        "wait_for_exit": {"type": "boolean", "description": "Wait through output until exit or wait_ms."},
        "max_bytes": {"type": "integer", "minimum": 64, "maximum": 4096},
        "stop_request_id": _REQUEST,
    },
    "if": {"required": ["handle"]},
    "then": {"if": {"required": ["stop_request_id"]}, "then": {"maxProperties": 2}},
    "else": {"maxProperties": 0},
}


def _failure(message: str) -> ToolFailure:
    return ToolFailure(kind=ToolFailureKind.TOOL_ERROR, message=message)


@dataclass
class _Process:
    intent: ScriptRecord
    journal: OutputJournal = field(default_factory=OutputJournal)
    stop: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None
    state: str = "running"
    receipt: dict = field(default_factory=dict)

    def progress(self, event: dict[str, Any]) -> None:
        # Worker events are sampled previews, not an ordered stdout/stderr transport.
        if event.get("job_id"):
            self.receipt["job_id"] = event["job_id"]
        if event.get("output"):
            self.journal.append("progress", event["output"].encode())

    async def execute(self, handler: ToolHandler, args: Mapping[str, Any], context: ToolContext) -> None:
        target = replace(context, on_script_progress=self.progress)
        try:
            output = await handler({**args, "_process": self}, target)
            if isinstance(output, ToolFailure):
                self.state = "unknown" if output.details.get("outcome") == "unknown" else "rejected"
                self.receipt["note"] = output.message
                if output.details.get("code") == "cleanup_uncertain":
                    self.receipt["cleanup"] = "uncertain"
                if output.details.get("workspace_reset") is True:
                    self.receipt["workspace_reset"] = True
                return
            self.receipt.update(output)
            for stream in ("stdout", "stderr"):
                text = self.receipt.pop(stream, "")
                # Scratch streams are already in the journal. Workers report final streams on exit.
                if text and ("target" in args or self.intent.request["environment"] != "scratch"):
                    self.journal.append(stream, text.encode())
            if output.get("cleanup") != "confirmed":
                self.state = "unknown"
            elif output.get("stopped"):
                self.state = "stopped"
            elif output.get("error"):
                self.state = "failed"
            elif type(output.get("exit_code")) is int:
                self.state = "succeeded" if output["exit_code"] == 0 else "failed"
            else:
                self.state = "unknown"
        except (Exception, asyncio.CancelledError) as error:
            # Provider errors can include credentials. Never retry after an uncertain launch.
            if isinstance(error, KhaiError) and error.code == "cleanup_uncertain":
                self.receipt["cleanup"] = "uncertain"
            self.state = "unknown"
        finally:
            self.journal.close()
            if self.state == "unknown":
                context.reply_notices[self.intent.record_id] = (
                    "A process outcome is uncertain. Check its history before considering another run."
                )

    @property
    def target(self) -> str | None:
        """Only named worker jobs can share a turn with another process."""
        info = self.intent.request
        return info["environment"] if "profile" in info["runtime"] else None

    def status(self) -> dict:
        info = self.intent.request
        status = {
            "handle": self.intent.record_id, "state": self.state, "environment": info["environment"],
            "started_at": info["started_at"], "timeout_seconds": info["runtime"]["timeout_seconds"],
            "stop_requested": self.stop.is_set(),
        }
        if self.target is not None:
            status.update(target=self.target, environment=info["runtime"]["profile"])
        for key in ("job_id", "exit_code", "cleanup", "stopped", "workspace_reset"):
            if key in self.receipt:
                status[key] = self.receipt[key]
        if self.state == "unknown":
            status["note"] = "Outcome uncertain. Do not repeat this command."
        return status

    async def read(self, cursor: int, wait_ms: int, limit: int, wait_for_exit: bool) -> dict:
        if wait_for_exit and self.task is not None and not self.task.done() and wait_ms:
            # Reject future or split UTF-8 cursors before spending the turn waiting for exit.
            if cursor:
                await self.journal.read(cursor, 0, limit)
            # Unlike wait_for, a timeout or cancelled poll cannot cancel the underlying process.
            await asyncio.wait((self.task,), timeout=wait_ms / 1000)
            wait_ms = 0
        page = await self.journal.read(cursor, wait_ms, limit)
        return {**self.receipt, **self.status(), **page}


class ProcessGroup:
    """Keep private handles and bounded terminal receipts for exactly one turn."""

    def __init__(self, context: ToolContext) -> None:
        self.scope = (context.execution_owner, context.invocation_id)
        self.entries: dict[str, _Process] = {}
        self.lock = asyncio.Lock()
        self.closed = False

    @property
    def active(self) -> bool:
        return any(p.state == "running" for p in self.entries.values())

    async def close(self) -> None:
        """Always wait for teardown, even if the turn is cancelled while draining."""
        self.closed = True
        for process in self.entries.values():
            if process.state == "running":
                process.stop.set()

        async def drain() -> None:
            # A start may still hold the lock while persisting its intent.
            async with self.lock:
                tasks = [p.task for p in self.entries.values() if p.task is not None]
            await asyncio.gather(*tasks, return_exceptions=True)

        done = asyncio.create_task(drain())
        cancelled = False
        while not done.done():
            try:
                await asyncio.shield(done)
            except asyncio.CancelledError:
                cancelled = True
        if cancelled:
            raise asyncio.CancelledError


def managed_handler(
    tool: str, prepare: ToolHandler, launch: ToolHandler, sandbox: CodeSandbox | None,
    gpu: GpuSandbox | None, store: ScriptProvenanceStore,
) -> ToolHandler:
    """Run the ordinary execution tool with a turn-scoped journal and an explicit stop signal."""

    async def start(
        args: Mapping[str, Any], context: ToolContext, group: ProcessGroup,
    ) -> _Process | ToolFailure:
        request = digest([context.invocation_id, args["request_id"]])
        action = digest([tool, {k: v for k, v in args.items() if k != "yield_ms"}])
        for existing in group.entries.values():
            info = existing.intent.request
            if info["request_hash"] == request:
                if info["action_hash"] != action:
                    return _failure("Request ID already used for a different command.")
                return existing
        if group.closed:
            return _failure("This turn has ended. No new process can start.")
        # Resolve only after checking for a duplicate. A one-use approval can already be consumed.
        resolved = await prepare({k: v for k, v in args.items() if k not in MANAGED_FIELDS}, context)
        if isinstance(resolved, ToolFailure):
            return resolved
        # A local script or legacy target reserves the whole turn. The controller also
        # checks for physical-device conflicts across aliases, owners and invocations.
        target = resolved.get("target") if "_profile" in resolved else None
        for existing in group.entries.values():
            if target is not None and existing.target is not None and existing.target != target:
                continue
            if existing.state == "running":
                return _failure("A process is running. Read or stop it before starting another.")
            if existing.state == "unknown":
                return _failure("An earlier process outcome is uncertain. Do not launch another process.")
        pending = script_intent(tool, resolved, context, sandbox, gpu, DEFAULT_TIMEOUT_SECONDS)
        pending = replace(pending, request={
            **pending.request, "request_hash": request, "action_hash": action,
        })
        prior = await store.reserve_process(context.session, request, action, pending)
        if prior is not None:
            # Recovery cannot prove ownership of an earlier provider task. Return evidence only.
            process = _Process(prior, state="unknown" if prior.state == "pending" else prior.state)
            process.receipt.update(prior.result, provenance_id=prior.record_id, output_unavailable=True)
            process.journal.close()
        else:
            process = _Process(pending)

            async def launch_if_open(arguments: Mapping[str, Any], target: ToolContext):
                # Teardown may have started during reservation. Finalize the intent without dispatch.
                if group.closed:
                    process.stop.set()
                    return {"exit_code": None, "stopped": "cancelled", "cleanup": "confirmed"}
                return await launch(arguments, target)

            handler = recorded_script(
                launch_if_open, tool, store, sandbox, gpu, DEFAULT_TIMEOUT_SECONDS, reserved=pending,
            )
            process.task = asyncio.create_task(process.execute(handler, resolved, context))
        group.entries[process.intent.record_id] = process
        return process

    async def handle(args: Mapping[str, Any], context: ToolContext) -> Mapping[str, Any] | ToolFailure:
        if context.session is None:
            return _failure("Managed processes require a session.")
        if context.processes is None:
            context.processes = ProcessGroup(context)
        group = context.processes
        if group.scope != (context.execution_owner, context.invocation_id):
            return _failure("Process unavailable in this turn.")
        control = args.get("process")
        if control == {}:
            return {"processes": [p.status() for p in group.entries.values()]}
        try:
            async with group.lock:
                if control is None:
                    process = await start(args, context, group)
                    if isinstance(process, ToolFailure):
                        return process
                else:
                    process = group.entries.get(control["handle"])
                    if process is None:
                        return _failure("Process unavailable in this turn.")
                    if "stop_request_id" in control:
                        await store.reserve_process(
                            context.session, digest([context.invocation_id, control["stop_request_id"]]),
                            digest(["stop", control["handle"]]), None,
                        )
                        if process.state == "running":
                            process.stop.set()
        except ConflictError:
            return _failure("This request ID conflicts with a previous operation.")
        except KhaiError:
            return _failure("Process request could not be recorded. No new operation was started.")
        options = control if control is not None else args
        wait_for_exit = options.get("wait_for_exit", False)
        default_wait = 600_000 if wait_for_exit else 1000
        wait_ms = options.get("wait_ms", options.get("yield_ms", default_wait))
        try:
            return await process.read(
                int(options.get("cursor", 0)), int(wait_ms),
                int(options.get("max_bytes", 4096)), wait_for_exit or "stop_request_id" in options,
            )
        except ValueError:
            return _failure("Invalid cursor. Use zero or the next_cursor returned by this process.")

    return handle

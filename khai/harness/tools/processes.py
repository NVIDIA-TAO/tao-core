# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One live sandbox process per agent invocation. The gateway owns the task until verified teardown."""

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from khai.core.contracts.script_provenance import ScriptRecord
from khai.core.contracts.tools import ToolDefinition, ToolFailure, ToolFailureKind
from khai.core.errors import ConflictError, KhaiError
from khai.core.interfaces.sandbox import CodeSandbox, GpuSandbox, ScriptProvenanceStore
from khai.core.validation import digest
from khai.harness.tools.process_output import OutputJournal
from khai.harness.tools.registry import BoundTool, ToolContext, ToolEffect, ToolHandler
from khai.harness.tools.script_policy import DEFAULT_TIMEOUT_SECONDS, resolve_script
from khai.harness.tools.script_provenance import recorded_script, script_intent

START_PROCESS = "start_process"
READ_PROCESS = "read_process"
STOP_PROCESS = "stop_process"
LIST_PROCESSES = "list_processes"
_REQUEST = {"type": "string", "minLength": 1, "maxLength": 96}
_HANDLE = {"type": "string", "pattern": "^[0-9]{20}-[0-9a-f]{32}$"}
_WAIT = {"type": "integer", "minimum": 0, "maximum": 30000}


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
                return
            self.receipt.update(output)
            for stream in ("stdout", "stderr"):
                text = self.receipt.pop(stream, "")
                # Scratch streams are already in the journal. The GPU reports final streams on exit.
                if text and self.intent.request["environment"] == "pytorch":
                    self.journal.append(stream, text.encode())
            if output.get("cleanup") != "confirmed":
                self.state = "unknown"
            elif output.get("stopped"):
                self.state = "stopped"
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

    def status(self) -> dict:
        info = self.intent.request
        status = {
            "handle": self.intent.record_id, "state": self.state, "environment": info["environment"],
            "started_at": info["started_at"], "timeout_seconds": info["runtime"]["timeout_seconds"],
            "stop_requested": self.stop.is_set(),
        }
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


def process_bindings(
    launch: ToolHandler, properties: Mapping[str, Any], sandbox: CodeSandbox,
    gpu: GpuSandbox | None, store: ScriptProvenanceStore,
) -> tuple[BoundTool, ...]:
    """Use the same sandbox policy, trusted session and durable intent as blocking scripts."""

    async def start(
        args: Mapping[str, Any], context: ToolContext, group: ProcessGroup,
    ) -> _Process | ToolFailure:
        request = digest([context.invocation_id, args["request_id"]])
        action = digest([START_PROCESS, {k: v for k, v in args.items() if k != "yield_ms"}])
        for existing in group.entries.values():
            info = existing.intent.request
            if info["request_hash"] == request:
                if info["action_hash"] != action:
                    return _failure("Request ID already used for a different command.")
                return existing
        if group.closed:
            return _failure("This turn has ended. No new process can start.")
        if group.active:
            return _failure("A process is running. Read or stop it before starting another.")
        if any(p.state == "unknown" for p in group.entries.values()):
            return _failure("An earlier process outcome is uncertain. Do not launch another process.")
        resolved = resolve_script(args, args["interpreter"], context, gpu)
        pending = script_intent(START_PROCESS, resolved, context, sandbox, gpu, DEFAULT_TIMEOUT_SECONDS)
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
                launch_if_open, START_PROCESS, store, sandbox, gpu, DEFAULT_TIMEOUT_SECONDS, reserved=pending,
            )
            process.task = asyncio.create_task(process.execute(handler, resolved, context))
        group.entries[process.intent.record_id] = process
        return process

    def bind(name: str, description: str, fields: dict, required: list[str]) -> BoundTool:
        async def handle(args: Mapping[str, Any], context: ToolContext) -> Mapping[str, Any] | ToolFailure:
            if context.session is None:
                return _failure("Managed processes require a session.")
            if context.processes is None:
                context.processes = ProcessGroup(context)
            group = context.processes
            if group.scope != (context.execution_owner, context.invocation_id):
                return _failure("Process unavailable in this turn.")
            if name == LIST_PROCESSES:
                return {"processes": [p.status() for p in group.entries.values()]}
            try:
                async with group.lock:
                    if name == START_PROCESS:
                        process = await start(args, context, group)
                        if isinstance(process, ToolFailure):
                            return process
                    else:
                        process = group.entries.get(args["handle"])
                        if process is None:
                            return _failure("Process unavailable in this turn.")
                        if name == STOP_PROCESS:
                            await store.reserve_process(
                                context.session, digest([context.invocation_id, args["request_id"]]),
                                digest([STOP_PROCESS, args["handle"]]), None,
                            )
                            if process.state == "running":
                                process.stop.set()
            except ConflictError:
                return _failure("This request ID conflicts with a previous operation.")
            except KhaiError:
                return _failure("Process request could not be recorded. No new operation was started.")
            wait_for_exit = args.get("wait_for_exit", False)
            default_wait = 600_000 if wait_for_exit else 1000
            try:
                return await process.read(
                    int(args.get("cursor", 0)), int(args.get("wait_ms", args.get("yield_ms", default_wait))),
                    int(args.get("max_bytes", 4096)), wait_for_exit or name == STOP_PROCESS,
                )
            except ValueError:
                return _failure("Invalid cursor. Use zero or the next_cursor returned by this process.")

        readonly = name in (LIST_PROCESSES, READ_PROCESS)
        return BoundTool(
            definition=ToolDefinition(
                name=name, version="2" if name == START_PROCESS and gpu is not None else "1",
                description=description, input_schema={
                    "type": "object", "additionalProperties": False,
                    "properties": fields, "required": required,
                },
            ),
            handler=handle, effect=ToolEffect.READ_ONLY if readonly else ToolEffect.SIDE_EFFECTING,
        )

    return (
        bind(START_PROCESS, "Start one bounded script for this turn. Reuse request_id for the same attempt. "
             "yield_ms ends the wait, not the process. Read it to completion before answering.", {
                 **properties, "interpreter": {"type": "string", "enum": ["bash", "python"]},
                 "request_id": _REQUEST, "yield_ms": _WAIT,
             }, ["request_id", "interpreter", "script"]),
        bind(READ_PROCESS, "Read retained output from a byte cursor. Check state and gap.", {
            "handle": _HANDLE, "cursor": {"type": "integer", "minimum": 0},
            "wait_ms": {"type": "integer", "minimum": 0, "maximum": 600_000},
            "wait_for_exit": {
                "type": "boolean", "description": "Wait for exit despite output. Defaults to 600000 ms.",
            },
            "max_bytes": {"type": "integer", "minimum": 64, "maximum": 4096},
        }, ["handle"]),
        bind(STOP_PROCESS, "Request termination. Read until terminal and check cleanup.", {
            "handle": _HANDLE, "request_id": _REQUEST,
        }, ["handle", "request_id"]),
        bind(LIST_PROCESSES, "List this turn's process handles, time limits and states.", {}, []),
    )

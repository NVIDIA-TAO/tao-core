# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SessionService: transport-independent session operations behind the gateway."""

import asyncio
import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from khai.core.contracts.scope import SessionKey
from khai.core.contracts.script_provenance import (
    patch_sha256,
    project_identity,
    valid_project_metadata,
    valid_record_id,
)
from khai.core.contracts.sessions import ConversationMessage, SessionQuery, SessionState, SessionSummary
from khai.core.errors import CapabilityError, ConflictError, NotFoundError, ValidationError
from khai.harness.runtime.engine import API_VERSION
from khai.harness.sessions.lifecycle import SessionLifecycle
from khai.harness.tools.registry import execution_owner

if TYPE_CHECKING:
    from khai.apps.bootstrap.factory import HostSessionInputs
    from khai.harness.planning.coordinator import PlanRuntime
    from khai.integrations.sandbox.gpu import GpuExecution

MAX_PAGE_SIZE = 200
PLANS_NOT_IMPLEMENTED = "plans_not_implemented"


def _work_identity(work: Path) -> str | None:
    """Return the local workspace binding without exposing paths or following links."""
    from khai.integrations.storage.local_datasets import DirectoryRef, directory

    try:
        with directory(work) as fd:
            return project_identity(*DirectoryRef.of(work, fd))
    except (OSError, ValueError):
        return None


def _summary_view(summary: SessionSummary) -> dict[str, Any]:
    return {
        "session_id": summary.key.session_id,
        "version": summary.version,
        "created_at": summary.created_at,
        "updated_at": summary.updated_at,
    }


def _message_view(message: ConversationMessage) -> dict[str, Any]:
    return {
        "message_id": message.message_id,
        "request_id": message.request_id,
        "task_id": message.task_id,
        "role": message.role.value,
        "content": message.content,
    }


def _session_view(state: SessionState) -> dict[str, Any]:
    return {
        "user_id": state.key.scope.user_id,
        "session_id": state.key.session_id,
        "version": state.version,
        "created_at": state.created_at,
        "updated_at": state.updated_at,
        "message_count": len(state.transcript),
    }


class SessionService:
    """Serve session CRUD and public history for one configured scope; plans are not implemented."""

    def __init__(self, sessions: SessionLifecycle, *, inputs: "HostSessionInputs | None" = None) -> None:
        self._sessions = sessions
        self._inputs = inputs
        self._changing_inputs: set[str] = set()

    @contextmanager
    def _input_change(self, session_id: str) -> Iterator[None]:
        """Prevent a late attachment after a concurrent detach or session deletion."""
        if session_id in self._changing_inputs:
            raise ConflictError("inputs_busy", "A session input change is already in progress")
        self._changing_inputs.add(session_id)
        try:
            yield
        finally:
            self._changing_inputs.discard(session_id)

    @property
    def gpu(self) -> "GpuExecution | None":
        """The registered worker service, if configured for local script grants."""
        return self._inputs.gpu if self._inputs else None

    def current_user(self) -> dict[str, Any]:
        """Return the acting user. Placeholder: every request is the one configured user.

        Replace with identity derived from the request once authentication exists.
        """
        return {"api_version": API_VERSION, "user_id": self._sessions.binding.scope.user_id}

    async def create(self, input_grant: str | None = None) -> dict[str, Any]:
        """Prepare optional read-only inputs before making a new session visible."""
        key = SessionKey(scope=self._sessions.binding.scope, session_id=str(uuid.uuid4()))
        if input_grant is not None:
            if self._inputs is None:
                raise CapabilityError(
                    "host_inputs_unavailable",
                    "Use --read-only with a host OpenShell scratch gateway or --snapshot with a CPU session gateway.",
                )
            await self._inputs.prepare(key, input_grant)
        try:
            state = await self._sessions.create(key.session_id)
        except BaseException:
            if input_grant is not None and self._inputs is not None:
                await self._inputs.release(key)
            raise
        return self._view(state)

    def _view(self, state: SessionState) -> dict[str, Any]:
        view = {"api_version": API_VERSION, **_session_view(state)}
        if self._inputs is not None and (options := self._inputs.input_options()):
            view["input_options"] = list(options)
            if snapshots := self._inputs.snapshot_ids(state.key):
                view["snapshot_ids"] = snapshots
        if self._inputs is not None and self._inputs.active(state.key):
            view["read_only_inputs"] = True
            if getattr(self._inputs.sandbox, "session_workspace", False) is True:
                view["input_kind"] = "snapshot"
        if self.gpu is not None:
            owner = execution_owner(state.key)
            if self.gpu.active(owner):
                view["pytorch"] = self.gpu.describe(owner)
        return view

    def environments(self) -> dict[str, Any]:
        """Show registered local devices, separately from per-session grants and probes."""
        return {"api_version": API_VERSION, "pytorch": self.gpu.inventory() if self.gpu else None}

    async def artifacts(self, session_id: str) -> dict[str, Any]:
        """List retained exports for a known session, including after detach."""
        state = await self._sessions.restore(session_id)
        files = await self.gpu.artifacts(execution_owner(state.key)) if self.gpu else []
        return {"api_version": API_VERSION, "session_id": session_id, "artifacts": files}

    async def provenance(
        self, session_id: str, limit: int = 50, before: str | None = None,
    ) -> dict[str, Any]:
        """List private execution records, including after detach or a gateway restart."""
        if type(limit) is not int or not 1 <= limit <= MAX_PAGE_SIZE:
            raise ValidationError("invalid_page_size", f"limit must be between 1 and {MAX_PAGE_SIZE}")
        state = await self._sessions.restore(session_id)
        store = self._sessions.stores.provenance
        if store is None:
            raise CapabilityError("provenance_unavailable", "Script history is unavailable")
        records, cursor = await store.list(state.key, limit, before)
        return {
            "api_version": API_VERSION, "session_id": session_id,
            "records": [record.to_dict() for record in records], "next_before": cursor,
        }

    async def workspace_diff(self, session_id: str, record_id: str) -> dict[str, Any]:
        """Retrieve one verified private export, independent of sandbox lifetime."""
        state = await self._sessions.restore(session_id)
        store = self._sessions.stores.provenance
        if store is None:
            raise CapabilityError("provenance_unavailable", "Script history is unavailable")
        patch = await store.load_patch(state.key, record_id)
        if patch is None:
            raise NotFoundError("patch_not_found", "No patch for this execution record")
        data = {
            "api_version": API_VERSION, "session_id": session_id, "record_id": record_id,
            "patch": patch, "patch_sha256": patch_sha256(patch),
        }
        if self._inputs is None:
            return data
        # A downloadable patch need not be eligible for local application. Only join
        # immutable, successful attempts from this same session and pinned input.
        export = await store.get(state.key, record_id)
        if (not export or export.state != "succeeded" or export.request.get("tool") != "workspace_diff"
                or export.result.get("patch_sha256") != data["patch_sha256"]
                or "policy_version" not in export.request
                or not valid_record_id(export.request.get("base_id"))):
            return data
        request = export.request
        index = request.get("input_index")
        work_id = request.get("work_id")
        if type(index) is not int or not 0 <= index < 8 or not work_id:
            return data
        base = await store.get(state.key, request["base_id"])
        if (not base or base.state != "succeeded" or base.request.get("tool") != "copy_project"
                or type(base.request.get("input_index")) is not int or base.request["input_index"] != index
                or base.result.get("base_sha256") != request.get("base_sha256")
                or base.request.get("work_id") != work_id
                or await asyncio.to_thread(_work_identity, self._inputs.work) != work_id):
            return data
        project = {
            "project_id": base.request.get("project_id"),
            "work_id": work_id,
            "base_sha256": request.get("base_sha256"),
            "workspace_sha256": export.result.get("workspace_sha256"),
            "policy_version": request["policy_version"],
            "expires_at": request.get("expires_at"),
            "verification_exit_code": export.result.get("verification_exit_code"),
        }
        if valid_project_metadata(project):
            data["project"] = project
        return data

    async def cancel_script(self, session_id: str) -> None:
        """Wait for terminal worker cleanup without deleting the conversation."""
        state = await self._sessions.restore(session_id)
        if self.gpu is None:
            raise CapabilityError("gpu_unavailable", "GPU scripts are disabled")
        await self.gpu.cancel(execution_owner(state.key))

    async def list(self, limit: int, cursor: str | None) -> dict[str, Any]:
        """Return one page of sessions, newest activity first."""
        if not 0 < limit <= MAX_PAGE_SIZE:
            raise ValidationError("invalid_page_size", f"limit must be between 1 and {MAX_PAGE_SIZE}")
        page = await self._sessions.list(
            SessionQuery(scope=self._sessions.binding.scope, limit=limit, cursor=cursor)
        )
        return {
            "api_version": API_VERSION,
            "sessions": [_summary_view(item) for item in page.items],
            "next_cursor": page.next_cursor,
        }

    async def get(self, session_id: str) -> dict[str, Any]:
        """Return session metadata."""
        state = await self._sessions.restore(session_id)
        return self._view(state)

    async def messages(self, session_id: str) -> dict[str, Any]:
        """Return the public conversation history in transcript order."""
        state = await self._sessions.restore(session_id)
        return {
            "api_version": API_VERSION,
            "session_id": session_id,
            "messages": [_message_view(message) for message in state.transcript],
        }

    async def delete(self, session_id: str) -> None:
        """Delete a session at its current version; the store may refuse to drop retained work."""
        with self._input_change(session_id):
            state = await self._sessions.restore(session_id)
            await self._sessions.delete(state.key, state.version)
            if self._inputs is not None:
                await self._inputs.release(state.key)

    async def attach_input(self, session_id: str, token: str) -> dict[str, Any]:
        """Claim an interactive grant for the selected existing session only."""
        if self._inputs is None or not self._inputs.input_options():
            raise CapabilityError("host_inputs_unavailable", "Interactive inputs are not available here")
        with self._input_change(session_id):
            state = await self._sessions.restore(session_id)
            receipt = await self._inputs.attach(state.key, token)
            return {"api_version": API_VERSION, "session_id": session_id, "input": receipt}

    async def detach_inputs(self, session_id: str) -> None:
        """Revoke input access without deleting a conversation or its retained invocations."""
        with self._input_change(session_id):
            state = await self._sessions.restore(session_id)
            if self._inputs is not None:
                await self._inputs.release(state.key)

    async def plans(self, session_id: str) -> dict[str, Any]:
        """Fail explicitly: plans are not implemented, so no list can be reported honestly."""
        await self._sessions.restore(session_id)
        raise _plans_not_implemented()

    async def plan(self, session_id: str, plan_id: str) -> dict[str, Any]:
        """Fail explicitly: plans are not implemented."""
        await self._sessions.restore(session_id)
        raise _plans_not_implemented()


def _plans_not_implemented() -> CapabilityError:
    return CapabilityError(PLANS_NOT_IMPLEMENTED, "Plans are not implemented yet")


def plan_progress(runtime: "PlanRuntime | None", session_id: str, now: float | None = None) -> dict[str, Any]:
    """The live progress of the session's plans, as the plan threads last saw them (no backend call,
    so an open chat may poll it every few seconds): each executing plan with its status, run time,
    attempt, gear and steps (``_executing_view``), then each queued plan with its place in the
    queue of every session's plans (``_queue_place``), then each failed plan waiting for its automatic
    resume (``resume_at``). Empty without a plan runtime."""
    progress = runtime.progress(session_id) if runtime is not None else {}
    now = time.time() if now is None else now
    plans = [_executing_view(item["status"], item["read_at"], now) for item in progress.get("executing", ())]
    plans += [
        {"plan_id": item["plan_id"], "status": "queued", **_queue_place(item, now), **_execution_fields(item)}
        for item in progress.get("queued", ())
    ]
    plans += [
        {"plan_id": item["plan_id"], "status": "failed", "resume_at": item["resume_at"]}
        for item in progress.get("resuming", ())
    ]
    return {"api_version": API_VERSION, "session_id": session_id, "plans": plans}


def _executing_view(status: Mapping[str, Any], read_at: float, now: float) -> dict[str, Any]:
    """An executing plan's progress from the status the plan executor last read (``read_at``):
    ``elapsed_seconds`` since it started, the ``attempt`` of ``max_attempts`` (teachers) and the
    gear ``stage`` running; while its run is prepared, the ``phase`` (without a stage, why the plan runs);
    once it runs, ``steps_done`` of ``steps_total``, every step with its status and attempt (``steps``), the
    ``running`` steps, the ``next_step`` and the DEFT ``round``."""
    active = status.get("active") or {}
    progress = active.get("progress") or {}
    budget = status.get("budget") or {}
    started = _epoch(status.get("started_at"))
    why = status.get("reason") if status["status"] == "running" and not active else None
    return {
        "plan_id": status["plan_id"],
        "status": status["status"],
        "next": status.get("next"),
        "elapsed_seconds": None if started is None else max(0, round(now - started)),
        "attempt": active.get("attempt"),
        "max_attempts": budget.get("max_teachers"),
        "stage": active.get("stage"),
        "phase": progress.get("phase") or why,
        "steps_done": progress.get("steps_done"),
        "steps_total": progress.get("steps_total"),
        "steps": [dict(step) for step in progress.get("steps") or ()],
        "running": list(progress.get("running") or ()),
        "next_step": progress.get("next"),
        "round": progress.get("round"),
        "seconds_left": budget.get("seconds_left"),
        "updated_at": datetime.fromtimestamp(read_at, timezone.utc).isoformat(timespec="seconds"),
        **_execution_fields(status),
    }


def _queue_place(item: Mapping[str, Any], now: float) -> dict[str, Any]:
    """A queued plan's ``position`` (1: next to start) of ``queue_length`` and its
    ``estimated_wait_seconds`` (None: not known), less the time since the scheduler estimated it."""
    place = {key: item[key] for key in ("position", "queue_length") if key in item}
    if "estimated_wait_seconds" in item:
        wait, at = item["estimated_wait_seconds"], item.get("estimated_at")
        if wait is not None and at is not None:
            wait = max(0, round(wait - max(0.0, now - at)))
        place["estimated_wait_seconds"] = wait
    return place


def _execution_fields(item: Mapping[str, Any]) -> dict[str, Any]:
    """Preserve the service's configured constraints and observed-enforcement disclosure verbatim."""
    return {key: item[key] for key in ("execution_constraints", "execution_disclosure") if key in item}


def _epoch(text: Any) -> float | None:
    if not isinstance(text, str):
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None

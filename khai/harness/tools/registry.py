# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact-version tool registration; executable bindings never enter model requests."""

import hashlib
import inspect
import json
import math
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol

from khai.core.contracts.scope import SessionKey
from khai.core.contracts.tools import ToolCall, ToolDefinition, ToolFailure, ToolResult
from khai.core.errors import ConflictError, NotFoundError, ValidationError
from khai.core.validation import digest, require_non_empty
from khai.harness.agents.definitions import ToolRef

if TYPE_CHECKING:
    from khai.harness.agents.task_agent import AgentRun
    from khai.harness.context.checkpoints import CheckpointSink, LoopCheckpoint
    from khai.harness.tools.processes import ProcessGroup

DEFAULT_MAX_OUTPUT_BYTES = 64 * 1024


def execution_owner(session: SessionKey) -> str:
    """Stable private workspace identity for all invocations in a fully scoped session."""
    return digest({"session": session.to_dict()})


class ToolEffect(str, Enum):
    """Trusted implementation policy; retryability never proves effect safety."""

    UNKNOWN = "unknown"
    READ_ONLY = "read_only"
    SIDE_EFFECTING = "side_effecting"


@dataclass
class ToolContext:
    """What one agent turn's tools act for and hand back to the caller (never model arguments).

    ``owner`` is whose khai.cv plans the tools may see and change, and ``session`` the chat
    session the turn belongs to (it scopes retrieval for the agents the tools start).
    ``agent_runs`` collects the agent runs that agent tools started during the turn (the CV
    agent's), so the caller can persist them, at most ``max_handoffs`` of them (the run's limit);
    ``created_plan_id`` is the last plan a khai.cv action created; ``posted_command`` is whether a
    ``plan-command`` action posted a plan command. ``invocation_id`` is local runtime identity;
    ``checkpoint`` persists original private progress before external effects, and
    ``last_checkpoint``, the last checkpoint ``checkpoint`` saved, lets failure handling preserve
    pending calls without inventing results (a call whose checkpoint was never saved never ran).
    ``user_prompts`` are the conversation's user prompts up to this turn's, oldest first
    (``{"message_id", "text"}``; a sub-agent's run sees its turn's): a plan the turn creates keeps those
    since the conversation's plan before it in its record (``plan.json``), and a proposal or plan
    command the turn makes names the last, this turn's, as the request it came from. ``handoff`` is the
    task that an agent's run was handed (its ``to_input()``: the CV agent's ``instruction`` and
    ``intent``, the plan supervisor's ``plan_id``), None in the gateway agent's own turn.
    """

    owner: str
    session: SessionKey | None = None
    agent_runs: list["AgentRun"] = field(default_factory=list)
    max_handoffs: int = 0
    created_plan_id: str | None = None
    posted_command: bool = False
    invocation_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    parent_invocation_id: str | None = None
    checkpoint: "CheckpointSink | None" = field(default=None, repr=False)
    last_checkpoint: "LoopCheckpoint | None" = field(default=None, repr=False)
    # Tool-supplied facts for the public reply, shared across handoffs within this turn.
    reply_notices: dict[str, str] = field(default_factory=dict)
    user_prompts: tuple[Mapping[str, str], ...] = ()
    handoff: Mapping[str, Any] | None = None
    # Told each tool call about to run: its name and a public progress description.
    on_tool: Callable[[str, str], None] | None = field(default=None, repr=False)
    allowed_skills: tuple[str, ...] = ()
    # Workflow guides read in this invocation. An operation is a file of its workflow.
    loaded_skills: set[str] = field(default_factory=set, repr=False)
    # Private, turn-local observer. Only validated calls reach it, first at dispatch, then at completion.
    on_tool_activity: Callable[[ToolCall, ToolResult | None], None] | None = field(default=None, repr=False)
    on_script_progress: Callable[[dict[str, Any]], None] | None = field(default=None, repr=False)

    # Private to this invocation. Shared by callback-only dataclass replacements.
    script_timeouts: dict[tuple[str, str, str], int] = field(default_factory=dict, repr=False)
    processes: "ProcessGroup | None" = field(default=None, repr=False)

    @property
    def execution_owner(self) -> str:
        """Scope scratch by full session key. Keep sessionless tools in a separate namespace."""
        return execution_owner(self.session) if self.session is not None else digest({"owner": self.owner})


class ToolHandler(Protocol):
    """An injected async implementation; own/cancel all resources it starts."""

    async def __call__(
        self, arguments: Mapping[str, Any], context: ToolContext
    ) -> Mapping[str, Any] | ToolFailure:
        """Return the output object, or a definite failure (nothing changed)."""
        ...


@dataclass(frozen=True, kw_only=True)
class BoundTool:
    """One immutable definition/implementation binding, with an optional stricter timeout.

    ``interrupted``: for a tool whose calls end with the gateway, the result of a call that was still
    running when the gateway stopped (``ToolDispatcher.reconcile``)."""

    definition: ToolDefinition
    handler: ToolHandler
    timeout_seconds: float | None = None
    effect: ToolEffect = ToolEffect.UNKNOWN
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES
    implementation_version: str | None = None
    interrupted: ToolFailure | None = None
    private_arguments: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.definition, ToolDefinition):
            raise ValidationError("invalid_tool_binding", "Expected a typed tool definition")
        if inspect.isclass(self.handler) or not (
            inspect.iscoroutinefunction(self.handler)
            or inspect.iscoroutinefunction(getattr(self.handler, "__call__", None))
        ):
            raise ValidationError("invalid_tool_handler", "Tools require an async callable")
        limit = self.timeout_seconds
        if limit is not None and (
            type(limit) not in (float, int) or not math.isfinite(limit) or limit <= 0
        ):
            raise ValidationError("invalid_timeout", "Tool timeout must be finite and positive")
        if type(self.effect) is not ToolEffect:
            raise ValidationError("invalid_tool_effect", "Tool effect policy must be explicit and typed")
        if type(self.max_output_bytes) is not int or self.max_output_bytes <= 0:
            raise ValidationError("invalid_tool_output_limit", "Tool output byte limit must be positive")
        if self.implementation_version is not None:
            require_non_empty("implementation_version", self.implementation_version)
        if limit is not None:
            object.__setattr__(self, "timeout_seconds", float(limit))

    @property
    def ref(self) -> ToolRef:
        return ToolRef(name=self.definition.name, version=self.definition.version)


class ToolRegistry:
    """Append-only registry; never replace a published name/version binding.

    Composition registers implementations. Each request selects exact versions
    from its immutable agent definition, rejecting two versions with one visible name.
    """

    def __init__(self, bindings: tuple[BoundTool, ...] = ()) -> None:
        self._bindings: dict[tuple[str, str], BoundTool] = {}
        for binding in bindings:
            self.register(binding)

    def register(self, binding: BoundTool) -> None:
        if not isinstance(binding, BoundTool):
            raise ValidationError("invalid_tool_binding", "Expected a bound tool")
        key = (binding.ref.name, binding.ref.version)
        if key in self._bindings:
            raise ConflictError("duplicate_tool_binding", "Tool name/version is already registered")
        self._bindings[key] = binding

    def resolve(self, ref: ToolRef) -> BoundTool:
        if not isinstance(ref, ToolRef):
            raise ValidationError("invalid_tool_reference", "Expected an exact tool reference")
        try:
            return self._bindings[(ref.name, ref.version)]
        except KeyError:
            raise NotFoundError("unknown_tool", "The exact tool version is not registered") from None

    def select(self, refs: tuple[ToolRef, ...]) -> tuple[BoundTool, ...]:
        bindings = tuple(self.resolve(ref) for ref in refs)
        names = [binding.ref.name for binding in bindings]
        if len(names) != len(set(names)):
            raise ValidationError("ambiguous_tool_versions", "Select one version per model-visible name")
        return bindings

    def definitions(self, refs: tuple[ToolRef, ...]) -> tuple[ToolDefinition, ...]:
        return tuple(binding.definition for binding in self.select(refs))

    def fingerprint(self, refs: tuple[ToolRef, ...]) -> str:
        """Bind reviewed tool metadata and execution policy across a restore.

        The implementation version is a composition promise, not a hash of
        Python code. Change it when an implementation changes under a tool pin.
        """
        payload = [
            {
                "definition": binding.definition.to_dict(),
                "effect": binding.effect.value,
                "timeout_seconds": binding.timeout_seconds,
                "max_output_bytes": binding.max_output_bytes,
                "implementation_version": binding.implementation_version or binding.ref.version,
            }
            for binding in self.select(refs)
        ]
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

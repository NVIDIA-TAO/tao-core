# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit immutable agent configuration and exact-version resolution.

The application builds one ``AgentDefinition`` per agent (Intake, the CV agent, the plan
supervisor) and resolves them by exact reference (``AgentCatalog``); the agents, the context
builder and the tool loop read everything from it. A definition holds no provider client and no
executable handler.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import AgentModelConfig, Role
from khai.core.errors import ConflictError, NotFoundError, ValidationError
from khai.core.validation import require_non_empty, validate_json, validate_schema
from khai.harness.agents.retrieval import RetrievalPolicy
from khai.harness.context.summaries import CompactionPolicy
from khai.harness.cv.schema import digest

if TYPE_CHECKING:
    from khai.harness.tools.dispatcher import ToolDispatcher

_TOOL_NAME_PATTERN = re.compile(r"[a-zA-Z0-9_-]{1,64}")


@dataclass(frozen=True, kw_only=True)
class ToolRef:
    """Identify the exact registered implementation allowed for an agent."""

    name: str
    version: str

    def __post_init__(self) -> None:
        require_non_empty("name", self.name)
        require_non_empty("version", self.version)
        if _TOOL_NAME_PATTERN.fullmatch(self.name) is None:
            raise ValidationError("invalid_tool_name", "Tool name violates the portability policy")


def _require_count(name: str, value: int, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValidationError("invalid_limits", "Expected an integer execution limit", {"field": name})


def _require_timeout(name: str, value: float) -> None:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValidationError("invalid_limits", "Expected a finite positive timeout", {"field": name})


@dataclass(frozen=True, kw_only=True)
class ExecutionLimits:
    """Per-invocation budgets; context reserve excludes model output tokens.

    ``max_model_turns`` model calls and ``max_tool_calls`` tool calls per invocation, each model
    call within ``model_timeout_seconds``, each tool call within ``tool_timeout_seconds`` (unless
    its binding sets less) and the whole invocation within ``invocation_timeout_seconds``.
    ``max_handoffs`` sub-agent runs per invocation. A model request may use ``max_context_tokens``
    in all, of which the model's output and ``context_reserve_tokens`` (room for the next round's
    tool results) are kept free. Zero tool/handoff limits explicitly disable those operations.
    """

    max_model_turns: int
    max_tool_calls: int
    max_handoffs: int
    max_context_tokens: int
    context_reserve_tokens: int
    model_timeout_seconds: float
    tool_timeout_seconds: float
    invocation_timeout_seconds: float

    def __post_init__(self) -> None:
        _require_count("max_model_turns", self.max_model_turns, 1)
        _require_count("max_tool_calls", self.max_tool_calls, 0)
        _require_count("max_handoffs", self.max_handoffs, 0)
        _require_count("max_context_tokens", self.max_context_tokens, 1)
        _require_count("context_reserve_tokens", self.context_reserve_tokens, 0)
        if self.context_reserve_tokens >= self.max_context_tokens:
            raise ValidationError("invalid_limits", "Context reserve must leave input capacity")
        for name in ("model_timeout_seconds", "tool_timeout_seconds", "invocation_timeout_seconds"):
            _require_timeout(name, getattr(self, name))
            object.__setattr__(self, name, float(getattr(self, name)))


@dataclass(frozen=True, kw_only=True)
class ToolChoicePolicy:
    """When the tool loop makes the model call a tool (``LLMRequest.tool_choice``).

    Some endpoints rarely call tools on their own: they write what they would do (or claim it was
    done) as text. ``require_until``: every model call must call a tool until one of these tools
    succeeded in the run or a tool call failed; from then on the model chooses (it may fix the
    refused call, or report the refusal). Forcing past a refusal made models loop on read-only
    calls until ``tool_rounds_exhausted``. ``retry_tool`` with ``retry_markers``: when a reply calls no tool,
    holds every marker at the start of a line (outside ``<think>`` blocks) and ``retry_tool`` was not
    called in the run, the same request is sent once more, forcing ``retry_tool``.
    """

    require_until: tuple[str, ...] = ()
    retry_tool: str | None = None
    retry_markers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in (*self.require_until, *((self.retry_tool,) if self.retry_tool else ())):
            if _TOOL_NAME_PATTERN.fullmatch(name) is None:
                raise ValidationError("invalid_tool_choice", "Tool choice names an invalid tool")
        if bool(self.retry_tool) != bool(self.retry_markers):
            raise ValidationError("invalid_tool_choice", "A retry tool needs its markers")
        for marker in self.retry_markers:
            require_non_empty("retry_markers", marker)


def _freeze_schema_value(value: Any) -> Any:
    """Copy finite JSON into immutable containers without a core-private import."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise ValidationError("invalid_schema", "Schema object keys must be strings")
        return MappingProxyType({key: _freeze_schema_value(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze_schema_value(item) for item in value)
    raise ValidationError("invalid_schema", "Schema must contain only finite JSON values")


@dataclass(frozen=True, kw_only=True)
class AgentDefinition:
    """Configure an agent without executing providers, tools, or handoffs.

    The application chooses identities, prompts, model settings and gateway
    routing. Configuration contains no provider clients or executable handlers.

    ``task_name`` names the agent's invocations (default: the agent's name). Only the ``gateway``
    agent (Intake) sees the public conversation (its last ``history_messages``) and user memory;
    internal agents get their structured task only, checked against ``input_schema``.
    """

    ref: AgentRef
    instructions: str
    instruction_role: Role
    model: AgentModelConfig
    limits: ExecutionLimits
    allowed_tools: tuple[ToolRef, ...] = ()
    handoff_targets: tuple[AgentRef, ...] = ()
    input_schema: Mapping[str, Any] | None = field(default=None, repr=False)
    output_schema: Mapping[str, Any] | None = field(default=None, repr=False)
    retrieval: RetrievalPolicy | None = None
    task_name: str = ""
    gateway: bool = False
    history_messages: int = 0
    compaction: CompactionPolicy | None = None
    tool_choice: ToolChoicePolicy | None = None

    def __post_init__(self) -> None:
        _require_instance("ref", self.ref, AgentRef)
        require_non_empty("instructions", self.instructions)
        if type(self.instruction_role) is not Role or self.instruction_role not in (
            Role.SYSTEM,
            Role.DEVELOPER,
        ):
            raise ValidationError(
                "invalid_instruction_role", "Instructions require system or developer role"
            )
        _require_instance("model", self.model, AgentModelConfig)
        _require_instance("limits", self.limits, ExecutionLimits)
        if (
            self.model.max_output_tokens + self.limits.context_reserve_tokens
            >= self.limits.max_context_tokens
        ):
            raise ValidationError(
                "invalid_context_capacity", "Model output and safety reserve must leave input capacity"
            )
        _require_tuple("allowed_tools", self.allowed_tools, ToolRef)
        _require_tuple("handoff_targets", self.handoff_targets, AgentRef)
        names = [tool.name for tool in self.allowed_tools]
        if len(names) != len(set(names)):
            raise ValidationError(
                "duplicate_tool_name", "An agent may expose only one version of each tool"
            )
        if len(self.handoff_targets) != len(set(self.handoff_targets)):
            raise ValidationError(
                "duplicate_handoff_target", "Handoff targets must be unique exact references"
            )

        if self.compaction is not None:
            _require_instance("compaction", self.compaction, CompactionPolicy)
        if self.tool_choice is not None:
            _require_instance("tool_choice", self.tool_choice, ToolChoicePolicy)
            chosen = {*self.tool_choice.require_until, self.tool_choice.retry_tool} - {None}
            if not chosen <= set(names):
                raise ValidationError("invalid_tool_choice", "A tool choice must name an allowed tool")
        if self.retrieval is not None:
            _require_instance("retrieval", self.retrieval, RetrievalPolicy)
        for name in ("input_schema", "output_schema"):
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, Mapping):
                raise ValidationError("invalid_schema", "Agent schema must be an object")
            try:
                schema = _freeze_schema_value(value)
            except RecursionError as error:
                raise ValidationError("invalid_schema", "Output schema must be acyclic JSON") from error
            validate_schema(schema)
            if schema.get("type") != "object":
                raise ValidationError(
                    f"invalid_{name}", "Agent input/output schemas must declare an object"
                )
            object.__setattr__(self, name, schema)
        if not self.task_name:
            object.__setattr__(self, "task_name", self.ref.name)
        _require_count("history_messages", self.history_messages, 0)
        if self.history_messages and not self.gateway:
            raise ValidationError(
                "internal_agent_history", "Only the gateway agent receives the conversation"
            )

    def require_input(self, value: Mapping[str, Any]) -> None:
        """Validate structured task input without selecting domain semantics.

        Concrete agents supply their own schema. The framework does not infer a
        TaskSpec, confirm it for the user, or compile a CV plan here.
        """
        if self.input_schema is not None:
            validate_json(value, self.input_schema)

    @property
    def input_budget(self) -> int:
        """Tokens a request may use for its input: the context less the output and the reserve."""
        return (
            self.limits.max_context_tokens
            - self.model.max_output_tokens
            - self.limits.context_reserve_tokens
        )

    def fingerprint(self, dispatcher: ToolDispatcher) -> str:
        """Identify everything behind the agent's replies: the definition and its tool bindings."""
        # ``tool_choice`` only when set, so definitions without one keep their fingerprints.
        choice = {} if self.tool_choice is None else {"tool_choice": asdict(self.tool_choice)}
        return digest(
            {
                **choice,
                "agent": self.ref.to_dict(),
                "task_name": self.task_name,
                "instructions": self.instructions,
                "instruction_role": self.instruction_role.value,
                "model": self.model.to_dict(),
                "limits": asdict(self.limits),
                "tools": dispatcher.binding_fingerprint(self.allowed_tools),
                "handoff_targets": [target.to_dict() for target in self.handoff_targets],
                "input_schema": _thaw(self.input_schema),
                "output_schema": _thaw(self.output_schema),
                "gateway": self.gateway,
                "history_messages": self.history_messages,
                "compaction": None if self.compaction is None else asdict(self.compaction),
                "retrieval": None
                if self.retrieval is None
                else asdict(self.retrieval, dict_factory=_plain),
            }
        )


def _require_instance(name: str, value: Any, expected: type) -> None:
    if not isinstance(value, expected):
        raise ValidationError("invalid_definition", "Unexpected configuration type", {"field": name})


def _require_tuple(name: str, value: Any, expected: type) -> None:
    if type(value) is not tuple or any(not isinstance(item, expected) for item in value):
        raise ValidationError(
            "invalid_definition", "Expected a tuple of typed references", {"field": name}
        )


def _thaw(value: Any) -> Any:
    """A frozen schema as plain JSON (for the fingerprint)."""
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def _plain(items: list[tuple[str, Any]]) -> dict[str, Any]:
    """``asdict`` with enum members as their values and tuples as lists (JSON for the digest)."""
    return {
        key: value.value
        if isinstance(value, Enum)
        else list(value)
        if isinstance(value, tuple)
        else value
        for key, value in items
    }


@dataclass(frozen=True, kw_only=True)
class AgentCatalog:
    """Resolve reviewed immutable definitions by exact name and version."""

    definitions: tuple[AgentDefinition, ...]
    _by_ref: Mapping[AgentRef, AgentDefinition] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _require_tuple("definitions", self.definitions, AgentDefinition)
        definitions: dict[AgentRef, AgentDefinition] = {}
        for definition in self.definitions:
            if definition.ref in definitions:
                raise ConflictError("duplicate_agent", "An exact agent reference is already registered")
            definitions[definition.ref] = definition
        object.__setattr__(self, "_by_ref", MappingProxyType(definitions))

    def resolve(self, ref: AgentRef) -> AgentDefinition:
        """Reject unknown versions rather than silently selecting another agent."""
        _require_instance("ref", ref, AgentRef)
        try:
            return self._by_ref[ref]
        except KeyError as error:
            raise NotFoundError("unknown_agent", "Agent definition is not registered") from error

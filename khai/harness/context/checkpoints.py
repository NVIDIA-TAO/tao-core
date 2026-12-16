# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private tool-loop progress handed to the host's durable checkpoint callback."""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from khai.core.contracts.invocations import AgentPhase
from khai.core.contracts.llm import Message
from khai.core.contracts.scope import SessionKey
from khai.harness.agents.definitions import AgentDefinition
from khai.harness.context.summaries import ContextSummary


@dataclass(frozen=True, kw_only=True)
class LoopCheckpoint:
    """Original messages, never compacted replacements; summaries are separate derived state:
    the history and exchange summaries, and ``result_summaries``, the summaries of long tool
    results by call id.

    A waiting model/tool phase is evidence of uncertain work, not permission to
    replay a model request or tool effect after a crash. The host owns persistence.
    """

    invocation_id: str
    definition: AgentDefinition
    definition_fingerprint: str
    task: Mapping[str, Any] = field(repr=False)
    session: SessionKey | None
    exchange: tuple[Message, ...] = field(repr=False)
    phase: AgentPhase
    model_turns: int = 0
    tool_calls: int = 0
    summary_calls: int = 0
    parent_invocation_id: str | None = None
    history_summary: ContextSummary | None = field(default=None, repr=False)
    exchange_summary: ContextSummary | None = field(default=None, repr=False)
    result_summaries: Mapping[str, str] = field(default_factory=dict, repr=False)

    def to_state(self) -> dict[str, Any]:
        """Protected checkpoint metadata; this includes summary content, not telemetry."""
        return {
            "compaction_state_version": 1,
            "config_fingerprint": self.definition_fingerprint,
            "model_turns": self.model_turns,
            "tool_calls": self.tool_calls,
            "summary_calls": self.summary_calls,
            "history_summary": (
                None if self.history_summary is None else self.history_summary.to_dict()
            ),
            "exchange_summary": (
                None if self.exchange_summary is None else self.exchange_summary.to_dict()
            ),
            "result_summaries": dict(self.result_summaries),
        }


CheckpointSink = Callable[[LoopCheckpoint], Awaitable[None]]


class CheckpointPersistenceError(RuntimeError):
    """A failed checkpoint fences the loop; never normalize it to a tool result."""

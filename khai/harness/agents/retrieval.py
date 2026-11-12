# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable per-agent retrieval configuration; text guides relevance, never authority."""

import math
from dataclasses import dataclass, field
from enum import Enum

from khai.core.contracts.exchanges import AgentTask
from khai.core.contracts.knowledge import KnowledgeQuery
from khai.core.contracts.memory import MemoryQuery
from khai.core.contracts.retrieval import require_filter_values, require_retrieval_limit
from khai.core.contracts.scope import SessionKey
from khai.core.errors import ValidationError
from khai.core.validation import require_non_empty

DEFAULT_MAX_QUERY_CHARS = 4096
MAX_KNOWLEDGE_QUERIES = 8
MAX_KNOWLEDGE_RESULTS = 100


class RetrievalFailureMode(str, Enum):
    REQUIRED = "required"
    OMIT_UNAVAILABLE = "omit_unavailable"


@dataclass(frozen=True, kw_only=True)
class RetrievalQuery:
    """Use configured text or one explicitly selected top-level task string.

    A selected field affects keyword relevance only. Model/user text cannot set
    collections, ownership, sharing, versions, limits or other trusted filters.
    No prompt or private history is selected implicitly.
    """

    text: str | None = field(default=None, repr=False)
    task_field: str | None = None
    max_chars: int = DEFAULT_MAX_QUERY_CHARS

    def __post_init__(self) -> None:
        if (self.text is None) == (self.task_field is None):
            raise ValidationError(
                "invalid_retrieval_query", "Configure exactly one text or task-field query"
            )
        for name in ("text", "task_field"):
            value = getattr(self, name)
            if value is not None:
                require_non_empty(name, value)
        if type(self.max_chars) is not int or self.max_chars <= 0:
            raise ValidationError("invalid_retrieval_query", "Query character limit must be positive")
        if self.text is not None and len(self.text) > self.max_chars:
            raise ValidationError(
                "retrieval_query_too_large", "Configured query exceeds its character bound"
            )

    def resolve(self, task: AgentTask) -> str:
        """Reject missing/non-text opted-in fields without copying other task content."""
        text = self.text if self.text is not None else task.input.get(self.task_field)
        require_non_empty("retrieval_query", text)
        if len(text) > self.max_chars:
            raise ValidationError("retrieval_query_too_large", "Task query exceeds its character bound")
        return text


@dataclass(frozen=True, kw_only=True)
class MemoryRetrieval:
    query: RetrievalQuery
    include_cross_session: bool = False
    limit: int = 5
    kinds: tuple[str, ...] = ()
    source_versions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.query, RetrievalQuery) or type(self.include_cross_session) is not bool:
            raise ValidationError(
                "invalid_memory_policy", "Memory policy requires explicit typed query and sharing"
            )
        require_retrieval_limit(self.limit)
        for name in ("kinds", "source_versions"):
            values = getattr(self, name)
            if type(values) is not tuple:
                raise ValidationError("invalid_memory_policy", "Memory filters must be immutable tuples")
            require_filter_values(name, values)

    def for_task(self, task: AgentTask, session: SessionKey) -> MemoryQuery:
        return MemoryQuery(
            session=session,
            text=self.query.resolve(task),
            include_cross_session=self.include_cross_session,
            limit=self.limit,
            kinds=self.kinds,
            source_versions=self.source_versions,
        )


@dataclass(frozen=True, kw_only=True)
class KnowledgeRetrieval:
    query: RetrievalQuery
    collections: tuple[str, ...]
    snapshots: tuple[str, ...] = ()
    source_versions: tuple[str, ...] = ()
    task: str | None = None
    model: str | None = None
    stage: str | None = None
    limit: int = 5
    failure_mode: RetrievalFailureMode | None = None

    def __post_init__(self) -> None:
        if self.failure_mode is not None and type(self.failure_mode) is not RetrievalFailureMode:
            raise ValidationError("invalid_knowledge_policy", "Knowledge failure mode must be typed")
        if not isinstance(self.query, RetrievalQuery) or not self.collections:
            raise ValidationError(
                "invalid_knowledge_policy", "Knowledge policy requires query and named collections"
            )
        require_retrieval_limit(self.limit)
        for name in ("collections", "snapshots", "source_versions"):
            values = getattr(self, name)
            if type(values) is not tuple:
                raise ValidationError(
                    "invalid_knowledge_policy", "Knowledge filters must be immutable tuples"
                )
            require_filter_values(name, values)
        for name in ("task", "model", "stage"):
            value = getattr(self, name)
            if value is not None:
                require_non_empty(name, value)

    def for_task(self, task: AgentTask, session: SessionKey) -> KnowledgeQuery:
        return KnowledgeQuery(
            session=session,
            text=self.query.resolve(task),
            collections=self.collections,
            snapshots=self.snapshots,
            source_versions=self.source_versions,
            task=self.task,
            model=self.model,
            stage=self.stage,
            limit=self.limit,
        )


@dataclass(frozen=True, kw_only=True)
class RetrievalPolicy:
    """Definition-versioned retrieval bounds; missing sources are disabled.

    ``knowledge`` remains the first source for existing definitions. Additional
    ``knowledge_queries`` run independently in tuple order; their configured limits
    total at most 100. Each knowledge source may override the overall failure mode.
    """

    timeout_seconds: float
    max_content_chars: int
    memory: MemoryRetrieval | None = None
    knowledge: KnowledgeRetrieval | None = None
    failure_mode: RetrievalFailureMode = RetrievalFailureMode.REQUIRED
    knowledge_queries: tuple[KnowledgeRetrieval, ...] = ()

    @property
    def knowledge_sources(self) -> tuple[KnowledgeRetrieval, ...]:
        """Knowledge queries in deterministic priority order, legacy source first."""
        return (() if self.knowledge is None else (self.knowledge,)) + self.knowledge_queries

    def __post_init__(self) -> None:
        if type(self.knowledge_queries) is not tuple or any(
            not isinstance(source, KnowledgeRetrieval) for source in self.knowledge_queries
        ):
            raise ValidationError("invalid_retrieval_policy", "Knowledge queries must be a typed tuple")
        if self.memory is None and self.knowledge is None and not self.knowledge_queries:
            raise ValidationError("empty_retrieval_policy", "Retrieval policy must enable a source")
        for name, expected in (("memory", MemoryRetrieval), ("knowledge", KnowledgeRetrieval)):
            value = getattr(self, name)
            if value is not None and not isinstance(value, expected):
                raise ValidationError(
                    "invalid_retrieval_policy", "Retrieval source policy has an invalid type"
                )
        if (
            len(self.knowledge_sources) > MAX_KNOWLEDGE_QUERIES
            or sum(source.limit for source in self.knowledge_sources) > MAX_KNOWLEDGE_RESULTS
        ):
            raise ValidationError(
                "knowledge_query_limit", "Knowledge queries exceed the aggregate count or result bound"
            )
        timeout = self.timeout_seconds
        if type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout <= 0:
            raise ValidationError(
                "invalid_retrieval_policy", "Retrieval timeout must be finite and positive"
            )
        if type(self.max_content_chars) is not int or self.max_content_chars <= 0:
            raise ValidationError(
                "invalid_retrieval_policy", "Aggregate retrieved-content bound must be positive"
            )
        if type(self.failure_mode) is not RetrievalFailureMode:
            raise ValidationError("invalid_retrieval_policy", "Retrieval failure mode must be typed")
        object.__setattr__(self, "timeout_seconds", float(timeout))

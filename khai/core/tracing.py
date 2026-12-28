# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An optional tracer: a scope per chat turn and agent run, and a span per tool and model call.

Apps attach one to the ``TelemetryRecorder`` they inject (``recorder.tracer``); without one, or
without a recorder, every call here runs the work unchanged. A tracer must never change the work's
outcome: its own failures stay inside it.
"""

import asyncio
import contextvars
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Protocol, TypeVar

T = TypeVar("T")


class ScopeStatus:
    """What a scope's owner reports at its end: a failure that did not raise (``fail``)."""

    def __init__(self) -> None:
        self.error_type: str | None = None

    def fail(self, error_type: str) -> None:
        self.error_type = error_type


class Tracer(Protocol):
    def agent_scope(
        self, name: str, *, input: Any = None, **metadata: Any
    ) -> AbstractContextManager[ScopeStatus]:
        """A named scope around one chat turn or agent run; it ends with an error status when the body
        raises or calls ``fail`` on the yielded status."""
        ...

    async def tool_call(
        self,
        name: str,
        arguments: Mapping[str, Any] | None,
        call_id: str,
        run: Callable[[], Awaitable[Any]],
        *,
        session_id: str | None,
    ) -> Any:
        """Run one tool call, traced, and return its result unchanged."""
        ...

    async def llm_call(
        self,
        payload: Mapping[str, Any],
        headers: Mapping[str, str],
        read: Callable[[], Awaitable[bytes]],
        *,
        responses_api: bool,
        session_id: str | None,
    ) -> bytes:
        """Run one model request, traced, and return the response body unchanged."""
        ...

    def child_context(self) -> "contextvars.Context | None":
        """The context to create a concurrent child task in (None: the default copy)."""
        ...


class NoTracer:
    """The tracer used when none is attached: it only runs the work."""

    def agent_scope(
        self, name: str, *, input: Any = None, **metadata: Any
    ) -> AbstractContextManager[ScopeStatus]:
        return nullcontext(ScopeStatus())

    async def tool_call(self, name, arguments, call_id, run, *, session_id):  # noqa: ANN001
        return await run()

    async def llm_call(self, payload, headers, read, *, responses_api, session_id):  # noqa: ANN001
        return await read()

    def child_context(self) -> "contextvars.Context | None":
        return None


def create_child_task(tracer: Tracer, coroutine: Coroutine[Any, Any, T]) -> "asyncio.Task[T]":
    """``asyncio.create_task`` in the tracer's child context, so concurrent tasks keep separate scopes."""
    context = tracer.child_context()
    if context is None:
        return asyncio.create_task(coroutine)
    return context.run(asyncio.create_task, coroutine)


NO_TRACER: Tracer = NoTracer()

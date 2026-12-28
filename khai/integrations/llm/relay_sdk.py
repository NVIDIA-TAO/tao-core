# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NeMo Relay's Python API as KHAI's tracer (``KHAI_NEMO_RELAY=true`` with ``KHAI_NEMO_RELAY_MODE=sdk``).

The gateway proxy only sees model calls, so its trace holds a whole chat session and has no tool
spans or agent names. This tracer gives one root scope per chat turn (or per plan-supervisor run), a
named Agent scope per agent run, a Tool span per tool call and an LLM span per model call. Every event
carries ``session_id`` metadata, which Relay exports as ``session.id``. The export uses the plugin
configuration the gateway mode writes (``plugins.toml``).

Tracing never changes KHAI's outcome: a failure inside Relay is logged and the work runs or returns
as it would untraced. The runtime is process-wide: the app starts it once and stops it at shutdown,
and it serves calls from any event loop (the CLI opens the app on its own loop, the gateway and the
plan executor run on others).
"""

import asyncio
import contextlib
import contextvars
import json
import logging
from collections.abc import Awaitable, Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

from khai.core._json import thaw_json
from khai.core.tracing import ScopeStatus

_LOGGER = logging.getLogger(__name__)
_IN_SCOPE: contextvars.ContextVar[bool] = contextvars.ContextVar("khai_relay_in_scope", default=False)
# Relay start, flush and close never hold KHAI's start or shutdown longer than this.
_LIFECYCLE_TIMEOUT_SECONDS = 10.0


class RelayTracer:
    """A ``khai.core.tracing.Tracer`` backed by NeMo Relay; inactive until ``start`` succeeds."""

    def __init__(self) -> None:
        self._activation: Any = None

    @property
    def active(self) -> bool:
        return self._activation is not None

    async def start(self, plugins_toml: Path) -> bool:
        """Start the Relay runtime with this plugin configuration; False (logged) when it cannot, or
        when its activation report shows no working observability component."""
        if self._activation is not None:
            return True
        try:
            import nemo_relay

            activation = await asyncio.wait_for(
                nemo_relay.plugin.initialize(
                    {"version": 1, "components": []}, additional_plugins_toml=str(plugins_toml)
                ),
                _LIFECYCLE_TIMEOUT_SECONDS,
            )
        except Exception as error:  # noqa: BLE001 - tracing must never stop KHAI
            _LOGGER.warning("NeMo Relay SDK did not start (%s); KHAI runs without tracing", error)
            return False
        try:
            problem = _report_problem(getattr(activation, "report", None))
        except Exception as error:  # noqa: BLE001 - an unreadable report is not a working export
            problem = f"unreadable activation report ({type(error).__name__})"
        if problem is not None:
            _LOGGER.warning("NeMo Relay SDK not used (%s); KHAI runs without tracing", problem)
            try:
                await asyncio.wait_for(activation.close(), _LIFECYCLE_TIMEOUT_SECONDS)
            except Exception as error:  # noqa: BLE001
                _LOGGER.warning("NeMo Relay close failed: %s", error or type(error).__name__)
            return False
        self._activation = activation
        _LOGGER.info("NeMo Relay SDK tracing on, exporting with %s", plugins_toml)
        return True

    async def stop(self) -> None:
        """Flush and close the Relay runtime; safe to call more than once."""
        activation, self._activation = self._activation, None
        if activation is None:
            return
        try:
            import nemo_relay

            await asyncio.wait_for(nemo_relay.subscribers.flush_async(), _LIFECYCLE_TIMEOUT_SECONDS)
        except Exception as error:  # noqa: BLE001 - includes the timeout: shutdown goes on
            _LOGGER.warning("NeMo Relay flush failed: %s", error or type(error).__name__)
        finally:
            try:
                await asyncio.wait_for(activation.close(), _LIFECYCLE_TIMEOUT_SECONDS)
            except Exception as error:  # noqa: BLE001
                _LOGGER.warning("NeMo Relay close failed: %s", error or type(error).__name__)

    @contextlib.contextmanager
    def agent_scope(self, name: str, *, input: Any = None, **metadata: Any) -> Iterator[ScopeStatus]:
        """A named Agent scope under the open one; outside any, a trace root on a scope stack of its own."""
        with contextlib.ExitStack() as owned:
            handle = None
            if self._activation is not None:
                try:
                    import nemo_relay

                    if not _IN_SCOPE.get():
                        owned.enter_context(nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()))
                    handle = nemo_relay.scope.push(
                        name, nemo_relay.ScopeType.Agent, metadata=_metadata(metadata), input=input
                    )
                    owned.callback(_IN_SCOPE.reset, _IN_SCOPE.set(True))
                except Exception as error:  # noqa: BLE001
                    _LOGGER.warning("NeMo Relay scope %s not opened: %s", name, error)
            status = ScopeStatus()
            output: dict[str, Any] = {"status": "ok"}
            end: dict[str, Any] | None = None
            try:
                yield status
            except BaseException as error:
                status.fail(type(error).__name__)
                raise
            finally:
                if status.error_type is not None:
                    output = {"status": "error", "error": status.error_type}
                    end = {"otel.status_code": "ERROR", "error.type": status.error_type}
                if handle is not None:
                    try:
                        import nemo_relay

                        nemo_relay.scope.pop(handle, output=output, metadata=end)
                    except Exception as error:  # noqa: BLE001
                        _LOGGER.warning("NeMo Relay scope %s not closed: %s", name, error)

    def child_context(self) -> Any:
        """For a concurrent child task inside an open scope: a copy of the current context with a fork of
        Relay's scope stack, so the child's spans nest under that scope. Outside any scope: None, and
        the child's first scope starts its own trace (a fork there would give it an unexported parent)."""
        if self._activation is None or not _IN_SCOPE.get():
            return None
        try:
            import nemo_relay

            return nemo_relay.fork_asyncio_context()
        except Exception as error:  # noqa: BLE001
            _LOGGER.warning("NeMo Relay child context not created: %s", error)
            return None

    async def _isolated(self, execute: Callable[[], Awaitable[Any]], holder: dict[str, Any]) -> Any:
        """Run one Relay execution, created and awaited in a child task with its own scope stack
        (concurrent callers never share one); a cancelled caller cancels the work it started and the
        Relay task together, and waits for both."""
        context = self.child_context()

        async def execution() -> Any:
            if context is not None:
                return await execute()
            import nemo_relay

            # no open scope to fork: the call gets a stack of its own
            with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
                return await execute()

        if context is None:
            relay = asyncio.ensure_future(execution())
        else:
            relay = context.run(asyncio.ensure_future, execution())
        try:
            return await asyncio.shield(relay)
        except asyncio.CancelledError:
            current = asyncio.current_task()
            cancelling = getattr(current, "cancelling", None)  # Python 3.11+ (nemo-relay needs 3.11)
            if cancelling is not None and cancelling() == 0 and relay.cancelled():
                raise _RelayCancelled() from None  # Relay cancelled its own task: the work's outcome stands
            work = holder.get("task")
            for task in (work, relay):
                if task is not None and not task.done():
                    task.cancel()
            await asyncio.gather(*(t for t in (work, relay) if t is not None), return_exceptions=True)
            raise

    async def tool_call(
        self,
        name: str,
        arguments: Mapping[str, Any] | None,
        call_id: str,
        run: Callable[[], Awaitable[Any]],
        *,
        session_id: str | None,
    ) -> Any:
        """Run one tool call as a Relay Tool span; the tool runs exactly once, traced or not."""
        if self._activation is None:
            return await run()
        import nemo_relay

        holder: dict[str, Any] = {}

        async def invoke(_args: Any) -> Any:
            # The work runs once, in a task this call owns, so a cancelled caller can stop it and wait;
            # Relay calling the callback again gets the same work.
            task = holder.get("task")
            if task is None:
                task = holder["task"] = asyncio.ensure_future(run())
            result = await asyncio.shield(task)
            try:
                payload = _tool_json(result)
            except Exception:  # noqa: BLE001 - an unserializable result is still the tool's result
                payload = {"unserializable_result": True}
            if getattr(result, "failure", None) is not None:
                raise _ToolFailed(payload)  # Relay ends the span with an error; the result is returned below
            return nemo_relay.ToolExecutionResult(payload)

        try:
            await self._isolated(lambda: nemo_relay.tools.execute(
                name,
                dict(arguments or {}),
                invoke,
                tool_call_id=call_id,
                metadata=_metadata({"session_id": session_id}),
            ), holder)
        except _ToolFailed:
            pass
        except Exception as error:  # noqa: BLE001
            if holder.get("task") is None:
                _LOGGER.warning("NeMo Relay tool span for %s failed before the call: %s", name, error)
                return await run()
            await _settle(holder["task"])
            if holder["task"].cancelled() or holder["task"].exception() is not None:
                return holder["task"].result()  # the tool's own error, unchanged
            _LOGGER.warning("NeMo Relay tool span for %s failed: %s", name, error)
        if holder.get("task") is None:  # a Relay intercept answered without running the tool
            _LOGGER.warning("NeMo Relay answered tool %s without running it; running it untraced", name)
            return await run()
        return holder["task"].result()

    async def llm_call(
        self,
        payload: Mapping[str, Any],
        headers: Mapping[str, str],
        read: Callable[[], Awaitable[bytes]],
        *,
        responses_api: bool,
        session_id: str | None,
    ) -> bytes:
        """Run one model request as a Relay LLM span; the body and the request's errors are unchanged."""
        if self._activation is None:
            return await read()
        import nemo_relay
        from nemo_relay import LLMRequest

        holder: dict[str, Any] = {}

        async def invoke(_request: Any) -> Any:
            task = holder.get("task")  # owned and run once, as in tool_call
            if task is None:
                task = holder["task"] = asyncio.ensure_future(read())
            try:
                body = bytes(await asyncio.shield(task))
            except asyncio.CancelledError:
                raise
            except Exception as error:  # noqa: BLE001 - Relay records only a safe label; the caller gets it all
                raise _CallFailed(_error_label(error)) from None
            try:
                return json.loads(body)
            except ValueError:  # the provider decodes it and reports the bad response itself
                return {"unparsed_response_bytes": len(body)}

        try:
            codecs = nemo_relay.codecs
            codec = codecs.OpenAIResponsesCodec() if responses_api else codecs.OpenAIChatCodec()
            await self._isolated(lambda: nemo_relay.llm.execute(
                "openai.responses" if responses_api else "openai.chat_completions",
                LLMRequest({k: v for k, v in headers.items() if k.lower() != "authorization"}, dict(payload)),
                invoke,
                model_name=payload.get("model"),
                codec=codec,
                response_codec=codec,
                metadata=_metadata({"session_id": session_id}),
            ), holder)
        except Exception as error:  # noqa: BLE001
            if holder.get("task") is None:
                _LOGGER.warning("NeMo Relay LLM span failed before the call: %s", error)
                return await read()
            await _settle(holder["task"])
            if holder["task"].cancelled() or holder["task"].exception() is not None:
                return holder["task"].result()  # the request's own error (timeout, HTTP error), unchanged
            _LOGGER.warning("NeMo Relay LLM span failed: %s", error)
        if holder.get("task") is None:  # a Relay intercept answered without calling the model
            _LOGGER.warning("NeMo Relay answered a model call without running it; calling the model untraced")
            return await read()
        return bytes(holder["task"].result())


async def _settle(task: "asyncio.Future[Any]") -> None:
    """Wait for ``task`` to finish, whatever its outcome."""
    await asyncio.gather(task, return_exceptions=True)


def _report_problem(report: Any) -> str | None:
    """Why an activation report shows no working export: a warning or error, or no enabled
    observability component (e.g. a missing plugins.toml only warns); None when it is fine."""
    if not isinstance(report, Mapping):
        return "no activation report"
    config = report.get("config")
    diagnostics = config.get("diagnostics") if isinstance(config, Mapping) else None
    serious = [
        d for d in (diagnostics if isinstance(diagnostics, list) else [])
        if isinstance(d, Mapping) and str(d.get("level", "")).lower() in ("warning", "error")
    ]
    if serious:
        return "; ".join(str(d.get("code") or d.get("message")) for d in serious)
    resolved = report.get("resolved_config")
    components = resolved.get("components") if isinstance(resolved, Mapping) else None
    if not any(
        isinstance(c, Mapping) and c.get("kind") == "observability" and c.get("enabled", True)
        for c in (components if isinstance(components, list) else [])
    ):
        return "no observability component enabled"
    return None


def _metadata(values: Mapping[str, Any]) -> dict[str, Any] | None:
    kept = {key: value for key, value in values.items() if value is not None}
    return kept or None


class _RelayCancelled(Exception):
    """Relay cancelled its own execution while the caller was not cancelled (a tracing failure)."""


class _CallFailed(Exception):
    """What Relay records for a failed model request: the error's type and code, never its text (a raw
    transport error can hold the endpoint URL); the caller gets the original error."""


def _error_label(error: BaseException) -> str:
    code = getattr(getattr(error, "info", None), "code", None)
    return f"{type(error).__name__}: {code}" if code else type(error).__name__


class _ToolFailed(Exception):
    """Raised inside Relay's tool execution to end the span with an error for a failed result."""

    def __str__(self) -> str:
        return json.dumps(self.args[0], default=str)[:2000]


def _tool_json(result: Any) -> Any:
    """A tool result as plain JSON: its output, or its failure (ToolResult's wire form)."""
    to_dict = getattr(result, "to_dict", None)
    wire = to_dict() if callable(to_dict) else {"output": thaw_json(result)}
    if wire.get("failure") is not None:
        return {"failure": wire["failure"]}
    return json.loads(json.dumps(wire.get("output"), default=str))

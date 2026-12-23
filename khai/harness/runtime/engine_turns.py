# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One chat turn: the running turn task, the model/tool loop, the completed reply and the
failure/done events. Methods on ``ChatService``; the class mixes this in."""


import logging
import time
import uuid
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from typing import Any

from khai.core.contracts.events import EventAudience, HarnessEvent, HarnessEventKind
from khai.core.contracts.exchanges import AgentTask
from khai.core.contracts.invocations import (
    AgentCheckpoint,
    AgentPhase,
    CompletionRef,
    InvocationState,
    UserTurnContext,
)
from khai.core.contracts.llm import Message, Role, pending_tool_calls
from khai.core.contracts.requests import UserRequest
from khai.core.contracts.runtime import Publication, RuntimeCommit
from khai.core.contracts.scope import InvocationKey
from khai.core.contracts.sessions import ConversationMessage, SessionState
from khai.core.errors import KhaiError, NotFoundError
from khai.core.telemetry import observe
from khai.harness.agents.intake import CHAT_TASK_NAME
from khai.harness.context.checkpoints import LoopCheckpoint
from khai.harness.logs import bind, elapsed_ms, log_event
from khai.harness.runtime.engine_types import (
    API_VERSION,
    CHAT_STATE_VERSION,
    ChatEvent,
    TurnOutcome,
    _Channel,
    _Outcome,
    _request_view,
)
from khai.harness.runtime.reply_guards import (
    answer_with_cv_agent,
    guard_reply,
    needs_cv_agent,
    unusable_reply,
)
from khai.harness.sessions.lifecycle import require_gateway_message
from khai.harness.tools.loop import ToolLoopResult
from khai.harness.tools.registry import ToolContext

_LOGGER = logging.getLogger(__name__)

class _Turns:
    async def _run(self, session: SessionState, text: str, queue: _Channel) -> TurnOutcome:
        """Run the turn, logged as ``turn.start`` and ``turn.end`` with the session's ids."""
        session_id = session.key.session_id
        request_id = uuid.uuid4().hex
        with (
            bind(session_id=session_id, request_id=request_id),
            observe(
                self._telemetry,
                "turn.completed",
                component="agent_runtime",
                category="harness",
                session_id=session_id,
                request_id=request_id,
            ) as observation,
        ):
            usage_scope = (
                self._telemetry.collect_model_usage() if self._telemetry is not None else nullcontext(None)
            )
            with usage_scope as usage:
                try:
                    log_event(_LOGGER, "turn.start")
                    started = time.monotonic()
                    outcome = await self._answer(session, text, request_id, queue)
                    error = outcome.error
                    observation.outcome = "failure" if error is not None else "success"
                    if error is not None:
                        observation.attributes["error_code"] = error.info.code
                    log_event(
                        _LOGGER,
                        "turn.end",
                        duration_ms=elapsed_ms(started),
                        ok=error is None,
                        error_code=error.info.code if error is not None else None,
                    )
                    return outcome
                finally:
                    if usage is not None:
                        measurements, complete = usage.finish()
                        observation.measurements.update(measurements)
                        observation.attributes["usage_complete"] = complete

    async def _answer(
        self, session: SessionState, text: str, request_id: str, queue: _Channel
    ) -> TurnOutcome:
        session_id = session.key.session_id
        try:
            outcome = await self._turn(session, text, request_id, queue)
        except KhaiError as error:
            outcome = TurnOutcome(error=error)
            queue.put(self._error_event(session_id, request_id, error, None))
            queue.put(self._done_event(session_id, request_id, "failed"))
        except BaseException:
            # Unexpected failure or cancellation: tell the listener, then let the task fail.
            unexpected = self._failure_event(
                session_id, request_id, "internal_error", "The turn failed unexpectedly"
            )
            queue.put(unexpected)
            queue.put(self._done_event(session_id, request_id, "failed"))
            raise
        else:
            queue.put(
                self._done_event(
                    session_id, request_id, "completed" if outcome.error is None else "failed"
                )
            )
        finally:
            queue.complete = True
        return outcome

    async def _turn(
        self, session: SessionState, text: str, request_id: str, queue: _Channel
    ) -> TurnOutcome:
        key = session.key
        gateway = self._sessions.binding.gateway
        task_id = uuid.uuid4().hex
        request = UserRequest(request_id=request_id, task_id=task_id, session=key, text=text)
        # The harness validates the submission and prepares the user's transcript entry.
        prepared = await self._sessions.prepare_accept(request)
        user_message = prepared.transcript[-1]
        history = _request_view(prepared.transcript[:-1])
        invocation_key = InvocationKey(session=key, invocation_id=uuid.uuid4().hex)
        invocation = InvocationState(
            key=invocation_key,
            request_id=request_id,
            task_id=task_id,
            task=AgentTask(name=CHAT_TASK_NAME, input={"text": text}),
            model=self._agent.model,
            checkpoint=AgentCheckpoint(
                active_agent=gateway,
                phase=AgentPhase.AWAITING_MODEL,
                state={
                    "chat_state_version": CHAT_STATE_VERSION,
                    "config_fingerprint": self._agent.fingerprint,
                },
            ),
            messages=(Message(role=Role.USER, content=text),),
        )
        await self._commit(
            RuntimeCommit(
                commit_id=f"{request_id}:accept",
                session=replace(prepared, invocations=(*prepared.invocations, invocation_key)),
                invocations=(invocation,),
                requests=(request,),
            )
        )
        queue.put(
            ChatEvent(
                name="accepted",
                data={
                    "api_version": API_VERSION,
                    "session_id": key.session_id,
                    "request_id": request_id,
                    "message_id": user_message.message_id,
                },
            )
        )
        failure: KhaiError | None = None
        answer: ToolLoopResult | None = None

        async def checkpoint(snapshot: LoopCheckpoint) -> None:
            await self._persist_checkpoint(snapshot, key, invocation_key)

        context = ToolContext(
            owner=key.session_id,
            session=key,
            invocation_id=invocation_key.invocation_id,
            checkpoint=checkpoint,
            request_message={"message_id": user_message.message_id, "text": text},
            user_texts=tuple(
                message.content
                for message in prepared.transcript
                if message.role == Role.USER and message.kind == "message"
            ),
            user_prompts=_user_prompts(prepared.transcript),
        )
        window = await self._history_window(prepared)
        try:
            with bind(agent=gateway.name):
                summary = await self._history_summary(prepared, history)
                answer = await self._agent.reply(context, history, text, window, summary=summary)
            failure = unusable_reply(
                answer.turn, gateway.name, self._agent.model.max_output_tokens
            )
            if failure is None and await self._needs_cv_agent(key, answer, context):
                answer = await self._answer_with_cv_agent(
                    answer, context, history, text, window, summary, key.session_id
                )
        except KhaiError as error:
            failure = error
        current = await self._sessions.restore(key.session_id)
        active = await self._sessions.stores.invocations.load(invocation_key)
        if active is None:
            raise NotFoundError("invocation_not_found", "The accepted invocation is missing")
        reply = await self._complete(
            current,
            active,
            request,
            _Outcome(
                gateway=gateway,
                answer=answer,
                failure=failure,
                agent_runs=tuple(context.agent_runs),
                window=window,
                progress=context.last_checkpoint,
                created_plan_id=context.created_plan_id,
                reply_notices=tuple(context.reply_notices.values()),
            ),
        )
        created = context.created_plan_id is not None or any(
            run.created_plan_id is not None and run.error is None for run in context.agent_runs
        )
        if self._on_plans_changed is not None and (created or context.posted_command):
            self._on_plans_changed()
        if failure is None:
            queue.put(ChatEvent(name="message", data={"api_version": API_VERSION, **reply}))
            return TurnOutcome(
                reply={
                    "api_version": API_VERSION,
                    "user_message": {"message_id": user_message.message_id, "content": text},
                    "reply": reply,
                }
            )
        queue.put(self._error_event(key.session_id, request_id, failure, reply))
        return TurnOutcome(error=failure)

    async def _needs_cv_agent(self, key: Any, answer: ToolLoopResult, context: ToolContext) -> bool:
        """True when Intake wrote its own clarification before the service saw the request
        (``reply_guards.needs_cv_agent``)."""
        return await needs_cv_agent(
            key.session_id, answer, context,
            self._agent.definition.allowed_tools, self._proposal_pending,
        )

    async def _answer_with_cv_agent(
        self,
        answer: ToolLoopResult,
        context: ToolContext,
        history: Any,
        text: str,
        window: int | None,
        summary: Any,
        session_id: str,
    ) -> ToolLoopResult:
        """The turn's second and only retry, its first model call forced to ``cv_agent``
        (``reply_guards.answer_with_cv_agent``)."""
        return await answer_with_cv_agent(
            self._agent.reply, answer, context, history, text, window, summary, session_id
        )

    async def _complete(
        self,
        session: SessionState,
        invocation: InvocationState,
        request: UserRequest,
        outcome: _Outcome,
    ) -> dict[str, Any]:
        """Commit the reply (or recorded failure), its public event, the completed invocation and
        the turn's CV agent runs."""
        gateway, answer, failure = outcome.gateway, outcome.answer, outcome.failure
        turn = answer.turn if answer is not None else None
        event_id = uuid.uuid4().hex
        if failure is None:
            assert turn is not None
            notices = [notice for notice in outcome.reply_notices if notice not in turn.text]
            kind, text, error_info = (
                HarnessEventKind.OUTPUT,
                "\n\n".join((*notices, guard_reply(turn.text, outcome.agent_runs))),
                None,
            )
        else:
            info = failure.info
            kind, text, error_info = (
                HarnessEventKind.ERROR,
                f"The model request failed: {info.message} ({info.code})",
                info,
            )
        event = HarnessEvent(
            event_id=event_id,
            request_id=request.request_id,
            task_id=request.task_id,
            session=session.key,
            agent=gateway.name,
            sequence=session.next_event_sequence,
            time=self._timestamp(),
            kind=kind,
            payload={"text": text},
            error=error_info,
            invocation=invocation.key,
            audience=EventAudience.USER,
        )
        messages = self._private_history(invocation, answer)
        pending = pending_tool_calls(messages)
        state = {
            **dict(invocation.checkpoint.state),
            **(outcome.progress.to_state() if outcome.progress is not None else {}),
            **self._completion_state(turn, outcome.window, answer, outcome.created_plan_id),
        }
        if failure is not None:
            state["failure"] = failure.info.to_dict()
        completed = replace(
            invocation,
            messages=messages,
            checkpoint=AgentCheckpoint(
                active_agent=gateway,
                phase=AgentPhase.AWAITING_TOOLS if pending else AgentPhase.COMPLETED,
                pending_calls=pending,
                state=state,
            ),
            completion=None if pending else CompletionRef(event_id=event_id),
        )
        assistant_message = require_gateway_message(
            session, event, UserTurnContext(invocation=completed, request=request)
        )
        with_runs, run_states, run_exchanges = await self._with_agent_runs(
            session, completed, outcome.agent_runs
        )
        if outcome.created_plan_id is not None:
            plan_ids = tuple(dict.fromkeys((*with_runs.plan_ids, outcome.created_plan_id)))
            with_runs = replace(with_runs, plan_ids=plan_ids)
        await self._commit(
            RuntimeCommit(
                commit_id=f"{request.request_id}:complete",
                session=replace(
                    with_runs,
                    transcript=(*session.transcript, assistant_message),
                    next_event_sequence=event.sequence + 1,
                ),
                invocations=(completed, *run_states),
                exchanges=run_exchanges,
                publications=(Publication(event=event),),
            )
        )
        return {
            "session_id": session.key.session_id,
            "request_id": request.request_id,
            "message_id": assistant_message.message_id,
            "event_id": event_id,
            "sequence": event.sequence,
            "content": text,
        }



    def _error_event(
        self, session_id: str, request_id: str, error: KhaiError, reply: dict[str, Any] | None
    ) -> ChatEvent:
        info = error.info
        data: dict[str, Any] = {
            "api_version": API_VERSION,
            "session_id": session_id,
            "request_id": request_id,
            "error": {"code": info.code, "message": info.message, "retryable": info.retryable},
        }
        if reply is not None:
            data["message_id"] = reply["message_id"]
        return ChatEvent(name="error", data=data)

    @staticmethod
    def _failure_event(session_id: str, request_id: str, code: str, message: str) -> ChatEvent:
        return ChatEvent(
            name="error",
            data={
                "api_version": API_VERSION,
                "session_id": session_id,
                "request_id": request_id,
                "error": {"code": code, "message": message, "retryable": False},
            },
        )

    @staticmethod
    def _done_event(session_id: str, request_id: str, status: str) -> ChatEvent:
        return ChatEvent(
            name="done",
            data={
                "api_version": API_VERSION,
                "session_id": session_id,
                "request_id": request_id,
                "status": status,
            },
        )


def _user_prompts(
    transcript: Sequence[ConversationMessage],
) -> tuple[dict[str, str], ...]:
    """The user's prompts in ``transcript``, oldest first, as ``ToolContext.user_prompts``; a
    notice the plan runtime appended is none of them."""
    return tuple(
        {"message_id": message.message_id, "text": message.content}
        for message in transcript
        if message.role == Role.USER and message.kind == "message"
    )

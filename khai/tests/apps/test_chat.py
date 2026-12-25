# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ChatService: persisted turns, history, failures, serialization and survival of listeners."""

import asyncio
import json
import unittest
from dataclasses import replace
from unittest import mock

from khai.core.contracts.events import HarnessEventKind
from khai.core.contracts.runtime import PublicationQuery
from khai.core.contracts.llm import FinishReason, LLMTurn, ModelRef, Role, TokenUsage
from khai.core.contracts.tools import ToolCall
from khai.core.errors import ConflictError, NotFoundError, ProviderError, ValidationError

from khai.apps.bootstrap.factory import ApplicationFactory
from khai.apps.config.llm import DeftModelSettings, LLMSettings
from khai.harness.agents.tool_support import KhaiCvToolSettings
from khai.harness.agents.intake import INTAKE_BASE_PROMPT
from khai.harness.context.tool_results import RESULT_SUMMARY_INSTRUCTIONS
from khai.harness.runtime.engine import MAX_USER_TEXT_CHARS
from khai.harness.planning.manager import automatic_message
from apps_support import (
    ScriptedLLM,
    TemporaryDirectoryMixin,
    drain,
    sent_texts,
    make_chat_service,
    make_config,
)


def scripted(turns):
    """The model's ``turns`` in order; a long tool result's summary call (``summarize_result``) gets a
    short summary apart from them, whenever it runs."""
    remaining = iter(turns)

    async def generate(request):
        if request.messages[0].content == RESULT_SUMMARY_INSTRUCTIONS:
            return LLMTurn(text="summary", finish_reason=FinishReason.END_TURN)
        return next(remaining)

    return generate


class FlakyRuntime:
    """Delegates to the real store, but can lose a commit's acknowledgement or fail before it."""

    def __init__(self, inner, *, lose_ack=(), fail_before=(), get_commit_fails=False):
        self._inner = inner
        self._lose_ack = set(lose_ack)
        self._fail_before = set(fail_before)
        self._get_commit_fails = get_commit_fails
        self.commits = []

    async def commit(self, batch):
        step = batch.commit_id.rsplit(":", 1)[-1]
        self.commits.append(step)
        if step in self._fail_before:
            raise ProviderError("sqlite_busy", "Database busy", retryable=True)
        receipt = await self._inner.commit(batch)
        if step in self._lose_ack:
            raise ProviderError("acknowledgement_lost", "Commit acknowledgement lost")
        return receipt

    async def get_commit(self, session, commit_id):
        if self._get_commit_fails:
            raise ProviderError("sqlite_busy", "Database busy")
        return await self._inner.get_commit(session, commit_id)


class ChatServiceTests(TemporaryDirectoryMixin, unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.config = make_config(self.directory)
        self.application = await ApplicationFactory(self.config).open()
        session = await self.application.sessions.create("s1")
        self.session_key = session.key

    async def turn(self, service, text, session_id="s1"):
        handle = await service.start_turn(session_id, text)
        return await drain(handle)

    async def stored(self):
        """Reopen the database from scratch, as a restarted gateway would."""
        reopened = await ApplicationFactory(self.config).open()
        return reopened, await reopened.sessions.restore("s1")

    async def test_turn_persists_both_messages_event_and_completed_invocation(self):
        llm = ScriptedLLM()
        service = make_chat_service(self.application, llm)

        events = await self.turn(service, "hello")

        self.assertEqual([name for name, _ in events], ["accepted", "message", "done"])
        self.assertEqual(events[1][1]["content"], "echo: hello")
        self.assertEqual(events[2][1]["status"], "completed")
        reopened, session = await self.stored()
        self.assertEqual([(m.role.value, m.content) for m in session.transcript],
                         [("user", "hello"), ("assistant", "echo: hello")])
        self.assertEqual(session.next_event_sequence, 2)
        publications = await reopened.store.coordinator.events(self.session_key, PublicationQuery())
        self.assertEqual([(p.event.kind, p.event.sequence) for p in publications],
                         [(HarnessEventKind.OUTPUT, 1)])
        invocation = await reopened.store.invocations.load(session.invocations[0])
        self.assertTrue(invocation.is_terminal)
        self.assertEqual([m.role for m in invocation.messages], [Role.USER, Role.ASSISTANT])

    def _deft_site(self):
        """A scripted khai-cv site with a DEFT profile: the chat config, its LLM settings and a task."""
        cv = self.directory / "khai-cv.json"
        cv.write_text(json.dumps({
            "db": "loop.sqlite", "workspace": "work", "site": "site.json",
            "execution": {"backend": "scripted", "scenario": "scenario.json", "state": "jobs"},
        }))
        (self.directory / "scenario.json").write_text("{}")
        stores = {key: {"backend": "local", "root": key} for key in ("data", "models")}
        (self.directory / "site.json").write_text(json.dumps({"stores": stores}))
        for role in ("proxy", "mining_pool"):  # dataset folders in the prepared layout; the benchmark is optional
            (self.directory / "data" / role / "images").mkdir(parents=True)
            (self.directory / "data" / role / "annotations.jsonl").write_text("")
        llm = LLMSettings(
            model_name="harness-chat", base_url="https://chat.example/v1", max_context_tokens=32000,
            max_output_tokens=512,
            deft=DeftModelSettings(model="operator/deft-vision", base_url="https://deft.example/v1"),
        )
        task = {
            "schema_version": 1, "workflow": "deft_mining", "model": {"id": "siglip2-pas"},
            "data_root": str(self.directory / "data"), "kpi": {"objectives": [{"metric": "retrieval_map", "target": 0.8}]},
            "deployment": {"device": "gpu", "runtime": "ort"}, "budget": {"gpu_hours": 2},
            "methods": {module: {"name": "deterministic_v2"} for module in ("gap_analysis", "mining")},
        }
        return replace(self.config, llm=llm, cv=KhaiCvToolSettings(config_path=cv)), llm, task

    async def test_proposal_shows_the_deft_model_even_when_both_agents_omit_it(self):
        config, llm, task = self._deft_site()

        def tool(name, **arguments):
            return LLMTurn(text="", finish_reason=FinishReason.TOOL_USE,
                           tool_calls=(ToolCall(call_id=name, name=name, arguments=arguments),))

        question = LLMTurn(text="Do you approve this plan?", finish_reason=FinishReason.END_TURN)
        turns = [
            tool("cv_agent", instruction="propose", intent="Train a retrieval model"),
            tool("plan_propose", task=task, idempotency_key="proposal-1"),
            LLMTurn(text="Proposal ready.", finish_reason=FinishReason.END_TURN), question,
            tool("plan_proposal"), question,
        ]
        with (
            mock.patch("khai.apps.bootstrap.factory.resolve_llm_settings", return_value=llm),
            mock.patch("khai.integrations.llm.openai.OpenAICompatibleProvider.generate", side_effect=scripted(turns)),
        ):
            application = await ApplicationFactory(config).open()
            self.addAsyncCleanup(application.close_resources)
            for request, tool_call in (
                ("Propose a plan", ("cv_agent", "Train a retrieval model")),
                ("Show the pending plan again", ("plan_proposal", "{}")),
            ):
                events = await self.turn(application.chat, request)
                # the gateway agent's own tool call is announced, with a snippet of its arguments
                self.assertEqual([name for name, _ in events], ["accepted", "tool", "message", "done"])
                self.assertEqual((events[1][1]["tool"], events[1][1]["summary"]), tool_call)
                self.assertEqual((events[1][1]["api_version"], events[1][1]["session_id"]), (1, "s1"))
                events = [events[0], *events[2:]]
                self.assertEqual(events[1][1]["content"], (
                    "The plan supervisor and all LLM-backed gear steps are configured to use operator/deft-vision"
                    " at https://deft.example/v1."
                    # siglip2-pas names its own synthetic method, but the site has no /model sdg services.
                    "\n\nNo synthetic data generation is used in this plan: no text-to-image model and verifier"
                    " are set (/model → sdg sets them), so every round mines the data pool."
                    # The data root gives the benchmark if_present, which the proposal states before approval.
                    f"\n\nWarning: The benchmark is taken from {self.directory / 'data' / 'benchmark'} if that"
                    " folder exists when the plan starts; without it the plan is judged on the proxy (validation)"
                    " set only and no samples are kept apart as a test set."
                    "\n\nDo you approve this plan?"
                ))
            session = await application.sessions.restore("s1")
            self.assertEqual(session.transcript[-1].content, events[1][1]["content"])
            invocation = await application.store.invocations.load(session.invocations[-1])
            self.assertEqual(invocation.messages[-1].content, question.text)

    async def test_an_approved_plan_keeps_the_users_prompts_in_its_record(self):
        config, llm, task = self._deft_site()

        def tool(name, **arguments):
            return LLMTurn(text="", finish_reason=FinishReason.TOOL_USE,
                           tool_calls=(ToolCall(call_id=name, name=name, arguments=arguments),))

        turns = [
            tool("cv_agent", instruction="propose", intent="Train a retrieval model"),
            tool("plan_propose", task=task, idempotency_key="proposal-1"),
            LLMTurn(text="Proposal ready.", finish_reason=FinishReason.END_TURN),
            LLMTurn(text="Do you approve this plan?", finish_reason=FinishReason.END_TURN),
            tool("plan_approve", idempotency_key="approve-1"),
            LLMTurn(text="Plan created.", finish_reason=FinishReason.END_TURN),
        ]
        prompts = ["Train a retrieval model to mAP 0.8", "Yes, approve it"]
        with (
            mock.patch("khai.apps.bootstrap.factory.resolve_llm_settings", return_value=llm),
            mock.patch("khai.integrations.llm.openai.OpenAICompatibleProvider.generate", side_effect=scripted(turns)),
        ):
            application = await ApplicationFactory(config).open()
            self.addAsyncCleanup(application.close_resources)
            for request in prompts:
                await self.turn(application.chat, request)
            session = await application.sessions.restore("s1")

        [plan_id] = session.plan_ids
        record = json.loads((self.directory / "work" / plan_id / "plan.json").read_text())
        users = [message for message in session.transcript if message.role is Role.USER]
        self.assertEqual(
            record["user_prompts"],
            [{"message_id": message.message_id, "text": message.content} for message in users],
        )
        self.assertEqual([prompt["text"] for prompt in record["user_prompts"]], prompts)

    async def test_the_reply_to_an_approval_names_the_real_plan_whatever_the_model_writes(self):
        """A model may write a plan id it did not read (``kcv-0066``): the gateway shows the id
        ``plan_approve`` returned above the reply."""
        config, llm, task = self._deft_site()

        def tool(name, **arguments):
            return LLMTurn(text="", finish_reason=FinishReason.TOOL_USE,
                           tool_calls=(ToolCall(call_id=name, name=name, arguments=arguments),))

        invented = "Plan created: kcv-0066 \u2014 queued for execution."
        turns = [
            tool("cv_agent", instruction="propose", intent="Train a retrieval model"),
            tool("plan_propose", task=task, idempotency_key="proposal-1"),
            LLMTurn(text="Proposal ready.", finish_reason=FinishReason.END_TURN),
            LLMTurn(text="Do you approve this plan?", finish_reason=FinishReason.END_TURN),
            tool("plan_approve", idempotency_key="approve-1"),
            LLMTurn(text=invented, finish_reason=FinishReason.END_TURN),
        ]
        with (
            mock.patch("khai.apps.bootstrap.factory.resolve_llm_settings", return_value=llm),
            mock.patch("khai.integrations.llm.openai.OpenAICompatibleProvider.generate", side_effect=scripted(turns)),
        ):
            application = await ApplicationFactory(config).open()
            self.addAsyncCleanup(application.close_resources)
            await self.turn(application.chat, "Train a retrieval model to mAP 0.8")
            events = await self.turn(application.chat, "Yes, approve it")
            session = await application.sessions.restore("s1")

        [plan_id] = session.plan_ids
        self.assertRegex(plan_id, r"^plan-[0-9a-f]{12}$")
        self.assertEqual(
            [name for name, _ in events], ["accepted", "tool", "message", "done"]
        )  # plan_approve is announced before its reply
        self.assertEqual(
            events[2][1]["content"], f"Plan {plan_id} was created: queued for execution.\n\n{invented}"
        )

    async def test_model_receives_system_prompt_then_history_then_new_message(self):
        llm = ScriptedLLM()
        service = make_chat_service(self.application, llm)
        await self.turn(service, "first")
        await self.turn(service, "second")

        system = llm.requests[1].messages[0]
        self.assertTrue(system.content.startswith(INTAKE_BASE_PROMPT))
        self.assertIn("Plans are not available yet", system.content)
        self.assertEqual(
            [(m.role.value, m.content) for m in llm.requests[1].messages[1:]],
            [("user", "first"), ("assistant", "echo: first"), ("user", "second")],
        )
        _, session = await self.stored()
        self.assertEqual(session.next_event_sequence, 3)

    async def test_a_later_turn_reads_an_automatic_message_without_its_raw_error(self):
        """The user sees a failed plan's raw error and Intake explains it in the turn it starts; later
        turns keep only Intake's summary, not the raw error."""
        llm = ScriptedLLM()
        service = make_chat_service(self.application, llm)
        raw = "Worker w failed the preflight check (1 check failed):\n- disk: 12.0 GB free"
        update = automatic_message({"text": "Plan p1 has failed.", "raw_error": raw})
        await self.turn(service, update)
        await self.turn(service, "why did it fail?")

        self.assertEqual(llm.requests[0].messages[-1].content, update)
        earlier = llm.requests[1].messages[1]
        self.assertEqual(
            (earlier.role, earlier.content),
            (Role.USER, "[automatic] Plan p1 has failed.\n\n(The raw error was shown to the user and is left out here.)"),
        )
        _, session = await self.stored()
        self.assertEqual(session.transcript[0].content, update)  # the stored transcript keeps it

    async def test_history_window_keeps_whole_recent_exchanges_only(self):
        llm = ScriptedLLM()
        service = make_chat_service(self.application, llm, history_messages=3)
        for text in ("one", "two", "three"):
            await self.turn(service, text)
        # Window of 3 over [one, echo1, two, echo2] is [echo1, two, echo2]; it must start at a user turn.
        sent = [(m.role.value, m.content) for m in llm.requests[2].messages[1:]]
        self.assertEqual(sent, [("user", "two"), ("assistant", "echo: two"), ("user", "three")])

    async def test_zero_history_sends_only_the_new_message(self):
        llm = ScriptedLLM()
        service = make_chat_service(self.application, llm, history_messages=0)
        await self.turn(service, "one")
        await self.turn(service, "two")
        self.assertEqual(sent_texts(llm.requests[1]), ["two"])

    async def test_model_failure_is_recorded_and_the_session_stays_usable(self):
        llm = ScriptedLLM(failures=[ProviderError("provider_timeout", "Model request timed out", retryable=True)])
        service = make_chat_service(self.application, llm)

        handle = await service.start_turn("s1", "hello")
        events = await drain(handle)
        with self.assertRaises(ProviderError):
            await handle.result()

        self.assertEqual([name for name, _ in events], ["accepted", "error", "done"])
        self.assertEqual(events[1][1]["error"]["code"], "provider_timeout")
        self.assertTrue(events[1][1]["error"]["retryable"])
        self.assertEqual(events[2][1]["status"], "failed")
        reopened, session = await self.stored()
        self.assertEqual([m.role.value for m in session.transcript], ["user", "assistant"])
        self.assertIn("provider_timeout", session.transcript[1].content)
        publications = await reopened.store.coordinator.events(self.session_key, PublicationQuery())
        self.assertEqual(publications[0].event.kind, HarnessEventKind.ERROR)
        self.assertEqual(publications[0].event.error.code, "provider_timeout")
        self.assertTrue((await reopened.store.invocations.load(session.invocations[0])).is_terminal)

        recovered = await self.turn(service, "again")
        self.assertEqual([name for name, _ in recovered], ["accepted", "message", "done"])

    async def test_unusable_model_replies_are_recorded_as_errors(self):
        cases = {
            "empty_model_reply": LLMTurn(text="   ", finish_reason=FinishReason.END_TURN),
            "unexpected_tool_calls": LLMTurn(
                text="calling",
                finish_reason=FinishReason.TOOL_USE,
                tool_calls=(ToolCall(call_id="c1", name="search"),),
            ),
        }
        for code, turn in cases.items():
            with self.subTest(code=code):
                service = make_chat_service(self.application, ScriptedLLM(turns=[turn]))
                events = await self.turn(service, "hi")
                self.assertEqual(events[1][1]["error"]["code"], code)
        _, session = await self.stored()
        self.assertEqual([m.role.value for m in session.transcript], ["user", "assistant"] * 2)

    async def test_a_reply_that_used_its_whole_output_budget_says_to_raise_it_and_is_logged(self):
        turn = LLMTurn(text="", finish_reason=FinishReason.MAX_TOKENS, provider_finish_reason="length")
        service = make_chat_service(self.application, ScriptedLLM(turns=[turn]))
        with self.assertLogs("khai.harness.agents.task_agent", "WARNING") as logs:
            events = await self.turn(service, "hi")
        error = events[1][1]["error"]
        self.assertEqual(error["code"], "empty_model_reply")
        self.assertIn("used its whole output budget", error["message"])
        self.assertIn("Raise KHAI_LLM_MAX_OUTPUT_TOKENS", error["message"])
        (record,) = [record for record in logs.records if record.getMessage() == "agent.empty_reply"]
        self.assertEqual(record.levelname, "WARNING")

    async def test_invalid_requests_fail_before_anything_is_persisted(self):
        llm = ScriptedLLM()
        service = make_chat_service(self.application, llm)
        for text in ("", "   \n", "x" * (MAX_USER_TEXT_CHARS + 1)):
            with self.subTest(length=len(text)), self.assertRaises(ValidationError):
                await service.start_turn("s1", text)
        with self.assertRaises(NotFoundError):
            await service.start_turn("missing", "hello")
        self.assertEqual(llm.requests, [])
        _, session = await self.stored()
        self.assertEqual(session.transcript, ())
        # Failed validation must not leave the session marked busy.
        self.assertEqual([n for n, _ in await self.turn(service, "ok")], ["accepted", "message", "done"])

    async def test_second_turn_in_the_same_session_is_refused_until_the_first_finishes(self):
        gate = asyncio.Event()
        llm = ScriptedLLM(gate=gate)
        service = make_chat_service(self.application, llm)
        first = await service.start_turn("s1", "slow")
        await asyncio.sleep(0)

        with self.assertRaises(ConflictError) as caught:
            await service.start_turn("s1", "impatient")
        self.assertEqual(caught.exception.code, "turn_in_progress")

        gate.set()
        reply = await first.result()
        self.assertEqual(reply["reply"]["content"], "echo: slow")
        await drain(first)
        self.assertEqual([n for n, _ in await self.turn(service, "next")], ["accepted", "message", "done"])

    async def test_turn_completes_and_saves_even_if_nobody_listens(self):
        service = make_chat_service(self.application, ScriptedLLM())
        handle = await service.start_turn("s1", "hello")
        result = await handle.result()  # never reads events, like a disconnected SSE client
        self.assertEqual(result["reply"]["content"], "echo: hello")
        _, session = await self.stored()
        self.assertEqual([m.content for m in session.transcript], ["hello", "echo: hello"])

    async def test_shutdown_cancels_a_running_turn_and_ends_its_event_stream(self):
        llm = ScriptedLLM(gate=asyncio.Event())
        service = make_chat_service(self.application, llm)
        handle = await service.start_turn("s1", "hello")
        async with asyncio.timeout(5):
            while not llm.requests:  # the turn was accepted and waits on the model
                await asyncio.sleep(0.01)

        await service.close()

        names = [name for name, _ in await drain(handle)]
        self.assertEqual(names, ["accepted", "error", "done"])
        _, session = await self.stored()
        # The user's message is kept; its invocation stays AWAITING_MODEL, with no reply.
        self.assertEqual([m.role.value for m in session.transcript], ["user"])
        # Cancellation released the session lock.
        self.assertEqual(
            [n for n, _ in await self.turn(make_chat_service(self.application, ScriptedLLM()), "again")],
            ["accepted", "message", "done"],
        )

    async def test_cancelling_a_turn_before_it_starts_still_releases_the_session_and_ends_the_stream(self):
        service = make_chat_service(self.application, ScriptedLLM())
        handle = await service.start_turn("s1", "hello")

        await service.close()  # no await since start_turn: the task has not taken its first step

        names = await asyncio.wait_for(drain(handle), timeout=5)
        self.assertEqual([name for name, _ in names], ["error", "done"])
        self.assertEqual(names[1][1]["status"], "failed")
        again = make_chat_service(self.application, ScriptedLLM())
        self.assertEqual([n for n, _ in await self.turn(again, "ok")], ["accepted", "message", "done"])
        # The same service must also be reusable: the busy flag was released.
        self.assertEqual([n for n, _ in await self.turn(service, "also ok")], ["accepted", "message", "done"])

    async def test_failure_while_accepting_stops_before_calling_the_model(self):
        llm = ScriptedLLM()
        service = make_chat_service(self.application, llm)
        real_commit = service._runtime.commit

        async def failing_commit(batch):
            raise ConflictError("session_version_conflict", "Conversation version changed")

        service._runtime.commit = failing_commit
        try:
            handle = await service.start_turn("s1", "hello")
            events = await drain(handle)
        finally:
            service._runtime.commit = real_commit
        self.assertEqual([n for n, _ in events], ["error", "done"])
        self.assertEqual(llm.requests, [])
        with self.assertRaises(ConflictError):
            await handle.result()

    async def completed_invocation(self):
        reopened, session = await self.stored()
        return session, await reopened.store.invocations.load(session.invocations[-1])

    async def chat_invocations(self):
        reopened, session = await self.stored()
        return [await reopened.store.invocations.load(key) for key in session.invocations]

    async def test_a_finished_turns_late_callback_cannot_release_the_next_turns_lock(self):
        llm = ScriptedLLM()
        service = make_chat_service(self.application, llm)
        first = await service.start_turn("s1", "a")
        await drain(first)
        llm.gate = asyncio.Event()  # the next turn will block in the model call

        second = await service.start_turn("s1", "b")  # starts while the first task's callback may be pending
        await asyncio.sleep(0.05)
        with self.assertRaises(ConflictError) as caught:
            await service.start_turn("s1", "c")
        self.assertEqual(caught.exception.code, "turn_in_progress")

        llm.gate.set()
        self.assertEqual((await second.result())["reply"]["content"], "echo: b")
        _, session = await self.stored()
        self.assertEqual([m.role.value for m in session.transcript], ["user", "assistant", "user", "assistant"])

    async def test_stream_ends_only_after_the_session_is_free(self):
        service = make_chat_service(self.application, ScriptedLLM())
        await self.turn(service, "a")
        # No sleep: the stream's end must already imply the next turn is admitted.
        handle = await service.start_turn("s1", "b")
        self.assertEqual([n for n, _ in await drain(handle)], ["accepted", "message", "done"])

    async def test_user_message_uses_the_harness_acceptance_path(self):
        await self.turn(make_chat_service(self.application, ScriptedLLM()), "hello")
        _, session = await self.stored()
        self.assertTrue(session.transcript[0].message_id.startswith("request:"))
        self.assertTrue(session.transcript[1].message_id.startswith("event:"))

    async def test_invocation_records_config_fingerprint_usage_and_effective_model(self):
        turn = LLMTurn(
            text="answer",
            finish_reason=FinishReason.END_TURN,
            provider_finish_reason="stop",
            usage=TokenUsage(input_tokens=11, output_tokens=3),
            effective_model=ModelRef(provider="fake", name="fake-model-2024-01"),
        )
        service = make_chat_service(self.application, ScriptedLLM(turns=[turn]))
        await self.turn(service, "hello")

        _, invocation = await self.completed_invocation()
        state = invocation.checkpoint.state
        self.assertEqual(state["chat_state_version"], 2)
        self.assertEqual(state["config_fingerprint"], service._agent.fingerprint)
        self.assertEqual(state["history_window"], 40)
        model_turn = state["model_turn"]
        self.assertEqual(model_turn["finish_reason"], "end_turn")
        self.assertEqual(model_turn["provider_finish_reason"], "stop")
        self.assertEqual((model_turn["usage"]["input_tokens"], model_turn["usage"]["output_tokens"]), (11, 3))
        self.assertEqual(model_turn["effective_model"]["name"], "fake-model-2024-01")
        self.assertEqual(invocation.messages[-1].finish_reason, FinishReason.END_TURN)

    async def test_the_next_turns_history_window_follows_the_reported_input_tokens(self):
        # input budget: 1000 context - 100 output - 0 reserve = 900; 900 tokens is 100%: two
        # exchanges dropped from the 40-message window
        full = LLMTurn(
            text="long", finish_reason=FinishReason.END_TURN, usage=TokenUsage(input_tokens=900)
        )
        service = make_chat_service(self.application, ScriptedLLM(turns=[full]))
        await self.turn(service, "first")
        await self.turn(service, "second")

        windows = [state.checkpoint.state["history_window"] for state in await self.chat_invocations()]
        self.assertEqual(windows, [40, 36])

    async def test_fingerprint_changes_with_history_window_or_model(self):
        base = make_chat_service(self.application, ScriptedLLM())._agent.fingerprint
        self.assertEqual(base, make_chat_service(self.application, ScriptedLLM())._agent.fingerprint)
        self.assertNotEqual(base, make_chat_service(self.application, ScriptedLLM(), history_messages=3)._agent.fingerprint)

    async def test_an_empty_model_outcome_is_kept_in_private_history_without_fabricated_text(self):
        turn = LLMTurn(text="", finish_reason=FinishReason.MAX_TOKENS, provider_finish_reason="length")
        await self.turn(make_chat_service(self.application, ScriptedLLM(turns=[turn])), "hello")

        _, invocation = await self.completed_invocation()
        last = invocation.messages[-1]
        self.assertEqual((last.role, last.content, last.finish_reason), (Role.ASSISTANT, "", FinishReason.MAX_TOKENS))
        self.assertEqual(invocation.checkpoint.state["model_turn"]["provider_finish_reason"], "length")

    async def test_a_tool_call_reply_is_recorded_in_checkpoint_state_and_does_not_break_completion(self):
        turn = LLMTurn(
            text="calling",
            finish_reason=FinishReason.TOOL_USE,
            tool_calls=(ToolCall(call_id="c1", name="search"),),
        )
        events = await self.turn(make_chat_service(self.application, ScriptedLLM(turns=[turn])), "hello")

        self.assertEqual(events[1][1]["error"]["code"], "unexpected_tool_calls")
        _, invocation = await self.completed_invocation()
        self.assertTrue(invocation.is_terminal)
        rejected = invocation.checkpoint.state["model_turn"]["rejected_tool_calls"]
        self.assertEqual([dict(call) for call in rejected], [{"call_id": "c1", "name": "search"}])
        self.assertEqual([m.role for m in invocation.messages], [Role.USER])

    async def test_a_lost_acknowledgement_is_reconciled_instead_of_failing_the_turn(self):
        for step in ("accept", "complete"):
            with self.subTest(lost=step):
                session_id = f"lost-{step}"
                await self.application.sessions.create(session_id)
                llm = ScriptedLLM()
                service = make_chat_service(self.application, llm)
                service._runtime = FlakyRuntime(self.application.store.coordinator, lose_ack=[step])

                events = await self.turn(service, "hello", session_id)

                self.assertEqual([n for n, _ in events], ["accepted", "message", "done"])
                self.assertEqual(len(llm.requests), 1)  # the model was not called again
                session = await (await ApplicationFactory(self.config).open()).sessions.restore(session_id)
                self.assertEqual([m.role.value for m in session.transcript], ["user", "assistant"])
                self.assertEqual(session.next_event_sequence, 2)

    async def test_a_commit_that_did_not_happen_is_reported_not_papered_over(self):
        llm = ScriptedLLM()
        service = make_chat_service(self.application, llm)
        service._runtime = FlakyRuntime(self.application.store.coordinator, fail_before=["complete"])

        handle = await service.start_turn("s1", "hello")
        events = await drain(handle)

        self.assertEqual([n for n, _ in events], ["accepted", "error", "done"])
        self.assertEqual(events[1][1]["error"]["code"], "sqlite_busy")
        with self.assertRaises(ProviderError):
            await handle.result()
        self.assertEqual(len(llm.requests), 1)
        _, session = await self.stored()
        self.assertEqual([m.role.value for m in session.transcript], ["user"])

    async def test_when_reconciliation_itself_fails_the_original_error_is_raised(self):
        service = make_chat_service(self.application, ScriptedLLM())
        service._runtime = FlakyRuntime(
            self.application.store.coordinator, fail_before=["accept"], get_commit_fails=True
        )
        handle = await service.start_turn("s1", "hello")
        events = await drain(handle)
        self.assertEqual([n for n, _ in events], ["error", "done"])
        self.assertEqual(events[0][1]["error"]["code"], "sqlite_busy")
        self.assertEqual(service._runtime.commits, ["accept"])  # nothing was retried

    async def test_sessions_do_not_share_history(self):
        await self.application.sessions.create("s2")
        llm = ScriptedLLM()
        service = make_chat_service(self.application, llm)
        await self.turn(service, "private to s1", "s1")
        await self.turn(service, "hello from s2", "s2")
        self.assertEqual(sent_texts(llm.requests[1]), ["hello from s2"])


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The agents' tools for plans that run as workflows: which agent has which tool, what the turn of a call has
to do with it, and a whole plan that is made with nothing but the tools."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from compile_support import inner, workflow
from plan_support import ANNA, BEN, PlanBench, score, scores
from workflow_support import fails

from khai.core.contracts.tools import ToolCall, ToolFailureKind
from khai.core.workflow.names import StepState
from khai.harness.agents.cv_agent import CV_AGENT
from khai.harness.agents.plan_tools import (
    CV_AGENT_TOOLS,
    FEEDBACK_TOOLS,
    INTAKE_TOOLS,
    SUPERVISOR_TOOLS,
    past_plan_facts,
    plan_tool_bindings,
    plan_tool_refs,
    plan_tools,
)
from khai.harness.planning.manager import automatic_message
from khai.harness.readers import MAX_LOG_LINES, LogReader
from khai.harness.tools.dispatcher import DispatchContext, ToolDispatcher
from khai.harness.tools.registry import ToolContext, ToolRegistry
from khai.harness.workflow.plans.evidence import PlanEvidence

QUICK = {"workflow": {"intent": {"evaluate": True}}}  # it only scores the start model
EVENT = {"text": "Plan plan-1 has news."}


class Talk:
    """A conversation about ``plans``. A turn starts with what the user ``says``, or with a message of KHAI
    itself (``hears``); then the agents call their tools."""

    def __init__(self, plans, owner=ANNA):
        self.owner, self.configured, self.prompts, self.calls = owner, True, [], 0
        self.dispatcher = ToolDispatcher(ToolRegistry(plan_tool_bindings(plans, lambda: self.configured)))
        self.says("hello")

    def says(self, text):
        self.prompts.append({"message_id": f"request:{len(self.prompts) + 1}", "text": text})
        self.turn = ToolContext(owner=self.owner, user_prompts=tuple(self.prompts))

    def hears(self, item=EVENT):
        self.says(automatic_message(item))

    # ---- the agents
    def intake(self, tool, **arguments):
        return self._call(INTAKE_TOOLS, self.turn, tool, arguments)

    def cv_agent(self, tool, intent="score my model", **arguments):
        """The CV agent runs inside Intake's turn."""
        if not self.turn.agent_runs:
            self.turn.agent_runs.append(SimpleNamespace(agent=CV_AGENT))
        return self._call(CV_AGENT_TOOLS, self._child(intent=intent), tool, arguments)

    def feedback(self, tool, **arguments):
        return self._call(FEEDBACK_TOOLS, self._child(question="why?"), tool, arguments)

    def supervisor(self, plan_id, tool, *, about=None, **arguments):
        """The plan supervisor, which was woken for this plan. No user is there. ``about``: another plan."""
        self.woken = ToolContext(owner=self.owner, handoff={"instruction": "decide", "plan_id": plan_id})
        return self._call(SUPERVISOR_TOOLS, self.woken, tool, {"plan_id": about or plan_id, **arguments})

    def _child(self, **handoff):
        turn = self.turn
        return ToolContext(
            owner=self.owner,
            parent_invocation_id=turn.invocation_id,
            user_prompts=turn.user_prompts,
            reply_notices=turn.reply_notices,
            handoff=handoff,
        )

    def _call(self, names, context, tool, arguments):
        """What a tool gives: its result, or the code of its refusal."""
        self.calls += 1
        if any(one.name == tool and one.writes for one in plan_tools()):
            arguments = {"idempotency_key": f"{context.invocation_id}-{self.calls}", **arguments}
        limits = DispatchContext(
            allowed_tools=plan_tool_refs(names), tool_timeout_seconds=30, tool_context=context
        )
        call = ToolCall(call_id=f"call-{self.calls}", name=tool, arguments=arguments)
        self.last = asyncio.run(self.dispatcher.invoke(call, limits))
        if self.last.ok:
            return self.last.to_dict()["output"]["result"]
        details = self.last.failure.details
        return details["error"]["code"] if "error" in details else self.last.failure.kind


@pytest.fixture
def bench(tmp_path):
    """The plans of a made-up field of work, whose programs a test plays."""
    bench = PlanBench(tmp_path, baseline=fails(times=1, then=score(0.95)))
    yield bench
    bench.engine.close()


@pytest.fixture
def plans(bench, tmp_path):
    """The plans, as the tools see them."""
    return SimpleNamespace(
        service=bench.service,
        backend=bench.backend,
        domain=lambda _: bench.domain,
        evidence=PlanEvidence(bench.parts, LogReader(tmp_path / "logs")),
        past_plans=None,  # those of a made-up field of work cannot be searched
    )


@pytest.fixture
def talk(plans):
    return Talk(plans)


# ---- which agent has which tools ---------------------------------------------------------------------------
def test_each_agent_has_the_tools_of_its_role(talk):
    tools = {tool.name: tool for tool in plan_tools()}
    assert {*INTAKE_TOOLS, *CV_AGENT_TOOLS, *SUPERVISOR_TOOLS, *FEEDBACK_TOOLS} == set(tools)
    writes = {name for name, tool in tools.items() if tool.writes}
    assert writes & set(CV_AGENT_TOOLS) == {"plan_propose"}
    assert writes & set(FEEDBACK_TOOLS) == set()
    assert writes & set(INTAKE_TOOLS) == {"plan_approve", "plan_command", "plan_answer", "plan_resume"}
    # the evidence is for the agent that explains, and nobody else needs it
    evidence = {"diagnose", "plan_history", "read_file", "search_logs", "plan_search"}
    assert evidence <= set(FEEDBACK_TOOLS)
    assert not evidence & {*INTAKE_TOOLS, *CV_AGENT_TOOLS, *SUPERVISOR_TOOLS}
    # nobody but the user, through Intake, approves a plan or answers the supervisor
    assert not {"plan_approve", "plan_answer", "plan_command", "plan_propose"} & set(SUPERVISOR_TOOLS)
    for name, tool in tools.items():
        needed = tool.definition().input_schema["required"]
        assert ("idempotency_key" in needed) == tool.writes, name
    assert talk.intake("workflow_run", plan_id="plan-1") is ToolFailureKind.NOT_ALLOWED


# ---- a whole plan ------------------------------------------------------------------------------------------
def test_the_tools_are_enough_for_a_plan_from_the_request_to_the_result(cv_gateway):
    gateway = cv_gateway()
    talk = Talk(gateway.plans)
    task = gateway.task(**QUICK)

    talk.says("How good is my model?")
    assert "siglip2-pas" in [one["id"] for one in talk.intake("catalog")["models"]]
    draft = talk.cv_agent("task_draft", task=task)
    assert draft["task"]["model"]["candidates"] == ["siglip2-pas"]
    shown = talk.cv_agent("plan_propose", task=task, digest=draft["digest"])
    assert (shown["proposed"], shown["digest"]) == (True, draft["digest"])
    assert set(talk.turn.reply_notices) == {"proposal", "proposal_synthetic_data"}
    assert talk.intake("plan_approve") == "approval_pending"  # the user has not seen it yet
    assert talk.intake("status") == {"plans": []}

    talk.says("yes, go")
    created = talk.intake("plan_approve")
    plan_id = created["plan_id"]
    assert talk.turn.created_plan_id == plan_id
    assert talk.turn.reply_notices == {"plan_created": f"Plan {plan_id} was created: queued for execution."}
    assert created["request_trace"]["proposed_in"] == "request:2"
    assert created["request_trace"]["approved_in"] == "request:3"

    gateway.backend.start(ANNA, plan_id, "executor-1")
    gateway.carry_on(plan_id)
    status = talk.supervisor(plan_id, "status")
    assert (status["next"], status["next_gears"][0]["skill"]) == ("decide", "deft")
    file = gateway.file(plan_id)
    checked = talk.supervisor(plan_id, "workflow_compile", gear="data", workflow=file)
    started = talk.supervisor(plan_id, "workflow_run", version=checked["version"])
    assert (started["gear"], started["version"], started["status"]) == ("data", 1, "running")
    gateway.carry_on(plan_id)

    talk.says("And?")
    status = talk.intake("status", plan_id=plan_id)
    assert (status["status"], status["next"]) == ("completed", "done")
    assert Path(status["delivery"]["report"]).read_text().startswith(f"# KHAI run {plan_id}")
    made = talk.feedback("step_result", plan_id=plan_id, step="baseline")
    assert made["outputs"]["evaluation"]["metrics"]["retrieval_map"] == 0.5
    assert talk.feedback("workflow_file", plan_id=plan_id)["workflow"] == file

    talk = Talk(gateway.plans, BEN)  # another conversation compares the plans of this gateway
    [row] = talk.feedback("plan_search", sql="SELECT plan_id, status, this_conversation FROM plans")["rows"]
    assert row == {"plan_id": plan_id, "status": "completed", "this_conversation": 0}
    assert talk.feedback("plan_search", sql="DELETE FROM plans") == "invalid_query"
    [read] = asyncio.run(past_plan_facts(gateway.plans)(BEN, [plan_id]))["plans"]
    assert (read["found"], read["facts"]["teacher"]) == (True, "siglip2-pas")
    assert talk.feedback("diagnose", plan_id=plan_id) == "unknown_plan"  # its evidence is not theirs


def test_the_evidence_leads_to_the_step_that_failed(bench, talk, tmp_path):
    (tmp_path / "logs").mkdir()
    plan_id = bench.start()
    bench.run(plan_id)
    bench.carry_on(plan_id)
    lines = [
        f"2026-12-25 10:00:0{number} WARNING khai {what} plan_id={plan_id}"
        for number, what in enumerate(("one", "two"))
    ]
    (tmp_path / "logs" / "gateway-1.log").write_text("\n".join(lines) + "\n")

    assert talk.feedback("diagnose")["plans"][0]["plan_id"] == plan_id
    [failure] = talk.feedback("diagnose", plan_id=plan_id)["failures"]
    assert (failure["step"], failure["cause"], failure["now"]) == ("baseline", "program_error", "failed")
    page = talk.feedback("read_file", path=f"{failure['folder']}/request.json", start=2)
    assert (page["start"], page["next_start"]) == (2, None)
    whole = talk.feedback("read_file", path=f"{failure['folder']}/request.json")
    assert whole["lines"][1:] == page["lines"]
    happened = talk.feedback("plan_history", plan_id=plan_id)["events"]
    assert happened[0]["what"] == "created" and happened[-1]["what"] == "attention"
    assert talk.feedback("search_logs", plan_id=plan_id)["lines"] == lines
    assert talk.feedback("search_logs", text="TWO", last=5)["lines"] == lines[1:]
    assert talk.feedback("search_logs", until="2026-12-25 10:00:00")["lines"] == lines[:1]

    assert talk.feedback("read_file", path="/etc/hostname") == "unknown_file"
    assert talk.feedback("search_logs", since="yesterday") == "invalid_arguments"
    assert talk.feedback("search_logs", last=MAX_LOG_LINES + 1) is ToolFailureKind.INVALID_ARGUMENTS
    bench.service.run(ANNA, bench.key(), plan_id)
    bench.carry_on(plan_id)
    [failure] = talk.feedback("diagnose", plan_id=plan_id)["failures"]
    assert failure["now"] == StepState.SUCCEEDED.value


def test_a_model_of_the_catalog_shows_its_settings(cv_gateway):
    talk = Talk(cv_gateway().plans)
    found = talk.cv_agent("model", model_id="siglip2-pas")
    assert found["supports_epochs"] is True and "lora" in found["presets"]
    assert "$ref" not in str(found["config_schema"])
    assert talk.cv_agent("model", model_id="gpt-7") == "unknown_model"
    assert talk.intake("catalog", task_profile="embedding.retrieval.v1")["planning"]["defaults"]
    assert talk.intake("catalog", task_profile="cooking") == "unknown_task"
    assert "embedding.retrieval.v1" in talk.last.failure.message


def test_a_new_plan_goes_on_from_one_that_has_ended(tmp_path):
    """Another conversation knows the plan by its id, and asks for one more round."""
    bench = PlanBench(tmp_path, **scores(0.5, 0.6, 0.7, 0.8))
    talk = Talk(SimpleNamespace(service=bench.service, backend=bench.backend), BEN)
    first = bench.start(ANNA)
    talk.says(f"one more round on top of {first}")
    more = {"task": {"rounds": 3}, "continues": first}
    assert talk.cv_agent("task_draft", **more) == "plan_not_ended"
    assert "once it has ended" in talk.last.failure.message
    bench.run(first)
    bench.carry_on(first)

    draft = talk.cv_agent("task_draft", **more)
    assert (draft["task"]["rounds"], draft["summary"]["continues"]["finished_steps"]) == (3, 11)
    given = {**more, "digest": draft["digest"]}
    assert talk.cv_agent("plan_propose", task=more["task"], digest=draft["digest"]) == "unconfirmed_task"
    assert talk.cv_agent("plan_propose", **given)["proposed"] is True
    assert talk.turn.reply_notices["proposal_continues"].startswith(
        f"This new plan goes on from plan {first}, which has ended:"
    )
    talk.says("yes")
    second = talk.intake("plan_approve")["plan_id"]
    assert (bench.store.plan(second).continues, bench.store.plan(second).owner) == (first, BEN)
    assert talk.intake("plan", plan_id=second)["continues"] == first
    talk.says(f"rather change {second}")
    assert talk.cv_agent("task_draft", task={"rounds": 4}, continues=second) == "plan_not_ended"
    bench.engine.close()


# ---- the turn of a call ------------------------------------------------------------------------------------
def test_what_the_user_decides_needs_a_message_of_the_user(bench, talk):
    """KHAI starts a turn itself to tell the user something. In such a turn Intake can only talk."""
    plan_id = bench.start()
    bench.service.ask(ANNA, bench.key(), plan_id, "May I look 3 deep?", {"toy-find": {"depth": 3}})
    bench.service.propose(ANNA, bench.key(), {"target": 0.8})
    talk.hears()
    wishes = {
        "plan_answer": {"answer": "yes", "agreed": True},
        "plan_command": {"kind": "stop", "text": "it takes too long"},
        "plan_resume": {},
    }
    for tool, said in wishes.items():
        assert talk.intake(tool, plan_id=plan_id, **said) == "no_user_message", tool
    assert talk.intake("plan_approve") == "approval_pending"
    assert (bench.status(plan_id), len(bench.store.plans())) == ("awaiting_answer", 1)
    assert not talk.turn.posted_command

    talk.says("yes, do it")
    assert talk.intake("plan_answer", plan_id=plan_id, **wishes["plan_answer"])["agreed"] is True
    assert talk.turn.posted_command
    assert bench.store.plan(plan_id).settings == {"toy-find": {"depth": 3}}


def test_a_command_says_which_request_it_comes_from(bench, talk):
    plan_id = bench.start()
    talk.says("only one round, please")
    talk.intake("plan_command", plan_id=plan_id, kind="change", text="one round")
    [command] = bench.store.commands(plan_id, pending=True)
    assert command.origin == {"request": {"message_id": "request:2", "text": "only one round, please"}}
    talk.says("no, stop it")
    assert talk.intake("plan_command", plan_id=plan_id, kind="stop", text="no")["status"] == "handled"
    assert bench.status(plan_id) == "stopping"


def test_a_proposal_is_shown_to_the_user_and_not_to_an_agent_that_only_reads_it(cv_gateway):
    gateway = cv_gateway()
    talk = Talk(gateway.plans)
    gateway.service.propose(ANNA, gateway.key(), gateway.task(**QUICK))
    talk.says("what was wrong with my last request?")
    assert talk.feedback("plan_proposal")["proposal"]["digest"]
    assert talk.turn.reply_notices == {}
    talk.intake("plan_proposal")
    assert set(talk.turn.reply_notices) == {"proposal", "proposal_synthetic_data"}


def test_without_a_model_for_the_supervisor_no_plan_is_made(bench, talk):
    bench.service.propose(ANNA, bench.key(), {})
    talk.configured = False
    assert talk.intake("plan_approve") == "deft_not_configured"
    assert talk.intake("plan_proposal")["proposal"]["digest"]
    talk.configured = True  # the user names one with /model
    assert talk.intake("plan_approve")["status"] == "queued"


def test_a_conversation_does_not_see_the_plans_of_another_one(bench, talk):
    plan_id = bench.start(BEN)
    for tool in ("status", "plan", "reports", "workflow_status", "workflow_file"):
        assert talk.intake(tool, plan_id=plan_id) == "unknown_plan", tool
    assert talk.intake("status") == {"plans": []}


# ---- the plan supervisor -----------------------------------------------------------------------------------
def test_the_supervisor_repairs_a_step_with_what_the_tools_tell_it(bench, talk):
    """Each time it is woken it starts afresh: what it needs has to come from the tools."""
    plan_id = bench.start()
    file = bench.file(plan_id)
    talk.supervisor(plan_id, "workflow_compile", gear="data", workflow=file)
    talk.supervisor(plan_id, "workflow_run", version=1)
    bench.carry_on(plan_id)

    status = talk.supervisor(plan_id, "status")
    assert (status["next"], status["gears"][0]["failures"][0]["step"]) == ("decide", "baseline")
    assert talk.supervisor(plan_id, "step_result", step="baseline")["error"]["message"] == "it failed"
    assert talk.supervisor(plan_id, "step_logs", step="baseline", lines=5)["text"] == ""
    assert talk.supervisor(plan_id, "workflow_file")["workflow"] == file

    wrong = workflow()
    inner(wrong, "train")["uses"] = "toy-train/tarin"
    found = talk.supervisor(
        plan_id, "workflow_compile", gear="data", workflow=bench.file(plan_id, "data", wrong)
    )
    assert (found["version"], found["tries_left"]) == (None, 2)
    assert "toy-train/tarin" in found["problems"][0]
    assert talk.supervisor(plan_id, "workflow_run", version=2) == "not_compiled"

    asked = talk.supervisor(
        plan_id, "ask_user", question="May I look 3 deep?", settings={"toy-find": {"depth": 3}}
    )
    assert asked["status"] == "awaiting_answer"
    talk.says("yes")
    talk.intake("plan_answer", plan_id=plan_id, answer="yes", agreed=True)
    deeper = workflow()
    inner(deeper, "find")["with"]["depth"] = 3
    text = bench.file(plan_id, "data", deeper)
    assert talk.supervisor(plan_id, "workflow_compile", gear="data", workflow=text)["version"] == 2
    talk.supervisor(plan_id, "workflow_run", version=2, note="it looks 3 deep now")
    bench.carry_on(plan_id)
    assert talk.supervisor(plan_id, "status")["status"] == "candidate_found"


def test_the_supervisor_changes_only_the_plan_that_it_was_woken_for(bench, talk):
    mine, other = bench.start(), bench.start()
    file = bench.file(other)
    assert talk.supervisor(mine, "workflow_compile", about=other, gear="data", workflow=file) == "other_plan"
    assert talk.supervisor(mine, "finish", about=other) == "other_plan"
    assert talk.supervisor(mine, "status", about=other)["plan_id"] == other  # it may look
    assert bench.store.files(other) == []


def test_a_gear_can_be_ended_and_a_plan_finished(bench, talk):
    plan_id = bench.start(gears=["data", "more"])
    bench.run(plan_id)
    bench.carry_on(plan_id)
    assert talk.supervisor(plan_id, "workflow_cancel", reason="it fails")["gear"] == "data"
    bench.carry_on(plan_id)
    assert [one["gear"] for one in talk.supervisor(plan_id, "status")["next_gears"]] == ["more"]
    assert talk.supervisor(plan_id, "finish", note="Enough.")["ends_as"] == "exhausted"
    bench.carry_on(plan_id)
    assert bench.delivery(plan_id)["note"] == "Enough."


def test_a_change_makes_a_new_plan_at_once_or_a_proposal_that_says_what_it_changes(bench, talk):
    plan_id = bench.start()
    assert talk.supervisor(plan_id, "replan", change={"rounds": 5}, reason="faster") == "no_command"
    talk.says("do five rounds")
    talk.intake("plan_command", plan_id=plan_id, kind="change", text="five rounds")
    shown = talk.supervisor(plan_id, "replan", change={"rounds": 5}, reason="five rounds")
    assert shown["approval_needed"] == ["rounds goes from 2 to 5"]
    assert talk.woken.created_plan_id is None
    bench.say(plan_id)

    talk.says("show me")
    talk.intake("plan_proposal")
    assert talk.turn.reply_notices["proposal_replaces"] == (
        f"This proposal takes the place of plan {plan_id} once you approve it (five rounds). It needs your"
        " approval because:\n- rounds goes from 2 to 5"
    )
    talk.says("rather only one")
    talk.intake("plan_command", plan_id=plan_id, kind="change", text="one round")
    created = talk.supervisor(plan_id, "replan", change={"rounds": 1}, reason="one round")
    assert (created["parent_plan_id"], talk.woken.created_plan_id) == (plan_id, created["plan_id"])

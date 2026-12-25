# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The plan supervisor of a site that runs its plans as workflows.

What its skills say is true: their examples work, and their tables have every cause and every code. And the
real agent can do its work with the tools and the skills that it has. Only its model is made up: it follows a
script (``Scripted``).
"""

import asyncio
import json
import re

from cv_plan_support import FILES, cv_plan, inner, methods, workflow_file
from plan_support import ANNA

from khai.core.contracts.llm import (
    AgentModelConfig,
    FinishReason,
    LLMTurn,
    ModelCapabilities,
    ModelRef,
)
from khai.core.contracts.tools import ToolCall
from khai.core.workflow.names import Cause, CommandKind
from khai.harness.agents.definitions import ExecutionLimits
from khai.harness.agents.plan_supervisor import PROCEDURES, PlanSupervisor, plan_supervisor_definition
from khai.harness.agents.plan_tools import plan_tool_bindings
from khai.harness.context.builder import ContextBuilder
from khai.harness.skills import load_skills
from khai.harness.tools.dispatcher import ToolDispatcher
from khai.harness.tools.registry import ToolContext, ToolRegistry
from khai.harness.workflow.compile import settings_problems
from khai.harness.workflow.documents import read_yaml, write_yaml

SKILLS = load_skills()
MODEL = AgentModelConfig(model=ModelRef(provider="test", name="model"), max_output_tokens=4_000)
CAPABILITIES = ModelCapabilities(max_context_tokens=64_000, max_output_tokens=8_000, supports_tools=True)
LIMITS = ExecutionLimits(
    max_model_turns=12,
    max_tool_calls=32,
    max_handoffs=0,
    model_timeout_seconds=30,
    tool_timeout_seconds=60,
    invocation_timeout_seconds=120,
    max_context_tokens=64_000,
    context_reserve_tokens=1_000,
)
QUICK = {"workflow": {"intent": {"evaluate": True}}}  # it only scores the start model


# ---- what the skills say -----------------------------------------------------------------------------------
def example(skill, language):
    """The one example in this language that a skill shows."""
    [text] = re.findall(rf"```{language}\n(.*?)```", SKILLS.skills[skill].instructions, re.DOTALL)
    return text


def table(skill, heading):
    """The first column of the table after ``heading``, its names only."""
    text = SKILLS.skills[skill].instructions.split(heading)[1]
    rows = re.match(r"\s*\|.*?\|\n\s*\|[-| ]+\|\n((?:\s*\|.*\|\n)+)", text).group(1)
    return re.findall(r"`(\w+)`", "\n".join(row.split("|")[1] for row in rows.splitlines()))


def test_the_causes_of_a_failure_are_all_explained():
    listed = table("workflow-yaml", "What the causes mean:\n")
    assert sorted(listed) == sorted(cause.value for cause in Cause)


def test_the_example_for_the_supervisor_s_own_settings_works():
    document = workflow_file()
    inner(document, "train")["with"] = read_yaml(example("workflow-yaml", "yaml"), "example")["with"]
    plan = cv_plan(chosen=methods("astra_attribute", generates=True))
    lock = plan.compile(document).document
    assert inner(lock, "train")["runtime"] == {"dataset.train.num_workers": 4}


def test_the_example_of_a_question_asks_for_a_setting_that_a_plan_can_take():
    asked, plan = json.loads(example("workflow-yaml", "json")), cv_plan()
    assert set(asked) == {"question", "settings"}
    assert settings_problems(asked["settings"], plan.approved, plan.offer, plan.kit) == []


def test_the_examples_of_a_change_make_a_new_request(desk):
    """``plan-command`` shows how a change of the user is written."""
    shown = re.findall(
        r"^ *\| ([^|]+) \| `(\{.*?\})`", SKILLS.skills["plan-command"].instructions, re.MULTILINE
    )
    before, after = desk.draft(), {}
    for wish, change in shown:
        after[wish] = desk.requests.draft(desk.requests.changed(before, json.loads(change)))["task"]
    assert after["another target"]["kpi"]["objectives"][0]["target"] == 0.8
    assert after["4 rounds"]["deft_mining"]["iterations"] == 4
    assert after["20 GPU-hours"]["budget"]["gpu_hours"] == 20
    assert len(after) == 3


# ---- the agent ---------------------------------------------------------------------------------------------
class Scripted:
    """A model that follows a ``script``: a generator that yields the next call (the tool's name and its
    arguments), gets what the tool gave, and returns the agent's last words."""

    def __init__(self, script):
        self.script, self.requests = script, []

    async def generate(self, request):
        self.requests.append(request)
        given = request.messages[-1].tool_result
        try:
            tool, arguments = self.script.send(given)
        except StopIteration as end:
            return LLMTurn(text=end.value, finish_reason=FinishReason.END_TURN)
        call = ToolCall(call_id=f"call-{len(self.requests)}", name=tool, arguments=arguments)
        return LLMTurn(text="", finish_reason=FinishReason.TOOL_USE, tool_calls=(call,))


def call(tool, **arguments):
    """One call in a script: what the tool gives, without what is around it."""
    given = yield tool, arguments
    assert given.ok, given
    output = given.to_dict()["output"]
    return output.get("result", output)


def wake(gateway, script, plan_id, command=None):
    """Wake the real plan supervisor of a gateway for a plan. Its report, and what the plans know of the
    run."""
    registry = ToolRegistry((*plan_tool_bindings(gateway.plans), SKILLS.binding()))
    builder = ContextBuilder(ToolDispatcher(registry), CAPABILITIES)
    model = Scripted(script)
    agent = PlanSupervisor(plan_supervisor_definition(MODEL, LIMITS, SKILLS, workflows=True), model, builder)
    context = ToolContext(owner=ANNA)
    run = asyncio.run(agent.supervise(ANNA, plan_id, command, (), context=context))
    assert run.error is None, run.error
    return run


def writes_the_next_file(plan_id):
    """The way of the skills ``next-gear`` and ``workflow-yaml``: read how the plan stands, load the skills
    and the ready file, change it as the status says, check it and start it."""
    status = yield from call("status", plan_id=plan_id)
    [choice] = status["next_gears"]
    loaded = yield from call("skill_load", names=["next-gear", "workflow-yaml", choice["skill"]])
    assert [one["skill"] for one in loaded["skills"]] == ["next-gear", "workflow-yaml", "deft"]
    ready = yield from call("skill_load", name=choice["skill"], file=choice["start_from"])
    document = read_yaml(ready["content"], choice["start_from"])
    document["steps"] = [step for step in document["steps"] if step.get("id") not in choice["leave_out"]]
    document["metadata"] = {
        "name": "deft-score",
        "plan": plan_id,
        "gear": choice["gear"],
        "skill": choice["skill"],
    }
    text = write_yaml(document)
    checked = yield from call(
        "workflow_compile", plan_id=plan_id, gear=choice["gear"], workflow=text, idempotency_key="check-1"
    )
    assert checked.get("problems") is None, checked
    yield from call("workflow_run", plan_id=plan_id, version=checked["version"], idempotency_key="run-1")
    return "Nothing had run yet, so I started the Data Gear."


def test_the_supervisor_writes_the_file_of_a_gear_and_starts_it(cv_gateway):
    gateway = cv_gateway()
    plan_id = gateway.start(**QUICK)
    run = wake(gateway, writes_the_next_file(plan_id), plan_id)
    assert run.report == "Nothing had run yet, so I started the Data Gear."
    gateway.carry_on(plan_id)
    view = gateway.view(plan_id)
    assert (view["status"], view["targets"]["kpi"]["value"]) == ("completed", 0.5)
    ready = read_yaml(FILES["score-only"].read_text(), "score-only.yaml")
    written = read_yaml(gateway.backend.view.workflow_file(gateway.store.plan(plan_id))["workflow"], "w.yaml")
    assert written["steps"] == ready["steps"]


def test_the_supervisor_lets_a_step_run_again(cv_gateway):
    gateway = cv_gateway()
    lost = {"code": "job_failed", "message": "DataLoader worker (pid 7) is killed by signal: Bus error."}
    gateway.site.docker().failures = {"baseline.r0": [lost]}
    plan_id = gateway.start(**QUICK)
    gateway.run(plan_id)
    gateway.carry_on(plan_id)

    def repairs():
        status = yield from call("status", plan_id=plan_id)
        [failure] = status["gears"][-1]["failures"]
        assert (failure["step"], failure["cause"]) == ("baseline", "program_error")
        yield from call("skill_load", names=["workflow-yaml", "deft-evaluate"])
        logs = yield from call("step_logs", plan_id=plan_id, step=failure["step"])
        assert lost["message"] in logs["error"]["message"]
        yield from call("workflow_run", plan_id=plan_id, idempotency_key="again-1")
        return "A loader process died, so the baseline runs again."

    wake(gateway, repairs(), plan_id)
    gateway.carry_on(plan_id)
    assert gateway.status(plan_id) == "completed"


def test_the_supervisor_makes_the_change_that_the_user_wants(cv_gateway):
    gateway = cv_gateway()
    plan_id = gateway.start()
    text = "one round is enough"
    gateway.service.post_command(ANNA, gateway.key(), plan_id, CommandKind.CHANGE, text)
    [command] = gateway.store.commands(plan_id, pending=True)

    def changes():
        yield from call("skill_load", name="plan-command")
        approved = yield from call("plan", plan_id=plan_id)
        assert approved["spec"]["source_task"]["deft_mining"]["iterations"] == 2
        change = {"deft_mining": {"iterations": 1}}
        made = yield from call(
            "replan", plan_id=plan_id, change=change, reason=text, idempotency_key="replan-1"
        )
        return f"The plan {made['plan_id']} has one round instead of two."

    handled = {"command_id": command.command_id, "kind": "change", "text": text}
    run = wake(gateway, changes(), plan_id, handled)
    assert run.created_plan_id is not None
    assert gateway.store.plan(run.created_plan_id).spec["source_task"]["deft_mining"]["iterations"] == 1
    assert gateway.store.replaced_by(plan_id) == run.created_plan_id


def test_the_skills_for_one_decision_fit_into_one_answer():
    loaded = asyncio.run(
        SKILLS.binding().handler({"names": [*PROCEDURES, "deft", "deft-train"]}, ToolContext(owner=ANNA))
    )
    assert len(loaded["skills"]) == 5

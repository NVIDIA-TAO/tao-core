# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The plan supervisor of a site that runs its plans as workflows.

What its skills say is true: their examples work, and their tables have every cause and every code. And the
real agent can do its work with the tools and the skills that it has. Only its model is made up: it follows a
script (``Scripted``).
"""

import asyncio
import itertools
import json
import re
from types import SimpleNamespace

import pytest
from container_support import IMAGE
from cv_gateway_support import EXAMPLES, writes_the_next_file
from cv_plan_support import FILES, IMAGES, cv_plan, inner, methods, workflow_file
from pipeline_support import MASTER, PIPELINE, SignDesk
from plan_support import ANNA
from script_support import Scripted, call

from khai.core.contracts.llm import AgentModelConfig, ModelCapabilities, ModelRef
from khai.core.workflow.names import Cause, CommandKind
from khai.harness.agents.definitions import ExecutionLimits
from khai.harness.agents.plan_supervisor import PROCEDURES, PlanSupervisor, plan_supervisor_definition
from khai.harness.agents.plan_tools import plan_tool_bindings
from khai.harness.context.builder import ContextBuilder
from khai.harness.cv.pipelines.kit import PipelineKit, allowed, plan_values
from khai.harness.skills import load_skills
from khai.harness.tools.dispatcher import ToolDispatcher
from khai.harness.tools.registry import ToolContext, ToolEffect, ToolRegistry
from khai.harness.tools.sandbox import sandbox_bindings
from khai.harness.workflow.compile import compile_workflow, settings_problems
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
COMPOSED = {
    "master": f"{MASTER}steps: [sign-train, sign-read, sign-score]\n",
    "workflow": None,
}  # a pipeline without a ready file
QUICK = {"workflow": {"intent": {"evaluate": True}}}  # it only scores the start model


LISTS = ("train_list", "check_list", "truth")


# ---- what the skills say -----------------------------------------------------------------------------------
def example(skill, language, part=""):
    """The one example in this language that a skill shows, in the ``part`` with this heading if it has
    several."""
    [text] = re.findall(rf"```{language}\n(.*?)```", section(skill, part), re.DOTALL)
    return text


def section(skill, heading=""):
    """The part of a skill below this heading; the whole skill without one."""
    text = SKILLS.skills[skill].instructions
    return re.split(r"^## ", text.split(f"\n## {heading}\n")[1], flags=re.MULTILINE)[0] if heading else text


def table(skill, heading):
    """The first column of the table after ``heading``, its names only."""
    text = SKILLS.skills[skill].instructions.split(heading)[1]
    rows = re.match(r"\s*\|.*?\|\n\s*\|[-| ]+\|\n((?:\s*\|.*\|\n)+)", text).group(1)
    return re.findall(r"`(\w+)`", "\n".join(row.split("|")[1] for row in rows.splitlines()))


def test_the_causes_of_a_failure_are_all_explained():
    listed = table("workflow-yaml", "What the causes mean:\n")
    assert sorted(listed) == sorted(cause.value for cause in Cause)


def test_the_example_for_the_supervisor_s_own_settings_works():
    document, shown = workflow_file(), example("workflow-yaml", "yaml", "How the steps are connected")
    inner(document, "train")["with"] = read_yaml(shown, "example")["with"]
    plan = cv_plan(chosen=methods("astra_attribute", generates=True))
    lock = plan.compile(document).document
    assert inner(lock, "train")["runtime"] == {"dataset.train.num_workers": 4}


def test_the_example_of_a_step_of_the_site_is_the_one_of_its_skill():
    """``test_cv_plans_extra_steps`` runs a file with it."""
    shown = read_yaml(example("workflow-yaml", "yaml", "Add a step of this site"), "example")
    own = (EXAMPLES / "label-check" / "SKILL.md").read_text()
    assert shown == read_yaml(re.search(r"```yaml\n(.*?)```", own, re.DOTALL)[1], "label-check")


def test_the_example_of_a_file_from_step_cards_can_run(tmp_path):
    document = read_yaml(example("workflow-yaml", "yaml", "Write a file from step cards"), "example")
    site = SignDesk(tmp_path, **COMPOSED, images=document["images"])
    files = {f"data.{name}": {"uri": "file:///a", "sha256": "a" * 64, "schema": "file"} for name in LISTS}
    values = plan_values(site.pipeline.asks, {"data.signs": "/data/signs", "epochs": 5}, files)
    approved = allowed(site.pipeline, document["metadata"]["plan"], values)
    lock = compile_workflow(document, approved, site.pipeline.on(site.offer), PipelineKit()).workflow
    assert [step.name for step in lock.every_step] == ["train", "read", "score"]
    assert lock.steps[0].settings == {"epochs": 5}


def test_the_example_of_a_question_asks_for_a_setting_that_a_plan_can_take():
    asked, plan = json.loads(example("workflow-yaml", "json")), cv_plan()
    assert set(asked) == {"question", "settings"}
    assert settings_problems(asked["settings"], plan.approved, plan.offer, plan.kit) == []


def changes_shown():
    """How ``plan-command`` writes each change that a user can want."""
    text = SKILLS.skills["plan-command"].instructions
    rows = re.findall(r"^ *\| ([^|]+) \| `(\{.*?\})`", text, re.MULTILINE)
    return {wish: json.loads(change) for wish, change in rows}


def test_the_example_of_a_change_of_a_pipeline_makes_a_new_request(signs):
    change = changes_shown()["another answer to a question of a pipeline that this site has added"]
    before = signs.draft(values={"epochs": 3})
    after = signs.requests.draft(signs.requests.changed(before, change))
    assert after["task"] == {**before["task"], "values": {**before["task"]["values"], "epochs": 5}}


def test_the_examples_of_a_change_make_a_new_request(desk):
    shown = {wish: change for wish, change in changes_shown().items() if "pipeline" not in wish}
    here = {"device": "rtx-pro-6000", "runtime": "trt"}  # the GPU of the desk's worker
    card = (EXAMPLES / "label-check" / "skill.yaml").read_text().split("version: 1.0.0\n")[1]
    desk.own_skills(f"name: label-check\n{card}", images={**IMAGES, "label_check": IMAGE})
    before, after = desk.draft(deployment=here), {}
    for wish, change in shown.items():
        after[wish] = desk.requests.draft(desk.requests.changed(before, change))
    assert after["another target"]["task"]["kpi"]["objectives"][0]["target"] == 0.8
    assert after["4 rounds"]["task"]["deft_mining"]["iterations"] == 4
    assert after["20 GPU-hours"]["task"]["budget"]["gpu_hours"] == 20
    mining = after["at most 4,000 mined rows in a round"]["task"]["methods"]["mining"]
    assert mining == {"name": "knn_embedding", "params": {"max_samples": 4000}}
    searches = after["a search for better training settings"]
    assert "gears" not in before["task"] and list(searches["task"]["gears"]) == ["hpo"]
    copies = after["small copies of the model"]
    for changed in (copies, after["a limit on the speed"]):
        assert changed["task"]["gears"] == {"model": {"precisions": ["fp16", "int8"]}}
    [own] = after["one more step, which this site has added"]["task"]["extra_steps"]
    assert (own["uses"], own["settings"]) == ("label-check", {"min_score": 0.25})
    assert len(after) == 8
    # Two of the rows say how to take a gear out again.
    out = re.findall(r"`(\{[^`]*null\}\})`", SKILLS.skills["plan-command"].instructions)
    for with_gear, leave_out in zip((searches, copies), out, strict=True):
        without = desk.requests.draft(desk.requests.changed(with_gear, json.loads(leave_out)))
        assert "gears" not in without["summary"]["execution_constraints"]


# ---- the agent ---------------------------------------------------------------------------------------------
def wake(gateway, script, plan_id, command=None, skills=SKILLS):
    """Wake the real plan supervisor of a gateway for a plan. Its report, and what the plans know of the
    run."""
    registry = ToolRegistry((*plan_tool_bindings(gateway.plans), skills.binding()))
    builder = ContextBuilder(ToolDispatcher(registry), CAPABILITIES)
    model = Scripted(script)
    agent = PlanSupervisor(plan_supervisor_definition(MODEL, LIMITS, skills), model, builder)
    context = ToolContext(owner=ANNA)
    run = asyncio.run(agent.supervise(ANNA, plan_id, command, (), context=context))
    assert run.error is None, run.error
    return run


def test_no_call_that_a_restart_cut_off_can_block_the_supervisor(cv_gateway):
    """The next gateway has to know how the call ended before it wakes the supervisor again. So each tool only
    reads, or can be called again with the same key, or says that its calls end with the gateway."""
    scripts = sandbox_bindings(SimpleNamespace(writable=()))
    registry = ToolRegistry((*plan_tool_bindings(cv_gateway().plans), SKILLS.binding(), *scripts))
    supervisor = plan_supervisor_definition(MODEL, LIMITS, SKILLS, sandbox=True)
    for tool in registry.select(supervisor.allowed_tools):
        needed = tool.definition.input_schema.get("required", ())
        settled = tool.effect is ToolEffect.READ_ONLY or "idempotency_key" in needed or tool.interrupted
        assert settled, tool.ref.name


def test_the_supervisor_writes_the_file_of_a_gear_and_starts_it(cv_gateway):
    gateway = cv_gateway()
    plan_id = gateway.start(**QUICK)
    run = wake(gateway, writes_the_next_file(plan_id), plan_id)
    assert run.report == "I started the gear data."
    gateway.carry_on(plan_id)
    view = gateway.view(plan_id)
    assert (view["status"], view["targets"]["kpi"]["value"]) == ("completed", 0.5)
    ready = read_yaml(FILES["score-only"].read_text(), "score-only.yaml")
    written = read_yaml(gateway.backend.view.workflow_file(gateway.store.plan(plan_id))["workflow"], "w.yaml")
    assert written["steps"] == ready["steps"]


def test_the_supervisor_can_begin_with_the_model_gear_and_needs_no_other_one(cv_gateway):
    """The user only wants a fast copy of a model. What the status and the skills say is enough to write
    a file that scores the start model and copies it."""
    gateway = cv_gateway()
    limits = [{"task": "system", "metric": "latency_ms", "max": 10}]
    plan_id = gateway.start(
        **QUICK,
        kpi={"objectives": [{"metric": "retrieval_map"}], "guards": limits},
        deployment={"device": "local", "runtime": "trt"},
    )
    wake(gateway, writes_the_next_file(plan_id, "model"), plan_id)
    gateway.carry_on(plan_id)
    view = gateway.view(plan_id)
    assert (view["status"], [one["gear"] for one in view["gears"]]) == ("candidate_found", ["model"])
    assert view["targets"]["latency"]["met"]
    written = gateway.written(plan_id)
    assert inner(written, "original")["inputs"]["checkpoint"] == "${plan.start_checkpoint}"
    assert "${gears." not in write_yaml(written)


HERE = {"device": "local", "runtime": "trt"}
BETTER = {"objectives": [{"target": 0.505}]}  # one round of the loop reaches it
FAST = [{"task": "system", "metric": "latency_ms", "max": 10}]  # what an FP16 copy meets


@pytest.mark.parametrize(
    ("request_", "gears"),
    [
        ({"kpi": BETTER}, ["data"]),
        ({**QUICK, "kpi": {"objectives": [{"metric": "retrieval_map"}], "guards": FAST}}, ["model"]),
        ({"kpi": {**BETTER, "guards": FAST}}, ["data", "model"]),
    ],
    ids=["accuracy", "speed", "both"],
)
def test_the_supervisor_writes_only_the_files_of_the_gears_that_the_plan_needs(cv_gateway, request_, gears):
    """One file each time it is woken. The next gear gets its file only after the one before has ended, and
    KHAI ends the plan after the last one."""
    gateway = cv_gateway()
    plan_id = gateway.start(**request_, deployment=HERE)
    for number, gear in enumerate(gears, start=1):
        assert gateway.view(plan_id)["status"] == "awaiting_decision"
        wake(gateway, writes_the_next_file(plan_id, gear), plan_id)
        assert [file.gear for file in gateway.store.files(plan_id)] == gears[:number]
        gateway.carry_on(plan_id)
    runs = gateway.engine_store.runs(plan_id)
    assert [run.gear for run in runs] == gears
    assert all(before.ended_at <= after.started_at for before, after in itertools.pairwise(runs))
    assert gateway.view(plan_id)["status"] == "candidate_found"


def test_the_supervisor_reads_the_order_of_the_gears_in_a_skill():
    """No code has it, so the skill has to name every gear of KHAI, and what a plan wants of it."""
    text = SKILLS.skills["next-gear"].instructions
    first = text.partition("| The plan wants | Run first | Then |")[2].partition("\n\n")[0]
    rows = [row.split("|")[1:3] for row in first.splitlines()[2:]]
    assert {wants.split(":")[0].strip(): gear.strip() for wants, gear in rows} == {
        "A model that is better at its task, or to know how good it is": "`data`",
        "Only speed, less memory or small copies": "`model`",
        "Both": "`data`",
    }


def test_the_supervisor_writes_a_file_from_the_step_cards_of_a_site(sign_gateway):
    """It reads the cards with ``skill_load``, and connects the steps by their formats."""
    gateway = sign_gateway(files=COMPOSED)
    plan_id = gateway.start()
    skills = load_skills(gateway.plans.skills.root)
    wake(gateway, _composes(plan_id), plan_id, skills=skills)
    gateway.carry_on(plan_id)
    view = gateway.view(plan_id)
    assert (view["status"], view["gears"][0]["gear"]) == ("completed", PIPELINE)


def _composes(plan_id):
    status = yield from call("status", plan_id=plan_id)
    [choice] = status["next_gears"]
    assert choice["start_from"] == ""
    steps = re.findall(r"[a-z]+-[a-z]+", choice["change"][0].partition("only: ")[2])
    loaded = yield from call("skill_load", names=["next-gear", "workflow-yaml", choice["skill"], *steps])
    cards = {one["skill"]: json.dumps(one) for one in loaded["skills"]}
    assert all("signs.model" in cards[name] for name in ("sign-train", "sign-read"))  # what connects them
    shown = next(text for name, text in cards.items() if name == "workflow-yaml")
    part = json.loads(shown)["instructions"].split("\n## Write a file from step cards\n")[1]
    document = read_yaml(re.search(r"```yaml\n(.*?)```", part, re.DOTALL)[1], "example")
    document["metadata"]["plan"] = plan_id
    document["images"] = json.loads(cards[choice["skill"]])["images"]
    text = write_yaml(document)
    checked = yield from call(
        "workflow_compile", plan_id=plan_id, gear=choice["gear"], workflow=text, idempotency_key="check-1"
    )
    assert checked.get("problems") is None, checked
    yield from call("workflow_run", plan_id=plan_id, version=checked["version"], idempotency_key="run-1")
    return "I trained the reader, and scored it."


def test_the_supervisor_starts_the_file_of_the_plan_that_its_own_goes_on_from(cv_gateway):
    """The earlier plan has run it with another number of loader processes."""
    gateway = cv_gateway()
    first = gateway.start(**QUICK)
    file, loaders = gateway.write(first), {"dataset.train.num_workers": 2}
    inner(file, "baseline")["with"] = {"runtime": loaders}
    gateway.run(first, document=file)
    gateway.carry_on(first)

    second = gateway.start(continues=first)
    run = wake(gateway, writes_the_next_file(second), second)
    assert run.report == "I started the gear data."
    gateway.carry_on(second)
    view = gateway.view(second)
    assert (view["status"], view["taken_over"][0]["plan_id"]) == ("completed", first)
    assert inner(gateway.written(second), "baseline")["with"] == {"runtime": loaders}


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
        yield from call("skill_load", names=["workflow-yaml", "data-gear/evaluate"])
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
        SKILLS.binding().handler(
            {"names": [*PROCEDURES, "data-gear", "data-gear/train"]}, ToolContext(owner=ANNA)
        )
    )
    assert len(loaded["skills"]) == 5

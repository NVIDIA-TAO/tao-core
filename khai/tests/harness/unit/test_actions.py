# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import hashlib
import json
import logging
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import harness_support
import pytest
from harness_support import MODEL_A, SCENARIO, task, write_site

from khai.core.contracts.tools import ToolCall, ToolFailureKind
from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.cv.defaults import with_methods
from khai.core.errors import CapabilityError, ConflictError, KhaiError, NotFoundError, ValidationError
from khai.harness.agents.cv_agent import CV_AGENT as CV_AGENT_REF
from khai.harness.agents.feedback_agent import FEEDBACK_AGENT
from khai.harness.agents.instructions import (
    CV_AGENT,
    FEEDBACK,
    INTAKE,
    PLAN_SUPERVISOR,
    agent_instructions,
)
from khai.harness.agents.khai_cv_tool import (
    CV_AGENT_ROLE,
    FEEDBACK_ROLE,
    INTAKE_ROLE,
    PLAN_SUPERVISOR_ROLE,
    khai_cv_bindings,
    khai_cv_instructions,
    khai_cv_tool_refs,
)
from khai.harness.agents.tool_support import KhaiCvToolSettings
from khai.harness.cv.loop.actions import run_action
from khai.harness.cv.loop.store import LoopStore, Proposal
from khai.harness.cv.registries.packaged import model_manifests
from khai.harness.cv.runner.run_spec import no_gain_patience
from khai.harness.cv.site import endpoint_defaults, load_site
from khai.harness.logs import CorrelationFilter, TextFormatter
from khai.harness.planning.manager import automatic_message
from khai.harness.skills import load_skills
from khai.harness.tools.dispatcher import DispatchContext, ToolDispatcher
from khai.harness.tools.registry import ToolContext, ToolEffect, ToolRegistry


def catalog_models() -> list[str]:
    """The model ids of the catalog: the built-in models and the fixture models."""
    return sorted(manifest["id"] for manifest in model_manifests().values())


@pytest.fixture
def config(tmp_path, monkeypatch):
    # The requests' datasets sit in the site's data store, as a real site's do.
    roles = harness_support.TASK["data"]
    data = {role: harness_support.dataset_folder(tmp_path / "data", role) for role in roles}
    monkeypatch.setitem(harness_support.TASK, "data", data)
    write_site(tmp_path / "site.json")
    (tmp_path / "scenario.json").write_text(json.dumps(SCENARIO))
    (tmp_path / "task.json").write_text(json.dumps(task()))
    path = tmp_path / "khai-cv.json"
    path.write_text(
        json.dumps(
            {
                "db": "state/loop.sqlite",
                "workspace": "state/work",
                "site": "site.json",
                "execution": {"backend": "scripted", "scenario": "scenario.json", "state": "state/jobs"},
            }
        )
    )
    return path


def test_actions_return_json_and_advance_the_loop(config):
    models = run_action(config, "s1", "catalog", {})
    draft = run_action(config, "s1", "task-draft", {"task": task()})
    created = run_action(
        config,
        "s1",
        "plan-create",
        {"task": task(), "digest": draft["digest"], "idempotency_key": "c1"},
    )
    started = run_action(
        config,
        "s1",
        "start",
        {"plan_id": created["plan_id"], "executor": "e1", "idempotency_key": "s1"},
    )
    status = run_action(config, "s1", "status", {"plan_id": created["plan_id"]})

    # The catalog is the built-in models and the fixture models, each bound by its model id.
    assert [model["id"] for model in models["models"]] == catalog_models()
    assert (created["status"], started["attempt"]) == ("queued", 1)
    assert (status["status"], status["next"]) == ("awaiting_decision", "decide")
    # The first teacher is the first catalog binding serving the task: oneformer (0.93 mIoU at 83 ms).
    assert status["attempts"][0]["stages"][0]["values"] == {"kpi": 0.93, "latency": 83.0}


def test_the_config_sets_how_long_a_decision_may_wait(config):
    raw = json.loads(config.read_text())
    config.write_text(json.dumps({**raw, "decision_overdue_seconds": 0.001}))
    draft = run_action(config, "s1", "task-draft", {"task": task()})
    created = run_action(
        config, "s1", "plan-create", {"task": task(), "digest": draft["digest"], "idempotency_key": "c1"}
    )
    plan_id = created["plan_id"]
    run_action(config, "s1", "start", {"plan_id": plan_id, "executor": "e1", "idempotency_key": "s1"})
    run_action(config, "s1", "status", {"plan_id": plan_id})  # the stage ends: awaiting a decision

    told = run_action(config, "s1", "queue", {})["to_report"]
    events = [(item["event"], item.get("ref")) for item in told]
    assert events == [("submitted", None), ("progress", "1/data"), ("decision_overdue", "1/data")]
    run_action(config, "s1", "reported", {"plan_id": plan_id, "event": "progress", "ref": "1/data"})
    assert [item["event"] for item in run_action(config, "s1", "queue", {})["to_report"]] == [
        "submitted",
        "decision_overdue",
    ]

    config.write_text(json.dumps({**raw, "decision_overdue_seconds": 0}))
    with pytest.raises(ValidationError):
        run_action(config, "s1", "queue", {})


def test_a_retried_write_returns_the_first_response(config):
    values = {"task": task(), "idempotency_key": "c1"}

    first = run_action(config, "s1", "plan-create", values)
    again = run_action(config, "s1", "plan-create", values)

    assert first == again
    assert len(run_action(config, "s1", "status", {})["plans"]) == 1


def test_a_refused_action_raises_its_error(config):
    with pytest.raises(KhaiError) as refused:
        run_action(config, "s1", "plan-create", {"task": task(), "digest": "0" * 64, "idempotency_key": "c1"})
    with pytest.raises(ValidationError) as missing:
        run_action(config.parent / "missing.json", "s1", "status", {})

    assert refused.value.info.code == "unconfirmed_task"
    assert missing.value.info.code == "invalid_config"


def test_run_action_is_the_action_as_a_function_call(config):
    created = run_action(config, "s1", "plan-create", {"task": task(), "idempotency_key": "c1"})

    assert created["status"] == "queued"
    assert run_action(config, "s2", "status", {})["plans"] == []
    with pytest.raises(ValidationError) as unknown:
        run_action(config, "s1", "unknown", {})
    assert unknown.value.info.code == "unknown_action"


def _settings(config):
    return KhaiCvToolSettings(config_path=config)


def _call(name, arguments):
    return ToolCall(call_id="call-1", name=name, arguments=arguments)


def _dispatch(settings, role, call, context):
    dispatcher = ToolDispatcher(ToolRegistry(khai_cv_bindings(settings)))
    allowed = khai_cv_tool_refs(role)
    return asyncio.run(
        dispatcher.invoke(
            call, DispatchContext(allowed_tools=allowed, tool_timeout_seconds=30, tool_context=context)
        )
    )


def test_each_action_of_a_role_is_its_own_tool(config):
    settings = _settings(config)
    registry = ToolRegistry(khai_cv_bindings(settings))
    refs = khai_cv_tool_refs(CV_AGENT_ROLE)
    tools = {definition.name: definition for definition in registry.definitions(refs)}
    bindings = {binding.ref.name: binding for binding in registry.select(refs)}

    assert sorted(tools) == [
        "attempt",
        "catalog",
        "model",
        "plan",
        "plan_propose",
        "runs",
        "status",
        "task_draft",
    ]
    schema = tools["plan_propose"].input_schema
    assert list(schema["required"]) == ["task", "idempotency_key"]
    assert schema["properties"]["task"]["type"] == "object"
    assert "lease" not in tools["status"].input_schema["properties"]
    assert bindings["status"].effect is ToolEffect.READ_ONLY
    assert bindings["catalog"].effect is ToolEffect.READ_ONLY  # a failure is never an unknown outcome
    assert bindings["plan_propose"].effect is ToolEffect.SIDE_EFFECTING
    assert "# Agent: CV agent" in khai_cv_instructions(CV_AGENT_ROLE)


def test_the_feedback_agent_and_the_plan_supervisor_read_the_evidence_of_a_failure_read_only(config):
    registry = ToolRegistry(khai_cv_bindings(_settings(config)))
    diagnosis = {"diagnose", "plan_history", "read_file", "search_logs"}
    for role in (FEEDBACK_ROLE, PLAN_SUPERVISOR_ROLE):
        bindings = {binding.ref.name: binding for binding in registry.select(khai_cv_tool_refs(role))}
        assert diagnosis <= set(bindings)
        assert {bindings[name].effect for name in diagnosis} == {ToolEffect.READ_ONLY}
        assert "call `diagnose` with the `plan_id`" in khai_cv_instructions(role)
        assert "call `diagnose` without a `plan_id`" in khai_cv_instructions(role)
    # The Feedback agent only reads; Intake and the CV agent hand failures to it.
    feedback = registry.select(khai_cv_tool_refs(FEEDBACK_ROLE))
    assert {binding.effect for binding in feedback} == {ToolEffect.READ_ONLY}
    assert "# Agent: Feedback agent" in khai_cv_instructions(FEEDBACK_ROLE)
    for role in (INTAKE_ROLE, CV_AGENT_ROLE):
        assert not diagnosis & {ref.name for ref in khai_cv_tool_refs(role)}


def test_the_diagnosis_actions_read_only_their_owners_plans(config, tmp_path):
    plan_id = run_action(config, "s1", "plan-create", {"task": task(), "idempotency_key": "c1"})["plan_id"]
    logs = tmp_path / "logs"
    logs.mkdir()
    line = f"2026-11-19 08:00:00,000 INFO actions action.run plan_id={plan_id}"
    (logs / "20261119T080000Z.log").write_text(f"{line}\n2026-11-19 08:00:01,000 INFO actions other\n")
    report = tmp_path / "state" / "work" / plan_id / "delivery" / "report.md"
    report.parent.mkdir(parents=True, exist_ok=True)  # the plan's request trace is there
    report.write_text("# Report\n")
    spec = tmp_path / "models" / "ngc" / "nvidia" / "tao" / "m" / "v1" / "experiment.yaml"
    spec.parent.mkdir(parents=True)
    spec.write_text("model_name: clip\n")

    found = run_action(config, "s1", "diagnose", {"plan_id": plan_id})
    facts = (found["plan_id"], found["status"], found["attempt"], found["stages"])
    assert facts == (plan_id, "queued", None, [])
    assert run_action(config, "s1", "plan-history", {"plan_id": plan_id})["attempts"] == []
    assert run_action(config, "s1", "search-logs", {}, log_dir=logs)["lines"] == [line]
    assert run_action(config, "s1", "read-file", {"path": str(report)})["lines"] == ["# Report"]
    # The models store is the site's: any conversation reads its text files.
    assert run_action(config, "s2", "read-file", {"path": str(spec)})["lines"] == ["model_name: clip"]
    for name, values in (
        ("diagnose", {"plan_id": plan_id}),
        ("plan-history", {"plan_id": plan_id}),
        ("search-logs", {"plan_id": plan_id}),
        ("read-file", {"path": str(report)}),
    ):
        with pytest.raises(NotFoundError):
            run_action(config, "s2", name, values, log_dir=logs)
    assert run_action(config, "s2", "search-logs", {}, log_dir=logs)["lines"] == []


@pytest.mark.parametrize("agent", [INTAKE, CV_AGENT, FEEDBACK, PLAN_SUPERVISOR])
def test_each_agent_has_packaged_instructions_without_skill_front_matter(agent):
    text = agent_instructions(agent)

    assert text.startswith("# Agent: ")
    assert "## Execution Contract" in text
    assert not text.startswith("---")


def test_the_plan_supervisor_reports_the_kpis_change_and_the_outcome_that_finish_returns():
    """Its final report quotes what ``finish`` returns in ``delivery``: the KPI against the baseline
    (QAA-132), copied rather than computed, and what a plan that runs one workflow found. The final
    report is its ``run-report`` skill, which its instructions tell it to load when the plan ends."""
    report = load_skills().skills["run-report"].instructions

    assert "load the `run-report` skill" in agent_instructions(PLAN_SUPERVISOR)
    assert "from `delivery.kpi_change`, never computed by you" in report
    assert "`relative_change`, a fraction: 0.1 is\n  +10%" in report
    assert "Take the numbers from\n  the `finish` result's `delivery.outcome`" in report


def test_the_plan_supervisor_starts_the_model_gear_and_tries_the_next_teacher_after_a_teacher_file_failure(
    config,
):
    """QAB-136, QAA-065: a teacher that meets the accuracy KPI but misses a latency or memory target goes
    through the Model Gear (`model_gear`, which only the plan supervisor has). QAA-136/146: a gear stage
    or segment that failed on the teacher's model files ends that teacher, not the plan."""
    registry = ToolRegistry(khai_cv_bindings(_settings(config)))
    selected = registry.select(khai_cv_tool_refs(PLAN_SUPERVISOR_ROLE))
    supervisor = {binding.ref.name: binding for binding in selected}
    assert "idempotency_key" in supervisor["model_gear"].definition.input_schema["required"]
    for role in (CV_AGENT_ROLE, FEEDBACK_ROLE, INTAKE_ROLE):
        assert "model_gear" not in [ref.name for ref in khai_cv_tool_refs(role)]
    instructions = agent_instructions(PLAN_SUPERVISOR)
    deft_loop = load_skills().skills["deft-loop"].instructions
    for text in (instructions, deft_loop):
        assert "`model_gear_due`" in text and "`model_gear`" in text
    assert "A gear stage failed on the teacher's model files" in instructions
    assert "`attempt <n> data gear failed`" in instructions


def test_the_deft_loop_skill_stops_after_as_many_rounds_without_a_gain_as_the_code_does():
    """One round, KHAI's default patience: a supervisor that writes its rounds stops where the fixed DEFT
    workflow stops."""
    deft_loop = " ".join(load_skills().skills["deft-loop"].instructions.split())

    assert no_gain_patience({}) == 1
    assert "stop once a round kept the previous checkpoint" in deft_loop
    assert "two rounds in a row" not in deft_loop


def test_a_role_without_instructions_gets_only_the_tool_rules():
    assert "# Agent:" not in khai_cv_instructions(INTAKE_ROLE)


def test_intake_lists_every_model_of_the_site_with_the_catalog_tool(config):
    """Intake answers which and how many models the site has from `catalog`, which lists them all
    (it retrieves no catalog records: apps test_knowledge)."""
    listed = _dispatch(_settings(config), INTAKE_ROLE, _call("catalog", {}), ToolContext(owner="s1"))

    assert listed.ok
    assert [model["id"] for model in listed.output["result"]["models"]] == catalog_models()
    rules = khai_cv_instructions(INTAKE_ROLE)
    assert "`catalog` lists every CV teacher available for training" in rules
    assert "answer from its result only" in rules


def test_a_catalog_of_an_unknown_task_profile_is_refused_naming_the_profiles(config):
    """QAB-070: a task profile the site does not have (an agent's guess such as `image_retrieval`) is
    refused with `unknown_task` and the site's profiles, never answered with an empty model list; a
    known profile lists its models."""
    settings = _settings(config)
    guessed = _dispatch(
        settings, INTAKE_ROLE, _call("catalog", {"task_profile": "image_retrieval"}), ToolContext(owner="s1")
    )
    known = _call("catalog", {"task_profile": "embedding.retrieval.v1"})
    listed = _dispatch(settings, INTAKE_ROLE, known, ToolContext(owner="s1"))

    assert not guessed.ok
    error = guessed.failure.details["error"]
    assert error["code"] == "unknown_task"
    assert "embedding.retrieval.v1" in error["message"]
    assert {"id": "embedding.retrieval.v1", "category": "embedding"} in error["details"]["task_profiles"]
    assert listed.ok and "siglip2-pas" in [model["id"] for model in listed.output["result"]["models"]]


def test_intake_asks_for_every_missing_value_in_one_message_from_the_catalog(config):
    """QAA-073/074: Intake reads the values no default gives from its `catalog` tool and asks for
    everything missing at once, never what the user gave, and never asks for a benchmark (the
    proposal's `no_benchmark` warning covers it, QAA-045)."""
    listed = _dispatch(_settings(config), INTAKE_ROLE, _call("catalog", {}), ToolContext(owner="s1"))

    assert "required_without_default" in listed.output["result"]["planning"]
    assert "`planning.required_without_default`" in khai_cv_instructions(INTAKE_ROLE)
    text = " ".join(agent_instructions(INTAKE).split())
    assert "Ask for everything that is missing or unclear in one short message" in text
    assert "Never ask again for what the user already gave." in text
    assert "never ask for it, the proposal warns when there is none" in text
    assert "ask for it once" not in text
    cv_agent = " ".join(agent_instructions(CV_AGENT).split())
    assert "Report every issue left, of every kind below, in one `Needs from the user:` list" in cv_agent


def test_intake_says_a_value_the_model_does_not_have_is_not_supported():
    """QAB-043 (US-061): a preset (metric, model) the user chose that the model does not have is
    refused by `task_draft`; Intake tells the user that value is not supported and lists the
    supported ones."""
    text = " ".join(agent_instructions(INTAKE).split())

    assert "say that the value, by its name, is not supported" in text
    assert "list the supported ones so the user can choose" in text


def test_intake_recommends_a_metric_and_asks_for_latency_with_the_deployment():
    """QAA-077 (US-022 AC3): a missing metric is asked with a recommendation from the catalog and a
    reason, and accepting it chooses it. QAA-075 (US-022 AC2): a missing deployment is asked with the
    latency limit in the same message."""
    text = " ".join(agent_instructions(INTAKE).split())

    assert "recommend a metric with the question: the `metrics` of the model the user named" in text
    assert "A reply that accepts the recommendation" in text
    assert "a target alone needs no question" in text
    assert "ask in the same message whether the model has a latency limit (or none)" in text


def test_feedback_offers_a_budget_increase_for_a_plan_that_used_its_budget():
    """QAA-102 (US-026 AC6): asked what a plan that used its budget needs to continue, Feedback says it
    needs more budget, which the user approves before anything runs."""
    text = " ".join(agent_instructions(FEEDBACK).split())

    assert "to continue it needs more budget: the user can approve a budget increase" in text
    assert "only after the user approves it; nothing continues on its own" in text


def test_intake_says_a_maximum_cost_is_not_supported():
    """QAA-067 (US-018 AC1): KHAI has no pricing; a maximum cost the user asks for is declined in the
    reply, never stored or shown as a plan value."""
    text = " ".join(agent_instructions(INTAKE).split())

    assert "a maximum cost is not supported: KHAI cannot enforce a spending cap" in text
    assert "Never write a cost into the request or show one as a plan value." in text
    # it says so in the reply that shows the proposal, before it (QAA-067 reads that first reply)
    assert "such as a maximum cost, say so first, in this reply, before the proposal" in text


def test_a_comparison_says_which_changes_improve_and_which_regress():
    """QAA-178 (US-067 AC2): a baseline-vs-optimized comparison marks each change as an improvement or a
    regression by the metric's direction, so a latency drop (a negative delta) reads as an improvement."""
    for agent in (INTAKE, FEEDBACK):
        text = " ".join(agent_instructions(agent).split())
        assert "whether it is an improvement or a regression by the metric's direction" in text
        assert "so a latency that drops is an improvement" in text


def test_the_plan_supervisor_ends_a_workflow_without_exhausted_as_completed():
    """QAA-226: the supervisor finishes a workflow that judges nothing `completed` and never repeats a
    refused call (`action_not_allowed`)."""
    text = " ".join(agent_instructions(PLAN_SUPERVISOR).split())
    rule = "(a gap analysis, an evaluation, mining or training on its own) ends `completed`"
    assert rule in text
    assert "| `action_not_allowed` |" in text and "never repeat a refused call" in text


def test_a_tool_runs_its_action_in_process_and_records_the_created_plan(config):
    settings = _settings(config)
    context = ToolContext(owner="s1")
    arguments = {"task": task(), "idempotency_key": "p1"}
    proposed = _dispatch(settings, CV_AGENT_ROLE, _call("plan_propose", arguments), context)
    assert proposed.ok and proposed.output["result"]["proposed"] and context.created_plan_id is None

    created = _dispatch(settings, INTAKE_ROLE, _call("plan_approve", {"idempotency_key": "a1"}), context)
    refused = _dispatch(settings, CV_AGENT_ROLE, _call("status", {"plan_id": "nope"}), context)
    other_role = _dispatch(
        settings, CV_AGENT_ROLE, _call("stop", {"plan_id": "nope", "idempotency_key": "s"}), context
    )

    assert created.ok and context.created_plan_id == created.output["result"]["plan_id"]
    # The proposal's notices are gone; the gateway names the created plan itself.
    plan_id = created.output["result"]["plan_id"]
    assert context.reply_notices == {"plan_created": f"Plan {plan_id} was created: queued for execution."}
    assert refused.failure.kind is ToolFailureKind.TOOL_ERROR
    assert refused.failure.details["error"]["code"] == "unknown_plan"
    assert "outcome" not in refused.failure.details
    assert other_role.failure.kind is ToolFailureKind.NOT_ALLOWED


def test_the_cv_agent_can_draft_a_target_without_a_metric_and_sees_it_filled(config):
    partial = task(kpi={"objectives": [{"target": 0.9}]})

    drafted = _dispatch(
        _settings(config), CV_AGENT_ROLE, _call("task_draft", {"task": partial}), ToolContext(owner="s1")
    )

    assert drafted.ok, drafted.failure
    applied = drafted.output["result"]["defaults_applied"]
    assert any(line.startswith("kpi.objectives[0].metric = ") for line in applied), applied


def test_the_cv_agent_sees_every_missing_user_input_in_one_draft_refusal(config):
    """QAA-073: the ``task_draft`` refusal names the missing deployment target and KPI target together,
    with the inputs no default gives (``required_without_default``), so one question covers them."""
    partial = task(kpi={"objectives": [{"metric": "miou"}]})
    partial.pop("deployment")

    drafted = _dispatch(
        _settings(config), CV_AGENT_ROLE, _call("task_draft", {"task": partial}), ToolContext(owner="s1")
    )

    error = drafted.failure.details["error"]
    assert error["code"] == "invalid_task"
    assert list(error["details"]["issues"]) == [
        "deployment: the plan needs a deployment target (device and runtime)",
        "kpi/objectives: at least one objective needs a target",
    ]
    required = list(error["details"]["required_without_default"])
    assert required == ["deployment.device", "deployment.runtime"]


def test_an_approved_plan_keeps_the_turns_user_prompts_which_the_model_cannot_supply(config):
    settings = _settings(config)
    prompts = ({"message_id": "m1", "text": "Improve my detector"}, {"message_id": "m2", "text": "yes"})
    context = ToolContext(owner="s1", user_prompts=prompts)
    proposal = _call("plan_propose", {"task": task(), "idempotency_key": "p1"})
    _dispatch(settings, CV_AGENT_ROLE, proposal, context)
    forged = {"idempotency_key": "a1", "user_prompts": [{"message_id": "x", "text": "not said"}]}

    refused = _dispatch(settings, INTAKE_ROLE, _call("plan_approve", forged), context)
    created = _dispatch(settings, INTAKE_ROLE, _call("plan_approve", {"idempotency_key": "a1"}), context)

    assert not refused.ok  # not a tool argument
    plan_id = created.output["result"]["plan_id"]
    record = json.loads((config.parent / "state" / "work" / plan_id / "plan.json").read_text())
    assert record["user_prompts"] == list(prompts)


def test_a_plan_names_the_request_and_intent_it_came_from_which_the_model_cannot_supply(config):
    settings = _settings(config)
    asked = {"message_id": "request:aaa", "text": "Improve my segmenter to mIoU 0.9"}
    approved = {"message_id": "request:bbb", "text": "yes"}
    intent = "Goal: improve my segmenter\nKPI: miou 0.9"
    # the CV agent's run inside Intake's turn: it sees the turn's prompts and the intent it was handed
    proposing = ToolContext(
        owner="s1", user_prompts=(asked,), handoff={"instruction": "propose", "intent": intent}
    )
    forged = {"task": task(), "idempotency_key": "p0", "origin": {"intent": "never handed over"}}

    refused = _dispatch(settings, CV_AGENT_ROLE, _call("plan_propose", forged), proposing)
    proposed = _dispatch(
        settings, CV_AGENT_ROLE, _call("plan_propose", {"task": task(), "idempotency_key": "p1"}), proposing
    )
    approving = ToolContext(owner="s1", user_prompts=(asked, approved))
    created = _dispatch(settings, INTAKE_ROLE, _call("plan_approve", {"idempotency_key": "a1"}), approving)

    assert not refused.ok and proposed.ok, proposed.failure  # not a tool argument
    result = created.output["result"]
    assert list(result["request_trace"]["requests"]) == ["request:aaa", "request:bbb"]
    assert (result["request_trace"]["proposed_in"], result["request_trace"]["approved_in"]) == (
        "request:aaa",
        "request:bbb",
    )
    trace = json.loads(Path(result["request_trace"]["file"]).read_text())
    assert (trace["proposal"]["intent"], trace["proposal"]["request"]["text"]) == (intent, asked["text"])
    assert trace["approval"]["request"]["text"] == "yes"
    spec = run_action(config, "s1", "plan", {"plan_id": result["plan_id"]})["spec"]
    assert trace["task"] == spec["source_task"] and trace["trace"] == spec["trace"]
    assert spec["trace"]["proposed_in"] == "request:aaa"


def test_a_plan_command_names_the_request_it_was_posted_in(config):
    plan_id = run_action(config, "s1", "plan-create", {"task": task(), "idempotency_key": "c1"})["plan_id"]
    asked = {"message_id": "request:ccc", "text": "Stop it, the data is wrong"}
    context = ToolContext(owner="s1", user_prompts=(asked,))
    arguments = {"plan_id": plan_id, "kind": "stop", "text": "wrong data", "idempotency_key": "k1"}

    posted = _dispatch(_settings(config), INTAKE_ROLE, _call("plan_command", arguments), context)

    assert posted.ok, posted.failure
    with closing(LoopStore(config.parent / "state" / "loop.sqlite")) as store:
        [command] = store.plan_commands(plan_id)
    assert command.origin == {"request": asked}


def test_a_proposal_with_a_short_maximum_runtime_is_shown_with_its_warning(config):
    settings = _settings(config)
    short = task(budget={"gpu_hours": 2, "wall_clock_s": 600})
    proposing, reading = ToolContext(owner="s1"), ToolContext(owner="s1")
    warning = (
        "Warning: The maximum runtime of 10 minutes may be too short to run the plan: it is stopped when"
        " the time is up, whatever it has reached by then. A maximum runtime of at least 1 hour is"
        " suggested."
    )

    proposed = _dispatch(
        settings, CV_AGENT_ROLE, _call("plan_propose", {"task": short, "idempotency_key": "p1"}), proposing
    )
    read = _dispatch(settings, INTAKE_ROLE, _call("plan_proposal", {}), reading)

    assert proposed.ok and read.ok, proposed.failure
    assert proposing.reply_notices["proposal_warnings"] == warning
    assert reading.reply_notices["proposal_warnings"] == warning
    assert [item["code"] for item in proposed.output["result"]["summary"]["warnings"]] == ["short_runtime"]
    approved = _dispatch(settings, INTAKE_ROLE, _call("plan_approve", {"idempotency_key": "a1"}), reading)
    assert approved.ok and "proposal_warnings" not in reading.reply_notices
    assert "proposal_synthetic_data" not in reading.reply_notices
    plain = ToolContext(owner="s1")
    again = {"task": task(), "idempotency_key": "p2"}
    _dispatch(settings, CV_AGENT_ROLE, _call("plan_propose", again), plain)
    # a 100-hour default warns of nothing; every proposal says whether it generates synthetic data
    assert set(plain.reply_notices) == {"proposal", "proposal_synthetic_data"}
    assert plain.reply_notices["proposal_synthetic_data"].startswith("No synthetic data generation is used")


def test_a_proposal_keeps_and_shows_its_gpu_count_gpu_hours_and_maximum_runtime(config):
    """The GPU count, GPU-hours and maximum runtime a user sets are kept in the stored proposal (its task
    and draft) and shown in its summary, with GPU-hours counted as GPUs x hours."""
    settings = _settings(config)
    limited = task(gpu_count=2, budget={"gpu_hours": 24, "wall_clock_s": 21600})

    call = _call("plan_propose", {"task": limited, "idempotency_key": "p1"})
    proposed = _dispatch(settings, CV_AGENT_ROLE, call, ToolContext(owner="s1"))

    assert proposed.ok, proposed.failure
    with closing(LoopStore(config.parent / "state" / "loop.sqlite")) as store:
        stored = store.proposal("s1")
    assert (stored.task["gpu_count"], stored.task["budget"]) == (2, {"gpu_hours": 24, "wall_clock_s": 21600})
    summary = stored.draft["summary"]
    assert summary["budget"] == "24 GPU hours (GPUs x hours), a maximum runtime of 6 hours"
    budget = summary["execution_constraints"]["budget"]
    assert (budget["gpu_count"], budget["multiplied_by_gpu_count"]) == (2, True)
    assert summary["execution_constraints"]["runtime"]["limit_seconds"] == 21600
    assert "24 GPU-hours (active-Job hours x GPUs; the plan uses 2 GPUs)" in summary["execution_disclosure"]


def test_the_cv_agent_can_only_propose_and_intake_approves_what_the_user_saw(config):
    settings = _settings(config)
    turn = ToolContext(owner="s1")
    proposed = _dispatch(
        settings, CV_AGENT_ROLE, _call("plan_propose", {"task": task(), "idempotency_key": "p1"}), turn
    )
    turn.agent_runs.append(
        SimpleNamespace(agent=CV_AGENT_REF)
    )  # it ran in this turn: the user has not seen it

    create = _dispatch(
        settings, CV_AGENT_ROLE, _call("plan_create", {"task": task(), "idempotency_key": "c1"}), turn
    )
    same_turn = _dispatch(settings, INTAKE_ROLE, _call("plan_approve", {"idempotency_key": "a1"}), turn)
    waiting = _dispatch(settings, INTAKE_ROLE, _call("plan_proposal", {}), ToolContext(owner="s1"))

    assert proposed.ok and run_action(config, "s1", "status", {})["plans"] == []
    assert create.failure.kind is ToolFailureKind.NOT_ALLOWED
    assert same_turn.failure.details["error"]["code"] == "approval_pending"
    assert waiting.output["result"]["proposal"]["digest"] == proposed.output["result"]["digest"]


def test_a_turn_that_khai_started_itself_cannot_approve_a_plan(config):
    """In an automatic turn Intake tells the user about a plan. Nobody has said yes to anything in it."""
    run_action(config, "s1", "plan-propose", {"task": task(), "idempotency_key": "p1"})
    news = {"message_id": "request:2", "text": automatic_message({"text": "Plan plan-1 has ended."})}
    request = {"message_id": "request:3", "text": "yes, start it"}

    told = ToolContext(owner="s1", user_prompts=(news,))
    refused = _dispatch(
        _settings(config), INTAKE_ROLE, _call("plan_approve", {"idempotency_key": "a1"}), told
    )
    said = ToolContext(owner="s1", user_prompts=(news, request))
    approved = _dispatch(
        _settings(config), INTAKE_ROLE, _call("plan_approve", {"idempotency_key": "a2"}), said
    )

    assert refused.failure.details["error"]["code"] == "approval_pending"
    assert approved.ok and approved.output["result"]["status"] == "queued"


def test_harness_only_configuration_explains_why_a_plan_cannot_be_approved(config):
    settings = KhaiCvToolSettings(config_path=config, plans_enabled=False)
    request = _call("plan_approve", {"idempotency_key": "a1"})
    result = _dispatch(settings, INTAKE_ROLE, request, ToolContext(owner="s1"))
    assert result.failure.details["error"]["code"] == "deft_not_configured"
    assert not run_action(config, "s1", "status", {})["plans"]


def test_a_feedback_agent_run_in_the_turn_does_not_hold_back_the_approval(config):
    run_action(config, "s1", "plan-propose", {"task": task(), "idempotency_key": "p1"})
    turn = ToolContext(owner="s1")
    turn.agent_runs.append(SimpleNamespace(agent=FEEDBACK_AGENT))  # the user asked why something failed

    approved = _dispatch(
        _settings(config), INTAKE_ROLE, _call("plan_approve", {"idempotency_key": "a1"}), turn
    )

    assert approved.ok and approved.output["result"]["status"] == "queued"


def test_approving_creates_exactly_the_proposed_plan_once(config):
    proposed = run_action(config, "s1", "plan-propose", {"task": task(), "idempotency_key": "p1"})

    approved = run_action(config, "s1", "plan-approve", {"idempotency_key": "a1"})
    again = run_action(config, "s1", "plan-approve", {"idempotency_key": "a1"})
    with pytest.raises(NotFoundError) as nothing:
        run_action(config, "s1", "plan-approve", {"idempotency_key": "a2"})
    plan = run_action(config, "s1", "plan", {"plan_id": approved["plan_id"]})["spec"]

    assert (approved, approved["status"]) == (again, "queued")
    assert plan["task_digest"] == proposed["digest"]
    assert plan["defaults_applied"] == proposed["defaults_applied"]
    assert nothing.value.code == "no_proposal"
    assert run_action(config, "s1", "plan-proposal", {}) == {"proposal": None}
    with pytest.raises(NotFoundError):
        run_action(config, "s2", "plan-approve", {"idempotency_key": "a1"})


def test_an_approved_plan_is_logged_as_json_with_where_its_record_is(config, caplog):
    proposal = {"task": task(), "idempotency_key": "p1"}
    run_action(config, "s1", "plan-propose", proposal, llm_endpoint=ENDPOINT)
    with caplog.at_level(logging.INFO, logger="khai.harness.cv.loop.service"):
        approved = run_action(config, "s1", "plan-approve", {"idempotency_key": "a1"}, llm_endpoint=ENDPOINT)
        # A repeat of the same approval returns the first response and logs nothing more.
        run_action(config, "s1", "plan-approve", {"idempotency_key": "a1"}, llm_endpoint=ENDPOINT)

    lines = [record for record in caplog.records if record.getMessage() == "plan.approved"]
    (logged,) = [record.khai_event_fields for record in lines]
    path = config.parent / "state" / "work" / approved["plan_id"] / "plan.json"
    record = json.loads(path.read_text())
    plan_id = approved["plan_id"]
    assert (logged["plan_id"], logged["session_id"], logged["origin"]) == (plan_id, "s1", "approved")
    assert logged["record"] == str(path)
    shown = json.loads(json.dumps(logged["plan"]))  # the line's JSON
    # The plan as recorded, without the CV defaults, which only its record keeps.
    defaults = record["resolved"]["cv_defaults"]
    assert {**shown, "resolved": {**shown["resolved"], "cv_defaults": defaults}} == record
    assert "cv_defaults" not in shown["resolved"]
    assert shown["resolved"]["llm_endpoint"] == ENDPOINT


def _logged(caplog, event: str) -> list[tuple[int, dict]]:
    """The level and the JSON fields of each ``event`` line the CV service logged."""
    lines = [record for record in caplog.records if record.getMessage() == event]
    return [(record.levelno, json.loads(json.dumps(record.khai_event_fields))) for record in lines]


# A KPI metric the task profile does not report: the task cannot be planned (``invalid_task``).
UNKNOWN_METRIC = {"kpi": {"objectives": [{"metric": "no_such_metric", "target": 0.5}]}}


def test_a_drafted_task_is_logged_at_info_as_given_and_as_completed(config, caplog):
    given = task()
    with caplog.at_level(logging.INFO, logger="khai.harness.cv.loop.service"):
        draft = run_action(config, "s1", "task-draft", {"task": given})

    ((level, logged),) = _logged(caplog, "task.drafted")
    assert level == logging.INFO
    assert (logged["session_id"], logged["digest"]) == ("s1", draft["digest"])
    assert logged["task"] == given
    assert logged["completed"] == json.loads(json.dumps(draft["task"]))
    assert _logged(caplog, "task.draft_failed") == []


def test_a_refused_draft_or_proposal_is_logged_with_why_and_its_task(config, caplog):
    invalid = task(**UNKNOWN_METRIC)
    # The same refusal with secret-looking text in the task, which the log masks.
    secret = task(kpi={"objectives": [{"metric": "no_such_metric_token=abc12345", "target": 0.5}]})
    digest = run_action(config, "s1", "task-draft", {"task": task()})["digest"]
    # That draft's task.drafted line is captured too when INFO is already on (pytest's --log-level, or
    # another test's logging setup): only the refused calls' lines are checked.
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="khai.harness.cv.loop.service"):
        with pytest.raises(ValidationError):
            run_action(config, "s1", "task-draft", {"task": secret})
        with pytest.raises(ValidationError):
            run_action(config, "s1", "plan-propose", {"task": invalid, "idempotency_key": "p1"})
        with pytest.raises(ValidationError):
            unconfirmed = {"task": task(), "digest": "0" * 64, "idempotency_key": "p2"}
            run_action(config, "s1", "plan-propose", unconfirmed)

    ((level, drafted),) = _logged(caplog, "task.draft_failed")
    (first, unplannable), (second, unconfirmed) = _logged(caplog, "plan.propose_failed")
    assert level == first == second == logging.WARNING
    assert drafted["session_id"] == "s1"
    assert drafted["task"]["kpi"]["objectives"][0]["metric"] == "no_such_metric_token=[redacted]"
    assert "abc12345" not in json.dumps(drafted)
    for refused in (drafted, unplannable):
        assert (refused["error_code"], refused["reason"]) == ("invalid_task", "The task cannot be planned")
        assert any("no_such_metric" in issue for issue in refused["issues"])
        assert "details" not in refused  # its defaults_applied is not why it was refused
    assert (unplannable["idempotency_key"], unplannable["task"]) == ("p1", invalid)
    assert unconfirmed["error_code"] == "unconfirmed_task"
    assert unconfirmed["reason"] == "The task differs from the draft with that digest"
    assert (unconfirmed["digest"], unconfirmed["details"]) == ("0" * 64, {"expected_digest": digest})
    assert _logged(caplog, "task.drafted") == []


def test_a_conversations_diagnosis_reads_back_the_refusals_the_service_logged(config, tmp_path):
    """What the service logs (``task.drafted``, ``plan.propose_failed``) the diagnosis reads back from the
    gateway log: this conversation's refusal, why, and the draft whose completed task it refused."""
    logs = tmp_path / "logs"
    logs.mkdir()
    handler = logging.FileHandler(logs / "20261124T080000Z.log")
    handler.setFormatter(TextFormatter())
    handler.addFilter(CorrelationFilter())
    service = logging.getLogger("khai.harness.cv.loop.service")
    level = service.level
    service.setLevel(logging.INFO)
    service.addHandler(handler)
    try:
        draft = run_action(config, "s1", "task-draft", {"task": task()})
        with pytest.raises(ValidationError):
            unconfirmed = {"task": draft["task"], "digest": "0" * 64, "idempotency_key": "p1"}
            run_action(config, "s1", "plan-propose", unconfirmed)
        with pytest.raises(ValidationError):  # another conversation's
            run_action(
                config, "s2", "plan-propose", {"task": task(**UNKNOWN_METRIC), "idempotency_key": "p1"}
            )
    finally:
        service.removeHandler(handler)
        service.setLevel(level)
        handler.close()

    found = run_action(config, "s1", "diagnose", {}, log_dir=logs)

    (refusal,) = found["refusals"]
    assert (refusal["event"], refusal["error_code"]) == ("plan.propose_failed", "unconfirmed_task")
    assert refusal["details"] == {"expected_digest": draft["digest"]}
    assert (refusal["from_draft"]["digest"], refusal["from_draft"]["refused"]) == (
        draft["digest"],
        "completed",
    )
    profile = task()["task"]
    assert {"path": "task", "given": profile, "completed": [profile]} in refusal["from_draft"]["changed"]
    assert (
        run_action(config, "s2", "diagnose", {}, log_dir=logs)["refusals"][0]["error_code"] == "invalid_task"
    )


def test_a_refused_plan_approval_replan_or_revision_is_logged_with_why(config, caplog):
    plan_id = run_action(config, "s1", "plan-create", {"task": task(), "idempotency_key": "c1"})["plan_id"]
    run_action(config, "s1", "start", {"plan_id": plan_id, "executor": "e1", "idempotency_key": "s1"})
    run_action(config, "s1", "status", {"plan_id": plan_id})  # the stage ends: awaiting a decision
    with caplog.at_level(logging.INFO, logger="khai.harness.cv.loop.service"):
        with pytest.raises(NotFoundError):
            run_action(config, "s1", "plan-approve", {"idempotency_key": "a1"})
        with pytest.raises(ValidationError):
            run_action(config, "s1", "plan-create", {"task": task(**UNKNOWN_METRIC), "idempotency_key": "c2"})
        with pytest.raises(KhaiError):
            change = {"plan_id": plan_id, "change": UNKNOWN_METRIC, "reason": "r", "idempotency_key": "r1"}
            run_action(config, "s1", "replan", change)
        checked = run_action(config, "s1", "revision-validate", {"plan_id": plan_id, "gears": {}})
        with pytest.raises(KhaiError):
            run_action(config, "s1", "propose", {"plan_id": plan_id, "proposal": {}, "idempotency_key": "x1"})

    events = ("plan.approve_failed", "plan.create_failed", "plan.replan_failed", "revision.invalid")
    lines = [_logged(caplog, event) for event in (*events, "revision.propose_failed")]
    assert [len(logged) for logged in lines] == [1] * 5
    assert {level for ((level, _),) in lines} == {logging.WARNING}
    approval, creation, replan, revision, proposal = (fields for ((_, fields),) in lines)
    assert (approval["error_code"], approval["idempotency_key"]) == ("no_proposal", "a1")
    assert approval["reason"] == "There is no plan proposal to approve"
    assert any("no_such_metric" in issue for issue in creation["issues"])
    assert (replan["plan_id"], replan["change"]) == (plan_id, UNKNOWN_METRIC)
    assert replan["error_code"] and replan["reason"]
    assert (revision["plan_id"], revision["issues"]) == (plan_id, checked["issues"])
    assert not checked["valid"] and checked["issues"]
    assert (proposal["plan_id"], proposal["idempotency_key"]) == (plan_id, "x1")
    assert proposal["error_code"] and proposal["reason"]


def test_a_draft_that_changes_the_model_settings_is_proposed_and_approved_as_drafted(config):
    change = {"model": {"variant": "fixture-v2"}}
    draft = run_action(config, "s1", "task-draft", {"task": task(model={"id": MODEL_A, "config": change})})
    # The agent proposes the draft's completed task, whose model is the id's canonical form.
    proposal = {"task": draft["task"], "digest": draft["digest"], "idempotency_key": "p1"}
    proposed = run_action(config, "s1", "plan-propose", proposal)
    approved = run_action(config, "s1", "plan-approve", {"idempotency_key": "a1"})
    plan = run_action(config, "s1", "plan", {"plan_id": approved["plan_id"]})["spec"]

    assert draft["task"]["model"] == {
        "candidates": [MODEL_A],
        "max_candidates": 1,
        "config": change,
        "preset": "narrow",  # the model's default preset, filled in
    }
    assert proposed["digest"] == plan["task_digest"] == draft["digest"]
    assert plan["gears"]["model"]["model_id"] == MODEL_A
    assert plan["gears"]["data_gear"]["config"] == {**change, "train": {"num_gpus": 1}}


def test_a_plan_that_changes_the_model_settings_can_be_replanned(config):
    change = {"model": {"variant": "fixture-v2"}}
    created = {"task": task(model={"id": MODEL_A, "config": change}), "idempotency_key": "c1"}
    old = run_action(config, "s1", "plan-create", created)
    # The new task is the old plan's task, whose model is the id's canonical form, with the change.
    replan = {"plan_id": old["plan_id"], "change": {"budget": {"gpu_hours": 20}}, "reason": "r"}
    new = run_action(config, "s1", "replan", {**replan, "idempotency_key": "r1"})
    plan = run_action(config, "s1", "plan", {"plan_id": new["plan_id"]})["spec"]

    assert (plan["parent_plan_id"], plan["budget"]["gpu_hours"]) == (old["plan_id"], 20)
    assert plan["gears"]["data_gear"]["config"] == {**change, "train": {"num_gpus": 1}}


def test_an_approved_plan_is_kept_as_its_record_with_everything_it_runs_with(config):
    methods = {**task()["methods"], "gap_analysis": {"name": "astra_attribute"}}
    arguments = {"task": task(methods=methods), "idempotency_key": "p1"}
    proposed = run_action(config, "s1", "plan-propose", arguments, llm_endpoint=ENDPOINT)
    approved = run_action(config, "s1", "plan-approve", {"idempotency_key": "a1"}, llm_endpoint=ENDPOINT)

    plan_id = approved["plan_id"]
    record = json.loads((config.parent / "state" / "work" / plan_id / "plan.json").read_text())
    spec = run_action(config, "s1", "plan", {"plan_id": plan_id})["spec"]
    assert (record["plan_id"], record["origin"], record["plan"]) == (plan_id, "approved", spec)
    # What the user was shown and approved.
    assert record["approved"]["summary"] == proposed["summary"]
    assert approved["execution_constraints"] == proposed["summary"]["execution_constraints"]
    assert approved["execution_disclosure"] == proposed["summary"]["execution_disclosure"]
    assert spec["execution_constraints"] == approved["execution_constraints"]
    assert record["approved"]["digest"] == proposed["digest"] == spec["task_digest"]
    # What the PlanSpec leaves to the site, resolved when it was approved: the gap analysis asks the
    # gateway's own model (its URL and key variable; never the key), the mining is the request's.
    resolved = record["resolved"]
    gap_analysis, mining = resolved["methods"]["gap_analysis"], resolved["methods"]["mining"]
    assert gap_analysis["name"] == "astra_attribute"
    assert gap_analysis["vlm"] == {"model": "gpt-vision", "base_url": LLM_URL, "source": "gateway"}
    assert {name: gap_analysis["params"][name] for name in ENDPOINT} == ENDPOINT
    shipped = load_cv_defaults()["methods"]["gap_analysis"]["astra_attribute"]
    assert gap_analysis["params"]["max_calls"] == shipped["max_calls"]  # complete: every param
    requested = task()["methods"]["mining"]["params"]
    assert (mining["source"], mining["params"]["max_samples"]) == ("request", requested["max_samples"])
    assert (resolved["llm_endpoint"], resolved["vlm_endpoint"]) == (ENDPOINT, None)
    assert resolved["cv_defaults"]["methods"]["gap_analysis"]["astra_attribute"]["model"] == "gpt-vision"
    assert resolved["config"]  # the teacher's whole configuration


def test_a_plan_records_only_the_deft_model_endpoint_and_key_reference(config, monkeypatch):
    monkeypatch.setenv(VLM_ENDPOINT["api_key_env"], "fixture-deft-secret")
    endpoints = {"vlm_endpoint": VLM_ENDPOINT}
    astra = {"name": "astra_attribute"}
    arguments = {"task": task(methods={**task()["methods"], "gap_analysis": astra}), "idempotency_key": "p1"}
    proposed = run_action(config, "s1", "plan-propose", arguments, **endpoints)
    assert proposed["summary"]["deft_model"] == proposed["summary"]["methods"]["gap_analysis"]["vlm"]["model"]
    assert proposed["summary"]["deft_model"] == VLM_ENDPOINT["model"]
    assert "fixture-deft-secret" not in json.dumps(proposed)
    approved = run_action(config, "s1", "plan-approve", {"idempotency_key": "a1"}, **endpoints)
    data = (config.parent / "state" / "work" / approved["plan_id"] / "plan.json").read_text()
    assert "fixture-deft-secret" not in data
    record = json.loads(data)
    assert record["approved"]["summary"]["deft_model"] == VLM_ENDPOINT["model"]
    resolved = record["resolved"]
    params = resolved["methods"]["gap_analysis"]["params"]
    assert {name: params[name] for name in VLM_ENDPOINT} == VLM_ENDPOINT
    assert resolved["llm_endpoint"] is None
    assert resolved["vlm_endpoint"] == VLM_ENDPOINT


def test_approval_requires_a_new_proposal_when_the_deft_endpoint_changes(config):
    proposal = {"task": task(), "idempotency_key": "p1"}
    run_action(config, "s1", "plan-propose", proposal, vlm_endpoint=VLM_ENDPOINT)
    changed = {**VLM_ENDPOINT, "base_url": "https://new.example/v1"}
    with pytest.raises(ConflictError) as refused:
        run_action(config, "s1", "plan-approve", {"idempotency_key": "a1"}, vlm_endpoint=changed)
    assert refused.value.code == "deft_profile_changed"
    updated = run_action(
        config, "s1", "plan-propose", {**proposal, "idempotency_key": "p2"}, vlm_endpoint=changed
    )
    assert updated["summary"]["deft_base_url"] == changed["base_url"]
    approved = run_action(config, "s1", "plan-approve", {"idempotency_key": "a2"}, vlm_endpoint=changed)
    assert approved["plan_id"]


def test_approval_requires_a_new_proposal_when_the_own_checkpoint_file_changed(config, tmp_path):
    own = tmp_path / "trained.model"
    own.write_bytes(b"trained weights")
    asked = task(model={"id": MODEL_A, "checkpoint": str(own)})
    proposed = run_action(config, "s1", "plan-propose", {"task": asked, "idempotency_key": "p1"})
    own.write_bytes(b"retrained weights")  # the same file, other bytes

    with pytest.raises(ConflictError) as refused:
        run_action(config, "s1", "plan-approve", {"idempotency_key": "a1"})
    run_action(config, "s1", "plan-propose", {"task": asked, "idempotency_key": "p2"})
    approved = run_action(config, "s1", "plan-approve", {"idempotency_key": "a2"})
    plan = run_action(config, "s1", "plan", {"plan_id": approved["plan_id"]})["spec"]

    retrained = hashlib.sha256(b"retrained weights").hexdigest()
    assert proposed["summary"]["start_checkpoint"]["sha256"] == hashlib.sha256(b"trained weights").hexdigest()
    assert refused.value.code == "checkpoint_changed"
    assert refused.value.detail["now"] == {"uri": own.as_uri(), "sha256": retrained}
    assert plan["gears"]["model"]["checkpoint"] == {
        "uri": own.as_uri(),
        "sha256": retrained,
        "schema": "model-checkpoint",
    }


def test_approval_refused_for_a_changed_deft_vlm_names_the_proposed_and_the_current_one(config):
    proposal = {"task": task(), "idempotency_key": "p1"}
    run_action(config, "s1", "plan-propose", proposal, vlm_endpoint=VLM_ENDPOINT)
    changed = {**VLM_ENDPOINT, "base_url": "http://10.63.177.208:8000/v1"}

    with pytest.raises(ConflictError) as refused:
        run_action(config, "s1", "plan-approve", {"idempotency_key": "a1"}, vlm_endpoint=changed)

    assert refused.value.info.to_dict()["details"] == {
        "proposed": {"model": VLM_ENDPOINT["model"], "base_url": VLM_ENDPOINT["base_url"]},
        "current": {"model": changed["model"], "base_url": changed["base_url"]},
    }
    assert f"proposed with qwen3-vl at {VLM_URL}" in refused.value.info.message
    assert "/model deft is now qwen3-vl at http://10.63.177.208:8000/v1" in refused.value.info.message
    # Still waiting to be proposed again: nothing was created.
    assert run_action(config, "s1", "plan-proposal", {}, vlm_endpoint=changed)["proposal"]


def test_a_shown_proposal_made_with_another_deft_vlm_says_to_propose_again(config):
    proposal = {"task": task(), "idempotency_key": "p1"}
    run_action(config, "s1", "plan-propose", proposal, vlm_endpoint=VLM_ENDPOINT)
    same = {**VLM_ENDPOINT, "base_url": VLM_URL + "/"}  # a trailing slash is the same endpoint
    shown = run_action(config, "s1", "plan-proposal", {}, vlm_endpoint=same)["proposal"]
    assert "deft_profile_changed" not in [item["code"] for item in shown["summary"].get("warnings") or ()]

    changed = {**VLM_ENDPOINT, "base_url": "http://10.63.177.208:8000/v1"}
    shown = run_action(config, "s1", "plan-proposal", {}, vlm_endpoint=changed)["proposal"]

    (stale,) = [item for item in shown["summary"]["warnings"] if item["code"] == "deft_profile_changed"]
    assert stale["details"]["current"]["base_url"] == changed["base_url"]
    assert "Propose the plan again" in stale["message"]


def test_intake_reads_the_proposal_against_the_deft_vlm_set_with_model_now(config):
    """The tool reads a stored proposal with the gateway's current settings (``current_settings``), not
    those its agent was built with, and the gateway shows the stale warning and the proposed URL."""
    proposal = {"task": task(), "idempotency_key": "p1"}
    run_action(config, "s1", "plan-propose", proposal, vlm_endpoint=VLM_ENDPOINT)
    changed = {**VLM_ENDPOINT, "base_url": "http://10.63.177.208:8000/v1"}
    current = KhaiCvToolSettings(config_path=config, vlm_endpoint=changed)
    built = KhaiCvToolSettings(
        config_path=config, vlm_endpoint=VLM_ENDPOINT, current_settings=lambda: current
    )
    turn = ToolContext(owner="s1")

    result = _dispatch(built, INTAKE_ROLE, _call("plan_proposal", {}), turn)

    assert result.ok, result.failure
    assert turn.reply_notices["proposal"].endswith(f"configured to use qwen3-vl at {VLM_URL}.")
    warnings = turn.reply_notices["proposal_warnings"]
    assert "/model deft is now qwen3-vl at http://10.63.177.208:8000/v1" in warnings


def test_only_actions_with_the_plans_own_deft_profile_move_it(config):
    """The gateway runs a plan's actions with the DEFT profile it was approved with, and everything
    else (the plan scheduler's queue, Intake's reads) with the current one: those must not submit or
    drive the plan's gear sessions, whose Astra Jobs would then get the other profile's endpoint."""
    (config.parent / "scenario.json").write_text(json.dumps({**SCENARIO, "polls_to_finish": 100}))
    jobs = config.parent / "state" / "jobs" / "execution.json"

    def polls():
        return sum(job["polls"] for job in json.loads(jobs.read_text()).values())

    approved = {**VLM_ENDPOINT, "api_key_env": "KHAI_DEFT_KEY_" + "a" * 64}
    current = {**approved, "model": "another-vlm"}
    run_action(config, "s1", "plan-propose", {"task": task(), "idempotency_key": "p1"}, vlm_endpoint=approved)
    approve = {"idempotency_key": "a1"}
    plan_id = run_action(config, "s1", "plan-approve", approve, vlm_endpoint=approved)["plan_id"]
    start = {"plan_id": plan_id, "executor": "e1", "idempotency_key": "s1"}
    run_action(config, "s1", "start", start, vlm_endpoint=approved)
    submitted = polls()
    assert submitted > 0

    run_action(config, "s1", "queue", {}, vlm_endpoint=current)
    run_action(config, "s1", "status", {"plan_id": plan_id}, vlm_endpoint=current)
    run_action(config, "s1", "status", {"plan_id": plan_id})  # no profile at all
    assert polls() == submitted

    # A trailing slash names the same endpoint.
    same = {**approved, "base_url": approved["base_url"] + "/"}
    run_action(config, "s1", "status", {"plan_id": plan_id}, vlm_endpoint=same)
    assert polls() > submitted


def test_reading_an_older_proposal_cannot_attribute_it_to_the_current_deft_model(config):
    path = config.parent / "state" / "loop.sqlite"
    path.parent.mkdir()
    with closing(LoopStore(path)) as store, store.transaction():
        store.put_proposal("s1", Proposal(task(), "legacy", {"summary": {"teacher": MODEL_A}}, 1.0))
    settings = KhaiCvToolSettings(config_path=config, vlm_endpoint=VLM_ENDPOINT)
    turn = ToolContext(owner="s1")
    result = _dispatch(settings, INTAKE_ROLE, _call("plan_proposal", {}), turn)
    assert result.ok
    assert "no recorded DEFT model" in turn.reply_notices["proposal"]
    assert VLM_ENDPOINT["model"] not in turn.reply_notices["proposal"]


def test_a_new_proposal_replaces_the_one_before(config):
    run_action(config, "s1", "plan-propose", {"task": task(), "idempotency_key": "p1"})
    changed = {**task(), "budget": {"gpu_hours": 3}}
    second = run_action(config, "s1", "plan-propose", {"task": changed, "idempotency_key": "p2"})

    approved = run_action(config, "s1", "plan-approve", {"idempotency_key": "a1"})

    spec = run_action(config, "s1", "plan", {"plan_id": approved["plan_id"]})["spec"]
    assert spec["task_digest"] == second["digest"] and spec["budget"]["gpu_hours"] == 3


def test_a_proposal_shows_the_loop_the_user_approves(config):
    proposed = run_action(config, "s1", "plan-propose", {"task": task(), "idempotency_key": "p1"})

    loop = proposed["summary"]["loop"]
    assert loop["rounds"] >= 1 and loop["max_teachers"] >= 1
    assert loop["workflow"] and loop["steps"]


def test_the_catalog_tools_return_plain_json_for_bindings_with_default_operations(config):
    settings = _settings(config)
    context = ToolContext(owner="s1")

    catalog = _dispatch(settings, CV_AGENT_ROLE, _call("catalog", {}), context)
    model = _dispatch(settings, CV_AGENT_ROLE, _call("model", {"model_id": "segformer"}), context)

    assert catalog.ok, catalog.failure
    assert model.ok, model.failure
    row = next(row for row in catalog.output["result"]["models"] if row["id"] == "segformer")
    assert (type(row["kind"]), type(row["capabilities"][0])) == (str, str)


def test_the_model_tool_inlines_config_schema_references(config):
    settings = _settings(config)
    context = ToolContext(owner="s1")
    catalog = _dispatch(settings, CV_AGENT_ROLE, _call("catalog", {}), context).output["result"]

    for row in catalog["models"]:
        model = _dispatch(settings, CV_AGENT_ROLE, _call("model", {"model_id": row["id"]}), context)
        text = repr(model.output["result"]["config_schema"])
        assert "$ref" not in text and "$defs" not in text, row["id"]


def test_the_model_tool_lists_the_models_presets(config):
    settings = _settings(config)
    context = ToolContext(owner="s1")

    segformer = _dispatch(settings, CV_AGENT_ROLE, _call("model", {"model_id": "segformer"}), context)
    oneformer = _dispatch(settings, CV_AGENT_ROLE, _call("model", {"model_id": "oneformer"}), context)

    presets = segformer.output["result"]["presets"]
    assert presets["wide"]["config"] == {"model": {"variant": "fixture-v2"}, "train": {"num_gpus": 2}}
    assert presets["wide"]["description"].startswith("The fixture's second variant")
    assert (presets["narrow"].get("default"), presets["wide"].get("default")) == (True, None)
    assert oneformer.output["result"]["presets"] == {}


def test_the_completed_task_of_a_draft_can_be_created_as_it_is(config):
    draft = run_action(config, "s1", "task-draft", {"task": task()})
    completed = draft["task"]

    plan = run_action(
        config,
        "s1",
        "plan-create",
        {"task": completed, "digest": draft["digest"], "idempotency_key": "c1"},
    )

    assert completed["kpi"]["objectives"][0]["direction"] == "maximize"
    assert plan["status"] == "queued"


def test_a_given_direction_must_match_the_metric(config):
    wrong = task()
    wrong["kpi"]["objectives"][0]["direction"] = "minimize"

    with pytest.raises(KhaiError) as refused:
        run_action(config, "s1", "task-draft", {"task": wrong})

    assert refused.value.info.code == "invalid_task"
    assert any("direction" in issue for issue in refused.value.info.details["issues"])


def test_the_intake_plan_command_tool_posts_a_plan_command(config):
    plan_id = run_action(config, "s1", "plan-create", {"task": task(), "idempotency_key": "c1"})["plan_id"]
    context = ToolContext(owner="s1")
    arguments = {"plan_id": plan_id, "kind": "stop", "text": "wrong data", "idempotency_key": "k1"}

    posted = _dispatch(_settings(config), INTAKE_ROLE, _call("plan_command", arguments), context)

    assert [ref.name for ref in khai_cv_tool_refs(INTAKE_ROLE)] == [
        "attempt",
        "catalog",
        "plan",
        "plan_approve",
        "plan_command",
        "plan_proposal",
        "plan_resume",
        "runs",
        "status",
    ]
    assert posted.ok and context.posted_command
    assert run_action(config, "s1", "status", {"plan_id": plan_id})["next"] == "command"


def test_the_intake_plan_resume_tool_resumes_only_a_failed_plan(config):
    """The service resumes a plan its worker's preflight check failed (``test_loop``); here the tool
    refuses one that did not fail, and the other roles have no such tool."""
    plan_id = run_action(config, "s1", "plan-create", {"task": task(), "idempotency_key": "c1"})["plan_id"]
    context = ToolContext(owner="s1")
    arguments = {"plan_id": plan_id, "idempotency_key": "r1"}

    refused = _dispatch(_settings(config), INTAKE_ROLE, _call("plan_resume", arguments), context)

    assert not refused.ok and refused.failure.kind is ToolFailureKind.TOOL_ERROR
    assert refused.failure.details["error"]["code"] == "plan_not_failed"
    assert not context.posted_command
    for role in (CV_AGENT_ROLE, PLAN_SUPERVISOR_ROLE):
        assert "plan_resume" not in [ref.name for ref in khai_cv_tool_refs(role)]


@pytest.mark.parametrize("site", [{}, {"bindings": []}])
def test_the_model_catalog_is_the_built_in_model_configurations_not_the_sites(tmp_path, site):
    (tmp_path / "site.json").write_text(json.dumps(site))

    context = load_site(tmp_path / "site.json")

    assert sorted(context.bindings) == catalog_models()
    assert all(context.host(model).binding.model == model for model in context.bindings)


def test_a_site_that_still_lists_bindings_is_refused(tmp_path):
    binding = {"id": "teacher", "model": "segformer"}
    (tmp_path / "site.json").write_text(json.dumps({"bindings": [binding]}))

    with pytest.raises(ValidationError) as refused:
        load_site(tmp_path / "site.json")

    assert refused.value.code == "invalid_config"
    assert "khai/core/cv/config/models" in refused.value.info.message


ENDPOINT = {"model": "gpt-vision", "base_url": "https://llm.example/v1", "api_key_env": "KHAI_LLM_API_KEY"}
LLM_URL = ENDPOINT["base_url"]
# The gap analysis' own VLM endpoint (onboarding's KHAI_VLM_*).
VLM_URL = "http://vlm.local:8000/v1"
VLM_ENDPOINT = {"model": "qwen3-vl", "base_url": VLM_URL, "api_key_env": "KHAI_VLM_API_KEY"}


def test_the_gateways_llm_endpoint_is_what_the_methods_calling_an_llm_default_to(tmp_path):
    (tmp_path / "site.json").write_text(json.dumps({"bindings": []}))
    context = load_site(tmp_path / "site.json", ENDPOINT)
    astra = context.defaults["methods"]["gap_analysis"]["astra_attribute"]
    assert {name: astra[name] for name in ENDPOINT} == ENDPOINT
    assert astra["selection"] == "budget"  # Its other params keep their defaults.
    assert context.llm_endpoint == ENDPOINT  # what a proposal names as the gateway's VLM
    assert context.endpoints == (ENDPOINT,)
    shipped = load_site(tmp_path / "site.json")
    assert shipped.defaults["methods"]["gap_analysis"]["astra_attribute"]["api_key_env"] == "NVIDIA_API_KEY"
    assert shipped.llm_endpoint is None  # Without an endpoint, the CV defaults' own.
    assert shipped.endpoints == ()


def test_only_the_configured_deft_endpoint_is_available_to_astra(tmp_path):
    (tmp_path / "site.json").write_text(json.dumps({"bindings": []}))
    context = load_site(tmp_path / "site.json", ENDPOINT, VLM_ENDPOINT)
    astra = context.defaults["methods"]["gap_analysis"]["astra_attribute"]
    assert {name: astra[name] for name in VLM_ENDPOINT} == VLM_ENDPOINT
    assert (context.llm_endpoint, context.vlm_endpoint) == (ENDPOINT, VLM_ENDPOINT)
    assert context.endpoints == (VLM_ENDPOINT,)
    assert context.endpoint("http://vlm.local:8000/v1/") == VLM_ENDPOINT  # a trailing slash aside
    assert context.endpoint(LLM_URL) is None
    assert context.endpoint("http://other.local:8000/v1") is None


def test_a_site_file_with_cv_defaults_is_refused_the_cv_defaults_are_khais(tmp_path):
    chosen = {"methods": {"gap_analysis": {"default": "astra_attribute"}}}
    (tmp_path / "site.json").write_text(json.dumps({"cv_defaults": chosen}))
    with pytest.raises(ValidationError) as refused:
        load_site(tmp_path / "site.json", ENDPOINT)
    assert refused.value.code == "invalid_config"
    assert "cv_defaults" in refused.value.info.message


def test_a_requests_method_params_choose_over_the_gateways_endpoint():
    defaults = with_methods(
        load_cv_defaults(endpoint_defaults(ENDPOINT)),
        {"gap_analysis": {"name": "astra_attribute", "params": {"model": "user-vlm"}}},
    )
    astra = defaults["methods"]["gap_analysis"]
    assert astra["default"] == "astra_attribute"
    assert (astra["astra_attribute"]["model"], astra["astra_attribute"]["base_url"]) == (
        "user-vlm",
        ENDPOINT["base_url"],
    )


def test_the_proposal_names_the_gateways_vlm_and_the_user_can_choose_another(config):
    def propose(methods, key):
        arguments = {"task": task(methods=methods), "idempotency_key": key}
        return run_action(config, "s1", "plan-propose", arguments, llm_endpoint=ENDPOINT)

    astra = {**task()["methods"], "gap_analysis": {"name": "astra_attribute"}}
    gap_analysis = propose(astra, "p1")["summary"]["methods"]["gap_analysis"]
    assert gap_analysis["vlm"] == {"model": ENDPOINT["model"], "base_url": LLM_URL, "source": "gateway"}

    astra["gap_analysis"]["params"] = {"model": "user-vlm"}  # the user asks for another VLM model
    propose(astra, "p2")
    waiting = run_action(config, "s1", "plan-proposal", {}, llm_endpoint=ENDPOINT)["proposal"]
    shown = waiting["summary"]["methods"]["gap_analysis"]["vlm"]
    assert shown == {"model": "user-vlm", "base_url": LLM_URL, "source": "request"}
    assert waiting["task"]["methods"]["gap_analysis"]["params"] == {"model": "user-vlm"}


def test_a_chat_proposal_cannot_redirect_astra(config):
    asked = []
    endpoints = {"llm_endpoint": ENDPOINT, "vlm_endpoint": VLM_ENDPOINT}

    def propose(params, key):
        method = {"name": "astra_attribute", **({"params": params} if params else {})}
        methods = {**task()["methods"], "gap_analysis": method}
        arguments = {"task": task(methods=methods), "idempotency_key": key}
        check = lambda model, base_url: asked.append((model, base_url))  # noqa: E731
        return run_action(config, "s1", "plan-propose", arguments, vlm_check=check, **endpoints)

    default = propose({}, "p1")["summary"]["methods"]["gap_analysis"]["vlm"]
    assert default == {"model": "qwen3-vl", "base_url": "http://vlm.local:8000/v1", "source": "gateway"}
    for url in (LLM_URL, "http://elsewhere.local:9000/v1"):
        with pytest.raises(ValidationError) as refused:
            propose({"base_url": url, "model": "gpt-other"}, "p2")
        assert refused.value.code == "invalid_task"
    assert asked == []


def test_a_vlm_model_the_user_chooses_is_checked_before_the_plan_is_proposed(config):
    asked = []

    def check(model, base_url):
        asked.append(model)
        assert base_url == LLM_URL  # at the gateway's endpoint the default asks
        if model == "missing-vlm":
            raise CapabilityError("vlm_model_not_found", f"https://llm.example/v1 serves no model {model!r}")

    def propose(model, key):
        astra = {**task()["methods"], "gap_analysis": {"name": "astra_attribute", "params": {"model": model}}}
        arguments = {"task": task(methods=astra), "idempotency_key": key}
        return run_action(config, "s1", "plan-propose", arguments, llm_endpoint=ENDPOINT, vlm_check=check)

    propose("user-vlm", "p1")
    with pytest.raises(ValidationError) as refused:
        propose("missing-vlm", "p2")

    assert asked == ["user-vlm", "missing-vlm"]
    assert refused.value.code == "invalid_task"
    issue = "methods/gap_analysis/params/model: https://llm.example/v1 serves no model 'missing-vlm'"
    assert issue in refused.value.detail["issues"]
    # The proposal waiting is still the one whose VLM passed.
    waiting = run_action(config, "s1", "plan-proposal", {})["proposal"]
    assert waiting["summary"]["methods"]["gap_analysis"]["vlm"]["model"] == "user-vlm"


def test_a_draft_names_a_refused_vlm_with_the_other_issues_in_one_refusal(config):
    """A VLM model the endpoint does not serve is named with the task's other issues (the missing KPI
    target and deployment target), not after they are fixed."""

    def check(model, base_url):
        raise CapabilityError("vlm_model_not_found", f"{base_url} serves no model {model!r}")

    astra = {**task()["methods"], "gap_analysis": {"name": "astra_attribute", "params": {"model": "nope"}}}
    partial = task(methods=astra, kpi={"objectives": [{"metric": "miou"}]})
    partial.pop("deployment")
    with pytest.raises(ValidationError) as refused:
        run_action(config, "s1", "task-draft", {"task": partial}, llm_endpoint=ENDPOINT, vlm_check=check)

    assert refused.value.code == "invalid_task"
    assert list(refused.value.detail["issues"]) == [
        "deployment: the plan needs a deployment target (device and runtime)",
        "kpi/objectives: at least one objective needs a target",
        f"methods/gap_analysis/params/model: {LLM_URL} serves no model 'nope'",
    ]


def test_the_tools_pass_the_gateways_vlm_check_to_the_actions(config, monkeypatch):
    from khai.harness.agents import khai_cv_tool

    seen = []
    monkeypatch.setattr(khai_cv_tool, "run_action", lambda *arguments, **providers: seen.append(providers))
    check = object()
    credentials = {"KHAI_LLM_API_KEY": LLM_URL}
    settings = KhaiCvToolSettings(
        config_path=config,
        llm_endpoint=ENDPOINT,
        vlm_endpoint=VLM_ENDPOINT,
        credentials=credentials,
        vlm_check=check,
    )
    asyncio.run(khai_cv_tool.run_action_async(settings, "s1", "task-draft", {"task": task()}))
    assert seen[0]["vlm_check"] is check
    assert (seen[0]["vlm_endpoint"], seen[0]["credentials"]) == (VLM_ENDPOINT, credentials)


@pytest.mark.parametrize(
    "endpoint",
    [
        {**ENDPOINT, "model": " "},
        {"model": "m", "base_url": "https://llm.example/v1"},
        {**ENDPOINT, "extra": "x"},
    ],
)
def test_an_llm_endpoint_is_exactly_its_three_params(tmp_path, endpoint):
    (tmp_path / "site.json").write_text(json.dumps({"bindings": []}))
    for endpoints in ((endpoint,), (ENDPOINT, endpoint)):  # the LLM's, or the gap analysis VLM's
        with pytest.raises(ValidationError) as error:
            load_site(tmp_path / "site.json", *endpoints)
        assert error.value.code == "invalid_llm_endpoint"


def test_actions_pass_the_gateways_endpoints_and_keys_into_the_session(config, monkeypatch):
    from khai.harness.cv.loop import actions

    seen = []
    opened = actions.service_session

    def recording(*arguments, **providers):
        seen.append({name: providers.get(name) for name in ("llm_endpoint", "vlm_endpoint", "credentials")})
        return opened(*arguments, **providers)

    monkeypatch.setattr(actions, "service_session", recording)
    credentials = {"KHAI_LLM_API_KEY": LLM_URL}
    endpoints = {"llm_endpoint": ENDPOINT, "vlm_endpoint": VLM_ENDPOINT, "credentials": credentials}
    assert run_action(config, "owner", "status", {}, **endpoints)["plans"] == []
    assert seen == [endpoints]


def test_every_agent_tool_that_may_change_something_takes_an_idempotency_key(config):
    """A call a stopped plan-supervisor run left pending can then always be reconciled: a read-only
    tool changed nothing, and any other is repeated with its own key (``ToolDispatcher.reconcile``)."""
    registry = ToolRegistry(khai_cv_bindings(_settings(config)))
    for role in (CV_AGENT_ROLE, PLAN_SUPERVISOR_ROLE, FEEDBACK_ROLE, INTAKE_ROLE):
        for binding in registry.select(khai_cv_tool_refs(role)):
            if binding.effect is not ToolEffect.READ_ONLY:
                assert "idempotency_key" in binding.definition.input_schema["required"], binding.ref.name
    supervisor = registry.select(khai_cv_tool_refs(PLAN_SUPERVISOR_ROLE))
    bindings = {binding.ref.name: binding for binding in supervisor}
    for name in ("task_draft", "revision_validate", "model"):  # they check or show, storing nothing
        assert bindings[name].effect is ToolEffect.READ_ONLY


def test_a_stop_a_stopped_supervisor_run_left_pending_is_reconciled_without_a_second_effect(config):
    """The plan supervisor's ``stop`` ran but its gateway stopped before the result was recorded: the
    identical call returns the first response; a ``stop`` that never ran stops the plan once."""
    settings = _settings(config)
    dispatcher = ToolDispatcher(ToolRegistry(khai_cv_bindings(settings)))
    dispatch = DispatchContext(
        allowed_tools=khai_cv_tool_refs(PLAN_SUPERVISOR_ROLE),
        tool_timeout_seconds=30,
        tool_context=ToolContext(owner="s1"),
    )
    plans = [
        run_action(config, "s1", "plan-create", {"task": task(), "idempotency_key": key})["plan_id"]
        for key in ("c1", "c2")
    ]
    ran = _call("stop", {"plan_id": plans[0], "reason": "wrong data", "idempotency_key": "stop-1"})
    first = asyncio.run(dispatcher.invoke(ran, dispatch))
    assert first.ok, first.failure
    reconciled = asyncio.run(dispatcher.reconcile(ran, dispatch))
    assert reconciled == first
    unsent = _call("stop", {"plan_id": plans[1], "reason": "wrong data", "idempotency_key": "stop-2"})
    assert asyncio.run(dispatcher.reconcile(unsent, dispatch)).ok
    statuses = [run_action(config, "s1", "status", {"plan_id": plan})["status"] for plan in plans]
    assert statuses == ["stopped", "stopped"]

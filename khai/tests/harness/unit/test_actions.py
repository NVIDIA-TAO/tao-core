# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import logging
import re
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import harness_support
import pytest
from harness_cv_support import described_offers
from harness_support import MODEL_A, MODEL_B, PROFILE, SCENARIO, task, write_site

from khai.core.contracts.tools import ToolCall, ToolFailureKind
from khai.core.errors import (
    CapabilityError,
    ConflictError,
    KhaiError,
    NotFoundError,
    ValidationError,
)
from khai.harness.agents import khai_cv_tool
from khai.harness.agents.cv_agent import CV_AGENT as CV_AGENT_REF
from khai.harness.agents.feedback_agent import FEEDBACK_AGENT
from khai.harness.agents.instructions import (
    CV_AGENT,
    FEEDBACK,
    GEAR_AGENT,
    INTAKE,
    PLAN_SUPERVISOR,
    agent_instructions,
)
from khai.harness.agents.khai_cv_tool import (
    CV_AGENT_ROLE,
    FEEDBACK_ROLE,
    INTAKE_ROLE,
    PLAN_SUPERVISOR_ROLE,
    KhaiCvToolSettings,
    khai_cv_bindings,
    khai_cv_instructions,
    khai_cv_tool_refs,
)
from khai.harness.cv.context import CvContext
from khai.harness.cv.loop import actions
from khai.harness.cv.loop.actions import run_action
from khai.harness.cv.loop.session import load_site
from khai.harness.cv.loop.store import LoopStore, Proposal
from khai.harness.cv.registries.packaged import model_manifests
from khai.harness.logs import CorrelationFilter, TextFormatter
from khai.harness.tools.dispatcher import DispatchContext, ToolDispatcher
from khai.harness.tools.registry import ToolContext, ToolEffect, ToolRegistry


def catalog_models() -> list[str]:
    """The model ids of the catalog: the built-in models and the fixture models."""
    return sorted(manifest["id"] for manifest in model_manifests().values())


@pytest.fixture
def config(tmp_path, monkeypatch):
    # The requests' datasets sit in the site's data store, as a real site's do.
    data = {role: str(tmp_path / "data" / role) for role in harness_support.TASK["data"]}
    monkeypatch.setitem(harness_support.TASK, "data", data)
    monkeypatch.setattr(CvContext, "planning_offers", lambda self: described_offers())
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
    draft = run_action(config, "s1", "task-draft", {"task": task(), "provided": []})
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
    draft = run_action(config, "s1", "task-draft", {"task": task(), "provided": []})
    created = run_action(
        config, "s1", "plan-create", {"task": task(), "digest": draft["digest"], "idempotency_key": "c1"}
    )
    plan_id = created["plan_id"]
    run_action(config, "s1", "start", {"plan_id": plan_id, "executor": "e1", "idempotency_key": "s1"})
    run_action(config, "s1", "status", {"plan_id": plan_id})  # the stage ends: awaiting a decision

    told = run_action(config, "s1", "queue", {})["to_report"]
    events = [(item["event"], item.get("ref")) for item in told]
    assert events == [("submitted", None), ("progress", "1/data_gear"), ("decision_overdue", "1/data_gear")]
    run_action(config, "s1", "reported", {"plan_id": plan_id, "event": "progress", "ref": "1/data_gear"})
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
        "code_compare",
        "code_diff",
        "code_edit",
        "code_propose",
        "code_read",
        "code_session",
        "model",
        "plan",
        "plan_propose",
        "runs",
        "status",
        "study_propose",
        "study_status",
        "task_draft",
    ]
    assert bindings["code_read"].effect is ToolEffect.READ_ONLY
    assert bindings["code_diff"].effect is ToolEffect.READ_ONLY
    assert bindings["code_compare"].effect is ToolEffect.READ_ONLY
    assert bindings["code_edit"].effect is ToolEffect.SIDE_EFFECTING
    schema = tools["plan_propose"].input_schema
    # the draft handle and the full task are each optional — exactly one is enforced service-side
    assert list(schema["required"]) == ["idempotency_key"]
    assert schema["properties"]["task"]["type"] == "object"
    assert schema["properties"]["draft"]["type"] == "object"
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


def test_code_edit_is_the_writing_agents_and_code_diff_is_read_only(config):
    """Only the roles that write bundles edit them (CV agent, plan supervisor); every role that
    reads a bundle diffs two read-only (Intake included); Feedback, which reads no code, gets
    neither."""
    registry = ToolRegistry(khai_cv_bindings(_settings(config)))
    for role, editing in (
        (CV_AGENT_ROLE, True), (PLAN_SUPERVISOR_ROLE, True), (INTAKE_ROLE, False),
        (FEEDBACK_ROLE, False),
    ):
        names = [ref.name for ref in khai_cv_tool_refs(role)]
        assert ("code_edit" in names) is editing, role
    for role in (CV_AGENT_ROLE, PLAN_SUPERVISOR_ROLE, INTAKE_ROLE):
        bindings = {binding.ref.name: binding for binding in registry.select(khai_cv_tool_refs(role))}
        assert bindings["code_diff"].effect is ToolEffect.READ_ONLY
        assert bindings["code_compare"].effect is ToolEffect.READ_ONLY
    feedback = [ref.name for ref in khai_cv_tool_refs(FEEDBACK_ROLE)]
    assert "code_diff" not in feedback and "code_compare" not in feedback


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


@pytest.mark.parametrize("agent", [INTAKE, CV_AGENT, FEEDBACK, PLAN_SUPERVISOR, GEAR_AGENT])
def test_each_agent_has_packaged_instructions_without_skill_front_matter(agent):
    text = agent_instructions(agent)

    assert text.startswith("# Agent: ")
    assert "## Execution Contract" in text
    assert not text.startswith("---")


def test_the_plan_supervisor_reports_the_kpis_change_and_the_outcome_that_finish_returns():
    """Its final report quotes what ``finish`` returns in ``delivery``: the KPI against the baseline
    (QAA-132), copied rather than computed, and what a plan that runs one workflow found."""
    text = agent_instructions(PLAN_SUPERVISOR)

    assert "from `delivery.kpi_change`, never computed by you" in text
    assert "`relative_change`, a fraction: 0.1 is\n     +10%" in text
    assert "Take the numbers from\n     the `finish` result's `delivery.outcome`" in text


def test_a_role_without_instructions_gets_only_the_tool_rules():
    assert "# Agent:" not in khai_cv_instructions(INTAKE_ROLE)


def test_the_ask_user_contract_is_pinned_in_the_agents_instructions():
    cv_agent = agent_instructions(CV_AGENT)
    assert re.search(r"send the\s+`ask_user` message", cv_agent)
    assert "keep every item it lists and ask for nothing else" in cv_agent
    intake = agent_instructions(INTAKE)
    assert "`ask_user`, send that message" in intake
    assert "keep every item, ask nothing else" in intake
    # Runtime, teachers and the model are defaulted, not asked (QAA-073 run3 regression).
    assert "Never ask about the model, deployment, budget, runtime, teachers or GPU type" in intake


def test_intake_lists_every_model_of_the_site_with_the_catalog_tool(config):
    """Intake answers which and how many models the site has from `catalog`, which lists them all
    (it retrieves no catalog records: apps test_knowledge)."""
    listed = _dispatch(_settings(config), INTAKE_ROLE, _call("catalog", {}), ToolContext(owner="s1"))

    assert listed.ok
    assert [model["id"] for model in listed.output["result"]["models"]] == catalog_models()
    rules = khai_cv_instructions(INTAKE_ROLE)
    assert "`catalog` lists every CV teacher available for training" in rules
    assert "answer from its result only" in rules


def test_the_catalog_output_is_cached_per_site_and_never_poisoned(config):
    """``service.catalog``'s output is cached under (profile, describe digests, site digest): a
    caller that mutates the returned body never poisons the next call's."""
    first = run_action(config, "s1", "catalog", {})
    first["steps"].clear()
    first["planning"].clear()

    second = run_action(config, "s2", "catalog", {})

    assert second["steps"] and second["planning"]["workflow_intent"]
    assert {row["id"] for row in second["models"]} == set(catalog_models())


def test_a_tool_runs_its_action_in_process_and_records_the_created_plan(config):
    settings = _settings(config)
    context = ToolContext(owner="s1")
    arguments = {"task": task(), "idempotency_key": "p1"}
    proposed = _dispatch(settings, CV_AGENT_ROLE, _call("plan_propose", arguments), context)
    assert proposed.ok and proposed.output["result"]["proposed"] and context.created_plan_id is None
    # The run hands the proposal's agent view back next to the report (``AgentRun.attachments``):
    # the ``cv_agent`` tool's result shows it without a second tool result.
    attachment = context.attachments["proposal"]
    assert attachment["digest"] == proposed.output["result"]["digest"]
    assert "task" not in attachment and "summary" in attachment

    created = _dispatch(settings, INTAKE_ROLE, _call("plan_approve", {"idempotency_key": "a1"}), context)
    # The proposal's notices are gone; the gateway names the created plan itself.
    plan_id = created.output["result"]["plan_id"]
    assert context.reply_notices == {
        "plan_created": f"Plan {plan_id} was created: queued for execution."
    }
    refused = _dispatch(settings, CV_AGENT_ROLE, _call("status", {"plan_id": "nope"}), context)
    other_role = _dispatch(
        settings, CV_AGENT_ROLE, _call("stop", {"plan_id": "nope", "idempotency_key": "s"}), context
    )

    assert created.ok and context.created_plan_id == created.output["result"]["plan_id"]
    assert refused.failure.kind is ToolFailureKind.TOOL_ERROR
    assert refused.failure.details["error"]["code"] == "unknown_plan"
    assert "outcome" not in refused.failure.details
    assert other_role.failure.kind is ToolFailureKind.NOT_ALLOWED


def test_the_cv_agent_can_draft_a_target_without_a_metric_and_sees_it_filled(config):
    partial = task(kpi={"objectives": [{"target": 0.9}]})

    drafted = _dispatch(
        _settings(config),
        CV_AGENT_ROLE,
        _call("task_draft", {"task": partial, "provided": []}),
        ToolContext(owner="s1"),
    )

    assert drafted.ok, drafted.failure
    applied = drafted.output["result"]["defaults_applied"]
    assert any(line.startswith("kpi.objectives[0].metric = ") for line in applied), applied


def test_an_approved_plan_keeps_the_turns_user_prompts_which_the_model_cannot_supply(config):
    settings = _settings(config)
    prompts = (
        {"message_id": "m1", "text": "Improve my detector"},
        {"message_id": "m2", "text": "yes"},
    )
    context = ToolContext(owner="s1", user_prompts=prompts)
    proposal = _call("plan_propose", {"task": task(), "idempotency_key": "p1"})
    _dispatch(settings, CV_AGENT_ROLE, proposal, context)
    forged = {"idempotency_key": "a1", "user_prompts": [{"message_id": "x", "text": "not said"}]}

    refused = _dispatch(settings, INTAKE_ROLE, _call("plan_approve", forged), context)
    created = _dispatch(
        settings, INTAKE_ROLE, _call("plan_approve", {"idempotency_key": "a1"}), context
    )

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
    # Ours also warns `time_limit_below_estimate` (limit under the plan's estimate) and
    # `gpu_facts_unknown` (the scripted site's resource facts name no GPU).
    assert warning in proposing.reply_notices["proposal_warnings"]
    assert warning in reading.reply_notices["proposal_warnings"]
    assert "short_runtime" in [
        item["code"] for item in proposed.output["result"]["summary"]["warnings"]
    ]
    approved = _dispatch(settings, INTAKE_ROLE, _call("plan_approve", {"idempotency_key": "a1"}), reading)
    assert approved.ok and "proposal_warnings" not in reading.reply_notices
    plain = ToolContext(owner="s1")
    again = {"task": task(), "idempotency_key": "p2"}
    _dispatch(settings, CV_AGENT_ROLE, _call("plan_propose", again), plain)
    # a 100-hour default warns of no short runtime (the scripted site still warns gpu_facts_unknown)
    assert "proposal" in plain.reply_notices
    assert "may be too short" not in plain.reply_notices.get("proposal_warnings", "")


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
        draft = run_action(config, "s1", "task-draft", {"task": given, "provided": []})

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
    digest = run_action(config, "s1", "task-draft", {"task": task(), "provided": []})["digest"]
    # That draft's task.drafted line is captured too when INFO is already on (pytest's --log-level, or
    # another test's logging setup): only the refused calls' lines are checked.
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="khai.harness.cv.loop.service"):
        with pytest.raises(ValidationError):
            run_action(config, "s1", "task-draft", {"task": secret, "provided": []})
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
        assert refused["error_code"] == "unknown_metric"
        assert any("no_such_metric" in issue["message"] for issue in refused["issues"])
        # its defaults_applied is not why it was refused (the fields still open are its details)
        assert "defaults_applied" not in (refused.get("details") or {})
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
        draft = run_action(config, "s1", "task-draft", {"task": task(), "provided": []})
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
    refused = run_action(config, "s2", "diagnose", {}, log_dir=logs)["refusals"][0]
    assert refused["error_code"] == "unknown_metric"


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
    assert any("no_such_metric" in issue["message"] for issue in creation["issues"])
    assert (replan["plan_id"], replan["change"]) == (plan_id, UNKNOWN_METRIC)
    assert replan["error_code"] and replan["reason"]
    assert (revision["plan_id"], revision["issues"]) == (plan_id, checked["issues"])
    assert not checked["valid"] and checked["issues"]
    assert (proposal["plan_id"], proposal["idempotency_key"]) == (plan_id, "x1")
    assert proposal["error_code"] and proposal["reason"]


def test_a_draft_that_changes_the_model_settings_is_proposed_and_approved_as_drafted(config):
    change = {"model": {"variant": "fixture-v2"}}
    draft = run_action(
        config, "s1", "task-draft",
        {"task": task(model={"id": MODEL_A, "config": change}), "provided": []},
    )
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
    stages = plan["gears"]["gears"]
    assert stages[plan["gears"]["gear"]]["config"] == {**change, "train": {"num_gpus": 1}}


def test_a_plan_that_changes_the_model_settings_can_be_replanned(config):
    change = {"model": {"variant": "fixture-v2"}}
    created = {"task": task(model={"id": MODEL_A, "config": change}), "idempotency_key": "c1"}
    old = run_action(config, "s1", "plan-create", created)
    # The new task is the old plan's task, whose model is the id's canonical form, with the change.
    replan = {"plan_id": old["plan_id"], "change": {"budget": {"gpu_hours": 20}}, "reason": "r"}
    new = run_action(config, "s1", "replan", {**replan, "idempotency_key": "r1"})
    plan = run_action(config, "s1", "plan", {"plan_id": new["plan_id"]})["spec"]

    assert (plan["parent_plan_id"], plan["budget"]["gpu_hours"]) == (old["plan_id"], 20)
    stages = plan["gears"]["gears"]
    assert stages[plan["gears"]["gear"]]["config"] == {**change, "train": {"num_gpus": 1}}


def test_an_approved_plan_is_kept_as_its_record_with_everything_it_runs_with(config):
    methods = {**task()["methods"], "gap_analysis": {"name": "astra_attribute"}}
    arguments = {"task": task(methods=methods), "idempotency_key": "p1"}
    proposed = run_action(config, "s1", "plan-propose", arguments, llm_endpoint=ENDPOINT)
    approved = run_action(config, "s1", "plan-approve", {"idempotency_key": "a1"}, llm_endpoint=ENDPOINT)

    plan_id = approved["plan_id"]
    record = json.loads((config.parent / "state" / "work" / plan_id / "plan.json").read_text())
    spec = run_action(config, "s1", "plan", {"plan_id": plan_id})["spec"]
    assert (record["plan_id"], record["origin"]["kind"], record["plan"]) == (plan_id, "approved", spec)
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
    shipped = described_offers().methods()["gap_analysis.astra_attribute"]["defaults"]
    assert gap_analysis["params"]["max_calls"] == shipped["max_calls"]  # complete: every param
    requested = task()["methods"]["mining"]["params"]
    assert (mining["source"], mining["params"]["max_samples"]) == ("request", requested["max_samples"])
    assert (resolved["llm_endpoint"], resolved["vlm_endpoint"]) == (ENDPOINT, None)
    # The site's defaults document as loaded: the gateway's endpoint is layered under every
    # endpoint-calling method when params resolve (`CvContext.method_defaults`), not stored.
    assert resolved["cv_defaults"] is not None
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
    assert "deft_profile_changed" not in [
        item["code"] for item in shown["summary"].get("warnings") or ()
    ]

    changed = {**VLM_ENDPOINT, "base_url": "http://10.63.177.208:8000/v1"}
    shown = run_action(config, "s1", "plan-proposal", {}, vlm_endpoint=changed)["proposal"]

    (stale,) = [
        item for item in shown["summary"]["warnings"] if item["code"] == "deft_profile_changed"
    ]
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
        model = _dispatch(
            settings,
            CV_AGENT_ROLE,
            # the agent's view drops the schema until it asks for it (``agents/views.py``)
            _call("model", {"model_id": row["id"], "detail": "schema"}),
            context,
        )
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
    draft = run_action(config, "s1", "task-draft", {"task": task(), "provided": []})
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
        run_action(config, "s1", "task-draft", {"task": wrong, "provided": []})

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
        "close",
        "code_approve",
        "code_compare",
        "code_diff",
        "code_next",
        "code_promote",
        "code_read",
        "code_run",
        "code_session",
        "follow_up_approve",
        "follow_up_propose",
        "guide",
        "plan",
        "plan_approve",
        "plan_command",
        "plan_proposal",
        "plan_resume",
        "plan_retry",
        "runs",
        "status",
        "study_approve",
        "study_propose",
        "study_status",
        "study_stop",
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


def test_the_plan_retry_tool_is_the_users_the_supervisor_cannot_issue_it(config):
    """QAA-142: retry is a user command — Intake has the tool, the plan supervisor and the CV
    agent do not."""
    assert "plan_retry" in [ref.name for ref in khai_cv_tool_refs(INTAKE_ROLE)]
    for role in (CV_AGENT_ROLE, PLAN_SUPERVISOR_ROLE):
        assert "plan_retry" not in [ref.name for ref in khai_cv_tool_refs(role)]
    plan_id = run_action(config, "s1", "plan-create", {"task": task(), "idempotency_key": "c1"})["plan_id"]
    context = ToolContext(owner="s1")
    refused = _dispatch(
        _settings(config),
        INTAKE_ROLE,
        _call("plan_retry", {"plan_id": plan_id, "idempotency_key": "r1"}),
        context,
    )
    assert not refused.ok and refused.failure.kind is ToolFailureKind.TOOL_ERROR
    assert refused.failure.details["error"]["code"] == "plan_not_ended"


TASK_REQUEST = {  # a direct task: one evaluate stage and no KPI, so the plan idles
    "schema_version": 1,
    "workflow": {"step": "evaluate"},
    "task": PROFILE,
    "model": {"id": MODEL_B},
    "budget": {"gpu_hours": 2},
    "loop": "task",
}


def test_the_intake_follow_up_and_close_tools_drive_an_idle_task_plan(config):
    """A scripted Intake reply on an idle task plan: `follow_up_propose` previews the change,
    `follow_up_approve` runs its stage, `close` ends the plan; the other roles have no such
    tools."""
    settings = _settings(config)
    context = ToolContext(owner="s1")
    created = run_action(
        config,
        "s1",
        "plan-create",
        {
            "task": {**TASK_REQUEST, "data": task()["data"]},
            "idempotency_key": "c1",
        },
    )
    plan_id = created["plan_id"]
    run_action(
        config, "s1", "start", {"plan_id": plan_id, "executor": "e1", "idempotency_key": "s1"}
    )
    assert run_action(config, "s1", "status", {"plan_id": plan_id})["status"] == "idle"

    preview = _dispatch(
        settings,
        INTAKE_ROLE,
        _call(
            "follow_up_propose",
            {
                "plan_id": plan_id,
                "change": {"workflow": {"step": "check_pool"}},
                "reason": "check the pool too",
                "idempotency_key": "f1",
            },
        ),
        context,
    )
    assert preview.ok
    follow_up = preview.output["result"]["follow_up"]
    assert tuple(follow_up["steps"]) == ("check_pool",)

    approved = _dispatch(
        settings,
        INTAKE_ROLE,
        _call("follow_up_approve", {"plan_id": plan_id, "idempotency_key": "f2"}),
        context,
    )
    assert approved.ok and approved.output["result"]["status"] in ("queued", "running")
    # the follow-up's stage ends: the plan idles again, and `close` completes it
    assert run_action(config, "s1", "status", {"plan_id": plan_id})["status"] == "idle"

    closed = _dispatch(
        settings,
        INTAKE_ROLE,
        _call("close", {"plan_id": plan_id, "reason": "done", "idempotency_key": "f3"}),
        context,
    )
    assert closed.ok and closed.output["result"]["status"] == "completed"
    for role in (CV_AGENT_ROLE, PLAN_SUPERVISOR_ROLE):
        names = [ref.name for ref in khai_cv_tool_refs(role)]
        assert not {"follow_up_propose", "follow_up_approve", "close"} & set(names)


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
    assert "the gear images publish" in refused.value.info.message


ENDPOINT = {"model": "gpt-vision", "base_url": "https://llm.example/v1", "api_key_env": "KHAI_LLM_API_KEY"}
LLM_URL = ENDPOINT["base_url"]
# The gap analysis' own VLM endpoint (onboarding's KHAI_VLM_*).
VLM_URL = "http://vlm.local:8000/v1"
VLM_ENDPOINT = {"model": "qwen3-vl", "base_url": VLM_URL, "api_key_env": "KHAI_VLM_API_KEY"}


def test_the_gateways_llm_endpoint_is_what_the_methods_calling_an_llm_default_to(tmp_path):
    (tmp_path / "site.json").write_text(json.dumps({"bindings": []}))
    context = load_site(tmp_path / "site.json", described_offers(), llm_endpoint=ENDPOINT)
    astra = context.defaults["methods"]["gap_analysis"]["astra_attribute"]
    assert astra == ENDPOINT  # the override the method's own defaults merge over
    assert context.endpoints == (ENDPOINT,)
    shipped = described_offers().methods()["gap_analysis.astra_attribute"]["defaults"]
    assert shipped["api_key_env"] == "NVIDIA_API_KEY"  # Without an endpoint, the method's own.


def test_only_the_configured_deft_endpoint_is_available_to_astra(tmp_path):
    (tmp_path / "site.json").write_text(json.dumps({"bindings": []}))
    context = load_site(
        tmp_path / "site.json",
        described_offers(),
        llm_endpoint=ENDPOINT,
        vlm_endpoint=VLM_ENDPOINT,
    )
    astra = context.defaults["methods"]["gap_analysis"]["astra_attribute"]
    assert {name: astra[name] for name in VLM_ENDPOINT} == VLM_ENDPOINT
    assert (context.llm_endpoint, context.vlm_endpoint) == (ENDPOINT, VLM_ENDPOINT)
    assert context.endpoints == (VLM_ENDPOINT,)
    assert context.endpoint("http://vlm.local:8000/v1/") == VLM_ENDPOINT  # a trailing slash aside
    assert context.endpoint(LLM_URL) is None
    assert context.endpoint("http://other.local:8000/v1") is None


def test_a_sites_cv_defaults_still_choose_over_the_gateways_endpoint(tmp_path):
    chosen = {"methods": {"gap_analysis": {"astra_attribute": {"model": "site-vlm"}}}}
    (tmp_path / "site.json").write_text(json.dumps({"bindings": [], "cv_defaults": chosen}))
    context = load_site(tmp_path / "site.json", described_offers(), llm_endpoint=ENDPOINT)
    astra = context.defaults["methods"]["gap_analysis"]["astra_attribute"]
    assert (astra["model"], astra["base_url"], astra["api_key_env"]) == (
        "site-vlm",
        ENDPOINT["base_url"],
        ENDPOINT["api_key_env"],
    )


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
    # the LLM's, or the gap analysis VLM's
    for endpoints in (
        {"llm_endpoint": endpoint},
        {"llm_endpoint": ENDPOINT, "vlm_endpoint": endpoint},
    ):
        with pytest.raises(ValidationError) as error:
            load_site(tmp_path / "site.json", described_offers(), **endpoints)
        assert error.value.code == "invalid_llm_endpoint"


def test_actions_pass_the_gateways_endpoints_and_keys_into_the_session(config, monkeypatch):
    seen = []
    opened = actions.service_session

    def recording(*arguments, **providers):
        seen.append(
            {name: providers.get(name) for name in ("llm_endpoint", "vlm_endpoint", "credentials")}
        )
        return opened(*arguments, **providers)

    monkeypatch.setattr(actions, "service_session", recording)
    credentials = {"KHAI_LLM_API_KEY": LLM_URL}
    endpoints = {"llm_endpoint": ENDPOINT, "vlm_endpoint": VLM_ENDPOINT, "credentials": credentials}
    assert run_action(config, "owner", "status", {}, **endpoints)["plans"] == []
    assert seen == [endpoints]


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
    assert waiting["task"]["methods"]["gap_analysis"]["params"]["model"] == "user-vlm"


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
            raise CapabilityError(
                "vlm_model_not_found", f"https://llm.example/v1 serves no model {model!r}"
            )

    def propose(model, key):
        astra = {
            **task()["methods"],
            "gap_analysis": {"name": "astra_attribute", "params": {"model": model}},
        }
        arguments = {"task": task(methods=astra), "idempotency_key": key}
        return run_action(
            config, "s1", "plan-propose", arguments, llm_endpoint=ENDPOINT, vlm_check=check
        )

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


def test_the_tools_pass_the_gateways_vlm_check_to_the_actions(config, monkeypatch):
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
    asyncio.run(khai_cv_tool.run_action_async(settings, "s1", "task-draft", {"task": task(), "provided": []}))
    assert seen[0]["vlm_check"] is check
    assert (seen[0]["vlm_endpoint"], seen[0]["credentials"]) == (VLM_ENDPOINT, credentials)

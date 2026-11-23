# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import logging

import harness_support
import pytest
from harness_support import SCENARIO, task, write_site

from khai.core.contracts.tools import ToolCall, ToolFailureKind
from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.cv.defaults import with_methods
from khai.core.errors import CapabilityError, KhaiError, NotFoundError, ValidationError
from khai.harness.agents.instructions import (
    CV_AGENT,
    GEAR_AGENT,
    INTAKE,
    PLAN_SUPERVISOR,
    agent_instructions,
)
from khai.harness.agents.khai_cv_tool import (
    CV_AGENT_ROLE,
    INTAKE_ROLE,
    PLAN_SUPERVISOR_ROLE,
    KhaiCvToolSettings,
    khai_cv_bindings,
    khai_cv_instructions,
    khai_cv_tool_refs,
)
from khai.harness.cv.loop.actions import run_action
from khai.harness.cv.loop.session import endpoint_defaults, load_site
from khai.harness.cv.registries.packaged import model_manifests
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


def test_intake_and_the_plan_supervisor_read_the_evidence_of_a_failure_read_only(config):
    registry = ToolRegistry(khai_cv_bindings(_settings(config)))
    diagnosis = {"diagnose", "plan_history", "read_file", "search_logs"}
    for role in (INTAKE_ROLE, PLAN_SUPERVISOR_ROLE):
        bindings = {binding.ref.name: binding for binding in registry.select(khai_cv_tool_refs(role))}
        assert diagnosis <= set(bindings)
        assert {bindings[name].effect for name in diagnosis} == {ToolEffect.READ_ONLY}
        assert "call `diagnose` with the `plan_id`" in khai_cv_instructions(role)
    assert not diagnosis & {ref.name for ref in khai_cv_tool_refs(CV_AGENT_ROLE)}


def test_the_diagnosis_actions_read_only_their_owners_plans(config, tmp_path):
    plan_id = run_action(config, "s1", "plan-create", {"task": task(), "idempotency_key": "c1"})["plan_id"]
    logs = tmp_path / "logs"
    logs.mkdir()
    line = f"2026-11-19 08:00:00,000 INFO actions action.run plan_id={plan_id}"
    (logs / "20261119T080000Z.log").write_text(f"{line}\n2026-11-19 08:00:01,000 INFO actions other\n")
    report = tmp_path / "state" / "work" / plan_id / "delivery" / "report.md"
    report.parent.mkdir(parents=True)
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


@pytest.mark.parametrize("agent", [INTAKE, CV_AGENT, PLAN_SUPERVISOR, GEAR_AGENT])
def test_each_agent_has_packaged_instructions_without_skill_front_matter(agent):
    text = agent_instructions(agent)

    assert text.startswith("# Agent: ")
    assert "## Execution Contract" in text
    assert not text.startswith("---")


def test_a_role_without_instructions_gets_only_the_tool_rules():
    assert "# Agent:" not in khai_cv_instructions(INTAKE_ROLE)


def test_intake_lists_every_model_of_the_site_with_the_catalog_tool(config):
    """Intake answers which and how many models the site has from `catalog`, which lists them all
    (it retrieves no catalog records: apps test_knowledge)."""
    listed = _dispatch(_settings(config), INTAKE_ROLE, _call("catalog", {}), ToolContext(owner="s1"))

    assert listed.ok
    assert [model["id"] for model in listed.output["result"]["models"]] == catalog_models()
    rules = khai_cv_instructions(INTAKE_ROLE)
    assert "`catalog` lists every model of the site" in rules
    assert "answer from its result only" in rules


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
    assert refused.failure.kind is ToolFailureKind.TOOL_ERROR
    assert refused.failure.details["error"]["code"] == "unknown_plan"
    assert "outcome" not in refused.failure.details
    assert other_role.failure.kind is ToolFailureKind.NOT_ALLOWED


def test_the_cv_agent_can_only_propose_and_intake_approves_what_the_user_saw(config):
    settings = _settings(config)
    turn = ToolContext(owner="s1")
    proposed = _dispatch(
        settings, CV_AGENT_ROLE, _call("plan_propose", {"task": task(), "idempotency_key": "p1"}), turn
    )
    turn.agent_runs.append(object())  # the CV agent ran in this turn: the user has not seen it yet

    create = _dispatch(
        settings, CV_AGENT_ROLE, _call("plan_create", {"task": task(), "idempotency_key": "c1"}), turn
    )
    same_turn = _dispatch(settings, INTAKE_ROLE, _call("plan_approve", {"idempotency_key": "a1"}), turn)
    waiting = _dispatch(settings, INTAKE_ROLE, _call("plan_proposal", {}), ToolContext(owner="s1"))

    assert proposed.ok and run_action(config, "s1", "status", {})["plans"] == []
    assert create.failure.kind is ToolFailureKind.NOT_ALLOWED
    assert same_turn.failure.details["error"]["code"] == "approval_pending"
    assert waiting.output["result"]["proposal"]["digest"] == proposed.output["result"]["digest"]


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


def test_a_plans_record_keeps_the_endpoint_its_gap_analysis_asks_and_the_key_variable_never_the_key(config):
    endpoints = {"llm_endpoint": ENDPOINT, "vlm_endpoint": VLM_ENDPOINT}
    astra = {"name": "astra_attribute", "params": {"base_url": LLM_URL}}
    arguments = {"task": task(methods={**task()["methods"], "gap_analysis": astra}), "idempotency_key": "p1"}
    run_action(config, "s1", "plan-propose", arguments, **endpoints)
    approved = run_action(config, "s1", "plan-approve", {"idempotency_key": "a1"}, **endpoints)

    record = json.loads((config.parent / "state" / "work" / approved["plan_id"] / "plan.json").read_text())
    resolved = record["resolved"]
    # The plan asked the chat model's endpoint: its model and its key's variable, filled when drafted.
    params = resolved["methods"]["gap_analysis"]["params"]
    assert {name: params[name] for name in ENDPOINT} == {**ENDPOINT, "base_url": LLM_URL}
    requested = record["plan"]["source_task"]["methods"]["gap_analysis"]["params"]
    assert requested["api_key_env"] == "KHAI_LLM_API_KEY"
    assert (resolved["llm_endpoint"], resolved["vlm_endpoint"]) == (ENDPOINT, VLM_ENDPOINT)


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
        "diagnose",
        "plan",
        "plan_approve",
        "plan_command",
        "plan_history",
        "plan_proposal",
        "plan_resume",
        "read_file",
        "runs",
        "search_logs",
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


def test_the_gap_analysis_vlm_endpoint_is_what_they_default_to_and_either_endpoint_may_be_asked(tmp_path):
    (tmp_path / "site.json").write_text(json.dumps({"bindings": []}))
    context = load_site(tmp_path / "site.json", ENDPOINT, VLM_ENDPOINT)
    astra = context.defaults["methods"]["gap_analysis"]["astra_attribute"]
    assert {name: astra[name] for name in VLM_ENDPOINT} == VLM_ENDPOINT
    assert (context.llm_endpoint, context.vlm_endpoint) == (ENDPOINT, VLM_ENDPOINT)
    assert context.endpoints == (VLM_ENDPOINT, ENDPOINT)  # the default first
    assert context.endpoint("http://vlm.local:8000/v1/") == VLM_ENDPOINT  # a trailing slash aside
    assert context.endpoint(LLM_URL) == ENDPOINT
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


def test_the_user_can_choose_the_other_endpoint_and_a_model_there_in_the_chat(config):
    """With the gap analysis' own VLM endpoint, the proposal names it; the user may ask the chat
    model's endpoint instead, and the plan then asks it with that endpoint's key and model."""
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
    chosen = propose({"base_url": LLM_URL, "model": "gpt-other"}, "p2")
    assert chosen["summary"]["methods"]["gap_analysis"]["vlm"] == {
        "model": "gpt-other",
        "base_url": LLM_URL,
        "source": "request",
    }
    assert chosen["task"]["methods"]["gap_analysis"]["params"]["api_key_env"] == "KHAI_LLM_API_KEY"
    assert asked == [("gpt-other", LLM_URL)]
    with pytest.raises(ValidationError) as unknown:
        propose({"base_url": "http://elsewhere.local:9000/v1", "model": "x"}, "p3")
    (issue,) = unknown.value.detail["issues"]
    assert issue.startswith("methods/gap_analysis/params/base_url: The VLM check failed: unknown inference")
    assert "run onboarding again" in issue
    assert asked == [("gpt-other", LLM_URL)]  # nothing was sent to the unknown endpoint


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

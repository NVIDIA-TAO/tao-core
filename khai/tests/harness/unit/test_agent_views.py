# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The agents' views of tool results (``agents/views.py``): an ``Action``'s declared
``agent_view`` shapes the result the model sees; the service's output never changes."""



from khai.harness.agents.khai_cv_tool import CV_AGENT_ROLE
from khai.harness.agents.views import ViewSpec, apply_view
from khai.harness.cv.loop.actions import ACTIONS
from khai.harness.tools.registry import ToolContext
from tests.harness.unit.test_actions import _call, _dispatch, _settings, config  # noqa: F401


def _proposal() -> dict:
    """A plan proposal as ``plan-propose`` returns it: the TaskSpec body, the fields that repeat
    it and the summary, fields, warnings and handles the agent shows the user (intake.md step 4)."""
    return {
        "proposed": True,
        "task": {"task": ["optimize"], "data": {"proxy": {"path": "/p"}}, "kpi": {}},
        "defaults_applied": ["budget.gpu_hours"],
        "first_gears": {"model": {"model_id": "oneformer"}},
        "digest": "ab12",
        "draft": {"id": "d1", "sha256": "ab12"},
        "fields": {"budget.gpu_hours": "defaulted"},
        "warnings": ["the mining pool is small"],
        "missing": [],
        "ask_user": [],
        "summary": {
            "budget": "2.0 GPU-hours",
            "gpu": {"type": "A40", "workers": []},
            "deft_model": "qwen3-vl",
            "warnings": ["the mining pool is small"],
            "execution_constraints": {"rounds_are_maximum": True},
            "loop": {"teacher_wall_clock_s": {"oneformer": 3600}},
            "methods": {"gap_analysis": {"name": "astra"}},
            "model_preset": "accuracy",
            "model_config": {"backbone": "swin"},
        },
    }


def test_the_model_view_drops_the_config_schema_until_detail_schema():
    spec = ACTIONS["model"].agent_view
    output = {"id": "m1", "config": {"a": 1}, "config_schema": {"properties": {"a": {}}}}

    view = apply_view(spec, output, {"model_id": "m1"})

    assert "config_schema" not in view and view["config"] == {"a": 1}
    assert apply_view(spec, output, {"model_id": "m1", "detail": "schema"}) == output


def test_the_catalog_view_summarizes_step_rows_and_drops_gear_guides():
    spec = ACTIONS["catalog"].agent_view
    output = {
        "models": [{"id": "m1"}],
        "steps": [
            {
                "id": "compile",
                "gear": "model_gear",
                "kind": "compile",
                "built": True,
                "summary": "compile an exported engine",
                "required": ["device"],
                "roles": [],
                "dataset_roles": [],
                "sets_precision": True,
                "needs": [{"slot": "exported", "kind": "artifact"}],
                "gives": [{"slot": "engine", "kind": "artifact"}],
                "options": {"device": {"type": "string"}},
                "operation": "compile",
                "sections": ["compile"],
            },
            {
                "id": "mine",
                "gear": "data_gear",
                "kind": "mine",
                "built": False,
                "not_built": "the gear is not described",
                "summary": "mine hard samples",
                "required": [],
                "needs": [{"slot": "mining_pool", "kind": "dataset"}],
                "gives": [],
                "options": {},
            },
        ],
        "gears": [{"id": "data", "guide": "# long guide", "addresses": ["data"]}],
        "workflows": [{"id": "w", "settings": {"x": 1}}],
        "planning": {"steps": [{"id": "compile"}], "workflows": []},
    }

    view = apply_view(spec, output, {})

    first, second = view["steps"]
    assert first == {
        "id": "compile",
        "gear": "model_gear",
        "kind": "compile",
        "built": True,
        "summary": "compile an exported engine",
        "required": ["device"],
        "roles": [],
        "dataset_roles": [],
        "sets_precision": True,
        "needs": [{"slot": "exported", "kind": "artifact"}],
        "gives": [{"slot": "engine", "kind": "artifact"}],
    }
    assert "options" not in first and "operation" not in first and "sections" not in first
    assert second["not_built"] == "the gear is not described"
    assert view["gears"] == [{"id": "data", "addresses": ["data"]}]
    assert view["models"] == output["models"] and view["planning"] == output["planning"]
    assert view["workflows"] == output["workflows"]
    # detail: "full" restores the service's whole output
    assert apply_view(spec, output, {"detail": "full"}) == output


def test_the_catalog_view_s_step_selects_one_full_row():
    spec = ACTIONS["catalog"].agent_view
    rows = [
        {"id": "export", "built": True, "summary": "export", "options": {"x": {}}, "big": "…"},
        {"id": "compile", "built": True, "summary": "compile"},
    ]
    output = {"steps": rows, "gears": [{"id": "g", "guide": "…"}]}

    view = apply_view(spec, output, {"step": "compile"})

    assert view["steps"] == [rows[1]]  # the full row, not the summary fields
    assert view["gears"] == [{"id": "g"}]  # the rest of the view is still shaped


def test_the_proposal_view_drops_the_task_body_and_keeps_what_intake_shows():
    spec = ACTIONS["plan-propose"].agent_view
    view = apply_view(spec, _proposal(), {})

    for dropped in ("task", "defaults_applied", "first_gears"):
        assert dropped not in view
    # every field intake.md step 4 names stays
    summary = view["summary"]
    for field in ("budget", "gpu", "deft_model", "warnings", "execution_constraints"):
        assert field in summary
    for field in ("loop", "methods", "model_preset", "model_config"):
        assert field in summary
    assert view["fields"] == {"budget.gpu_hours": "defaulted"}
    assert view["warnings"] == ["the mining pool is small"]
    assert view["digest"] == "ab12" and view["draft"] == {"id": "d1", "sha256": "ab12"}


def test_the_plan_proposal_view_drops_the_same_fields_under_proposal():
    spec = ACTIONS["plan-proposal"].agent_view
    output = {"proposal": _proposal(), "other": 1}

    view = apply_view(spec, output, {})

    proposal = view["proposal"]
    for dropped in ("task", "defaults_applied", "first_gears"):
        assert dropped not in proposal
    assert proposal["summary"]["deft_model"] == "qwen3-vl"
    assert view["other"] == 1
    empty = {"proposal": None}
    assert apply_view(spec, empty, {}) == empty


def test_agent_only_params_are_tool_schema_but_not_action_values():
    catalog = ACTIONS["catalog"]
    agent_params = {param.name for param in catalog.params if param.agent_only}

    assert agent_params == {"detail", "step"}
    # ``internal`` params (origin) are the plan runtime's own and never reach the tool schema
    internal = {param.name for param in catalog.params if param.internal}
    assert not (agent_params & internal)


def test_the_catalog_tool_shows_the_view_and_strips_agent_only_params(config):  # noqa: F811
    result = _dispatch(
        _settings(config), CV_AGENT_ROLE, _call("catalog", {"detail": "summary"}), ToolContext(owner="s1")
    )

    assert result.ok
    catalog = result.output["result"]
    step = catalog["steps"][0]
    assert "options" not in step and "operation" not in step
    assert "summary" in step and "built" in step
    assert all("guide" not in gear for gear in catalog["gears"])
    # ``detail: full`` shows the service's output, option fields included
    full = _dispatch(
        _settings(config), CV_AGENT_ROLE, _call("catalog", {"detail": "full"}), ToolContext(owner="s1")
    )
    assert "options" in full.output["result"]["steps"][0]


def test_the_catalog_step_argument_returns_one_full_step_row(config):  # noqa: F811
    result = _dispatch(
        _settings(config),
        CV_AGENT_ROLE,
        _call("catalog", {"step": "evaluate_predictions"}),
        ToolContext(owner="s1"),
    )

    assert result.ok
    steps = result.output["result"]["steps"]
    assert [row["id"] for row in steps] == ["evaluate_predictions"]
    assert "options" in steps[0]  # the step's full row


def test_drop_paths_and_keep_fields_on_nested_lists():
    spec = ViewSpec(
        drop=("proposal.task", "gears[].guide"),
        keep_fields={"planning.workflows": ("id", "built")},
    )
    output = {
        "proposal": {"task": {"a": 1}, "digest": "x"},
        "gears": [{"id": "g", "guide": "…", "kept": 1}, "not-a-row"],
        "planning": {"workflows": [{"id": "w", "built": True, "settings_schema": {}}], "other": 1},
    }

    view = apply_view(spec, output, {})

    assert view == {
        "proposal": {"digest": "x"},
        "gears": [{"id": "g", "kept": 1}, "not-a-row"],
        "planning": {"workflows": [{"id": "w", "built": True}], "other": 1},
    }

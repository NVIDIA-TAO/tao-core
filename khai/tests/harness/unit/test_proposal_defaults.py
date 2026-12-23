# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a proposal fills in and checks before the user approves it: the plan's maximum runtime (100 hours
when the user gives none; refused at a minute or less; kept with a warning up to 30 minutes), and the same
TaskSpec fields whichever defaults the CV agent writes out."""

import pytest
from harness_support import site, task

from khai.core.cv.request import normalize
from khai.core.errors import ValidationError
from khai.harness.cv.approval import duration_text, proposal_notices
from khai.harness.cv.task import PlanCompiler, PlanHeader

HEADER = PlanHeader(plan_id="plan-1", compiled_at="2026-12-05T00:00:00Z")
SHORT = (
    "The maximum runtime of {} may be too short to run the plan: it is stopped when the time is up,"
    " whatever it has reached by then. A maximum runtime of at least 1 hour is suggested."
)


def compiler() -> PlanCompiler:
    return PlanCompiler(site())


def with_runtime(seconds: float) -> dict:
    return task(budget={"gpu_hours": 10, "wall_clock_s": seconds})


def test_a_plan_without_a_maximum_runtime_gets_100_hours_and_the_proposal_says_so():
    draft = compiler().draft(task())  # its budget gives only GPU hours

    summary = draft["summary"]
    assert draft["task"]["budget"] == {"gpu_hours": 10, "wall_clock_s": 360000}
    assert "budget.wall_clock_s = 360000 (planner.budget)" in draft["defaults_applied"]
    assert summary["budget"] == "10 GPU hours, a maximum runtime of 100 hours"
    assert summary["execution_constraints"]["runtime"] == {
        "limit_seconds": 360000,
        "limit_hours": 100.0,
        "source": "default",
        "counted_from": "plan_start",
        "action_at_limit": "request_stop_and_block_new_jobs",
        "exact_cutoff_guaranteed": False,
        "stop_latency": "Detection and confirmed worker shutdown can overshoot the limit.",
    }
    assert "maximum runtime 100 hours from the plan's start" in summary["execution_disclosure"]
    assert "warnings" not in summary
    assert compiler().compile(task(), draft["digest"], HEADER)["budget"]["wall_clock_s"] == 360000


@pytest.mark.parametrize("seconds, shown", [(60, "1 minute"), (59.5, "59.5 seconds"), (1, "1 second")])
def test_a_maximum_runtime_of_a_minute_or_less_is_refused(seconds, shown):
    for attempt in (compiler().draft, lambda value: compiler().compile(value, None, HEADER)):
        with pytest.raises(ValidationError) as refused:
            attempt(with_runtime(seconds))

        assert refused.value.code == "invalid_task"
        assert [issue["message"] for issue in refused.value.info.details["issues"]] == [
            f"budget/wall_clock_s: the plan's maximum runtime must be more than 1 minute; it is {shown}."
        ]


@pytest.mark.parametrize("seconds, shown", [(61, "1.02 minutes"), (600, "10 minutes"), (1800, "30 minutes")])
def test_a_maximum_runtime_up_to_30_minutes_is_kept_with_a_warning(seconds, shown):
    draft = compiler().draft(with_runtime(seconds))

    [warning] = [
        warning
        for warning in draft["summary"]["warnings"]
        if warning["code"] == "short_runtime"
    ]
    assert warning == {
        "code": "short_runtime",
        "message": SHORT.format(shown),
        "details": {"wall_clock_s": seconds, "suggested_wall_clock_s": 3600.0},
    }
    assert draft["task"]["budget"]["wall_clock_s"] == seconds  # the user's, kept
    assert draft["summary"]["execution_constraints"]["runtime"]["source"] == "request"
    assert f"Warning: {SHORT.format(shown)}" in proposal_notices(draft)["proposal_warnings"]
    # a warning does not block the plan
    spec = compiler().compile(with_runtime(seconds), draft["digest"], HEADER)
    assert spec["budget"]["wall_clock_s"] == seconds


@pytest.mark.parametrize("seconds", [1801, 3600, 172800])
def test_a_maximum_runtime_over_30_minutes_has_no_warning(seconds):
    draft = compiler().draft(with_runtime(seconds))

    assert "warnings" not in draft["summary"]
    assert set(proposal_notices(draft)) == {"proposal"}


@pytest.mark.parametrize(
    "seconds, text",
    [(360000, "100 hours"), (3600, "1 hour"), (5400, "1.5 hours"), (600, "10 minutes"), (90, "1.5 minutes"),
     (30, "30 seconds")],
)
def test_a_duration_is_shown_in_the_largest_unit_it_fills(seconds, text):
    assert duration_text(seconds) == text


def test_a_proposed_taskspec_has_the_same_fields_whichever_defaults_the_agent_writes_out():
    """One model leaves the defaults out, another writes them out: the same TaskSpec and digest."""
    terse = task()
    terse.pop("methods")
    spelled = {**terse, "decisions": {"answerer": "agent"}, "target": {"kind": "local"}, "methods": {}}

    first, second = compiler().draft(terse), compiler().draft(spelled)

    assert first["task"] == second["task"] and first["digest"] == second["digest"]
    assert set(first["task"]) == {
        "schema_version", "workflow", "workflow_version", "deft_mining", "task", "model", "data",
        "kpi", "methods", "deployment", "budget", "decisions", "target", "loop",
    }
    # our compiler resolves the default methods into the task (upstream leaves `methods` {}); an
    # empty block spelled out fills in nothing more than one left out (listed whole-block for the
    # terse request, per module for `{}`), and `decisions`/`target` spelled out are the user's
    assert first["task"]["methods"] == second["task"]["methods"]
    def top_level(lines):
        return {line.split(" ", 1)[0].split(".", 1)[0] for line in lines}
    assert top_level(first["defaults_applied"]) - {"decisions", "target"} == top_level(
        second["defaults_applied"]
    )
    assert not [
        line
        for line in second["defaults_applied"]
        if line.startswith(("decisions", "target"))
    ]


def test_a_request_normalizes_with_its_methods_decisions_and_target():
    request = normalize(
        {
            "schema_version": 1,
            "workflow": "deft_mining",
            "task": "segmentation.semantic.v1",
            "data": {"proxy": "/data/proxy", "mining_pool": "/data/pool"},
        }
    )

    assert (request["methods"], request["decisions"], request["target"]) == (
        {},
        {"answerer": "agent"},
        {"kind": "local"},
    )
    assert normalize(request) == request

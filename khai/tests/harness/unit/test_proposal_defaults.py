# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a proposal fills in and checks before the user approves it: the plan's maximum runtime (100 hours
when the user gives none; refused at a minute or less or above the site's maximum; kept with a warning up to
30 minutes), its GPU-hour budget (positive, at most the site's maximum, no model-operation count) and the
same TaskSpec fields whichever defaults the CV agent writes out."""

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
    assert summary["budget"] == "10 GPU hours (GPUs x hours), a maximum runtime of 100 hours"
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
        assert list(refused.value.info.details["issues"]) == [
            f"budget/wall_clock_s: the plan's maximum runtime must be more than 1 minute; it is {shown}"
        ]


@pytest.mark.parametrize(
    "budget, issue",
    [
        (
            {"gpu_hours": 10001},
            "budget/gpu_hours: the plan's GPU-hour budget (GPUs x hours) must be at most 10000 GPU-hours"
            " (this site's maximum); it is 10001",
        ),
        (
            {"gpu_hours": 10, "wall_clock_s": 3000000},
            "budget/wall_clock_s: the plan's maximum runtime must be at most 720 hours (this site's"
            " maximum); it is 833.33 hours",
        ),
    ],
)
def test_a_budget_above_the_sites_maximum_is_refused(budget, issue):
    """A GPU-hour budget or maximum runtime above the site's ``limits`` (``max_gpu_hours``,
    ``max_wall_clock_s``) is refused before the plan is proposed or created."""
    for attempt in (compiler().draft, lambda value: compiler().compile(value, None, HEADER)):
        with pytest.raises(ValidationError) as refused:
            attempt(task(budget=budget))

        assert refused.value.code == "invalid_task"
        assert list(refused.value.info.details["issues"]) == [issue]
    at_most = compiler().draft(task(budget={"gpu_hours": 10000, "wall_clock_s": 2592000}))
    assert at_most["task"]["budget"] == {"gpu_hours": 10000, "wall_clock_s": 2592000}


@pytest.mark.parametrize(
    "budget", [{"gpu_hours": 0}, {"gpu_hours": -2}, {"gpu_hours": 5, "wall_clock_s": -1}]
)
def test_a_budget_that_is_not_positive_is_refused(budget):
    with pytest.raises(ValidationError) as refused:
        compiler().draft(task(budget=budget))
    assert refused.value.code == "invalid_task"


def test_a_budget_with_a_model_operation_count_is_refused_with_what_bounds_a_plan():
    """No plan counts model operations, so ``max_model_operations`` is refused rather than ignored."""
    with pytest.raises(ValidationError) as refused:
        compiler().draft(task(budget={"gpu_hours": 10, "max_model_operations": 20}))

    assert refused.value.code == "invalid_task"
    issues = refused.value.info.details["issues"]
    assert any("budget.max_model_operations is not supported" in issue for issue in issues)


def test_the_catalog_names_the_sites_largest_budget():
    assert compiler().input_requirements()["limits"] == {"max_gpu_hours": 10000, "max_wall_clock_s": 2592000}


@pytest.mark.parametrize("seconds, shown", [(61, "1.02 minutes"), (600, "10 minutes"), (1800, "30 minutes")])
def test_a_maximum_runtime_up_to_30_minutes_is_kept_with_a_warning(seconds, shown):
    draft = compiler().draft(with_runtime(seconds))

    [warning] = draft["summary"]["warnings"]
    assert warning == {
        "code": "short_runtime",
        "message": SHORT.format(shown),
        "details": {"wall_clock_s": seconds, "suggested_wall_clock_s": 3600.0},
    }
    assert draft["task"]["budget"]["wall_clock_s"] == seconds  # the user's, kept
    assert draft["summary"]["execution_constraints"]["runtime"]["source"] == "request"
    assert proposal_notices(draft)["proposal_warnings"] == f"Warning: {SHORT.format(shown)}"
    # a warning does not block the plan
    spec = compiler().compile(with_runtime(seconds), draft["digest"], HEADER)
    assert spec["budget"]["wall_clock_s"] == seconds


@pytest.mark.parametrize("seconds", [1801, 3600, 172800])
def test_a_maximum_runtime_over_30_minutes_has_no_warning(seconds):
    draft = compiler().draft(with_runtime(seconds))

    assert "warnings" not in draft["summary"]
    assert set(proposal_notices(draft)) == {"proposal", "proposal_synthetic_data"}


def test_the_gateway_says_with_every_proposal_whether_the_plan_generates_synthetic_data():
    draft = compiler().draft(task())
    reason = draft["summary"]["synthetic_data"]["reason"]
    notice = f"No synthetic data generation is used in this plan: {reason}."
    assert proposal_notices(draft)["proposal_synthetic_data"] == notice
    used = {
        "used": True,
        "method": "zimage_t2i_v2",
        "source": "model",
        "algorithm": ["plan: a quota of images", "generate: the text-to-image model draws them"],
        "text_to_image_model": {"model": "z-image", "base_url": "http://generator.example/v1"},
        "verifier": {"base_url": "https://verify.example", "kind": "PAS verify service"},
        "follow_up_vlm": None,
        "per_round": "at most 5 candidate images (a pilot run)",
        "when": "When the advice says so.",
    }
    shown = proposal_notices({"summary": {"synthetic_data": used}})["proposal_synthetic_data"]
    assert shown.splitlines() == [
        "Synthetic data generation is used in this plan: a round may generate synthetic images besides "
        "mining, with zimage_t2i_v2 (the model's own method).",
        "- Text-to-image model: z-image at http://generator.example/v1",
        "- Verifier (PAS verify service): https://verify.example",
        "- Follow-up checks for dress and cropped jacket: none (no DEFT VLM), so neither is generated",
        "- Each round that generates: at most 5 candidate images (a pilot run)",
        "- When a round generates: When the advice says so.",
        "- How it generates:",
        "  1. plan: a quota of images",
        "  2. generate: the text-to-image model draws them",
    ]
    alone = {**used, "groups": ["shoe color=grey"], "per_round": "it tries 5 images in all"}
    shown = proposal_notices({"summary": {"synthetic_data": alone}})["proposal_synthetic_data"].splitlines()
    assert shown[0] == (
        "Synthetic data generation is used in this plan: it makes images of shoe color=grey, with "
        "zimage_t2i_v2 (the model's own method). It trains nothing."
    )
    assert "- How many: it tries 5 images in all" in shown and not any("round" in line for line in shown)
    # a proposal stored before the block existed shows no such notice
    assert "proposal_synthetic_data" not in proposal_notices({"summary": {}})


def test_the_gateway_says_which_ended_plan_a_proposal_goes_on_from():
    before = {
        "plan_id": "plan-1",
        "status": "exhausted",
        "reason": "the largest number of rounds is reached",
        "finished_steps": 14,
        "gpu_hours": 3.25,
        "different": ["rounds goes from 2 to 3", "epochs stay as they are"],
    }

    shown = proposal_notices({"summary": {"continues": before}})["proposal_continues"]

    assert shown.splitlines() == [
        "This new plan goes on from plan plan-1, which has ended: the largest number of rounds is reached.",
        "- Not done again: up to 14 finished steps (3.25 GPU-hours).",
        "- The limits of the new plan are for the new work only.",
        "- Different from that plan: rounds goes from 2 to 3; epochs stay as they are.",
    ]
    assert "proposal_continues" not in proposal_notices({"summary": {}})  # it begins from nothing


def test_a_plan_that_goes_on_says_what_has_to_run_again_and_which_settings_it_keeps():
    before = {
        "plan_id": "plan-1",
        "status": "failed",
        "reason": "a step failed",
        "finished_steps": 0,
        "gpu_hours": 0,
        "steps_in_old_images": 3,
        "different": [],
    }
    agreed = {
        "data-gear/mine": {"max_samples": 500, "params": {"neighbors": 5}},
        "data-gear/train/train": {"epochs": 4},
    }

    shown = proposal_notices({"summary": {"continues": before, "agreed_settings": agreed}})

    assert shown["proposal_continues"].splitlines() == [
        "This new plan goes on from plan plan-1, which has ended: a step failed.",
        "- Not done again: nothing, because that plan has no finished step that can be used.",
        "- Done again: 3 finished steps, because the site has newer images now.",
        "- The limits of the new plan are for the new work only.",
        "- It asks for the same as that plan.",
        "- It keeps the settings that you agreed to there: max_samples 500, neighbors 5 (data-gear/mine); "
        "epochs 4 (data-gear/train/train).",
    ]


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
        "schema_version", "workflow", "deft_mining", "task", "model", "data", "kpi", "methods",
        "deployment", "budget", "decisions", "target",
    }
    assert first["task"]["methods"] == {}  # every module runs its default method
    # an empty block fills in nothing, so it is not listed as a default
    assert not [line for line in first["defaults_applied"] if line.startswith(("methods", "deft_mining"))]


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

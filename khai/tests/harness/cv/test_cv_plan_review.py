# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which CV plans have a review of their rounds, and what the user hears of it before the approval
(``khai.harness.cv.plan.review``). What the review does in a plan is in ``test_cv_plans_review``."""

from types import SimpleNamespace

import pytest
from cv_plan_support import cv_plan, workflow_file
from cv_request_support import cv_request, ran

from khai.harness.cv.plan.changes import differences, same_steps
from khai.harness.cv.plan.review import may_follow
from khai.harness.cv.plan.spec import PlannedWork

ROWS = {"min": 500, "max": 20_000}  # between which numbers an agent may set a limit, as its step card says
TRAIN = {"workflow": {"intent": {"train": "training"}}, "roles": ("proxy", "training", "benchmark")}
MINE = {"workflow": {"intent": {"mine": True}}}


def number(rows):
    """What a request says when the user decides how many rows a round mines; None: as many as it finds."""
    return {"methods": {"mining": {"name": "knn_embedding", "params": {"max_samples": rows}}}}


def draft(desk, **changes):
    """The complete request on a site whose agents can run scripts."""
    return desk.requests.draft(cv_request(desk.data, **changes), ROWS)


def work(desk, plan_or_draft):
    """What a plan (its spec) or a draft would do."""
    make = PlannedWork.of_draft if "summary" in plan_or_draft else PlannedWork.of_plan
    return make(plan_or_draft, desk.context.workflows)


# ---- before the approval -----------------------------------------------------------------------------------
def test_the_user_reads_that_an_agent_may_limit_the_rows_of_a_round(desk):
    proposed = draft(desk)
    summary = proposed["summary"]
    assert summary["execution_constraints"]["rounds"]["mined_rows"] == {"limited_by": "agent", **ROWS}
    assert (
        "Before a round mines, an agent looks at the failures. It may limit how many rows the round takes,"
        " to between 500 and 20,000. It has no say when you give a number yourself, or say that you want no"
        " limit."
    ) in summary["execution_disclosure"]
    assert proposed["digest"] == desk.draft()["digest"]  # the request itself says nothing of it


@pytest.mark.parametrize(
    "request_", [number(4000), number(None), TRAIN, MINE], ids=["a number", "no limit", "train", "mine once"]
)
def test_a_plan_in_which_no_agent_decides_says_nothing_of_one(desk, request_):
    summary = draft(desk, **request_)["summary"]
    assert "mined_rows" not in summary["execution_constraints"]["rounds"]
    assert summary == desk.draft(**request_)["summary"]


# ---- a plan that comes after another one -------------------------------------------------------------------
def test_a_review_that_the_plan_did_not_have_has_to_be_approved(desk):
    before, after = desk.plan().spec, draft(desk)
    assert desk.requests.costs_more(before, after) == ["an agent may limit how many rows a round mines"]
    assert not same_steps(work(desk, before), work(desk, after))


def test_a_plan_can_lose_its_review_without_an_approval(desk):
    before, after = desk.create(cv_request(desk.data), draft(desk)).spec, desk.draft()
    assert desk.requests.costs_more(before, after) == []
    assert differences(work(desk, before), work(desk, after), desk.requests.gears) == [
        "no agent limits how many rows a round mines any more"
    ]
    assert not same_steps(work(desk, before), work(desk, after))


def may(desk, proposed, *runs, lock=None, **plan):
    """Whether a plan that comes after the one of a draft may have a review. ``runs``: the gears that this one
    has run, and ``lock`` the compiled file of its loop."""
    before = desk.facts(desk.create(cv_request(desk.data), proposed), *runs, **plan)
    store = SimpleNamespace(lock_document=lambda run_id: lock)
    return may_follow(store, before, work(desk, before.plan.spec))


@pytest.mark.parametrize(("without", "answer"), [((), True), (("review",), False)])
def test_after_a_loop_a_plan_has_a_review_only_when_the_loop_had_one(desk, without, answer):
    """With other rows in its rounds it could use nothing of the earlier plan. What counts is what has run:
    the approved plan may have had a review, and no place for its scripts later."""
    lock = cv_plan().compile(workflow_file("data-gear", "generate", *without)).document
    assert may(desk, draft(desk), ran(), lock=lock) is answer


def test_after_a_plan_that_has_run_no_round_its_limits_count(desk):
    assert may(desk, draft(desk))
    assert not may(desk, desk.draft())


def test_a_number_that_the_user_has_agreed_to_stays_in_the_next_plan(desk):
    assert not may(desk, draft(desk), settings={"data-gear/mine": {"max_samples": 4000}})
    assert may(desk, draft(desk), settings={"data-gear/mine": {"top_k": 10}})


def test_after_work_without_rounds_a_loop_can_have_a_review(desk):
    before = desk.facts(desk.plan(**MINE), ran())
    assert may_follow(SimpleNamespace(), before, work(desk, before.plan.spec))

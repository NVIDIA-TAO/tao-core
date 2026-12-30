# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One place for the requests of a site, whatever they ask for (``khai.harness.cv.site_requests``)."""

import pytest
from cv_plan_support import MODEL, PLAN_ID
from cv_request_support import cv_request
from pipeline_support import PIPELINE, WORKFLOW
from plan_support import ANNA

from khai.core.errors import ValidationError
from khai.harness.cv.plan.domain import CvDomain
from khai.harness.cv.schema import schema_issues
from khai.harness.cv.site_requests import request_schema
from khai.harness.workflow.plans.domain import Header
from khai.harness.workflow.plans.records import Proposal


@pytest.fixture
def site(sign_gateway):
    """The gateway of a site that has a pipeline."""
    return sign_gateway()


def requested(site, kind):
    """A request for the pipeline, or for KHAI's own gears."""
    return site.task() if kind == "pipeline" else cv_request(site.site.data)


KINDS = pytest.mark.parametrize("kind", ["pipeline", "gears"])


@KINDS
def test_a_request_is_planned_by_the_part_that_knows_its_kind(site, kind):
    requests = site.plans.requests()
    draft = requests.draft(requested(site, kind))
    assert ("pipeline" in draft["summary"], "loop" in draft["summary"]) == (
        kind == "pipeline",
        kind == "gears",
    )
    assert requests.stale(draft) is None
    proposal = Proposal(ANNA, draft["task"], draft["digest"], draft, 1_000.0)
    trace = {"requests": [], "file": "request_trace.json"}
    new = requests.create(proposal, Header(PLAN_ID, "2026-12-27T10:00:00Z", trace))
    assert ("pipeline" in new.spec, "gears" in new.spec) == (kind == "pipeline", kind == "gears")
    terms = requests.terms(new.spec)["execution_constraints"]
    assert terms == draft["summary"]["execution_constraints"]
    assert requests.costs_more(new.spec, draft) == []

    more = requests.draft(requests.changed(draft, {"budget": {"gpu_hours": 9}}))
    [why] = requests.costs_more(new.spec, more)
    assert "GPU-hours" in why


@KINDS
def test_empty_fields_of_the_other_kind_say_nothing(site, kind):
    """An agent may write every field that the tool knows."""
    requests, task = site.plans.requests(), requested(site, kind)
    empty = dict.fromkeys(("model", "data") if kind == "pipeline" else ("pipeline", "values", "place"))
    draft = requests.draft({**empty, **task})
    assert draft["digest"] == requests.draft(task)["digest"]
    changed = requests.changed(draft, {**empty, "budget": {"gpu_hours": 1}} if kind == "gears" else empty)
    assert requests.draft(changed)["summary"].keys() == draft["summary"].keys()


@KINDS
def test_an_agent_can_write_either_kind_of_request(site, kind):
    """The tool takes it, also with the fields of a pipeline left empty."""
    task, schema = requested(site, kind), request_schema()
    assert schema_issues(schema, task) == []
    assert schema_issues(schema, {"pipeline": None, "values": None, **task}) == []
    assert schema_issues(schema, site.plans.requests().draft(task)["task"]) == []


def test_khais_own_gears_have_no_place_for_single_steps(site):
    with pytest.raises(ValidationError) as refused:
        site.plans.requests().draft(
            {**requested(site, "gears"), "place": {"data-gear/train/train": {"worker": "w1"}}}
        )
    assert any("place" in issue for issue in refused.value.detail["issues"])


@pytest.mark.parametrize("wrong", [{"pipeline": ""}, {"pipeline": 3}, {"values": "3 epochs"}, {"values": []}])
def test_the_tool_refuses_what_no_request_can_have(wrong):
    [issue] = schema_issues(request_schema(), wrong)
    assert issue.startswith(*wrong)


@pytest.mark.parametrize("task", [None, "train a model", []])
def test_something_that_is_no_request_is_refused(site, task):
    with pytest.raises(ValidationError) as refused:
        site.plans.requests().draft(task)
    assert refused.value.code == "invalid_task"


def test_a_plan_for_khais_own_gears_never_becomes_one_for_a_pipeline(site):
    requests = site.plans.requests()
    draft = requests.draft(requested(site, "gears"))
    with pytest.raises(ValidationError, match="not for the pipeline sign-reader") as refused:
        requests.changed(draft, {"pipeline": PIPELINE})
    assert refused.value.code == "invalid_change"


def test_a_plan_for_a_pipeline_never_becomes_one_for_khais_own_gears(site):
    requests = site.plans.requests()
    draft = requests.draft(requested(site, "pipeline"))
    changed = requests.changed(draft, {"model": {"candidates": [MODEL]}})
    with pytest.raises(ValidationError) as refused:
        requests.draft(changed)
    [issue] = refused.value.detail["issues"]
    assert issue.startswith("model: a request for a pipeline has no such field")


def test_the_catalog_names_the_pipelines_beside_the_models(site):
    requests = site.plans.requests()
    own = CvDomain.catalog(requests.cv)
    found = requests.catalog()
    [pipeline] = found["planning"].pop("pipelines")
    assert (pipeline["pipeline"], pipeline["description"]) == (PIPELINE, "Learn to read signs, and score it.")
    assert found == own
    assert requests.model(MODEL) == requests.cv.model(MODEL)
    assert requests.context is requests.cv.context


def test_a_site_without_a_pipeline_does_not_speak_of_any(cv_gateway):
    assert "pipelines" not in cv_gateway().plans.requests().catalog()["planning"]


def test_a_pipeline_that_no_plan_can_use_does_not_harm_the_others(sign_gateway):
    gateway = sign_gateway(files={"workflow": WORKFLOW.replace("uses: sign-score", "uses: sign-draw")})
    requests = gateway.plans.requests()
    [pipeline] = requests.catalog()["planning"]["pipelines"]
    assert "score uses sign-draw, but this site has no such step card" in " ".join(pipeline["why_not"])
    assert requests.draft(requested(gateway, "gears"))["summary"]["loop"]

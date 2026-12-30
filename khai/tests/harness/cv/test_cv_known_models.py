# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The models that a site knows (``KnownModels``): those that a plan can use now, those that only the plans of
before still know, and those that cannot be used yet."""

from dataclasses import replace

import pytest
from cv_plan_support import MODEL
from cv_request_support import cv_request, renamed

from khai.core.cv.defaults import load
from khai.core.errors import KhaiError, ProviderError, ValidationError
from khai.harness.cv.planner.feasibility import serving_bindings, task_issues, teacher_issues
from khai.harness.cv.planner.model_catalog import CvModelCatalog
from khai.harness.cv.registries.models import KnownModels, ModelRegistry, catalog_specs

OURS, GONE = "our-retrieval", "their-retrieval"
REASON = "its image my_pytorch waits for a worker (none is connected)"
NOT_READY = f"The model {OURS} cannot be used yet: {REASON}"


def error_of(call, *arguments):
    """The error of a call."""
    with pytest.raises(KhaiError) as error:
        call(*arguments)
    return error.value


@pytest.fixture
def site(desk):
    """A site with KHAI's own models. One model of its own is not ready yet, and one is gone."""
    desk.change(known=KnownModels(catalog_specs(), earlier=(renamed(GONE),), waiting=lambda: {OURS: REASON}))
    return desk


def test_a_plan_can_use_a_model_that_khai_does_not_have_itself(desk):
    desk.change(known=KnownModels((*catalog_specs(), renamed(OURS))))
    draft = desk.draft(model={"id": OURS})
    assert draft["task"]["model"]["candidates"] == [OURS]
    assert desk.context.host(OURS).binding.spec.id == OURS


def test_only_models_that_can_be_used_now_are_in_the_catalog(site):
    models = site.context.models
    known = sorted(spec.id for spec in catalog_specs())
    assert models.ids() == sorted(site.context.bindings) == known
    assert [row["id"] for row in CvModelCatalog(site.context).for_agent()] == known
    request = site.draft()["task"]
    assert MODEL in [host.id for host in serving_bindings(site.context, request)]
    assert GONE not in [host.id for host in serving_bindings(site.context, request)]


# ---- not ready yet -----------------------------------------------------------------------------------------
def test_a_model_that_cannot_be_used_yet_is_refused_with_the_reason(site):
    context = site.context
    there = context.models.check_still_there
    for call in (context.models.get, there, context.host, CvModelCatalog(context).get):
        error = error_of(call, OURS)
        assert (type(error), error.code, error.info.retryable) == (ProviderError, "model_not_ready", True)
        assert error.message == NOT_READY
    [issue] = teacher_issues(context, OURS, site.draft()["task"])
    assert issue == {"code": "model_not_ready", "path": ["model"], "message": NOT_READY}


def test_a_request_for_it_is_refused_before_anything_else(site):
    """Not as a wrong request: the same one is fine a little later. ``task`` and ``data`` are missing, and
    nobody is asked for them now."""
    for model in ({"id": OURS}, {"candidates": [MODEL, OURS]}, {"candidates": {"ids": [OURS]}}):
        error = error_of(site.requests.draft, {"model": model})
        assert (error.code, error.message) == ("model_not_ready", NOT_READY)


def test_the_reason_is_the_one_of_this_moment(desk):
    waiting = {OURS: "its image is being pulled"}
    desk.change(known=KnownModels(catalog_specs(), waiting=lambda: waiting))
    assert "is being pulled" in error_of(desk.context.host, OURS).message
    waiting[OURS] = "it runs"
    assert error_of(desk.context.host, OURS).message.endswith(": it runs")
    del waiting[OURS]
    assert error_of(desk.context.host, OURS).code == "unknown_model"


def test_when_no_model_fits_the_ones_that_may_come_are_named(site):
    """Nobody knows yet what they can do."""
    request = {**site.draft()["task"], "task": ["pose.6d.v1"]}
    [issue] = task_issues(site.context, request)
    assert (issue["code"], issue["path"]) == ("unknown_model", ["model"])
    assert issue["message"] == (
        "No site binding serves pose.6d.v1. The site also has models that cannot be used yet:"
        f" {OURS} ({REASON})"
    )


# ---- gone --------------------------------------------------------------------------------------------------
def test_a_plan_of_before_still_finds_its_model(site):
    """Its status, its report and its files can still be read."""
    host = site.context.host(GONE)
    assert (host.id, host.binding.model, host.binding.spec) == (GONE, GONE, renamed(GONE))
    assert site.context.models.get(GONE) == renamed(GONE)


def test_no_new_plan_can_use_a_model_that_is_gone(site):
    context, known = site.context, ", ".join(site.context.models.ids())
    for call in (context.models.check_still_there, CvModelCatalog(context).get):
        error = error_of(call, GONE)
        assert (error.code, error.message) == (
            "unknown_model",
            f"The site has no model {GONE}. It has: {known}",
        )
    assert teacher_issues(context, GONE, site.draft()["task"])[0]["code"] == "unknown_model"
    assert error_of(site.requests.draft, cv_request(site.data, model={"id": GONE})).code == "invalid_task"


def test_a_plan_goes_on_with_a_model_whose_new_image_is_being_asked(desk):
    """It was described before, and the site says which image runs it now. A new plan waits for the answer."""
    before = (renamed(OURS), replace(renamed(GONE), image="ours"))
    waiting = {OURS: "its image does not have it", GONE: "its image is being asked"}
    desk.change(known=KnownModels(catalog_specs(), earlier=before, waiting=lambda: waiting))
    models = desk.context.models
    assert (desk.context.host(GONE).id, models.get(GONE).image) == (GONE, "ours")
    models.check_still_there(GONE)
    assert error_of(desk.requests.draft, {"model": {"id": GONE}}).code == "model_not_ready"
    error = error_of(models.check_still_there, OURS)  # no image has it, so the plan has to wait as well
    assert (error.code, error.info.retryable) == ("model_not_ready", True)


def test_what_can_be_used_now_counts_before_what_was_there():
    now, before = renamed(OURS, title="now"), renamed(OURS, title="before")
    models = ModelRegistry((now,), defaults=load(), earlier=(before,), waiting=lambda: {OURS: "asked again"})
    assert models.get(OURS).title == "now"
    assert not models.is_earlier(OURS)
    models.check_still_there(OURS)


def test_an_unknown_model_is_the_fault_of_the_request(site):
    error = error_of(site.context.host, "ghost")
    assert (type(error), error.code) == (ValidationError, "unknown_model")
    assert error.message.startswith("The site has no model ghost. It has: ")

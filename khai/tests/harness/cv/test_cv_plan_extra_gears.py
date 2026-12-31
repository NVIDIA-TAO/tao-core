# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a request says about its other gears (the block ``gears``): completed, checked, and shown to the user
before the approval."""

from dataclasses import replace

import pytest
from cv_plan_support import MODEL
from cv_request_support import cv_request

from khai.harness.cv.plan.spec import PlannedWork

LR, DECAY, SCHEDULER = "train.optim.vision_lr", "train.optim.weight_decay", "train.optim.scheduler"
OWN = {LR, DECAY, SCHEDULER, "train.optim.text_lr", "train.optim.warmup_steps"}  # what the model searches
EPOCHS = {"train.num_epochs": {"low": 1, "high": 5}}
FILLED_IN = {"trials": 8, "method": "random", "seed": 0, "default_first": True}
SECOND = {"id": "siglip2-pas-b", "model": MODEL}
TWO = {
    "task": "embedding.retrieval.v1",
    "kpi": {"objectives": [{"metric": "retrieval_map", "target": 0.85}]},  # both models have to serve it
    "model": {"candidates": [MODEL, SECOND["id"]], "max_candidates": 2},
}


def shown(desk, search, **request):
    """What the user sees of a search before the approval."""
    summary = desk.draft(gears={"hpo": search}, **request)["summary"]
    return summary["execution_constraints"]["gears"]["hpo"]


def only(*names):
    """A search over these settings of the model alone."""
    return {"params": dict.fromkeys(OWN - set(names))}


def other_model(host, **manifest):
    """The model of a site with other lines in its description."""
    spec = replace(host.binding.spec, manifest={**host.binding.spec.manifest, **manifest})
    return replace(host, binding=replace(host.binding, spec=spec))


# ---- a search for better training settings -----------------------------------------------------------------
def test_a_request_only_has_to_name_the_search(desk):
    draft = desk.draft(gears={"hpo": {}}, deft_mining={"epochs": 3})
    assert draft["task"]["gears"] == {"hpo": FILLED_IN}
    assert [line for line in draft["defaults_applied"] if line.startswith("gears.")] == [
        f"gears.hpo.{name} = {value} (planner.gears.hpo)" for name, value in FILLED_IN.items()
    ]
    limits = draft["summary"]["execution_constraints"]["gears"]["hpo"]
    space = limits.pop("space")
    assert limits == {**FILLED_IN, "epochs": 3, "gpus_per_trial": 2}  # as every training of the plan
    assert (set(space["params"]), space["grid_points"], space["sample_attempts"]) == (OWN, 3, 20)


def test_a_plan_without_a_search_says_nothing_about_one(desk):
    draft = desk.draft()
    assert "gears" not in draft["task"] and "gears" not in draft["summary"]["execution_constraints"]


def test_the_plan_keeps_the_search_that_the_user_has_seen(desk):
    request = {"gears": {"hpo": {"trials": 5, "space": only(LR)}}}
    seen = desk.draft(**request)["summary"]["execution_constraints"]["gears"]
    spec = desk.plan(**request).spec
    desk.change(defaults={"planner": {"gears": {"hpo": {"trials": 3, "grid_points": 7}}}})
    assert PlannedWork.of_plan(spec, desk.context.workflows).extra_gears == seen
    assert (shown(desk, {})["trials"], shown(desk, {})["space"]["grid_points"]) == (3, 7)


@pytest.mark.parametrize(
    ("search", "epochs"),
    [({}, 3), ({"epochs": 1}, 1), ({"space": {"params": EPOCHS}}, None)],
    ids=["as the plan", "its own", "it tries them out"],
)
def test_a_trial_is_as_long_as_the_user_says(desk, search, epochs):
    assert shown(desk, search, deft_mining={"epochs": 3})["epochs"] == epochs


def test_a_setting_that_the_user_gave_is_not_tried_out_unless_the_search_names_it(desk):
    fixed = {"model": {"config": {"train": {"optim": {"weight_decay": 0.02}}}}}
    assert shown(desk, {}, **fixed)["space"]["params"].keys() == OWN - {DECAY}
    named = {"params": {DECAY: {"low": 0.01, "high": 0.05}}}
    assert shown(desk, {"space": named}, **fixed)["space"]["params"][DECAY]["low"] == 0.01


@pytest.mark.parametrize(
    ("search", "request_", "why"),
    [
        (
            {},
            {"workflow": {"intent": {"evaluate": True}}},
            "gears/hpo: only a plan that trains a model can search for better training settings",
        ),
        (
            {},
            {"workflow": {"intent": {"train": "training"}}, "roles": ("proxy", "training")},
            "gears/hpo: a search keeps the model with the best score, but this request wants no score of a"
            " model",
        ),
        (
            {"gpus_per_trial": 2},
            {"gpu_count": 1},
            "gears/hpo/gpus_per_trial: is 2, but a step of this plan gets 1 (gpu_count)",
        ),
        (
            {"epochs": 2, "space": {"params": EPOCHS}},
            {},
            "gears/hpo/epochs: the search tries out train.num_epochs itself. Leave one of the two out",
        ),
        ({"space": only()}, {}, "gears/hpo/space: no setting is left to search"),
    ],
    ids=["no training", "no score", "too many GPUs", "two answers", "nothing to try"],
)
def test_a_search_that_the_plan_cannot_run_is_refused(desk, search, request_, why):
    assert desk.refused(gears={"hpo": search}, **request_) == [why]


MODEL_GEAR = {"deployment": {"device": "rtx-pro-6000", "runtime": "trt"}}


@pytest.mark.parametrize(
    ("gears", "problem"),
    [
        ({"hpo": {"trials": 0}}, "gears/hpo: Invalid settings: trials: "),
        ({"hpo": {"trials": 51}}, "gears/hpo: Invalid settings: trials: "),
        ({"hpo": {"method": "bayes"}}, "gears/hpo: Invalid settings: method: "),
        ({"hpo": {"seed": -1}}, "gears/hpo: Invalid settings: seed: "),
        ({"hpo": {"epochs": 0}}, "gears/hpo: Invalid settings: epochs: "),
        ({"hpo": {"gpus_per_trial": 0}}, "gears/hpo: Invalid settings: gpus_per_trial: "),
        ({"hpo": {"space": {"params": {}}}}, "gears/hpo: Invalid settings: space.params: "),
        ({"hpo": {"space": {"params": {LR: {"low": 1e-5}}}}}, "low and high together"),
        ({"hpo": {"when": "always"}}, "gears/hpo: Invalid settings: when: "),
        ({"model": {"precisions": []}}, "gears/model: Invalid settings: precisions: "),
        ({"model": {"precisions": ["fp4"]}}, "gears/model: Invalid settings: precisions"),
        ({"model": {"precisions": ["fp32"]}}, "gears/model: Invalid settings: precisions"),
        ({"model": {"precisions": ["fp16", "fp16"]}}, "precisions must name each precision once"),
        ({"tuning": {}}, "gears/tuning: KHAI has no such gear. A plan can also have hpo and model"),
    ],
)
def test_a_wrong_answer_about_a_gear_is_refused_with_its_place(desk, gears, problem):
    [found] = desk.refused(gears=gears, **MODEL_GEAR)
    assert problem in found


def test_a_user_who_only_limits_the_speed_needs_no_metric_and_no_target(desk):
    """KHAI fills in the metric without a target, and adds the gear that measures the speed."""
    score = {"intent": {"evaluate": True}}
    request = cv_request(desk.data, workflow=score, deployment={"device": "local", "runtime": "trt"})
    limits = [{"task": "system", "metric": "latency_ms", "max": 10}]
    draft = desk.requests.draft({**request, "kpi": {"guards": limits}})
    [objective] = draft["task"]["kpi"]["objectives"]
    assert (objective["metric"], objective.get("target")) == ("retrieval_map", None)
    assert [one["max"] for one in draft["task"]["kpi"]["guards"]] == [10]
    assert list(draft["summary"]["execution_constraints"]["gears"]) == ["model"]
    assert any("no target given" in line for line in draft["defaults_applied"])


def test_every_wrong_answer_is_named_at_once(desk):
    found = desk.refused(gears={"hpo": {"trials": 0, "seed": -1}, "tuning": {}})
    assert len(found) == 3


def test_a_gear_that_the_user_does_not_want_is_not_in_the_plan(desk):
    draft = desk.draft(gears={"hpo": {}})
    draft["task"]["gears"]["hpo"] = None
    assert "gears" not in desk.requests.draft(draft["task"])["summary"]["execution_constraints"]


def test_a_setting_that_nobody_can_try_out_is_refused_with_those_that_can(desk):
    [why] = desk.refused(gears={"hpo": {"space": {"params": {"dataset.train.batch_size": {"choices": [1]}}}}})
    assert why.startswith("gears/hpo/space: dataset.train.batch_size is no setting that can be searched.")
    assert all(name in why for name in OWN)


def test_a_model_that_takes_no_number_of_epochs_says_so(desk):
    work = desk.work()
    task = {**work.task, "gears": {"hpo": {"epochs": 2}}}
    host = other_model(desk.context.host(MODEL), supports_epochs=False)
    _, found = desk.requests.gears.of("hpo").complete(task, replace(work, task=task), host, False)
    assert found == ["gears/hpo/epochs: siglip2-pas does not take a number of epochs"]


@pytest.mark.parametrize(
    ("search", "found"),
    [
        # three values for each setting, and for the warm-up every one of its 21 steps
        ({"method": "grid", "trials": 4}, {"combinations": 3**4 * 21, "tried": 3}),
        ({"method": "grid", "trials": 4, "default_first": False, "space": only(SCHEDULER)}, None),
        ({"trials": 4}, None),
    ],
    ids=["too few trials", "a whole grid", "no grid"],
)
def test_a_grid_that_the_trials_cannot_finish_gets_a_warning(desk, search, found):
    warnings = desk.draft(gears={"hpo": search})["summary"].get("warnings") or []
    details = [one["details"] for one in warnings if one["code"] == "grid_not_complete"]
    assert details == ([found] if found else [])


def test_each_model_is_searched_with_settings_of_its_own(desk):
    desk.change(bindings=[SECOND])
    work, search = desk.work(**TWO, gears={"hpo": {"trials": 3}}), desk.requests.gears.of("hpo")
    first, second = desk.context.host(MODEL), desk.context.host(SECOND["id"])
    seen = work.extra_gears["hpo"]["space"]
    assert search.space(work, first) == search.space(work, second) == seen

    # another model may have nothing that a search could try out
    nothing = {"type": "object", "properties": {}}
    assert search.space(work, other_model(second, config_schema=nothing)) is None

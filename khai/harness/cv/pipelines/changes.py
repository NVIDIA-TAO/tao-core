# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A plan for a pipeline beside the one that it comes from: the request with the user's change in it, what is
different, and what of the earlier plan still holds.

The rules are the same as for KHAI's own gears (``khai.harness.cv.plan.changes``). A change that only makes a
running plan smaller goes on at once, and for everything else the user is asked again.
"""

from collections.abc import Collection, Iterator, Mapping
from copy import deepcopy
from typing import Any

from khai.core.errors import ValidationError
from khai.core.workflow.references import references
from khai.core.workflow.values import same, shown
from khai.harness.cv.limits import budget_differences
from khai.harness.cv.pipelines.pipeline import Pipeline
from khai.harness.cv.pipelines.questions import every_step
from khai.harness.cv.pipelines.texts import place_text, why
from khai.harness.cv.pipelines.work import IMAGES, PIPELINE, PipelineWork
from khai.harness.cv.plan.changes import CHANGE_SCHEMA, Difference, server_text
from khai.harness.cv.plan.continued import NOTHING_NEW, OTHER_GPU_COUNT
from khai.harness.cv.plan.results import CUT_SHORT
from khai.harness.cv.schema import merged, require_schema
from khai.harness.workflow.plans.domain import PlanFacts
from khai.harness.workflow.words import how_many, listed

_DEFAULT_RUNTIME = "budget.wall_clock_s = "  # how the line begins that says that KHAI has added the run time


def changed_request(draft: Mapping[str, Any], change: Any, pipeline: Pipeline | None) -> dict[str, Any]:
    """The request of ``draft`` with a ``change`` in it, which may be empty: only the fields that are
    different now. A new answer or a new place of a step takes the place of the old one, and ``null`` takes it
    out.
    ``pipeline``: the one that the request is for; None when the site has it no more."""
    require_schema(CHANGE_SCHEMA, change, "invalid_change", "The arguments do not match the tool schema")
    request, name = deepcopy(dict(draft["task"])), draft["task"][PIPELINE]
    if change.get(PIPELINE) not in (None, name):
        raise ValidationError(
            "invalid_change",
            f"This plan is for the pipeline {name}. Another pipeline needs a plan of its own",
            {PIPELINE: name},
        )
    budget, values = change.get("budget"), change.get("values")
    added = any(line.startswith(_DEFAULT_RUNTIME) for line in draft["defaults_applied"])
    if added and not (isinstance(budget, Mapping) and "wall_clock_s" in budget):
        request["budget"].pop("wall_clock_s", None)
    others = {field: value for field, value in change.items() if field not in (PIPELINE, "values")}
    changed = merged(request, others)
    if isinstance(change.get("place"), Mapping):
        places = {**(request.get("place") or {}), **change["place"]}
        changed["place"] = {uses: place for uses, place in places.items() if place is not None}
    if isinstance(values, Mapping):
        groups = {one.partition(".")[0] for one in (pipeline.asks if pipeline else ()) if "." in one}
        changed["values"] = _changed_answers(request.get("values") or {}, values, groups)
    elif "values" in change:
        changed["values"] = values
    return changed


def _changed_answers(
    answers: Mapping[str, Any], new: Mapping[str, Any], groups: Collection[str]
) -> dict[str, Any]:
    """The ``new`` answers in the place of the old ones. In a group, those that are not named stay. Any other
    mapping is one answer, so it is replaced whole."""
    inside = {
        name: {**(answers.get(name) or {}), **value}
        for name, value in new.items()
        if name in groups and isinstance(value, Mapping)
    }
    return {**answers, **new, **inside}


# ---- what is different -------------------------------------------------------------------------------------
def costs_more(before: PipelineWork, after: PipelineWork) -> list[str]:
    """Why the user has to approve the plan ``after``, which takes the place of the approved ``before``: what
    it may use more of, and everything that it does in another way."""
    return [text for matters, text in (*_limits(before, after), *_other_work(before, after)) if matters]


def _limits(before: PipelineWork, after: PipelineWork) -> Iterator[Difference]:
    """How much the plan may use, and on which GPUs."""
    yield from budget_differences(before.request["budget"], after.request["budget"])
    was, now = (work.constraints.get("rounds", {}).get("maximum", 0) for work in (before, after))
    if was != now:
        yield now > was, f"the loop has at most {how_many(now, 'round')} instead of {was}"
    for (was, now), steps in _other_gpus(before, after).items():
        gets = "gets" if len(steps) == 1 else "get"
        yield now > was, f"{listed(steps)} {gets} {how_many(now, 'GPU')} instead of {was}"
    was, now = before.gpu_limit, after.gpu_limit
    if was != now:
        said = ["any number" if one is None else str(one) for one in (was, now)]
        more = was is not None and (now is None or now > was)
        yield more, f"the GPUs that its steps may have at the same time change from {said[0]} to {said[1]}"
    for field, what in (("gpu_type", "the type of its GPUs"), ("gpu_devices", "the GPUs that it may use")):
        was, now = before.request.get(field), after.request.get(field)
        if was != now:
            yield True, f"{what} changes from {_said(was)} to {_said(now)}"
    old, new = (work.request.get("place") or {} for work in (before, after))
    for uses in sorted({*old, *new}):
        if old.get(uses) != new.get(uses):
            yield True, f"the place of {uses} changes from {_where(old.get(uses))} to {_where(new.get(uses))}"


def _where(place: Mapping[str, Any] | None) -> str:
    """The place of a step in words."""
    return place_text(place) if place else "any worker of the plan"


def _other_gpus(before: PipelineWork, after: PipelineWork) -> dict[tuple[int, int], list[str]]:
    """The steps that get another number of GPUs, by the old and the new number."""
    found: dict[tuple[int, int], list[str]] = {}
    old, new = before.constraints["steps"], after.constraints["steps"]
    for name in old.keys() & new.keys():
        if old[name]["gpus"] != new[name]["gpus"]:
            found.setdefault((old[name]["gpus"], new[name]["gpus"]), []).append(name)
    return {numbers: sorted(steps) for numbers, steps in sorted(found.items())}


def _other_work(before: PipelineWork, after: PipelineWork) -> Iterator[Difference]:
    """What makes the steps do something else. The user has to see all of it."""
    was, now = before.pipeline, after.pipeline
    if was["fingerprint"] != now["fingerprint"]:
        yield True, f"the pipeline {after.name} is another one on this site now"
    old, new = before.answers, after.answers
    for name in {**old, **new}:
        if not same(old.get(name), new.get(name)):
            yield True, f"{name} changes from {_said(old.get(name))} to {_said(new.get(name))}"
        elif name in after.files and before.files.get(name, {}).get("sha256") != after.files[name]["sha256"]:
            yield True, f"the file {after.files[name]['path']} ({name}) has another content now"
    old, new = before.constraints["servers"], after.constraints["servers"]
    for name in sorted({*old, *new}):
        if old.get(name) != new.get(name):
            said = f"from {server_text(old.get(name))} to {server_text(new.get(name))}"
            yield True, f"the server {name} changes {said}"
    yield from image_differences(before.constraints, after.constraints)


def image_differences(before: Mapping[str, Any], after: Mapping[str, Any]) -> Iterator[Difference]:
    """The images that have another address now, from the constraints of two plans. A plan of an earlier KHAI
    did not keep them."""
    old, new = before.get(IMAGES), after.get(IMAGES) or {}
    for name in sorted(old.keys() & new.keys()) if old else ():
        if old[name] != new[name]:
            yield True, f"the image {name} changes from {old[name]} to {new[name]}"


def _said(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        value = ", ".join(map(str, value)) or "an empty list"
    return "nothing" if value is None else shown(value)


# ---- a new plan that goes on from an ended one -------------------------------------------------------------
def facts(before: PlanFacts, old: PipelineWork, new: PipelineWork) -> dict[str, Any]:
    """How far the ended plan ``before`` has come, and everything that the new request changes, in words."""
    different = [text for _, text in (*_limits(old, new), *_other_work(old, new))]
    gears = [{"gear": run.gear, "reason": run.reason, "why": why(run)} for run in before.runs]
    return {"gears": gears, "different": different}


def warnings(before: PlanFacts, old: PipelineWork, new: PipelineWork) -> Iterator[dict[str, Any]]:
    """What the user should know before they approve the new plan."""
    plan_id, last = before.plan.plan_id, before.last
    if last is None:
        return
    others = _other_gpus(old, new)
    if others:
        steps = listed(sorted(name for names in others.values() for name in names))
        yield {
            "code": OTHER_GPU_COUNT,
            "message": f"In the new plan, {steps} would not have the same number of GPUs as in {plan_id}. So"
            " KHAI does this again, whatever that plan has finished.",
            "details": {
                name: {"before": was, "now": now} for (was, now), one in others.items() for name in one
            },
        }
    all_done = last.reason not in CUT_SHORT and not last.detail.get("failures")
    if all_done and not others and not any(_other_work(old, new)):
        yield {
            "code": NOTHING_NEW,
            "message": f"The plan {plan_id} has done all of this work already, with the same answers. The new"
            " plan would bring nothing new, unless the files in its folders have changed.",
            "details": {},
        }


def kept_settings(
    settings: Mapping[str, Mapping[str, Any]], old: PipelineWork, new: PipelineWork, pipeline: Pipeline
) -> dict[str, dict[str, Any]]:
    """The ``settings`` that the user has agreed to while the plan ``old`` ran, by step card, as far as they
    also hold for the plan ``new``. The newer request comes first: a setting that the workflow file takes from
    an answer falls away when that answer is another one now."""
    then, now = old.answers, new.answers
    changed = {name for name in {**then, **now} if not same(then.get(name), now.get(name))}
    kept = {}
    for uses, given in settings.items():
        card = pipeline.steps.get(uses)
        rules = card.params if card else {}
        holds = {
            name: value
            for name, value in given.items()
            if name in rules and not changed & _questions_of(pipeline, uses, name)
        }
        if holds:
            kept[uses] = holds
    return kept


def _questions_of(pipeline: Pipeline, uses: str, setting: str) -> set[str]:
    """The questions whose answers are in a setting of a step card, as the workflow file or the card itself
    has it. The file of a composed pipeline can take it from any of them."""
    if pipeline.is_composed:
        return {*pipeline.asks}
    steps = [step for _, step in every_step(pipeline.file("plan-any")) if step.uses == uses]
    lines = [step.settings.get(setting) for step in steps]
    read = [
        ".".join(one.path) for one in references([lines, pipeline.steps[uses].params[setting].get("default")])
    ]
    asks = pipeline.asks
    return {name for name in asks for one in read if name == one or name.startswith(f"{one}.")}


__all__ = ["changed_request", "costs_more", "facts", "kept_settings", "warnings"]

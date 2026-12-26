# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The settings of each trial of a search, as a ``code`` step: what a step card gets when it names
``hpo.propose``.

The settings of a trial follow from the approved search and from its number alone, never from the scores of
other trials. So trials can run side by side, and the same search always has the same trials.
"""

from collections.abc import Callable, Iterator, Mapping
from functools import partial
from itertools import islice
from typing import Any

from khai.core.cv.config.tuning import as_config
from khai.core.cv.validation import digest
from khai.core.cv.vocab import HpoMethod
from khai.harness.cv.hpo.sampler import draw, grid
from khai.harness.cv.registries.models import ModelRegistry
from khai.harness.cv.schema import merged
from khai.harness.workflow.steps.code import Rule, RuleCall

PROPOSE = "hpo.propose"


def hpo_rules(models: ModelRegistry) -> dict[str, Rule]:
    """The rule, by the name that a step card uses. ``models``: the models that the site knows."""
    return {PROPOSE: partial(propose, models)}


def propose(models: ModelRegistry, call: RuleCall) -> dict[str, Any]:
    """The training settings of one trial, by dotted name. ``hyperparameters`` is empty for a trial with the
    settings of the plan (``is_default``), and when nothing new is left to try (``found`` is false).

    ``request.search``: the approved search (``khai.harness.cv.plan.extra_gears``). ``request.trial``: the
    number of the trial. ``request.model`` and ``request.config``: the model, with the settings that all
    trials share."""
    request = call.request
    model, config = models.get(request["model"]), request.get("config") or {}

    def whole(settings: Mapping[str, Any]) -> str:
        return digest(model.configure(merged(config, as_config(settings))))

    settings = next(islice(_trials(request["search"], whole), request["trial"] - 1, None), None)
    return {"hyperparameters": settings or None, "is_default": settings == {}, "found": settings is not None}


def _trials(search: Mapping[str, Any], whole: Callable[[Mapping[str, Any]], str]) -> Iterator[dict[str, Any]]:
    """The settings of each trial, in order. It ends when ``sample_attempts`` settings in a row are nothing
    new: an earlier trial had them, or the model does not take them. ``whole``: what makes two trainings the
    same, the digest of all settings; ``ValueError`` when the model does not take them."""
    space, seed, attempts = search["space"], search["seed"], search["space"]["sample_attempts"]
    points = grid(space, space["grid_points"]) if search["method"] == HpoMethod.GRID else None
    tried, number = set(), 0

    def is_new(settings: Mapping[str, Any]) -> bool:
        try:
            one = whole(settings)
        except ValueError:
            return False
        known = one in tried
        tried.add(one)
        return not known

    if search["default_first"]:
        is_new({})  # so no other trial has the same settings by chance
        number = 1
        yield {}
    while True:
        number += 1
        drawn = (draw(space, seed, number, attempt) for attempt in range(1, attempts + 1))
        settings = next(filter(is_new, islice(points, attempts) if points else drawn), None)
        if settings is None:
            return
        yield settings


__all__ = ["PROPOSE", "hpo_rules", "propose"]

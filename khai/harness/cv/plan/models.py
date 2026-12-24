# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which model each gear of a plan works on, and what the plan uses of it.

A plan that improves a model may try more than one, one after the other, each in a gear of its own: ``data``,
``data-2``, ``data-3``. It begins with the model of the approved request. The next one is the first in the
order of the site's catalog that serves the request and has not had its turn. KHAI says which one that is; the
plan supervisor decides whether it is worth trying.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from khai.core.cv.vocab import Module
from khai.harness.cv.context import CvContext
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.gears import GearsContext, Teachers
from khai.harness.cv.methods import NEEDED_SERVERS, missing_servers, pin_sdg, pin_vlm, plan_methods
from khai.harness.cv.mining import mining_method
from khai.harness.cv.plan.spec import PlannedWork
from khai.harness.cv.planner.feasibility import serving_bindings
from khai.harness.cv.planner.model_selection import TeacherSelection
from khai.harness.cv.registries.bindings import HostBinding, by_priority
from khai.harness.workflow.plans.domain import PlanFacts

DATA_GEAR = "data"  # the gear that improves a model with data; also its name in a plan
GEARS = "gears"  # in what KHAI prepared for a plan: the model of each gear


@dataclass(frozen=True)
class GearModel:
    """A model as a plan uses it. ``host``: the model in KHAI's catalog. ``gears``: the plan's settings for it
    (``khai.harness.cv.gears``). ``config``: what the plan changes of its configuration. ``methods``: what
    finds its failures and gets data for them, ``{module: {name, params}}``, with the parameters that the plan
    itself says and the servers of this site. ``generates``: whether it can get synthetic data."""

    host: HostBinding
    gears: Mapping[str, Any]
    config: Mapping[str, Any]
    methods: Mapping[str, Mapping[str, Any]]
    generates: bool


class PlanModels:
    """The models of the plans of a site. ``defaults``: what the site adds to a request."""

    def __init__(self, context: CvContext, defaults: SiteDefaults) -> None:
        self.context = context
        self._teachers = Teachers(context, defaults.model_gear, defaults.teacher_wall_clock_s)
        self._selection = TeacherSelection(context)

    def next_gear(self, work: PlannedWork, facts: PlanFacts, missed: bool) -> str | None:
        """The name of the gear that may run next; None when there is none. ``missed``: the plan has a target
        that a better model could still reach."""
        if not facts.runs:
            return DATA_GEAR
        if not (work.is_loop and missed and len(facts.runs) < work.max_models):
            return None
        gear = f"{DATA_GEAR}-{len(facts.runs) + 1}"
        return gear if self.of(work, facts, gear) is not None else None

    def of(self, work: PlannedWork, facts: PlanFacts, gear: str) -> str | None:
        """The id of the model that a gear works on: the one that KHAI prepared for it, else the next one that
        has not had its turn. None when no other model can do the work."""
        prepared = facts.plan.prepared.get(GEARS) or {}
        if gear in prepared:
            return prepared[gear]
        if gear == DATA_GEAR:
            return self.first(work)
        used = {prepared.get(run.gear) or self.first(work) for run in facts.runs}
        hosts = by_priority({host.id: host for host in serving_bindings(self.context, work.task)})
        for host in hosts:
            if host.id not in used and not self._selection.teacher_issues(host.id, work.task):
                return host.id
        return None

    def first(self, work: PlannedWork) -> str:
        """The model that the user has approved."""
        return work.gears["model"]["model_id"]

    def model(self, work: PlannedWork, key: str) -> GearModel:
        """What the plan uses of the model ``key``."""
        host, gears = self.context.host(key), work.gears
        if key != self.first(work):
            draft = self._teachers.next_draft(key, work.task)
            gears = self._teachers.compile(draft, GearsContext(work.task, work.task["budget"]["gpu_hours"]))
        methods, config = plan_methods(gears, host, mining_method(self.context.defaults))
        gap = Module.GAP_ANALYSIS.value
        methods.setdefault(gap, {"name": self.context.defaults["methods"][gap]["default"], "params": {}})
        pin_vlm(self.context, methods)
        pin_sdg(self.context, methods)
        generates = work.is_loop and _generates(methods.get(Module.SYNTHETIC.value))
        if not generates:
            methods.pop(Module.SYNTHETIC.value, None)
        return GearModel(host, gears, config, methods, generates)


def _generates(method: Mapping[str, Any] | None) -> bool:
    """Whether a synthetic method can make data on this site: it is built, and its servers are there."""
    if method is None or method["name"] not in NEEDED_SERVERS:
        return False
    return not missing_servers(method["name"], method["params"])


__all__ = ["DATA_GEAR", "GEARS", "GearModel", "PlanModels"]

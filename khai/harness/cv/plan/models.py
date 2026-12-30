# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which model each gear of a plan works on, and what the plan uses of it.

A plan that improves a model may try more than one, one after the other, each in a Data Gear of its own:
``data``, ``data-2``, ``data-3``. It begins with the model of the approved request. The next one is the first
in the order of the site's catalog that serves the request and has not had its turn. A gear of another kind
goes on with the model of an earlier gear (``khai.harness.cv.plan.offers``).
"""

from collections.abc import Mapping, Sequence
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
from khai.harness.cv.schema import merged
from khai.harness.workflow.plans.domain import PlanFacts

GEARS = "gears"  # in what KHAI prepared for a plan: the model of each gear
TASK_OPTIONS = "task_options"  # in the settings of a model: how its task is scored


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

    def of(self, work: PlannedWork, facts: PlanFacts, gear: str) -> str:
        """The id of the model that a gear works on: the one that KHAI has prepared for it. Before that there
        is only the first model of the plan."""
        return (facts.plan.prepared.get(GEARS) or {}).get(gear) or self.first(work)

    def another(self, work: PlannedWork, facts: PlanFacts, gear: str, tried: Sequence[str]) -> str | None:
        """The id of the model for the next Data Gear ``gear``: the one that KHAI has prepared for it, else
        the next one that no gear in ``tried`` has worked on. None when no other model can do the work."""
        prepared = facts.plan.prepared.get(GEARS) or {}
        if gear in prepared:
            return prepared[gear]
        used = {self.of(work, facts, one) for one in tried}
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
        options = (work.task.get("scoring") or {}).get(host.binding.profile)
        if options:  # as a setting of the model it also holds for the trainings
            config = merged(config, {TASK_OPTIONS: options})
        pin_vlm(self.context, methods)
        pin_sdg(self.context, methods)
        asked = work.is_loop or work.image_groups is not None
        generates = asked and _generates(methods.get(Module.SYNTHETIC.value))
        if not generates:
            methods.pop(Module.SYNTHETIC.value, None)
        return GearModel(host, gears, config, methods, generates)


def _generates(method: Mapping[str, Any] | None) -> bool:
    """Whether a synthetic method can make data on this site: it is built, and its servers are there."""
    if method is None or method["name"] not in NEEDED_SERVERS:
        return False
    return not missing_servers(method["name"], method["params"])


__all__ = ["GEARS", "GearModel", "PlanModels", "TASK_OPTIONS"]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The requests for plans on a site, whatever kind of work they ask for (``PlanRequests``).

A request with a ``pipeline`` is for one of the pipelines that the site has added
(``khai.harness.cv.pipelines``). Every other one is for KHAI's own gears (``khai.harness.cv.plan``). A plan
stays what it is: a change, or a new plan that goes on from it, never makes a plan of the other kind of it.

An agent may name every field that a request can have, those of the other kind with ``null``. Such empty
fields say nothing.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from khai.core.errors import ValidationError
from khai.harness.cv.context import CvContext
from khai.harness.cv.pipelines.request import PipelineRequests
from khai.harness.cv.pipelines.work import PIPELINE
from khai.harness.cv.plan.domain import CvDomain
from khai.harness.cv.task_schema import draft_input_schema
from khai.harness.workflow.plans.domain import Header, NewPlan, PlanFacts, PlanRequests
from khai.harness.workflow.plans.records import Plan, Proposal

PIPELINES = "pipelines"  # in what a request has to say (``SiteRequests.catalog``)
_VALUES, _PLACE = "values", "place"
_ONLY_PIPELINES = (PIPELINE, _VALUES, _PLACE)  # the fields of a request that KHAI's own gears do not have


class SiteRequests:
    """The requests of a site as it is configured now. ``cv``: those for KHAI's own gears. ``pipelines``:
    those for the pipelines of the site."""

    def __init__(self, cv: CvDomain, pipelines: PipelineRequests) -> None:
        self.cv, self.pipelines = cv, pipelines

    @property
    def context(self) -> CvContext:
        """The site, with its servers as they are now."""
        return self.cv.context

    # ---- what a request can ask for ------------------------------------------------------------------------
    def catalog(self, task_profile: str | None = None) -> dict[str, Any]:
        """The models of the site and what a request has to say (``CvDomain.catalog``). ``planning.pipelines``
        has the pipelines of the site, if it has any."""
        found, own = self.cv.catalog(task_profile), self.pipelines.catalog()
        return {**found, "planning": {**found["planning"], PIPELINES: own}} if own else found

    def model(self, model_id: str) -> dict[str, Any]:
        """One model of the site, with its settings."""
        return self.cv.model(model_id)

    # ---- PlanRequests --------------------------------------------------------------------------------------
    def draft(self, task: Any, before: PlanFacts | None = None) -> dict[str, Any]:
        """The request, complete and checked."""
        if is_for_pipeline(task):
            return self.pipelines.draft(task, before)
        if isinstance(task, Mapping):
            empty = [name for name in _ONLY_PIPELINES if name in task and task[name] is None]
            task = {name: value for name, value in task.items() if name not in empty}
        return self.cv.draft(task, before)

    def stale(self, draft: Mapping[str, Any]) -> Mapping[str, Any] | None:
        """Why a draft cannot be approved any more."""
        return self._of(draft["task"]).stale(draft)

    def create(self, proposal: Proposal, header: Header) -> NewPlan:
        """The plan of a proposal."""
        return self._of(proposal.draft["task"]).create(proposal, header)

    def changed(self, draft: Mapping[str, Any], change: Any) -> Any:
        """The request with the user's change in it."""
        if is_for_pipeline(change) and not is_for_pipeline(draft["task"]):
            raise ValidationError(
                "invalid_change",
                f"This plan is for KHAI's own gears, not for the pipeline {change[PIPELINE]}. That needs a"
                " plan of its own",
                {PIPELINE: change[PIPELINE]},
            )
        return self._of(draft["task"]).changed(draft, change)

    def costs_more(self, spec: Mapping[str, Any], draft: Mapping[str, Any]) -> list[str]:
        """Why the user has to approve a changed plan."""
        return self._of(draft["task"]).costs_more(spec, draft)

    def continued(
        self, before: PlanFacts, draft: Mapping[str, Any]
    ) -> tuple[Mapping[str, Any], Sequence[Mapping[str, Any]]]:
        """What the user has to know about a new plan that goes on from an ended one."""
        return self._of(draft["task"]).continued(before, draft)

    def kept_settings(self, before: Plan, draft: Mapping[str, Any]) -> Mapping[str, Mapping[str, Any]]:
        """What the user has agreed to in the plan before, as far as it fits the new request."""
        return self._of(draft["task"]).kept_settings(before, draft)

    def terms(self, spec: Mapping[str, Any]) -> dict[str, Any]:
        """The limits of a plan, and in words what they mean."""
        return self._of(spec["source_task"]).terms(spec)

    def _of(self, task: Mapping[str, Any]) -> PlanRequests:
        return self.pipelines if is_for_pipeline(task) else self.cv


def request_schema() -> dict[str, Any]:
    """What an agent can write into a request, as a JSON schema. Whether the request is right shows only when
    it is complete (``SiteRequests.draft``)."""
    schema, empty = draft_input_schema(), {"type": "null"}
    schema["properties"] |= {
        PIPELINE: {
            "anyOf": [{"type": "string", "minLength": 1}, empty],
            "description": "The name of a pipeline of this site (planning.pipelines in the catalog). Such a"
            " request has besides it only values, budget, gpu_type, gpu_devices, gpu_count and place",
        },
        _VALUES: {
            "anyOf": [{"type": "object"}, empty],
            "description": "The user's answers to the questions of that pipeline (its asks), in the same"
            " groups",
        },
        _PLACE: {
            "anyOf": [{"type": "object"}, empty],
            "description": "Only for a pipeline, and only when the user wants single steps on a worker of"
            " their own: by step card, the worker (its id), the gpu_type or both, such as"
            ' {"pose-predict": {"gpu_type": "Jetson Thor"}}',
        },
    }
    return schema


def is_for_pipeline(task: Any) -> bool:
    """Whether a request is for a pipeline of the site."""
    return isinstance(task, Mapping) and task.get(PIPELINE) is not None


__all__ = ["PIPELINES", "SiteRequests", "is_for_pipeline", "request_schema"]

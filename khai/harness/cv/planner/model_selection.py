# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CV agent loop's model selection (``ModelSelection``): the first teacher (the top-ranked serving
binding) and why a binding, or the request itself, cannot start.
"""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.planning import Candidate
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import NotFoundError
from khai.harness.cv.context import CvContext
from khai.harness.cv.errors import fail
from khai.harness.cv.planner.feasibility import Issue, serving_bindings, task_issues, teacher_issues
from khai.harness.cv.planner.selection import Selection, select_candidates


class TeacherSelection:
    """Chooses and checks teachers among the site's bindings."""

    def __init__(self, context: CvContext) -> None:
        self.context = context

    def first_teacher(self, request: Mapping[str, Any]) -> str:
        """The binding id of attempt 1: the top of ``select_candidates`` over the bindings serving the
        completed request, ranked by each binding's ``priority`` (larger first; the catalog's bindings
        have none), then by binding id. ``unknown_model`` (``NotFoundError``) when none serves it.
        """
        hosts = serving_bindings(self.context, request)
        if not hosts:
            fail(
                ErrorCode.UNKNOWN_MODEL,
                f"No site binding serves {request['task'][0]}",
                kind=NotFoundError,
            )
        candidates = [
            Candidate(
                candidate_id=host.id, family=host.binding.spec.manifest.get("family", host.binding.model)
            )
            for host in hosts
        ]
        orientation = self.context.defaults["planner"]["selection"]["orientation"]
        priors = {host.id: {orientation: host.priority} for host in hosts if host.priority is not None}
        chosen = select_candidates(
            candidates, Selection(k=1, priors=priors), defaults=self.context.defaults
        )
        return chosen[0].candidate_id

    def teacher_issues(self, key: str, request: Mapping[str, Any]) -> list[Issue]:
        """Every reason binding ``key`` cannot be the completed request's teacher; empty when it can."""
        return teacher_issues(self.context, key, request)

    def task_issues(self, request: Mapping[str, Any]) -> list[Issue]:
        """Why no binding can start the completed request; empty when one can."""
        return task_issues(self.context, request)

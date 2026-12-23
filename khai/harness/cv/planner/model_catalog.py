# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CV agent loop's model catalog (``ModelCatalog``): the site's bindings by binding id, the ones of a
task, catalog summaries, the workflows the site can run and each task's metrics with their directions.
"""

from typing import Any

from khai.core.cv.vocab import CatalogKind, ErrorCode
from khai.core.errors import NotFoundError
from khai.harness.cv.context import CvContext
from khai.harness.cv.errors import fail
from khai.harness.cv.registries.bindings import HostBinding
from khai.harness.cv.registries.catalog import entries


class CvModelCatalog:
    """The CV models the loop may use: the context's bindings (one per built-in model configuration),
    by binding id."""

    def __init__(self, context: CvContext) -> None:
        self.context = context

    def get(self, key: str) -> HostBinding:
        """The site binding ``key`` (an exact id); ``unknown_model`` (``NotFoundError``) when the site
        has none.
        """
        if key not in self.context.bindings:
            fail(ErrorCode.UNKNOWN_MODEL, f"No site binding {key!r}", kind=NotFoundError)
        return self.context.host(key)

    def has(self, key: str) -> bool:
        """Whether the site has a binding ``key``."""
        return key in self.context.bindings

    def summaries(self, task_profile: str | None = None) -> list[dict[str, Any]]:
        """The catalog's model rows (what an agent chooses a model from), of one task profile when
        given.
        """
        return [
            row
            for row in entries(self.context)
            if row["kind"] == CatalogKind.MODELS
            and (task_profile is None or task_profile in row["task_profiles"])
        ]

    def workflows(self, task_profile: str | None = None) -> list[dict[str, Any]]:
        """The catalog's workflow rows (what a request's ``workflow`` may name: each workflow's id,
        title and description, the gears it needs, its dataset roles, its settings and the
        bindings that can run it), those a binding of one task profile can run when given. A
        workflow is listed only while every step type it uses is offered, so the rows are the
        installed gears'.
        """
        return [
            row
            for row in entries(self.context)
            if row["kind"] == CatalogKind.WORKFLOWS
            and (task_profile is None or task_profile in row["task_profiles"])
        ]

    def steps(self, task_profile: str | None = None) -> list[dict[str, Any]]:
        """The catalog's step rows (what a custom workflow or a single-step request composes: each
        offered step type's id, gear, summary, options and which are required, dataset roles,
        needs and gives); ``task_profile`` keeps the steps an operation of one of that profile's
        bindings runs, plus the steps that spend no operation.
        """
        operations = {
            getattr(operation, "value", operation)
            for host in self.context.bindings.values()
            if task_profile is None or host.binding.profile == task_profile
            for operation in host.operations
        }
        return [
            row
            for row in entries(self.context)
            if row["kind"] == CatalogKind.STEPS
            and (
                task_profile is None
                or row["operation"] is None
                or row["operation"] in operations
            )
        ]

    def metrics(self, task_profile: str) -> dict[str, str] | None:
        """``{metric id: direction}`` of the task profile's metrics; ``None`` for an unknown profile."""
        if task_profile not in self.context.tasks.ids():
            return None
        return {
            metric["id"]: metric["direction"]
            for metric in self.context.tasks.describe(task_profile)["metrics"]
        }

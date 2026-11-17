# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CV agent loop's model catalog (``ModelCatalog``): the site's bindings by binding id, the ones of a
task, catalog summaries and each task's metrics with their directions.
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

    def for_profile(self, task_profile: str) -> list[HostBinding]:
        """The bindings of one task profile, in binding-id order."""
        return [
            host
            for _, host in sorted(self.context.bindings.items())
            if host.binding.profile == task_profile
        ]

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

    def metrics(self, task_profile: str) -> dict[str, str] | None:
        """``{metric id: direction}`` of the task profile's metrics; ``None`` for an unknown profile."""
        if task_profile not in self.context.tasks.ids():
            return None
        return {
            metric["id"]: metric["direction"]
            for metric in self.context.tasks.describe(task_profile)["metrics"]
        }

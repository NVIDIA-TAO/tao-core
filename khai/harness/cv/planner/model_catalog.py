# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CV agent loop's model catalog (``ModelCatalog``): the site's bindings by binding id, the ones of a
task, catalog summaries and each task's metrics with their directions.
"""

from typing import Any

from khai.core.cv.validation import inline_refs
from khai.core.cv.vocab import CatalogKind, ErrorCode
from khai.core.errors import NotFoundError
from khai.harness.cv.context import CvContext
from khai.harness.cv.documents import plain
from khai.harness.cv.errors import fail
from khai.harness.cv.hpo.space import searchable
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

    def for_agent(self, task_profile: str | None = None) -> list[dict[str, Any]]:
        """``summaries`` as an agent asks for them. ``unknown_task`` for a task profile that the site does not
        have, naming the ones it has (``details.task_profiles``: each id and category), so a filter never
        reads as an empty catalog (QAB-070)."""
        tasks = self.context.tasks
        if task_profile is not None and task_profile not in tasks.ids():
            known = [{"id": key, "category": tasks.describe(key)["category"]} for key in tasks.ids()]
            fail(
                ErrorCode.UNKNOWN_TASK,
                f"No task profile {task_profile!r}; the site's task profiles: "
                + ", ".join(f"{one['id']} ({one['category']})" for one in known)
                + ". Ask again with one of them, or without a task profile for every model",
                details={"task_profiles": known},
            )
        return self.summaries(task_profile)

    def detail(self, key: str) -> dict[str, Any]:
        """A site binding's catalog row, its configuration, its named ``presets`` (each a description and the
        settings it sets), the settings that a search for better ones can try out (``searchable``), and the
        configuration schema, with its ``$defs`` references inlined (model providers reject ``$ref`` inside
        tool results)."""
        host = self.get(key)
        row = next(row for row in self.summaries() if row["id"] == host.id)
        manifest = host.binding.spec.manifest
        return {
            **row,
            "config": host.binding.config,
            "presets": manifest.get("presets") or {},
            "searchable": plain(searchable(manifest.get("config_schema") or {})),
            "config_schema": inline_refs(plain(manifest.get("config_schema", {}))),
            "supports_epochs": bool(manifest.get("supports_epochs")),
        }

    def metrics(self, task_profile: str) -> dict[str, str] | None:
        """``{metric id: direction}`` of the task profile's metrics; ``None`` for an unknown profile."""
        if task_profile not in self.context.tasks.ids():
            return None
        return {
            metric["id"]: metric["direction"]
            for metric in self.context.tasks.describe(task_profile)["metrics"]
        }

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task registry: the site's task profiles (``registries.packaged.task_profiles`` — the described
``capabilities.tasks`` join over the offers, else the declared ``tasks`` packages).

Each profile is the shared annotation, metric and scoring contract. Analyzer failure kinds and default
options come from the site's described images, not from profiles or imported gear code.
"""

from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from khai.core.cv.catalog.reader import task_digest
from khai.core.cv.config.spec import register_cache_reset
from khai.core.cv.schema.tasks import TaskProfile
from khai.core.cv.vocab import ComponentKind, ErrorCode
from khai.harness.cv.errors import fail
from khai.harness.cv.registries.packaged import model_manifests, task_profiles

if TYPE_CHECKING:
    from khai.harness.cv.offers import Offers


def manifest_tasks(manifest: Mapping[str, Any]) -> list[str]:
    """The task profiles a pack manifest serves (``tasks``); the first is primary."""
    return list(manifest["tasks"])


class TaskRegistry:
    """Task profiles by id (the catalog's unless ``profiles`` is given), each described with its
    gap-analysis contract and the catalog models whose primary task it is.
    """

    def __init__(
        self,
        profiles: Mapping[str, TaskProfile] | None = None,
        offers: "Offers | None" = None,
    ):
        self._profiles = dict(task_profiles(offers) if profiles is None else profiles)
        self._offers = offers
        self._models = {}
        for manifest in model_manifests(offers).values():
            self._models.setdefault(manifest_tasks(manifest)[0], []).append(manifest["id"])

    def ids(self) -> list[str]:
        """Every task profile id, sorted."""
        return sorted(self._profiles)

    def analyzer_operation(self) -> str:
        """The described analyzer component's operation name (``analyze`` when no image describes one:
        the data gear's convention, its image's ``components.yaml``)."""
        if self._offers is not None:
            for found in self._offers.components().values():
                entry = found["entry"]
                if entry.get("kind") == ComponentKind.ANALYZER and entry.get("operation"):
                    return str(entry["operation"])
        return "analyze"

    def describe(self, task_id: str) -> dict[str, Any]:
        """One task profile as JSON plus its ``primary_metric`` id, its ``gap_analyzer`` (failure kinds,
        default options) and its ``models.installed`` (catalog models whose primary task it is);
        ``unknown_task`` for an unknown id.
        """
        if task_id not in self._profiles:
            fail(ErrorCode.UNKNOWN_TASK, f"Unknown task profile: {task_id}")
        profile = self._profiles[task_id]
        analyzer = self._offers.task_analyzer(task_id) if self._offers is not None else {}
        return deepcopy(
            {
                **profile.model_dump(mode="json"),
                "primary_metric": profile.primary_metric.id,
                "gap_analyzer": {
                    "failure_kinds": list(analyzer.get("failure_kinds", [])),
                    "default_options": dict(analyzer.get("default_options", {})),
                },
                "models": {
                    "installed": sorted(self._models.get(task_id, [])),
                },
            }
        )

    def list(self) -> list[dict[str, Any]]:
        """Every task profile's description, by id."""
        return [self.describe(key) for key in self.ids()]

    def metric(self, task_id: str, metric_id: str) -> dict[str, Any] | None:
        """The task's definition of one metric, or None when it has none; ``unknown_task`` for an
        unknown task.
        """
        return next((m for m in self.describe(task_id)["metrics"] if m["id"] == metric_id), None)

    def contract_digest(self, task_id: str) -> str:
        """The task contract's ``task_digest`` — what a describe document's ``capabilities.tasks``
        entry and a Job's staged ``task_contract.sha256`` name; ``unknown_task`` for an unknown
        task.
        """
        if task_id not in self._profiles:
            fail(ErrorCode.UNKNOWN_TASK, f"Unknown task profile: {task_id}")
        return task_digest(self._profiles[task_id])

    def scorer_digest(self, task_id: str) -> str | None:
        """The scorer bundle's sha256 the site publishes for ``task_id``
        (``capabilities.scoring.<task>.bundle``); ``None`` when there are no describe documents
        or none publishes a bundle for it."""
        if self._offers is None:
            return None
        return (self._offers.scorers().get(task_id) or {}).get("bundle")


@lru_cache(maxsize=1)
def default_tasks() -> TaskRegistry:
    """The process-wide registry of the declared task profiles, rebuilt when the declarations
    change (``config.spec.plugin_specs``/``installed`` run every registered reset — without one
    the first read's set would be kept: empty when it ran before the plug-ins loaded)."""
    return TaskRegistry()


register_cache_reset(default_tasks.cache_clear)

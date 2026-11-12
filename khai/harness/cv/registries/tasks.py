# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task registry: the task profiles of the khai.core CV catalog (``registries.packaged.task_profiles``).

Each profile is the shared contract for every model of a task: annotation rows, metrics (the first is the
primary KPI), the scoring protocol and the gap analyzer's failure vocabulary. The harness reads them as
data; the scoring and analysis code that implements them runs in khai.cv's operation container.
"""

from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from typing import Any

from khai.core.cv.schema.tasks import TaskProfile
from khai.core.cv.vocab import ErrorCode
from khai.harness.cv.errors import fail
from khai.harness.cv.registries.packaged import model_manifests, task_profiles


def manifest_tasks(manifest: Mapping[str, Any]) -> list[str]:
    """The task profiles a pack manifest serves (``tasks``); the first is primary."""
    return list(manifest["tasks"])


class TaskRegistry:
    """Task profiles by id (the catalog's unless ``profiles`` is given), each described with its
    gap-analysis contract and the catalog models whose primary task it is.
    """

    def __init__(self, profiles: Mapping[str, TaskProfile] | None = None):
        self._profiles = dict(task_profiles() if profiles is None else profiles)
        self._models = {}
        for manifest in model_manifests().values():
            self._models.setdefault(manifest_tasks(manifest)[0], []).append(manifest["id"])

    def ids(self) -> list[str]:
        """Every task profile id, sorted."""
        return sorted(self._profiles)

    def describe(self, task_id: str) -> dict[str, Any]:
        """One task profile as JSON plus its ``primary_metric`` id, its ``gap_analyzer`` (failure kinds,
        default options) and its ``models`` (``installed``: the catalog models whose primary task it is;
        ``reference``); ``unknown_task`` for an unknown id.
        """
        if task_id not in self._profiles:
            fail(ErrorCode.UNKNOWN_TASK, f"Unknown task profile: {task_id}")
        profile = self._profiles[task_id]
        return deepcopy(
            {
                **profile.model_dump(mode="json"),
                "primary_metric": profile.primary_metric.id,
                "gap_analyzer": {
                    "failure_kinds": list(profile.gap_analysis.failure_kinds),
                    "default_options": dict(profile.gap_analysis.options),
                },
                "models": {
                    "installed": sorted(self._models.get(task_id, [])),
                    "reference": [m.model_dump(mode="json") for m in profile.reference_models],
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


@lru_cache(maxsize=1)
def default_tasks() -> TaskRegistry:
    """The process-wide registry of the catalog's task profiles."""
    return TaskRegistry()

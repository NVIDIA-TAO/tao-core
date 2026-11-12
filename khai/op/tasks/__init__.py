# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task registry: profiles, scoring, metric protocols and models for every supported task.

| Category              | Task profiles                                                                                  |
| --------------------- | ---------------------------------------------------------------------------------------------- |
| Segmentation          | segmentation.semantic.v1, segmentation.referring.v1, segmentation.instance.v1, segmentation.panoptic.v1 |
| Detection             | detection.boxes.v1, detection.grounding.v1                                                     |
| Depth                 | depth.metric.v1, depth.relative.v1, depth.stereo.v1                                            |
| Embedding / retrieval | embedding.retrieval.v1                                                                         |

Each task's contract (identity, annotation, metrics, protocol and its constants, scoring options, failure kinds, gap
options and slices, reference models) is khai.core data: ``khai.core/cv/catalog/tasks/<category>/<name>.yaml``
(``TaskProfile``). Its scoring code is a package ``<category>/<name>/`` here:

- ``evaluation.py``: the shared evaluation, the ``Task`` (per-sample ``score`` and dataset ``metrics``). Every model
  serving the task is scored by it; models never define comparable task metrics.

The task's gap analyzer lives in the data stack's task packages (registered through its plug-in);
``Task.gap_analyzer`` resolves it from ``plugins.registries().analyzers``.

Every pack of a task shares these, so all models of a task are measured the same way.
"""
from pathlib import Path
from typing import Any

from khai.core.cv.vocab import TASK_CATEGORY_TITLES
from khai.op.loader import discover, load_manifest, task_profiles
from khai.op.tasks.base import Task
from khai.op.tasks.depth import metric as depth_metric
from khai.op.tasks.depth import relative as depth_relative
from khai.op.tasks.depth import stereo as depth_stereo
from khai.op.tasks.detection import boxes as detection_boxes
from khai.op.tasks.detection import grounding as detection_grounding
from khai.op.tasks.embedding import retrieval as embedding_retrieval
from khai.op.tasks.segmentation import instance as segmentation_instance
from khai.op.tasks.segmentation import panoptic as segmentation_panoptic
from khai.op.tasks.segmentation import referring as segmentation_referring
from khai.op.tasks.segmentation import semantic as segmentation_semantic

_MODULES = (segmentation_semantic, segmentation_referring, segmentation_instance, segmentation_panoptic,
            detection_boxes, detection_grounding, depth_metric, depth_relative, depth_stereo, embedding_retrieval)
TASKS = {module.TASK.id: module.TASK for module in _MODULES}
if set(TASKS) != set(task_profiles()):   # every khai.core task has its scoring code here, and nothing else does
    raise ImportError(f"Task code and khai.core task profiles differ: {sorted(set(TASKS) ^ set(task_profiles()))}")
CATEGORIES = TASK_CATEGORY_TITLES


def get(profile: str) -> Task:
    """The shared ``Task`` of ``profile``; raises ValueError for an unknown profile."""
    if profile not in TASKS:
        raise ValueError(f"No task profile {profile}; supported: {', '.join(sorted(TASKS))}")
    return TASKS[profile]


def profiles(category: str | None = None) -> list[str]:
    """Profile ids, optionally for one category."""
    return [key for key, task in TASKS.items() if category is None or task.profile.category == category]


def _models_by_profile(packs_root: str | Path | None = None) -> dict[str, list[str]]:
    """Discovered model packs grouped by the profile their manifest declares, each list sorted."""
    models = {}
    for model, pack in discover(packs_root).items():
        models.setdefault(load_manifest(pack)["tasks"][0], []).append(model)
    return {profile: sorted(names) for profile, names in models.items()}


def installed_models(profile: str, packs_root: str | Path | None = None) -> list[str]:
    """Model packs whose manifest declares ``profile`` (discovered, never hard-coded)."""
    return _models_by_profile(packs_root).get(profile, [])


def _entry(profile: str, installed: list[str]) -> dict[str, Any]:
    """One registry entry: the profile, its gap analyzer's contract and the ``installed`` and reference models."""
    task = get(profile)
    analyzer = task.gap_analyzer
    base = next(cls for cls in analyzer.__mro__ if cls.__name__ == "GapAnalyzer")
    return {**task.describe_profile(),
            "gap_analyzer": {"class": f"{analyzer.__module__}:{analyzer.__qualname__}", "failure_kinds": list(analyzer.failure_kinds),
                             "default_options": dict(analyzer.default_options),
                             "base": f"{base.__module__}:{base.__qualname__}"},
            "models": {"installed": installed, "reference": [m.model_dump(mode="json") for m in task.profile.reference_models]}}


def describe(profile: str) -> dict[str, Any]:
    """The full registry entry: profile, gap analyzer contract and models."""
    return _entry(profile, installed_models(profile))


def catalog() -> dict[str, list[dict[str, Any]]]:
    """Every profile grouped by category (the packs are discovered once)."""
    installed = _models_by_profile()
    return {CATEGORIES[category]: [_entry(key, installed.get(key, [])) for key in profiles(category)] for category in CATEGORIES}


__all__ = ["CATEGORIES", "TASKS", "Task", "catalog",
           "describe", "get", "installed_models", "profiles"]

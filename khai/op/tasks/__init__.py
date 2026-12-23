# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task registry: profiles, scoring, metric protocols and models for every supported task.

Each task's shared contract (identity, annotation, metrics, protocol and scoring options)
is data — kind ``khai/task-contract@1`` — declared by a gear's ``tasks`` package (the model
stack's) and installed per Job from a staged contract document (``install``). Its code here is
the contract and codec layers (``tasks.base`` documents them):

- L1 ``contract.py``: ``TaskContract`` — the profile as data: scoring options and row validation;
- L2 ``codec.py``/``codecs.py``: ``TaskCodec`` and its helpers — row identities, assets, serialize
  and pseudo-labels;
- L3 ``scorer.py``: the ``Scorer`` interface — per-sample ``score`` and dataset ``metrics``. The
  task's scorer is the model stack's (registered through its plug-in): ``Task.scorer`` resolves
  it from ``plugins.registries().scorers`` and ``score``/``score_all``/``metrics`` fail
  ``UnsupportedOperation`` in an image without one. Models never define comparable task metrics.

``tasks`` builds a task's ``Task`` façade from its declared (or installed) profile: the codec by
task id (``_CODECS``; every other id gets ``TaskCodec``). The task's gap analyzer lives in the data
stack's task packages; ``Task.gap_analyzer`` resolves it from ``plugins.registries().analyzers``.

Every pack of a task shares these, so all models of a task are measured the same way.
"""
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from khai.core.cv.catalog.reader import task_digest
from khai.core.cv.vocab import TASK_CATEGORY_TITLES
from khai.op.loader import discover, load_manifest, task_profiles
from khai.op.tasks.base import Task
from khai.op.tasks.codec import TaskCodec
from khai.op.tasks.contract import TaskContract
from khai.op.tasks.detection.grounding.codec import GroundingCodec
from khai.op.tasks.installed import _INSTALLED, install, installed, installed_profile  # noqa: F401
from khai.op.tasks.segmentation.referring.codec import ReferringCodec

# The task ids whose rows need more than ``TaskCodec``: grounding (expression ids) and referring
# (region rasters and expression serialisation). Every other declared or installed task scores
# with the plain codec.
_CODECS = {"detection.grounding.v1": GroundingCodec, "segmentation.referring.v1": ReferringCodec}
CATEGORIES = TASK_CATEGORY_TITLES


def codec_for(profile: str) -> type[TaskCodec]:
    """The ``TaskCodec`` subclass of task ``profile``; the plain ``TaskCodec`` for every other id."""
    return _CODECS.get(profile, TaskCodec)


_BUILT: dict[str, tuple[str, Task]] = {}        # profile id -> (task_digest, Task), reused while the digest holds


def _table() -> dict[str, Task]:
    """The task of every known profile — declared (a gear's ``tasks`` package) and installed
    (a Job's ``task_contract``) — rebuilt cheaply: a ``Task`` is remade only when its profile's
    digest changed.
    """
    table = {}
    for profile in (*task_profiles().values(), *installed()):
        digest = task_digest(profile)
        cached = _BUILT.get(profile.id)
        if cached is None or cached[0] != digest:
            contract = TaskContract(profile)
            cached = (digest, Task(contract, codec_for(profile.id)(contract)))
            _BUILT[profile.id] = cached
        table[profile.id] = cached[1]
    return table


class _TaskTable(Mapping):
    """``TASKS``: the live task table — declared plus installed profiles, resolved on every read."""

    def __getitem__(self, profile: str) -> Task:
        return _table()[profile]

    def __iter__(self):
        return iter(_table())

    def __len__(self) -> int:
        return len(_table())


TASKS = _TaskTable()


def get(profile: str) -> Task:
    """The shared ``Task`` of ``profile``; raises ValueError for an unknown profile."""
    table = _table()
    if profile not in table:
        raise ValueError(f"No task profile {profile}; supported: {', '.join(sorted(table))}")
    return table[profile]


def profiles(category: str | None = None) -> list[str]:
    """Profile ids, optionally for one category."""
    return [key for key, task in _table().items() if category is None or task.profile.category == category]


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
    analyzer = task.gap_analyzer if task.failure_kinds else None
    base = next(cls for cls in analyzer.__mro__ if cls.__name__ == "GapAnalyzer") if analyzer else None
    return {**task.describe_profile(),
            "gap_analyzer": {"class": f"{analyzer.__module__}:{analyzer.__qualname__}", "failure_kinds": list(analyzer.failure_kinds),
                             "default_options": dict(analyzer.default_options),
                             "base": f"{base.__module__}:{base.__qualname__}"} if analyzer else {},
            "models": {"installed": installed}}


def describe(profile: str) -> dict[str, Any]:
    """The full registry entry: profile, gap analyzer contract and models."""
    return _entry(profile, installed_models(profile))


def catalog() -> dict[str, list[dict[str, Any]]]:
    """Every profile grouped by category (the packs are discovered once)."""
    installed = _models_by_profile()
    return {CATEGORIES[category]: [_entry(key, installed.get(key, [])) for key in profiles(category)] for category in CATEGORIES}


__all__ = ["CATEGORIES", "TASKS", "Task", "catalog", "codec_for",
           "describe", "get", "install", "installed_models", "installed_profile", "profiles"]

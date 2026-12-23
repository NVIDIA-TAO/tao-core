# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Job-installed task profiles.

A Job that names a task its image did not declare carries the contract document staged
(``task_contract: {sha256, path}``); the flow installs it here (``install``) so ``tasks.get``/
``TASKS`` and ``task_profile_of`` — which may run from a bundle module whose package declares no
tasks — resolve it. Kept apart from ``tasks``' registry so ``tasks.contract`` can look an
installed profile up without importing the registry (which imports it).
"""

from copy import deepcopy
from typing import Any

from khai.core.cv.catalog.reader import task_digest
from khai.core.cv.schema.tasks import TaskProfile
from khai.op.loader import task_profiles

_INSTALLED: dict[str, TaskProfile] = {}  # profile id -> profile installed from a staged task_contract


def install(document: Any, sha256: str) -> TaskProfile:
    """Register a task-contract document (kind ``khai/task-contract@1``, the Job's staged
    ``task_contract``) so ``get``/``TASKS`` resolve it. ``ValueError`` when ``sha256`` is not the
    profile's ``task_digest``, or when the id is already known — declared or installed — under a
    different digest.
    """
    profile = TaskProfile.parse(document, "task contract")
    actual = task_digest(profile)
    if actual != sha256:
        raise ValueError(
            f"Task contract {profile.id}: sha256 {sha256} does not match the document ({actual})")
    known = task_profiles().get(profile.id) or _INSTALLED.get(profile.id)
    if known is not None and task_digest(known) != actual:
        raise ValueError(
            f"Task contract {profile.id}: a different profile is already installed for this id")
    _INSTALLED[profile.id] = profile
    return profile


def installed() -> tuple[TaskProfile, ...]:
    """Every installed profile (shared — the table indexes them by id and digest)."""
    return tuple(_INSTALLED.values())


def installed_profile(category: str, name: str) -> TaskProfile | None:
    """The Job-installed profile of ``<category>/<name>`` (id ``<category>.<name>.v<n>``), a fresh
    copy; None when no contract was installed for it."""
    for profile in _INSTALLED.values():
        if profile.category == category and profile.id.split(".")[1] == name:
            return deepcopy(profile)
    return None


__all__ = ["install", "installed", "installed_profile"]

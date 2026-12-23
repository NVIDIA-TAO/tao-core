# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model manifests and task contracts the host registries read: the joined catalog and
``capabilities.tasks`` of the site's describe documents (``Offers.models`` / ``Offers.tasks``)
when the site has an offers store, else the declared ``models`` / ``tasks`` packages
(``catalog.reader`` — for callers with no describe store: tests and research compose). The host
never fetches a gear for either. ``khai.core.cv.catalog.reader`` owns the declared-package loading
(``docs/cv-configuration.md``). This module never imports khai.op.
"""

from typing import TYPE_CHECKING, Any

from khai.core.cv.catalog import reader
from khai.core.cv.schema.tasks import TaskProfile

if TYPE_CHECKING:
    from khai.harness.cv.offers import Offers


def model_manifests(offers: "Offers | None" = None) -> dict[str, dict[str, Any]]:
    """The model manifests by id (fresh copies): ``offers.models()`` — the join of the described
    configured images' ``capabilities.catalog`` — when ``offers`` has documents, else
    ``catalog.reader.model_manifests`` (no describe document fetched yet: the site loads
    before the describes exist).
    """
    if offers is not None and offers.documents:
        return offers.models()
    return reader.model_manifests()


def task_profiles(offers: "Offers | None" = None) -> dict[str, TaskProfile]:
    """The task profiles by id: the join of the described configured images'
    ``capabilities.tasks`` when ``offers`` has documents (``task_digest_conflict`` when two
    images publish one id under different digests), else the declared ``tasks`` packages."""
    if offers is not None and offers.documents:
        return {
            task_id: TaskProfile.parse(entry["contract"], f"task {task_id} of image {entry['image']}")
            for task_id, entry in offers.tasks().items()
        }
    return reader.task_profiles()


__all__ = ["model_manifests", "task_profiles"]

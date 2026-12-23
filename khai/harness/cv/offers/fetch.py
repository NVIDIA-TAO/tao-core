# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fill the describe store: ``khai-op describe --output`` in each configured image's container.

``fill`` is the one way the store gets a document the release did not ship (``Offers.configured``
reads only the store): for every configured image whose digest the store lacks, it asks the site to
run the describe Job in that image's container (``ExecutionSite.describe_image``) and stores the
document — after ``check_image`` accepts its contract versions (``offers.check``); a refused
document is not stored and fails the fill with ``image_contract_mismatch``. The site calls it
wherever the offers are needed and may be missing (``ExecutionSite.offers``,
``site/describes.py``): when the worker check opens the containers, before a Job is submitted,
and when planning reads the offers on a fresh install. An image whose Job leaves no readable
document stays undescribed (``Offers`` then fails ``undescribed_image``).
"""

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol

from khai.core.contracts.compute_projects import ProjectKey
from khai.harness.cv.offers.check import check_image, refuse_incompatible
from khai.harness.cv.offers.store import DescribeStore, digest_of


class _Site(Protocol):
    """What ``fill`` needs of the site (``ExecutionSite``): the configured images and a way to run
    ``khai-op describe`` in one of their containers."""

    execution: Any

    def describe_image(
        self, plan_project: ProjectKey, image_key: str
    ) -> Mapping[str, Any] | None: ...


def lacking(store: DescribeStore, images: Mapping[str, str]) -> list[str]:
    """The keys of ``images`` (image key -> pinned reference) whose digest ``store`` lacks."""
    return [key for key, image in images.items() if store.load(digest_of(image)) is None]


def fill(store: DescribeStore, site: _Site, plan_project: ProjectKey) -> list[str]:
    """Store the describe document of every configured image whose digest ``store`` lacks, by
    ``site.describe_image`` in that image's container, one Job per image concurrently (each Job
    runs in its own container); the image keys still without a document, in ``images`` order.
    A fetched document ``check_image`` refuses is not stored; any refusal fails the fill with
    ``image_contract_mismatch`` naming each refused image."""
    keys = lacking(store, site.execution.images)
    documents = _described(site, plan_project, keys)
    missing = []
    refused = []
    for key in keys:
        document = documents[key]
        if document is None:
            missing.append(key)
            continue
        check = check_image(document)
        if not check.ok:
            refused.append((key, check))
            continue
        store.save(digest_of(site.execution.images[key]), document)
    refuse_incompatible(refused)
    return missing


def _described(
    site: _Site, plan_project: ProjectKey, keys: list[str]
) -> dict[str, Mapping[str, Any] | None]:
    """``{key: document}`` for the image keys, the describe Jobs run at the same time; a Job's own
    failure raises as it does one at a time (the wait for the others still ends first)."""
    if len(keys) < 2:
        return {key: site.describe_image(plan_project, key) for key in keys}
    with ThreadPoolExecutor(max_workers=len(keys), thread_name_prefix="khai-describe") as pool:
        return dict(
            zip(keys, pool.map(lambda key: site.describe_image(plan_project, key), keys))
        )

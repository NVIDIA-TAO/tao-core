# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The containers a gear session leaves open while its run's decision is answered (``_WARM``).

A session resuming after an answered decision skips the worker's preflight check and the opening
of its plan Project's containers when what they found still holds (``warm``): the same worker
instance registered, within ``execution.warm_resume_seconds`` of the opening, the same configured
images, and every image's container still open on the worker (the latest generation of its
Project ready or running). Anything else takes the full path. ``remember`` is called once a
session's containers are open, ``forget`` when its plan's are released or its opening failed. The
kept Projects are in memory only: a restarted gateway always takes the full path.
"""

import logging
import threading
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from khai.core.contracts.compute_projects import ProjectState
from khai.harness.cv.site import placement, transfers

if TYPE_CHECKING:
    from khai.harness.cv.site.site import ExecutionSite

_LOG = logging.getLogger(__name__)

_READY = (ProjectState.READY, ProjectState.RUNNING)  # a container still open on the worker

# The containers each plan Project's opening left, by (plan_id, project_id).
_WARM: dict[tuple[str, str], "WarmProject"] = {}
_WARM_LOCK = threading.Lock()
_now = time.monotonic  # the clock, replaceable in tests


@dataclass(frozen=True)
class WarmProject:
    """A plan Project left open: its worker's identity (``worker_id``, ``instance_id``), when it
    opened (monotonic), the configured images it opened and the preflight report the session
    recorded."""

    worker_id: str
    instance_id: str
    opened_at: float
    images: tuple[str, ...]
    preflight: dict
    others: tuple[tuple[str, str], ...] = ()  # (worker id, instance id) of a site's other workers


def remember(
    plan_id: str,
    project_id: str,
    worker_id: str,
    instance_id: str,
    images: tuple[str, ...],
    preflight: dict,
    others: tuple[tuple[str, str], ...] = (),
) -> None:
    """Keep the plan Project as open for a resume after an answered decision (``warm``); ``others``:
    the instances of a site's other workers, each checked again too."""
    entry = WarmProject(worker_id, instance_id, _now(), images, preflight, others)
    with _WARM_LOCK:
        _WARM[(plan_id, project_id)] = entry


def forget(plan_id: str) -> None:
    """Drop every kept Project of ``plan_id``: its containers were released or its opening failed."""
    with _WARM_LOCK:
        for key in [key for key in _WARM if key[0] == plan_id]:
            del _WARM[key]


def warm(
    site: "ExecutionSite", plan_id: str, project_id: str, now: float | None = None
) -> WarmProject | None:
    """The plan Project still open for a resume after an answered decision, else None.

    Warm only while everything the preflight check and the opening found still holds: the same
    worker instance registered, at most ``execution.warm_resume_seconds`` since the opening (0:
    never warm), the same configured images and every image's latest-generation container still
    ready or running. Any failure to check means not warm.
    """
    entry = _WARM.get((plan_id, project_id))
    execution = getattr(site, "execution", None)
    compute = getattr(site, "compute", None)
    if entry is None or execution is None or compute is None:
        return None
    seconds = execution.warm_resume_seconds
    if seconds <= 0 or (now if now is not None else _now()) - entry.opened_at > seconds:
        return None
    if tuple(sorted(execution.images)) != entry.images:
        return None
    instances = ((entry.worker_id, entry.instance_id), *entry.others)
    workers = placement.all_workers(execution)
    try:
        for worker_id in workers:
            bound = site.on(worker_id) if len(workers) > 1 else site
            worker = transfers.registered_worker(bound)
            if (worker.worker_id, worker.instance_id) not in instances:
                return None
            ready = compute.call(
                lambda controller: _containers_ready(bound, controller, plan_id, project_id),
                transfers.CALL_SECONDS,
            )
            if not ready:
                return None
    except Exception:
        _LOG.debug("The warm resume of plan %s could not be confirmed; it runs cold", plan_id, exc_info=True)
        return None
    return entry


async def _containers_ready(
    site: "ExecutionSite", controller: object, plan_id: str, project_id: str
) -> bool:
    """Whether every image's container of the plan Project is still open on ``controller``: the
    latest generation of its Project exists and is ready or running (``open_project`` names each
    generation ``<project_id>.<image key>.<n>``)."""
    worker = getattr(site, "worker", None)
    plan_project = transfers.plan_project(controller, plan_id, project_id, worker)
    for image_key in placement.images_on(site.execution, worker):
        base = site.project(plan_project, image_key).key
        handle, number = None, 1
        while found := await controller.lookup_project(
            replace(base, project_id=f"{base.project_id}.{number}")
        ):
            handle, number = found, number + 1
        if handle is None:
            return False
        if (await controller.get_project(handle)).state not in _READY:
            return False
    return True

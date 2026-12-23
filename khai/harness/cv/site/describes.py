# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The describe Jobs that fill a site's describe store.

A configured image whose ``khai-op describe`` document the store lacks is asked for it by a Job in
that image's container (``image_document``), in a folder of its own beside the Job folders. A site
reads its offers in one place (``site_offers``): the fetch runs there, in a plan Project's
containers, and the offers are kept for the site once the store lacks no document. Planning, before
any plan exists, fetches in containers of its own that are closed after (``fetch_for_planning``).
"""

import json
import logging
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.compute_projects import ProjectKey, ProjectSpec
from khai.core.contracts.jobs import JobKey, JobSpec, ObjectTransfer
from khai.core.cv.container import ENTRYPOINT, OUTPUTS_DIR
from khai.core.errors import KhaiError
from khai.harness.cv.offers import DescribeStore, Offers, digest_of
from khai.harness.cv.offers.fetch import fill as fetch_describe
from khai.harness.cv.offers.fetch import lacking as lacking_describes
from khai.harness.cv.site import placement, transfers
from khai.harness.cv.site.sharing import decide
from khai.harness.logs import log_event

if TYPE_CHECKING:
    from khai.harness.cv.site.site import ExecutionSite

_LOGGER = logging.getLogger(__name__)
_DESCRIBE_THREADS = ThreadPoolExecutor(max_workers=1, thread_name_prefix="khai-describe-fetch")
# The one planning fetch a describe store has in flight, by its ``execution.root``: whoever is
# already fetching — a chat turn's own ``fetch_for_planning`` or the gateway's background
# ``start_fetch_for_planning`` — a second caller waits on it instead of running a second fetch.
_IN_FLIGHT: dict[str, "_InFlightFetch"] = {}
_IN_FLIGHT_LOCK = threading.Lock()
DESCRIBE_RUN = "describe"  # the run id of the describe Jobs that fill the describe store
# Planning reads the offers before any plan exists: its describe Jobs run in containers of this plan
# Project (``<DESCRIBE_PROJECT>.<image key>`` of plan ``DESCRIBE_PLAN``), closed once the Jobs ended.
DESCRIBE_PLAN = "describe"
DESCRIBE_PROJECT = "describe"
# <execution.root>/describe-jobs/<describe Job>: the describe Jobs' folders, beside the Job folders
# (``jobs/`` holds one folder per run Job and nothing else) and mounted beside the jobs root.
DESCRIBE_DIR = "describe-jobs"
DESCRIBE_JOB = "describe"  # describe-<image key>-<digest>: an image's describe Job, and its folder's name
DESCRIBE_FILE = "describe.json"  # <Job folder>/outputs/describe.json: ``khai-op describe --output``'s file
# A describe Job runs ``bash -c DESCRIBE_SCRIPT khai-describe <outputs dir> <file> <entrypoint>``: the
# outputs dir may not exist yet in the container (over S3 nothing creates it), then ``khai-op describe``
# writes the image's document there.
DESCRIBE_SCRIPT = 'mkdir -p "$1" && exec "$3" describe --output "$2"'


@dataclass(eq=False)
class _InFlightFetch:
    """One describe-store fetch a second caller waits on: its ``missing`` answer, or the error it
    raised (re-raised to the waiter — a caller of a failed fetch finds no in-flight one left and
    fetches again)."""

    done: threading.Event = field(default_factory=threading.Event)
    missing: list[str] | None = None
    error: BaseException | None = None


@dataclass(eq=False)
class KeptOffers:
    """The offers a site keeps, shared by its copies (``dataclasses.replace``): those it was given,
    else the describe store's once the store lacks no document of a configured image (None until
    then)."""

    offers: Offers | None = None


def site_offers(site: "ExecutionSite", plan_id: str | None = None, project_id: str | None = None) -> Offers:
    """The offers of ``site``'s configured images: the ones it keeps (``KeptOffers``), else built
    from the describe store under ``execution.root`` and kept once the store lacks no document.
    While one is lacking, each call builds them afresh, after fetching what is missing in the
    containers of the plan Project ``project_id`` when one is given (``_fetch``; without one,
    nothing is fetched)."""
    kept = site.kept
    if kept.offers is not None:
        return kept.offers
    if plan_id is not None:
        _fetch(site, plan_id, project_id)
    found = Offers.configured(site.execution)
    if not found.undescribed:
        kept.offers = found
    return found


def image_document(
    site: "ExecutionSite", plan_project: ProjectKey, image_key: str
) -> Mapping[str, Any] | None:
    """The describe document of ``execution.images[image_key]``, from a Job running
    ``khai-op describe --output`` in that image's container (its Project opened when needed);
    None when the Job left no readable document (why is logged). The Job's folder is one of
    ``describes``, never a Job folder (``jobs`` holds the run Jobs only), and is the image's,
    whichever plan Project asks; the document lands in its ``outputs/`` (over S3 the worker
    uploads it and the gateway downloads it back) and stays there: the controller runs the Job
    once per container, so asking again reads the same file."""
    project = site.project(plan_project, image_key)
    digest = digest_of(site.execution.images[image_key])
    name = f"{DESCRIBE_JOB}-{image_key}-{digest[:12]}"
    target = site.describes / name / OUTPUTS_DIR / DESCRIBE_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    files = site.files(site)
    job = _describe_job(site, project, name, files.returning(target))
    start = transfers.starting(site, project, job)
    reason = transfers.run_transfers_job(site, start, transfers.PROBE_SECONDS)
    if reason is None:
        files.fetch(target)
    document = _read_describe(target) if reason is None else None
    if document is None:
        log_event(
            _LOGGER,
            "gear.describe_failed",
            image=image_key,
            project_id=project.key.project_id,
            reason=reason or "no describe document",
        )
    return document


def _describe_job(
    site: "ExecutionSite", project: ProjectSpec, name: str, uploads: tuple[ObjectTransfer, ...]
) -> JobSpec:
    """The describe Job ``name`` of ``project``'s container: ``khai-op describe --output`` into the
    folder ``name`` of ``describes`` (``DESCRIBE_SCRIPT``), where a container sees the describe Jobs'
    folders (beside the jobs root); ``uploads``: what brings the document back after (nothing: the
    folder is shared). Its id carries its Project's, as a run Job's does: the controller keeps one
    Job per submission key, so each plan Project has its own."""
    out_dir = site.files(site).inside(transfers.roots_folder(site) / DESCRIBE_DIR) / name / OUTPUTS_DIR
    script = ("bash", "-c", DESCRIBE_SCRIPT, "khai-describe")
    argv = (*script, str(out_dir), str(out_dir / DESCRIBE_FILE), ENTRYPOINT)
    key = project.key
    job_name = f"{key.plan_id}.{key.project_id}.{name}"
    execution = ExecutionRef(
        plan_id=key.plan_id, project_id=key.project_id, run_id=DESCRIBE_RUN, job_id=job_name
    )
    return JobSpec(
        key=JobKey(scope=key.scope, target_id=key.target_id, execution=execution),
        submission_key=job_name,
        container=replace(project.container, argv=argv),
        post_transfers=uploads,
    )


def _fetch(site: "ExecutionSite", plan_id: str, project_id: str) -> list[str]:
    """Fill the describe store for the configured images it lacks (``offers.fetch.fill``), so
    ``image_for`` sees every image's offers: a describe Job in each such image's container of the
    plan Project ``project_id``, once this worker's way to the site's files is decided. The image
    keys still without a document. Every reader of the offers that may find them missing comes here
    through ``site_offers`` (the worker check in ``open``; ``submit``, ``status`` and ``cancel`` on a
    site the check never opened), and planning through ``fetch_for_planning``; a store that covers
    the images costs only its digest reads, and a site that keeps its offers reads no store."""
    if not _lacking(site):
        return []
    store, missing = DescribeStore(site.execution.root), []
    for worker_id in placement.all_workers(site.execution) if site.worker_id is None else (site.worker,):
        bound = site.on(worker_id)
        placed = placement.images_on(site.execution, bound.worker)
        if not lacking_describes(store, {key: site.execution.images[key] for key in placed}):
            continue
        worker = transfers.registered_worker(bound)
        decided = replace(bound, files=decide(bound, worker, plan_id, project_id))
        # an image is described on a worker it runs on: only those of this worker are asked here
        here = replace(decided, execution=replace(site.execution, images={key: site.execution.images[key] for key in placed}))

        async def plan_project(controller: Any, worker_id: str | None = bound.worker) -> ProjectKey:
            return transfers.plan_project(controller, plan_id, project_id, worker_id)

        missing += fetch_describe(store, here, site.compute.call(plan_project))
    return missing


def fetch_for_planning(site: "ExecutionSite") -> list[str]:
    """The fetch before any plan exists (planning reads the offers on a fresh install,
    where no worker check has filled the store): the describe Jobs run in containers of their own
    plan Project (``DESCRIBE_PLAN``), closed once the Jobs ended. The image keys still without a
    document; a store that covers the images opens and closes nothing. One fetch runs per store:
    a caller finding one in flight (``start_fetch_for_planning``'s background one at the gateway's
    start, or another reader's) waits for it instead of running a second one."""
    root = str(site.execution.root)
    with _IN_FLIGHT_LOCK:
        fetch = _IN_FLIGHT.get(root)
        if fetch is None:
            if not _lacking(site):
                return []
            fetch = _InFlightFetch()
            _IN_FLIGHT[root] = fetch
            owned = True
        else:
            owned = False
    if owned:
        _run_fetch(site, fetch, root)
    else:
        fetch.done.wait()
    if fetch.error is not None:
        raise fetch.error
    return fetch.missing or []


def start_fetch_for_planning(site: "ExecutionSite") -> bool:
    """Start the planning fetch in the background when the store lacks documents (the gateway's
    start does not wait for it); False when nothing is lacking or a fetch is already in flight —
    that one answers the callers that wait on it."""
    if not _lacking(site):
        return False
    root = str(site.execution.root)
    with _IN_FLIGHT_LOCK:
        if root in _IN_FLIGHT:
            return False
        fetch = _InFlightFetch()
        _IN_FLIGHT[root] = fetch
    _DESCRIBE_THREADS.submit(_run_fetch, site, fetch, root, log_errors=True)
    return True


def _run_fetch(
    site: "ExecutionSite", fetch: _InFlightFetch, root: str, log_errors: bool = False
) -> None:
    """Run the planning fetch ``fetch`` stands for (the synchronous caller itself, or the
    background thread), give it its answer or its error and free the store's in-flight slot."""
    try:
        fetch.missing = _fetch_for_planning(site)
    except BaseException as error:
        fetch.error = error
        if log_errors:
            _LOGGER.warning("the background describe fetch failed", exc_info=True)
    finally:
        fetch.done.set()
        with _IN_FLIGHT_LOCK:
            if _IN_FLIGHT.get(root) is fetch:
                del _IN_FLIGHT[root]


def _fetch_for_planning(site: "ExecutionSite") -> list[str]:
    if not _lacking(site):
        return []
    try:
        missing = _fetch(site, DESCRIBE_PLAN, DESCRIBE_PROJECT)
    finally:
        _close_containers(site)
    log_event(_LOGGER, "gear.describe_fetched", images=sorted(site.execution.images), missing=missing)
    return missing


def _lacking(site: "ExecutionSite") -> list[str]:
    """The configured image keys whose document the describe store lacks; none on a site that
    keeps its offers (those it was given, or a store that lacked none), which reads no store."""
    if site.kept.offers is not None:
        return []
    return lacking_describes(DescribeStore(site.execution.root), site.execution.images)


def _close_containers(site: "ExecutionSite") -> None:
    """Close the containers planning's describe Jobs ran in (``DESCRIBE_PLAN``); a failure to is
    logged, since what the fetch found, or why it failed, stands."""
    try:
        site.compute.call(lambda controller: controller.close_plan(DESCRIBE_PLAN))
    except KhaiError:
        _LOGGER.warning("could not close the describe containers", exc_info=True)


def _read_describe(path: Path) -> Mapping[str, Any] | None:
    """The ``khai-op describe`` document a describe Job wrote at ``path``; None when there is no
    readable one."""
    try:
        document = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return document if _is_describe(document) else None


def _is_describe(document: Any) -> bool:
    """Whether ``document`` (a Job's parsed output) is a ``khai-op describe`` document."""
    return (
        isinstance(document, Mapping)
        and isinstance(document.get("operations"), Mapping)
        and isinstance(document.get("capabilities"), Mapping)
    )

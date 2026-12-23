# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The worker's preflight check and its report.

Run each time a plan Project starts or resumes on a worker, before its containers open: each
image's registry login and the GPUs (the worker's ``check_readiness``), the free space of its disk
against ``execution.min_free_gb``, then how it gets the site's files (``sharing.check``, afresh).
A failed check raises ``worker_preflight_failed`` with the raw report.
"""

import grp
import logging
import pwd
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from khai.core.contracts.compute_projects import ProjectKey, ProjectSpec
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.contracts.workers import READINESS_GPU, READINESS_IMAGE
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import KhaiError, ProviderError
from khai.harness.cv.site import placement, workers
from khai.harness.cv.site.files import IDLE_ARGV, container
from khai.harness.cv.site.sharing import check, transfers_outcome, unshared_message
from khai.harness.cv.site.transfers import registered_worker
from khai.harness.logs import elapsed_ms, log_event

if TYPE_CHECKING:
    from khai.harness.cv.site.site import ExecutionSite

_LOGGER = logging.getLogger(__name__)
# The checks of a worker's preflight check (``ExecutionSite.preflight``), as its report names them: the worker
# answers at all, each image's registry login, the GPUs, the disk's free space, how it gets the files.
PREFLIGHT_WORKER, PREFLIGHT_IMAGE, PREFLIGHT_GPU = "worker", "image", "GPU"
PREFLIGHT_DISK, PREFLIGHT_FILES, PREFLIGHT_ACCESS = "disk", "files", "file_access"
PREFLIGHT_FAILED = ErrorCode.WORKER_PREFLIGHT_FAILED.value
# A step's Job its VLM endpoint still rate-limited after its retries (the gap analysis): its session
# fails with this code, and runs that step again once its plan is resumed.
RATE_LIMITED = ErrorCode.VLM_RATE_LIMITED.value
# A step's Job its worker's host killed (SIGKILL, exit code 137: most often out of host memory): its
# session fails with this code, and runs that step again once its plan is resumed.
JOB_KILLED = ErrorCode.JOB_KILLED.value
# A step's Job its worker stopped because the worker's accounting database was unavailable (most often
# a disk stall; the worker restarts): its session fails with this code, and runs that step again once
# its plan is resumed (by the plan scheduler, by itself).
WORKER_STOPPED = ErrorCode.WORKER_ACCOUNTING_UNAVAILABLE.value
# A step's error codes that fail its plan, resumable: the plan stops before any training ran and
# `plan-resume` continues it where it stopped.
PLAN_FAILING_CODES = frozenset(
    {
        PREFLIGHT_FAILED,
        ErrorCode.SITE_INPUT_UNREADABLE.value,
        ErrorCode.SITE_INPUT_INVALID.value,
        RATE_LIMITED,
        JOB_KILLED,
        WORKER_STOPPED,
    }
)
GIGABYTE = 1e9


def preflight_check(site: "ExecutionSite", plan_id: str, project_id: str) -> dict[str, Any]:
    """The worker's preflight check, run each time a gear session starts or resumes the plan
    Project ``project_id`` there, before its containers open. Every check runs again: nothing an
    earlier check found is trusted, since the worker machine can change. Returns what passed, as
    the session records it (the worker and its instance, when, the GB free on its disk, how it
    gets the site's files).

    The checks, as the report names them; the worker answers the first two (its
    ``check_readiness``, once per image):

    - ``image``, for each image of ``execution.images``: the worker's Docker holds it (no login
      needed), or can pull it with the registry login of the account the worker runs as. Only the
      user logs in, on the worker; KHAI never does;
    - ``GPU``: the NVIDIA driver and GPUs, and the NVIDIA Container Toolkit with Docker's nvidia
      runtime, so the containers get every GPU;
    - ``disk``: the disk of the worker's root folder has ``execution.min_free_gb`` GB free;
    - ``files``: the worker gets the site's files (``sharing.check``, afresh: the mount check,
      else the S3 transfers check), checked once the others passed (the transfers check runs a
      container of the default image).

    ``worker_preflight_failed`` when a check fails or the worker cannot be checked: its message
    is the raw report (each failed check's reason, what passed, what was not checked), its
    details each check's outcome.
    """
    started = time.monotonic()
    try:
        worker = registered_worker(site)
    except KhaiError as error:
        raise ProviderError(
            PREFLIGHT_FAILED,
            f"No worker could be checked for plan {plan_id}: {error.code}: {error.message}",
            {"plan_id": plan_id, "project_id": project_id, "worker": error.code},
        ) from None
    plan_project = ProjectKey(
        scope=worker.scope, target_id=worker.target_id, plan_id=plan_id, project_id=project_id
    )
    failed, passed, free_bytes = _readiness(site, worker, plan_project)
    min_free, skipped = site.execution.min_free_gb * GIGABYTE, []
    if free_bytes is None:  # the worker could not be asked
        skipped += [PREFLIGHT_GPU, PREFLIGHT_DISK]
    elif free_bytes < min_free:
        failed[PREFLIGHT_DISK] = (
            f"{free_bytes / GIGABYTE:.1f} GB free on the disk of the worker's root folder; a plan"
            f" needs at least {site.execution.min_free_gb:g} GB free there"
            " (gears.data.execution.min_free_gb). Free some space on the worker"
        )
    else:
        passed.append(
            f"{PREFLIGHT_DISK} ({free_bytes / GIGABYTE:.1f} GB free,"
            f" at least {site.execution.min_free_gb:g} GB needed)"
        )
    inaccessible = _file_access(site)
    if inaccessible is None:
        pass  # the Jobs' user names no uid this host knows: nothing checked
    elif inaccessible:
        failed[PREFLIGHT_ACCESS] = (
            f"the Jobs' user {site.execution.job_user()} cannot use these paths:"
            f" {'; '.join(inaccessible)}. Make them accessible to that uid:gid"
            " (or set gears.data.execution.container_user to a uid:gid that can)"
        )
    else:
        passed.append(PREFLIGHT_ACCESS)
    sharing = None
    if failed:
        skipped.append(PREFLIGHT_FILES)
    else:
        try:
            files, unshared, failure = check(site, worker, plan_id, project_id, fresh=True)
        except KhaiError as error:
            reason = f"{error.code}: {error.message}"
            failed[PREFLIGHT_FILES] = f"Worker {worker.worker_id} could not be checked: {reason}"
        else:
            sharing = files.mode if files is not None else ""
            if files is not None:
                passed.append(f"{PREFLIGHT_FILES} ({sharing})")
            else:
                outcome = transfers_outcome(site.execution.transfers_url, failure)
                failed[PREFLIGHT_FILES] = unshared_message(worker.worker_id, unshared, outcome)
    warnings = []
    configured, owner = site.execution.container_user, site.execution.owner_user
    if configured is not None and owner is not None and configured != owner:
        warnings.append(
            f"container_user_mismatch: the Jobs run as {configured}"
            f" (gears.data.execution.container_user) but the work root {site.execution.root}"
            f" belongs to {owner}; the folders the Jobs write may not be readable there"
        )
    log_event(
        _LOGGER,
        "gear.preflight",
        plan_id=plan_id,
        project_id=project_id,
        worker_id=worker.worker_id,
        failed=sorted(failed),
        free_bytes=free_bytes,
        sharing=sharing,
        warnings=warnings,
        duration_ms=elapsed_ms(started),
    )
    if failed:
        raise ProviderError(
            PREFLIGHT_FAILED,
            _report(worker.worker_id, plan_id, failed, passed, skipped),
            {
                "plan_id": plan_id,
                "project_id": project_id,
                "worker_id": worker.worker_id,
                "failed": dict(failed),
                "passed": passed,
                "not_checked": skipped,
                "free_bytes": free_bytes,
                "min_free_bytes": min_free,
            },
        )
    return {
        "worker_id": worker.worker_id,
        "instance_id": worker.instance_id,
        "checked_at": iso(time.time()),
        "free_gb": round(free_bytes / GIGABYTE, 1),
        "sharing": sharing,
        "warnings": warnings,
    }


def _file_access(site: "ExecutionSite") -> list[str] | None:
    """Every path the Jobs' effective ``uid:gid`` cannot use, with the missing permission:
    read on the stores' mount sources (the checkpoint and dataset roots a Job mounts) and write
    on the work root, computed from stat mode bits — root (uid 0) can always access. None when the
    user does not resolve to a uid:gid on this host (the check does not run)."""
    user = site.execution.job_user()
    uid_gid = _uid_gid(user) if user else None
    if uid_gid is None:
        return None
    uid, gid = uid_gid
    failures = []
    read_paths = [Path(mount.source) for mount in (site.paths.mounts if site.paths else ())]
    for path in read_paths:
        if not _can(path, uid, gid, "read"):
            failures.append(f"{path} (read)")
    root = site.execution.root  # the work root may not exist yet: check where its folders land
    while not root.exists() and root != root.parent:
        root = root.parent
    if not _can(root, uid, gid, "write"):
        failures.append(f"{site.execution.root} (write)")
    return failures


def _uid_gid(user: str) -> tuple[int, int] | None:
    """``user`` (``uid[:gid]`` or ``name[:group]``) as numbers, else None."""
    uid_s, _, gid_s = user.partition(":")
    try:
        uid, gid = int(uid_s), int(gid_s or uid_s)
    except ValueError:
        try:
            uid = pwd.getpwnam(uid_s).pw_uid
            gid = grp.getgrnam(gid_s).gr_gid if gid_s else pwd.getpwnam(uid_s).pw_gid
        except KeyError:
            return None
    return uid, gid


def _can(path: Path, uid: int, gid: int, need: str) -> bool:
    """``need`` ("read" or "write") on ``path`` for ``uid``/``gid`` from its mode bits."""
    if uid == 0:
        return True
    try:
        info = path.stat()
    except OSError:
        return False
    if info.st_uid == uid:
        bits = (info.st_mode >> 6) & 7
    elif info.st_gid == gid:
        bits = (info.st_mode >> 3) & 7
    else:
        bits = info.st_mode & 7
    required = 0b100 if need == "read" else 0b010
    if path.is_dir():  # a directory also needs search (x) for its entries to be used
        required |= 0b001
    return bits & required == required


def _readiness(
    site: "ExecutionSite", worker: WorkerRegistration, plan_project: ProjectKey
) -> tuple[dict[str, str], list[str], int | None]:
    """The worker's readiness check of each image's container (``check_readiness``): the failed
    checks with their reasons, the passed ones, and the bytes free on its disk (None when the worker
    could not be asked)."""
    failed: dict[str, str] = {}
    passed: list[str] = []
    gpu, free_bytes = None, None
    for image_key in sorted(placement.images_on(site.execution, site.worker)):
        image = site.execution.images[image_key]
        label = f"{PREFLIGHT_IMAGE} {image_key} ({image.rsplit('@', 1)[0]})"
        project = ProjectSpec(
            key=replace(plan_project, project_id=f"{plan_project.project_id}.{image_key}"),
            container=replace(container(site, image_key, IDLE_ARGV), mounts=(), data_dir_mount=None),
        )
        try:
            errors, free, gpus, gpu_probe_error, machine_id = site.compute.call(
                lambda controller: controller.plugins[worker.target_id].check_readiness(project)
            )
        except KhaiError as error:
            reason = f"{error.code}: {error.message}"
            failed[PREFLIGHT_WORKER] = f"Worker {worker.worker_id} could not be checked: {reason}"
            return failed, passed, None
        # the catalog's worker facts come from the readiness reports, not gears.data config
        workers.record_readiness(site.execution.root, worker, gpus, gpu_probe_error, machine_id)
        if READINESS_IMAGE in errors:
            failed[label] = errors[READINESS_IMAGE]
        else:
            passed.append(label)
        gpu = gpu or errors.get(READINESS_GPU)
        free_bytes = free if free_bytes is None else min(free_bytes, free)
    if gpu is not None:
        failed[PREFLIGHT_GPU] = (
            f"{gpu} (the containers need the NVIDIA driver, the NVIDIA Container Toolkit and Docker's"
            " nvidia runtime to use the GPUs)"
        )
    else:
        passed.append(PREFLIGHT_GPU)
    return failed, passed, free_bytes


def _report(
    worker_id: str, plan_id: str, failed: Mapping[str, str], passed: list[str], skipped: list[str]
) -> str:
    """The raw report of a failed preflight check: each failed check with its reason, then what passed
    and what was not checked."""
    count = "1 check" if len(failed) == 1 else f"{len(failed)} checks"
    lines = [
        f"Worker {worker_id} failed the preflight check, so plan {plan_id}'s gear cannot run there"
        f" ({count} failed):",
        *(f"- {check}: {reason}" for check, reason in failed.items()),
    ]
    if passed:
        lines.append(f"Passed: {'; '.join(passed)}.")
    if skipped:
        lines.append(f"Not checked until the checks above pass: {', '.join(skipped)}.")
    return "\n".join(lines)


def iso(seconds: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(seconds))

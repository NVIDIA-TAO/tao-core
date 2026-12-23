# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decide, once per worker instance, how a worker gets a site's files.

The mount check first: the gateway writes a new random token into each folder a container would
mount and the worker reads it back (``MountedFiles``). A worker that does not see every folder is
then checked for S3 transfers at ``execution.transfers_url`` (``transfers.check_transfers``, in a
probe container cancelled after: ``TransferredFiles``). What is decided is kept for the worker's
instance (``_SHARING_MODES``); a worker that gets the files by neither means is refused, and
checked again next time.
"""

import logging
import os
import secrets
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from khai.core.contracts.compute_projects import ProjectKey, ProjectSpec
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.contracts.workers import MOUNT_CHECK_FILE
from khai.core.cv.container import INPUTS_DIR
from khai.core.errors import KhaiError, ProviderError
from khai.harness.cv.site import placement, transfers
from khai.harness.cv.site.files import IDLE_ARGV, MountedFiles, SiteFiles, TransferredFiles, container
from khai.harness.logs import log_event

if TYPE_CHECKING:
    from khai.harness.cv.site.site import ExecutionSite

_LOGGER = logging.getLogger(__name__)
MOUNT_TOKEN_BYTES = 32  # a mount check token: 64 hex characters
MOUNT_TOKEN_MODE = 0o644  # used once and secret to no one: any account of the worker reads it
MOUNT_CHECK_UNWRITABLE = "mount_check_unwritable"  # the gateway cannot write the token there
MOUNT_TOKEN_MISMATCH = "mount_token_mismatch"  # the worker reads another token: another folder
PROBE_PROJECT = "transfers-probe"  # <project_id>.transfers-probe: the transfers check's container
UNSHARED_REASONS = {  # why a folder is not shared, by the worker's or the gateway's error code
    "mount_source_unavailable": "missing on the worker",
    "mount_source_not_allowed": "outside the worker's allowed mount roots",
    "unsafe_mount_source": "unsafe to mount",
    "mount_token_missing": "not shared (the worker sees another folder there)",
    "mount_token_mismatch": "not shared (the worker sees another folder there)",
    "mount_token_unreadable": "unreadable by the worker",
    "mount_check_unwritable": "the gateway cannot write its check file there",
}

# How each worker instance gets a site's files, by (worker id, instance id, mounts, transfers URL): a
# restarted worker registers with a new instance id and is checked again; a worker that gets them by no
# means is not kept. One check runs at a time: two would overwrite each other's tokens.
_SHARING_MODES: dict[tuple, type[SiteFiles]] = {}
_SHARING_LOCK = threading.Lock()


def kept_mode(site: "ExecutionSite", worker_id: str | None) -> str | None:
    """How ``worker_id`` was last decided to get the site's files (``SiteFiles.mode``), for any of
    its instances; None when it was not."""
    url = site.execution.transfers_url
    for (kept_worker, _instance, mounts, kept_url), files in reversed(list(_SHARING_MODES.items())):
        if kept_worker == worker_id and mounts == site.mounts and kept_url == url:
            return files.mode
    return None


def held_inputs(site: "ExecutionSite", worker_id: str | None) -> dict[str, int]:
    """What ``worker_id`` holds of the inputs every Job shares, sha256 -> size, for placement by
    locality: on a worker known to share the site's folders, every object the gateway holds here
    (nothing moves to it); else what the objects record says it holds there (its last instance:
    a delivery checks the instance again)."""
    cache = site.providers.artifacts
    if kept_mode(site, worker_id) == "mounts":
        return {
            path.name: path.stat().st_size
            for path in (cache.root.iterdir() if cache.root.is_dir() else ())
            if transfers._SHA256.fullmatch(path.name)
        }
    shared = transfers.object_url(site, transfers.roots_folder(site) / INPUTS_DIR) + "/"
    entry = transfers._objects(site)["workers"].get(worker_id) or {}
    held = {}
    for url, sha256 in (entry.get("held") or {}).items():
        if url.startswith(shared):
            remote, local = cache.remote(sha256), cache.root / sha256
            held[sha256] = remote["size"] if remote else (local.stat().st_size if local.is_file() else 0)
    return held


def home_image(site: "ExecutionSite") -> str:
    """The image a check of the site's worker runs in: the default image when it runs there, else
    the first that does (``placement.images_on``)."""
    on = placement.images_on(site.execution, site.worker)
    return site.execution.default_image if site.execution.default_image in on or not on else on[0]


def decide(
    site: "ExecutionSite", worker: WorkerRegistration, plan_id: str, project_id: str
) -> type[SiteFiles]:
    """How ``worker`` gets the site's files; ``worker_files_unshared`` when by no means this
    site runs (each folder's reason and the transfers check's outcome in the message)."""
    files, unshared, failure = check(site, worker, plan_id, project_id)
    if files is not None:
        return files
    outcome = transfers_outcome(site.execution.transfers_url, failure)
    raise ProviderError(
        "worker_files_unshared",
        unshared_message(worker.worker_id, unshared, outcome),
        {"worker_id": worker.worker_id, "unshared": unshared, "transfers": failure},
    )


def check(
    site: "ExecutionSite", worker: WorkerRegistration, plan_id: str, project_id: str, fresh: bool = False
) -> tuple[type[SiteFiles] | None, dict[str, str], str | None]:
    """How ``worker`` gets the site's files, the folders it does not see (each with its reason),
    and why the transfers check failed (None: it passed or did not run).

    ``MountedFiles`` when it sees every folder of ``mounts`` as the gateway does
    (``_unshared_mounts``); else ``TransferredFiles`` when it moves objects at
    ``execution.transfers_url`` (the transfers check in a container of the default image without
    mounts, cancelled after); else None. One check runs at a time; what is decided is kept for the
    worker's instance (``_SHARING_MODES``) for the Jobs that follow, None is checked again next
    time. ``fresh`` (the preflight check) checks again even when one is kept, and keeps what it
    finds.
    """
    url = site.execution.transfers_url
    kept = (worker.worker_id, worker.instance_id, site.mounts, url)
    if not fresh and kept in _SHARING_MODES:  # without the lock: another worker's check may run
        return _SHARING_MODES[kept], {}, None
    with _SHARING_LOCK:
        if not fresh and kept in _SHARING_MODES:
            return _SHARING_MODES[kept], {}, None
        for folder in (site.jobs, site.describes):  # the gateway's own, checked like the others
            folder.mkdir(parents=True, exist_ok=True)
        plan_project = ProjectKey(
            scope=worker.scope, target_id=worker.target_id, plan_id=plan_id, project_id=project_id
        )
        mounted = replace(site, files=MountedFiles)  # its containers mount the folders checked
        unshared = _unshared_mounts(site, mounted.project(plan_project, home_image(site)))
        files, failure = MountedFiles, None
        if unshared and url is None:
            files = None
        elif unshared:
            failure = _check_transfers_in_probe(mounted, plan_project, url)
            files = TransferredFiles if failure is None else None
        if files is not None:
            _SHARING_MODES[kept] = files
        else:
            _SHARING_MODES.pop(kept, None)  # a fresh check found no way: no Job uses an older one
    log_event(
        _LOGGER,
        "gear.file_sharing",
        worker_id=worker.worker_id,
        mode=files.mode if files is not None else "none",
        unshared=unshared,
        transfers=failure,
    )
    return files, unshared, failure


def _unshared_mounts(site: "ExecutionSite", project: ProjectSpec) -> dict[str, str]:
    """The folders ``project`` mounts that the worker does not see as the gateway does, each with
    the reason (an error code); empty when it sees every one.

    The gateway writes a new random token into each folder's ``MOUNT_CHECK_FILE``; the worker reads
    it back where its launch policy would mount the folder (the plugin's ``check_mounts``, which
    names only the Project). A peer that does not see the gateway's files cannot answer the token.
    """
    mounts = project.container.mounts
    tokens = {mount.source: _written_token(Path(mount.source)) for mount in mounts}
    unshared = {source: MOUNT_CHECK_UNWRITABLE for source, token in tokens.items() if token is None}
    written = tuple(mount for mount in mounts if tokens[mount.source] is not None)
    if written:
        checked = replace(project, container=replace(project.container, mounts=written))
        read, errors = site.compute.call(
            lambda controller: controller.plugins[project.key.target_id].check_mounts(checked)
        )
        unshared.update(errors)
        unshared.update(
            {source: MOUNT_TOKEN_MISMATCH for source, token in read.items() if token != tokens[source]}
        )
    return unshared


def _check_transfers_in_probe(site: "ExecutionSite", plan_project: ProjectKey, url: str) -> str | None:
    """``transfers.check_transfers`` in a container of the default image without mounts (the worker's own
    transfers need none), cancelled after."""
    probe = ProjectSpec(
        key=replace(plan_project, project_id=f"{plan_project.project_id}.{PROBE_PROJECT}"),
        container=replace(container(site, home_image(site), IDLE_ARGV), mounts=()),
    )
    try:
        return transfers.check_transfers(site, probe, url)
    finally:
        try:
            site.compute.call(lambda controller: controller.cancel_generations(probe.key))
        except KhaiError:  # the check's outcome stands; the worker's safeguards stop the container
            _LOGGER.warning("could not cancel the transfers check's container %s", probe.key.project_id)


def transfers_outcome(url: str | None, failure: str | None) -> str:
    """What the transfers check found, for a refusal: why S3 cannot stand in for the shared folders."""
    if url is None:
        return "no S3 location is configured for transfers (gears.data.execution.transfers_url)"
    return f"it cannot move objects at {url} ({failure})"


def unshared_message(worker_id: str, unshared: Mapping[str, str], transfers: str) -> str:
    """Why worker ``worker_id`` cannot run the site's Jobs: each folder's reason and the transfers'."""
    folders = "; ".join(
        f"{folder}: {UNSHARED_REASONS.get(code, code)}" for folder, code in sorted(unshared.items())
    )
    return f"Worker {worker_id} does not share the gear's folders with the gateway ({folders}); {transfers}"


def _written_token(folder: Path) -> str | None:
    """A new random token, written atomically to ``folder``'s ``MOUNT_CHECK_FILE``; None when the
    gateway cannot write it there."""
    token = secrets.token_hex(MOUNT_TOKEN_BYTES)
    try:
        descriptor, temporary = tempfile.mkstemp(prefix=".khai-mount-", dir=folder)
    except OSError:
        return None
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(token)
        os.chmod(temporary, MOUNT_TOKEN_MODE)
        os.replace(temporary, folder / MOUNT_CHECK_FILE)
    except OSError:
        Path(temporary).unlink(missing_ok=True)
        return None
    return token

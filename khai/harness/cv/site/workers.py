# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The registered workers' GPU facts, as the catalog states them.

Each worker's readiness check (``CHECK_READINESS``) reports its GPU inventory
(``nvidia-smi --query-gpu=index,name,memory.total``) beside its readiness errors. The site keeps the
last report of each registered worker in ``<execution.root>/workers.json`` (``record_readiness``, a
preflight and the catalog's refresh write it): the planning facts name each worker's GPU count and
model from it, not the site's ``gears.data`` config. A worker without a recorded report, or whose
reply carried no ``gpus`` (an older worker), reads as "GPU facts unknown" — never a configured guess.
"""

import json
import logging
import time
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from khai.core.contracts.compute_projects import ProjectSpec
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.contracts.workers import has_gpu_devices, has_gpu_type
from khai.core.cv.validation import atomic_json
from khai.harness.cv.site import placement
from khai.harness.cv.site.files import IDLE_ARGV, container
from khai.harness.cv.site.transfers import plan_project, worker_target

if TYPE_CHECKING:
    from khai.harness.cv.site.site import ExecutionSite

_LOGGER = logging.getLogger(__name__)
WORKERS_FILE = "workers.json"  # <execution.root>/workers.json
RECORD_VERSION = 1


def recorded(root: Path | None) -> dict[str, dict[str, Any]]:
    """Each worker's last readiness GPU facts: ``{worker_id: {instance_id, gpus, gpu_probe_error,
    checked_at}}``; ``gpus`` is the inventory list, ``None`` when the worker reported none (facts
    unknown, not zero). Empty without a record."""
    path = (root / WORKERS_FILE) if root is not None else None
    try:
        data = json.loads(path.read_text()) if path is not None and path.exists() else {}
    except (OSError, ValueError):
        return {}
    workers = data.get("workers")
    return workers if isinstance(workers, dict) else {}


def record_readiness(
    root: Path | None,
    worker: WorkerRegistration,
    gpus: Any,
    gpu_probe_error: str | None,
    machine_id: str | None = None,
) -> None:
    """Keep ``worker``'s last readiness GPU facts: its ``gpus`` inventory (or ``None`` when the
    reply carried none), its ``gpu_probe_error`` and its ``machine_id`` (the worker's machine as a
    digest, ``machine_identity`` — by which the gateway knows a worker on its own machine). A worker
    that reported no inventory at all keeps nothing — the reply did not say, not "no GPUs"."""
    if root is None or gpus is None:
        return
    path = root / WORKERS_FILE
    data = {"version": RECORD_VERSION, "workers": recorded(root)}
    data["workers"][worker.worker_id] = {
        "instance_id": worker.instance_id,
        "gpus": list(gpus),
        "gpu_probe_error": gpu_probe_error,
        "machine_id": machine_id,
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, data)


def worker_facts(root: Path | None) -> dict[str, Any]:
    """The catalog's execution facts from the recorded workers: ``workers`` (each ``{id, gpus,
    gpu_model, inventory, machine_id}`` — ``gpus`` the reported count and ``inventory`` the GPU
    records themselves, ``None`` when the worker's report is unknown), ``max_gpus_per_instance`` (the
    largest reported count, ``None`` when nothing reports) and ``note`` naming what is unknown."""
    workers = []
    for worker_id, entry in sorted(recorded(root).items()):
        gpus = entry.get("gpus")
        if gpus is not None and not gpus and entry.get("gpu_probe_error"):
            gpus = None  # the probe failed: facts unknown, not "zero GPUs"
        workers.append(
            {
                "id": worker_id,
                "gpus": len(gpus) if gpus is not None else None,
                "gpu_model": gpus[0].get("model") if gpus else None,
                "inventory": gpus,
                "machine_id": entry.get("machine_id"),
            }
        )
    counts = [worker["gpus"] for worker in workers if worker["gpus"] is not None]
    note = None
    if not workers:
        note = "no worker registered" if not recorded(root) else "worker GPU facts unknown"
    elif not counts:
        note = "worker GPU facts unknown"
    return {
        "workers": workers,
        "max_gpus_per_instance": max(counts) if counts else None,
        "note": note,
    }


def eligible(
    root: Path | None,
    worker_ids: Iterable[str | None],
    gpu_type: str | None = None,
    gpu_devices: Iterable[int] | None = None,
) -> tuple[str | None, ...]:
    """The ids of ``worker_ids`` whose recorded inventory does not rule them out for a plan: a GPU
    of ``gpu_type`` when one is named, and (with ``gpu_devices``, the plan's) a GPU of the type at
    each index. A worker whose facts are unknown — no recorded report, or its reply carried no
    ``gpus`` — stays (unknown is not absent); a recorded empty inventory, or one without a match,
    disqualifies it. All of them when nothing rules any out, so a stale record never strands a Job."""
    if not (gpu_type or gpu_devices):
        return tuple(worker_ids)
    facts = recorded(root)
    devices = tuple(gpu_devices or ())

    def runs(worker_id: str | None) -> bool:
        gpus = (facts.get(worker_id or "") or {}).get("gpus")
        if gpus is None:
            return True
        if gpu_type is not None and not has_gpu_type(gpus, gpu_type):
            return False
        return not devices or has_gpu_devices(gpus, devices, gpu_type)

    kept = tuple(worker_id for worker_id in worker_ids if runs(worker_id))
    return kept or tuple(worker_ids)


def refresh(site: "ExecutionSite") -> dict[str, Any]:
    """Ask the site's registered worker for its GPU facts once (one ``CHECK_READINESS`` of the first
    image's container — the inventory is the worker's, not the image's) and keep what it reports.
    Best effort: a worker that cannot be asked or reports nothing leaves the record as it was;
    returns ``worker_facts`` either way."""
    try:
        worker = _registered_now(site)
        image_key = next(iter(placement.images_on(site.execution, site.worker)), None)
        if image_key is not None:
            def probe(controller: Any) -> Any:
                key = plan_project(
                    controller, "worker-facts", "worker-facts", worker.worker_id
                )
                project = ProjectSpec(
                    key=key,
                    container=replace(
                        container(site, image_key, IDLE_ARGV), mounts=(), data_dir_mount=None
                    ),
                )
                return controller.plugins[key.target_id].check_readiness(project)

            _, _, gpus, gpu_probe_error, machine_id = site.compute.call(probe)
            record_readiness(site.execution.root, worker, gpus, gpu_probe_error, machine_id)
    except Exception as error:  # best effort: catalog facts never fail an action
        _LOGGER.warning(
            "site.worker_facts_failed worker=%s %s: %s",
            getattr(site, "worker", None),
            getattr(error, "code", type(error).__name__),
            str(error) or type(error).__name__,
        )
    return worker_facts(site.execution.root if site.execution is not None else None)


def _registered_now(site: "ExecutionSite") -> WorkerRegistration:
    """The site's worker if it is connected now (``registered_worker`` without the wait: catalog
    facts report an unregistered worker instead of stalling a chat on its arrival)."""

    async def registration(controller: Any) -> WorkerRegistration:
        plugin = controller.plugins[worker_target(controller, getattr(site, "worker", None))]
        return await plugin.listener.wait_for_worker(plugin.worker_id, timeout_seconds=1)

    return site.compute.call(registration)

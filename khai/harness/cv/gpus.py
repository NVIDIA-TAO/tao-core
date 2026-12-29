# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The GPUs that a request asks for, and what the workers have of them.

A request may say which type of GPU it wants (``gpu_type``), how many (``gpu_count``) or exactly which ones,
by their indexes on the worker (``gpu_devices``). What it leaves open follows from the workers that are
connected. ``workers`` are always these, in the order in which they have registered. ``outdated`` are the
workers that the gateway cannot use until a person upgrades them. No choice ever takes one of them, and people
are told.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from khai.core.contracts.worker_channels import (
    OutdatedWorker,
    WorkerRegistration,
    gpu_indexes,
    gpu_types,
    has_gpu_count,
    has_gpu_devices,
    has_gpu_type,
)
from khai.core.errors import ConflictError, KhaiError, ProviderError, ValidationError

NO_WORKER, TYPE_GONE = "no_gpu_worker", "gpu_type_unavailable"
COUNT_GONE, DEVICES_GONE = "gpu_count_unavailable", "gpu_devices_unavailable"
WORKER_OUTDATED = "worker_outdated"  # the code of a warning


def with_gpu_type(
    task: dict[str, Any], workers: Sequence[WorkerRegistration], outdated: Sequence[OutdatedWorker] = ()
) -> list[str]:
    """Check the task's GPU type against ``workers``, or give it one: the GPU of the first of them that lists
    one, which the returned ``defaults_applied`` line names. ``gpu_type_unavailable`` for a type that no
    worker has (``gpu_matches``), its details listing each GPU type they have and where (``available``);
    ``no_gpu_worker`` when no worker lists a GPU. A task that names its GPUs (``gpu_devices``, host indexes)
    needs a worker with a GPU of the type at each; without a type it gets the type of its first GPU there;
    ``gpu_devices_unavailable`` otherwise. One that says how many it wants (``gpu_count``) needs a worker with
    that many of one type; ``gpu_count_unavailable`` otherwise. Each refusal also names the ``outdated``
    workers, in its text and its details: one of them may have what is missing."""
    try:
        return _with_gpu_type(task, workers)
    except (ConflictError, ValidationError) as error:
        if not outdated:
            raise
        text = ". ".join((error.info.message, *map(_outdated_text, outdated)))
        details = {**error.info.details, "outdated_workers": [outdated_row(one) for one in outdated]}
        raise type(error)(error.code, text, details) from None


def _with_gpu_type(task: dict[str, Any], workers: Sequence[WorkerRegistration]) -> list[str]:
    listing = [worker for worker in workers if worker.gpus]
    if not listing:
        unlisted = {worker.worker_id: worker.gpu_error for worker in workers}
        raise ConflictError(
            NO_WORKER,
            "No worker registered with the gateway lists a GPU, so the plan's GPU type cannot be"
            + (" checked" if task.get("gpu_type") else " chosen")
            + (f" (registered without one: {', '.join(sorted(unlisted))})" if unlisted else "")
            + ". Start a worker with a GPU, then ask again",
            {"gpu_type": task.get("gpu_type"), "workers": unlisted},
        )
    wanted, devices, count = task.get("gpu_type"), task.get("gpu_devices"), task.get("gpu_count")
    if wanted is None and devices:
        return _with_devices_type(task, listing, devices)
    if wanted is None and count:
        return _with_count_type(task, listing, count)
    if wanted is None:
        first = listing[0]
        task["gpu_type"] = gpu_types(first)[0]
        return [
            f"gpu_type: {task['gpu_type']} (worker {first.worker_id}'s: the first worker registered"
            " with the gateway that lists its GPUs)"
        ]
    if not any(has_gpu_type(worker, wanted) for worker in listing):
        available = _available_gpus(listing)
        raise ValidationError(
            TYPE_GONE,
            f"No worker registered with the gateway has {wanted} GPUs; the GPUs registered now: "
            + "; ".join(f"{item['gpu_type']} ({', '.join(item['workers'])})" for item in available),
            {"gpu_type": wanted, "available": available},
        )
    if devices and not any(has_gpu_devices(worker, devices, wanted) for worker in listing):
        _refuse_devices(devices, wanted, listing)
    if count and not any(has_gpu_count(worker, count, wanted) for worker in listing):
        _refuse_count(count, wanted, listing)
    return []


def _with_count_type(task: dict[str, Any], listing: Sequence[WorkerRegistration], count: int) -> list[str]:
    """Give a task that asks for ``gpu_count`` GPUs but names no GPU type the type of the first GPU type, in
    index order, of which the first worker with at least that many has them; ``gpu_count_unavailable`` when no
    worker has that many GPUs of one type."""
    for worker in listing:
        for name in gpu_types(worker):
            if len(gpu_indexes(worker, name)) >= count:
                task["gpu_type"] = name
                return [
                    f"gpu_type: {name} (worker {worker.worker_id}'s: the first worker registered"
                    f" with {count} GPUs of one type)"
                ]
    _refuse_count(count, None, listing)
    return []


def _with_devices_type(
    task: dict[str, Any], listing: Sequence[WorkerRegistration], devices: Sequence[int]
) -> list[str]:
    """Give a task that names its GPUs (``gpu_devices``) but no GPU type the type of its first GPU on the
    first worker with a GPU at each of its indexes, all of that type; ``gpu_devices_unavailable`` when no
    worker has them."""
    for worker in listing:
        named = {gpu.index: gpu.name for gpu in worker.gpus}
        if devices[0] in named and has_gpu_devices(worker, devices, named[devices[0]]):
            task["gpu_type"] = named[devices[0]]
            return [
                f"gpu_type: {task['gpu_type']} (the type of GPUs {_indexes(devices)} on worker"
                f" {worker.worker_id}, the first worker registered with them)"
            ]
    _refuse_devices(devices, None, listing)
    return []


def gpu_field(error: KhaiError) -> str:
    """The field of a request that a refusal of ``with_gpu_type`` is about."""
    return "gpu_devices" if error.code == DEVICES_GONE else "gpu_type"


def gpu_count(task: Mapping[str, Any], workers: Sequence[WorkerRegistration]) -> dict[str, Any]:
    """How many GPUs a plan gets, which its GPU-hour budget counts, and why: ``count`` and ``basis``. As many
    as the task says (``gpu_count``) or names (``gpu_devices``), else those of the first worker with a GPU of
    its type there (``gpus_of_first_worker``, with the ``worker``): each step gets that many, whatever worker
    it runs on. The count is None when no worker is known (``every_gpu_of_worker``)."""
    if task.get("gpu_count"):
        return {"count": task["gpu_count"], "basis": "gpu_count"}
    if task.get("gpu_devices"):
        return {"count": len(task["gpu_devices"]), "basis": "gpu_devices"}
    wanted = task.get("gpu_type")
    first = next(
        (worker for worker in workers if worker.gpus and (not wanted or has_gpu_type(worker, wanted))), None
    )
    if first is None:
        return {"count": None, "basis": "every_gpu_of_worker"}
    count = len(gpu_indexes(first, wanted))
    return {"count": count, "basis": "gpus_of_first_worker", "worker": first.worker_id}


def gpu_summary(
    task: Mapping[str, Any], workers: Sequence[WorkerRegistration], counted: Mapping[str, Any]
) -> dict[str, Any]:
    """What a proposal shows of its GPUs: their type and the workers that have them; with ``gpu_devices``, the
    indexes (``devices``), and only the workers with a GPU at each. ``counted``: what ``gpu_count`` says of
    their number (``count``, ``count_basis``)."""
    wanted, devices = task.get("gpu_type"), task.get("gpu_devices")
    return {
        "type": wanted,
        "workers": [worker.worker_id for worker in workers if wanted and has_gpus(worker, task)],
        **({"devices": list(devices)} if devices else {}),
        "count": counted["count"],
        "count_basis": counted["basis"],
    }


def has_gpus(worker: WorkerRegistration, task: Mapping[str, Any]) -> bool:
    """Whether ``worker`` has a GPU of the task's type and, with them, its ``gpu_devices`` of the type
    and at least ``gpu_count`` GPUs of the type."""
    wanted, devices, count = task.get("gpu_type"), task.get("gpu_devices"), task.get("gpu_count")
    return (
        has_gpu_type(worker, wanted)
        and (not devices or has_gpu_devices(worker, devices, wanted))
        and (not count or has_gpu_count(worker, count, wanted))
    )


def worker_with(task: Mapping[str, Any], workers: Sequence[WorkerRegistration]) -> str:
    """The worker that has the GPUs that the user has named (``gpu_devices``): an index means nothing on
    another one. ``ProviderError`` when none has them now."""
    wanted, kind = task["gpu_devices"], task.get("gpu_type")
    for worker in workers:
        if has_gpu_devices(worker, wanted, kind):
            return worker.worker_id
    raise ProviderError(
        "worker_not_ready",
        f"no connected worker has the GPUs {_indexes(wanted)} of the plan",
        {"gpu_devices": list(wanted), "gpu_type": kind},
    )


def worker_row(worker: WorkerRegistration) -> dict[str, Any]:
    """A worker as the catalog lists it: its id and GPUs (or why it lists none)."""
    return {
        "worker_id": worker.worker_id,
        "gpus": _gpu_rows(worker),
        **({"gpu_error": worker.gpu_error} if worker.gpu_error else {}),
    }


def outdated_row(worker: OutdatedWorker) -> dict[str, Any]:
    """An outdated worker as the catalog lists it: its id and GPUs, the version that it has (None: it is from
    before there were versions), what is wrong with it and what a person has to do."""
    return {
        "worker_id": worker.worker_id,
        "gpus": _gpu_rows(worker),
        "service_version": worker.service_version,
        "problem": worker.problem,
        "advice": worker.advice,
    }


def outdated_warnings(workers: Sequence[OutdatedWorker]) -> list[dict[str, Any]]:
    """What the user is told before they approve a plan: one warning (``code``, ``message``, ``details``) for
    each worker that KHAI cannot use because of its version."""
    return [
        {"code": WORKER_OUTDATED, "message": f"{_outdated_text(worker)}.", "details": outdated_row(worker)}
        for worker in workers
    ]


def _outdated_text(worker: OutdatedWorker) -> str:
    having = f" with {gpu_names(worker)}" if worker.gpus else ""
    return f"The worker {worker.worker_id}{having} {worker.problem}. KHAI cannot use it. {worker.advice}"


def gpu_names(worker: WorkerRegistration | OutdatedWorker) -> str:
    """The worker's GPUs as ``<count> x <name>`` for each name, in index order."""
    return ", ".join(f"{len(gpu_indexes(worker, name))} x {name}" for name in gpu_types(worker))


def _gpu_rows(worker: WorkerRegistration | OutdatedWorker) -> list[dict[str, Any]]:
    return [_gpu_row(gpu) for gpu in sorted(worker.gpus, key=lambda gpu: gpu.index)]


def _gpu_row(gpu: Any) -> dict[str, Any]:
    """A GPU as the catalog and the refusals show it: its index, name and memory (GiB; ``shared_memory``:
    the system's, which the CPU shares)."""
    memory = None if gpu.memory_mib is None else round(gpu.memory_mib / 1024, 1)
    return {"index": gpu.index, "name": gpu.name, "memory_gib": memory, "shared_memory": gpu.shared_memory}


def _available_gpus(workers: Sequence[WorkerRegistration]) -> list[dict[str, Any]]:
    """Each GPU type the workers have, in the order they registered: its name, memory, and each worker
    with it and how many of those GPUs it has (``workers``, ``gpu_count``)."""
    found: dict[str, dict[str, Any]] = {}
    for worker in workers:
        for row in _gpu_rows(worker):
            item = found.setdefault(
                row["name"],
                {
                    "gpu_type": row["name"],
                    "memory_gib": row["memory_gib"],
                    "shared_memory": row["shared_memory"],
                    "workers": [],
                    "gpu_count": {},
                },
            )
            if worker.worker_id not in item["workers"]:
                item["workers"].append(worker.worker_id)
            item["gpu_count"][worker.worker_id] = item["gpu_count"].get(worker.worker_id, 0) + 1
    return list(found.values())


def _indexes(devices: Sequence[int]) -> str:
    return ", ".join(str(index) for index in devices)


def _refuse_count(count: int, gpu_type: str | None, workers: Sequence[WorkerRegistration]) -> None:
    """``gpu_count_unavailable``: no worker has ``count`` GPUs (of ``gpu_type`` when given) on one instance;
    its message and details give the most one has (``max_gpus_per_instance``) and each worker's GPUs
    (``available``)."""
    of_type = f" {gpu_type}" if gpu_type else ""
    most = max(
        (
            len(gpu_indexes(worker, gpu_type if gpu_type else name))
            for worker in workers
            for name in gpu_types(worker)
        ),
        default=0,
    )
    raise ValidationError(
        COUNT_GONE,
        f"No worker registered with the gateway has {count}{of_type} GPUs: a plan runs on one instance,"
        f" which has at most {most}{of_type} GPUs per instance now; the GPUs registered now: "
        + "; ".join(f"{worker.worker_id}: {gpu_names(worker)}" for worker in workers),
        {
            "gpu_count": count,
            "gpu_type": gpu_type,
            "max_gpus_per_instance": most,
            "available": {worker.worker_id: _gpu_rows(worker) for worker in workers},
        },
    )


def _refuse_devices(
    devices: Sequence[int], gpu_type: str | None, workers: Sequence[WorkerRegistration]
) -> None:
    """``gpu_devices_unavailable``: no worker has a GPU at each of ``devices`` (each of ``gpu_type`` when
    given); its details list each worker's GPUs by index (``available``)."""
    of_type = f" {gpu_type}" if gpu_type else ""
    available = {worker.worker_id: _gpu_rows(worker) for worker in workers}
    raise ValidationError(
        DEVICES_GONE,
        f"No worker registered with the gateway has{of_type} GPUs at indexes {_indexes(devices)}; the GPUs"
        " registered now: "
        + "; ".join(
            f"{worker_id}: " + ", ".join(f"{gpu['index']} {gpu['name']}" for gpu in gpus)
            for worker_id, gpus in available.items()
        ),
        {"gpu_devices": list(devices), "gpu_type": gpu_type, "available": available},
    )


__all__ = [
    "COUNT_GONE",
    "DEVICES_GONE",
    "NO_WORKER",
    "TYPE_GONE",
    "WORKER_OUTDATED",
    "gpu_count",
    "gpu_field",
    "gpu_names",
    "gpu_summary",
    "has_gpus",
    "outdated_row",
    "outdated_warnings",
    "with_gpu_type",
    "worker_row",
    "worker_with",
]

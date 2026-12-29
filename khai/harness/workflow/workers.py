# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which worker runs a step, and on which GPUs.

A worker is chosen for each step, not for a plan. The choice looks at these things in this order: the worker
the plan names, sandboxes if the step needs one for the scripts of its agent, the GPU type and enough free
GPUs, where the files of the step are, and the least work. When the user has said how many GPUs a plan may
use, steps that could run side by side wait for each other.

GPUs are booked: the choice writes them into the engine's database before anything starts, one row for each
GPU, so two steps never get the same one, whichever plans they belong to. The worker checks again before it
opens the container, because a program from outside KHAI may use the GPU.
"""

import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from khai.core.contracts.worker_channels import OutdatedWorker, WorkerRegistration, gpu_indexes
from khai.core.workflow.cards import GPU_SANDBOX
from khai.core.workflow.files import LockedStep
from khai.harness.workflow.store import StepKey, WorkflowStore

REMEMBER_SECONDS = 3600.0


class Fleet(Protocol):
    """The workers that are registered with the gateway."""

    def workers(self) -> Sequence[WorkerRegistration]:
        """The workers connected now, in the order they registered."""
        ...

    def outdated_workers(self) -> Sequence[OutdatedWorker]:
        """The workers that the gateway refused, because they have another version of the worker service."""
        ...


@dataclass(frozen=True)
class Placement:
    """Where a try runs: a worker, and the host indexes of the GPUs booked for it."""

    worker_id: str
    gpus: tuple[int, ...] = ()


@dataclass(frozen=True)
class NoPlace:
    """No worker can take the step now. ``waiting_for``: what it waits for, in words for the user."""

    waiting_for: str


@dataclass(frozen=True)
class _PassedOver:
    """A worker that is not asked again before ``until``, and what the step waits for there."""

    until: float
    waiting_for: str


class Placer:
    """Chooses workers and books GPUs in ``store``, for every run of the gateway."""

    def __init__(
        self, store: WorkflowStore, fleet: Fleet, *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.store, self.fleet, self.clock = store, fleet, clock
        self._avoided: dict[tuple[str, str], _PassedOver] = {}  # (step of a run, worker) -> until when

    def place(
        self, key: StepKey, step: LockedStep, near: Sequence[str] = (), most: int | None = None
    ) -> Placement | NoPlace:
        """A worker for the try ``key``, with its GPUs booked. ``near``: the workers that already have files
        of the step, the best first. ``most``: how many GPUs all steps of the run may have at the same time;
        a step that runs alone gets what its card says."""
        wanted = step.requirements
        connected = list(self.fleet.workers())
        fitting = [worker for worker in connected if _fits(worker, wanted)]
        if not fitting:
            return NoPlace(_missing(wanted, connected, self.fleet.outdated_workers()))
        booked, busy = self.store.booked(), self.store.busy_workers()
        own = sum(held.run_id == key.run_id for gpus in booked.values() for held in gpus.values())
        if most is not None and step.gpus and own and own + step.gpus > most:
            count = f"{most} GPU{'' if most == 1 else 's'}"
            return NoPlace(f"another step of the plan to end (it may use {count} at the same time)")
        order = {worker.worker_id: number for number, worker in enumerate(connected)}
        now, place = self.clock(), _place_key(key)

        def rank(worker: WorkerRegistration) -> tuple[bool, int, int, int]:
            name = worker.worker_id
            could_not = (place, name) in self._avoided  # after the pause it comes last, not never
            return (
                could_not,
                near.index(name) if name in near else len(near),
                busy.get(name, 0),
                order[name],
            )

        waiting_for = None
        for worker in sorted(fitting, key=rank):
            free = _free_gpus(worker, wanted, booked.get(worker.worker_id, {}))
            if len(free) < step.gpus:
                continue
            passed_over = self._avoided.get((place, worker.worker_id))
            if passed_over is not None and passed_over.until > now:
                waiting_for = waiting_for or passed_over.waiting_for
                continue
            gpus = free[: step.gpus]
            if self.store.book(key, worker.worker_id, gpus):
                return Placement(worker.worker_id, gpus)
        return NoPlace(waiting_for or _busy(wanted, step.gpus))

    def release(self, key: StepKey) -> None:
        """Free the GPUs of a try that has ended."""
        self.store.release(key)

    def avoid(self, key: StepKey, worker_id: str, seconds: float, waiting_for: str) -> None:
        """Pass over a worker for this step for ``seconds``: it was lost, or it could not take the step.
        ``waiting_for``: what the step waits for when no other worker is free. After that the step takes any
        other worker first, for ``REMEMBER_SECONDS``."""
        now = self.clock()
        kept = {place: one for place, one in self._avoided.items() if one.until + REMEMBER_SECONDS > now}
        self._avoided = {**kept, (_place_key(key), worker_id): _PassedOver(now + seconds, waiting_for)}

    def connected(self, worker_id: str) -> bool:
        """Whether the worker is registered now."""
        return any(worker.worker_id == worker_id for worker in self.fleet.workers())


def _place_key(key: StepKey) -> str:
    return f"{key.run_id}/{key.step}/{key.round}"


def _fits(worker: WorkerRegistration, wanted: Mapping[str, Any]) -> bool:
    """Whether the worker could run the step if nothing else ran on it."""
    if wanted.get("worker") and worker.worker_id != wanted["worker"]:
        return False
    if runs_scripts(wanted) and worker.sandbox_error is not None:
        return False
    # A step without GPUs can also want a worker of a kind: the program for a Jetson that packs its files
    least = 1 if wanted.get("gpu_type") else 0
    return len(_usable(worker, wanted)) >= max(wanted["gpu"], least)


def runs_scripts(wanted: Mapping[str, Any]) -> bool:
    """Whether a step with these requirements needs a sandbox on its worker, for the scripts of its agent."""
    return wanted.get("sandbox") == GPU_SANDBOX


def without_sandboxes(workers: Iterable[WorkerRegistration]) -> str:
    """Why each of these workers cannot run the scripts of agents, in words; empty when all of them can."""
    return "; ".join(f"{one.worker_id}: {one.sandbox_error}" for one in workers if one.sandbox_error)


def _usable(worker: WorkerRegistration | OutdatedWorker, wanted: Mapping[str, Any]) -> tuple[int, ...]:
    """The worker's GPUs of the right type, only the plan's own ones when it names them."""
    indexes = gpu_indexes(worker, wanted.get("gpu_type"))
    named = wanted.get("gpu_devices")
    return indexes if named is None else tuple(index for index in indexes if index in named)


def _free_gpus(
    worker: WorkerRegistration, wanted: Mapping[str, Any], booked: Iterable[int]
) -> tuple[int, ...]:
    taken = set(booked)
    return tuple(index for index in _usable(worker, wanted) if index not in taken)


def no_worker(
    wanted: Mapping[str, Any],
    connected: Sequence[WorkerRegistration],
    outdated: Sequence[OutdatedWorker] = (),
) -> str | None:
    """What a step with these requirements would wait for, because no connected worker offers it. None: one
    does. ``outdated``: the workers that the gateway cannot use; the text names those that would fit."""
    return (
        None if any(_fits(worker, wanted) for worker in connected) else _missing(wanted, connected, outdated)
    )


def _missing(
    wanted: Mapping[str, Any],
    connected: Sequence[WorkerRegistration],
    outdated: Sequence[OutdatedWorker] = (),
) -> str:
    """What no connected worker offers, and which outdated worker would after an upgrade."""
    text = _not_offered(wanted, connected)
    fitting = [
        f"the worker {one.worker_id} {one.problem}. {one.advice}"
        for one in outdated
        if (not wanted.get("worker") or one.worker_id == wanted["worker"])
        and len(_usable(one, wanted)) >= max(wanted["gpu"], 1 if wanted.get("gpu_type") else 0)
    ]
    return "; ".join([text, *fitting])


def _not_offered(wanted: Mapping[str, Any], connected: Sequence[WorkerRegistration]) -> str:
    if not connected:
        return "a worker (none is connected)"
    if wanted.get("worker") and all(worker.worker_id != wanted["worker"] for worker in connected):
        return f"the worker {wanted['worker']} (it is not connected)"
    if runs_scripts(wanted):
        able = [worker for worker in connected if _fits(worker, {**wanted, "sandbox": None})]
        if able:
            return f"a worker that can run the scripts of its agent ({without_sandboxes(able)})"
    return f"a worker with {_gpus(wanted, max(wanted['gpu'], 1))} ({_who_has_not(wanted)})"


def _who_has_not(wanted: Mapping[str, Any]) -> str:
    named = wanted.get("worker")
    return f"the worker {named} does not have that" if named else "none of the connected workers has that"


def _busy(wanted: Mapping[str, Any], gpus: int) -> str:
    if gpus == 0:
        return "a worker that can take one more step"
    where = f" on the worker {wanted['worker']}" if wanted.get("worker") else ""
    return f"{_gpus(wanted, gpus, free=True)}{where}"


def _gpus(wanted: Mapping[str, Any], count: int, *, free: bool = False) -> str:
    """``count`` GPUs as the plan asks for them: ``a free A100 GPU``, ``2 GPUs``, ``1 of the GPUs 0, 1``."""
    kind = f" {wanted['gpu_type']}" if wanted.get("gpu_type") else ""
    named = wanted.get("gpu_devices")
    if named is not None:
        which = (
            f"GPU{'' if len(named) == 1 else 's'} {', '.join(map(str, named))}{kind and f' ({kind.strip()})'}"
        )
        some = which if count == len(named) else f"{count} of the {which}"
        return f"{some} to be free" if free else some
    state = " free" if free else ""
    return f"{'a' if count == 1 else count}{state}{kind} GPU{'' if count == 1 else 's'}"


__all__ = ["Fleet", "NoPlace", "Placement", "Placer", "no_worker", "runs_scripts", "without_sandboxes"]

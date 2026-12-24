# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The GPU budget and the deadline of a plan, enforced by the engine.

The cost of a step is its number of GPUs times how long its program runs. The engine adds up the finished and
the running steps of every run of the plan, on all workers. The test set (the ``final`` part) has an
allowance of its own, so it can be scored when the budget is used up.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from khai.core.workflow.files import LockedStep
from khai.core.workflow.names import Cause, Reason
from khai.harness.workflow.store import FINAL, MAIN, RunLimits, WorkflowStore


@dataclass(frozen=True)
class RoundCost:
    """What one finished round took: GPU-seconds over all its steps, and seconds from start to end."""

    gpu_seconds: float
    seconds: float


@dataclass(frozen=True)
class StepLimit:
    """How long a step's program may run, and what it means when it runs that long: its card's own time
    limit (``timeout``), or the end of the plan's budget or time."""

    seconds: float
    cause: Cause
    reason: Reason | None = None


class Budget:
    """What the plan ``plan_id`` may still use in ``part`` of its files."""

    def __init__(
        self,
        store: WorkflowStore,
        plan_id: str,
        limits: RunLimits,
        part: str = MAIN,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._store, self._plan, self._limits, self._part, self._clock = store, plan_id, limits, part, clock

    @property
    def limit(self) -> float | None:
        """The GPU-seconds the part may use in all; None: no limit."""
        return self._limits.final_gpu_seconds if self._part == FINAL else self._limits.gpu_seconds

    def used(self) -> float:
        """The GPU-seconds used so far, running steps included."""
        return self._store.gpu_seconds(self._plan, self._part)

    def gpu_left(self) -> float | None:
        """The GPU-seconds that are left; None: no limit."""
        return None if self.limit is None else self.limit - self.used()

    def time_left(self) -> float | None:
        """The seconds until the plan's deadline; None: no deadline."""
        return None if self._limits.deadline is None else self._limits.deadline - self._clock()

    def spent(self) -> Reason | None:
        """The limit that is reached now, if one is."""
        time_left = self.time_left()
        if time_left is not None and time_left <= 0:
            return Reason.WALL_CLOCK
        gpu_left = self.gpu_left()
        return Reason.BUDGET if gpu_left is not None and gpu_left <= 0 else None

    def step_limit(self, step: LockedStep) -> StepLimit:
        """The smallest of the time limit on the step's card, what is left of the GPU budget for its GPUs, and
        the time until the deadline."""
        limit = StepLimit(float(step.timeout), Cause.TIMEOUT)
        gpu_left, time_left = self.gpu_left(), self.time_left()
        if step.gpus and gpu_left is not None and gpu_left / step.gpus < limit.seconds:
            limit = StepLimit(gpu_left / step.gpus, Cause.BUDGET, Reason.BUDGET)
        if time_left is not None and time_left < limit.seconds:
            limit = StepLimit(time_left, Cause.BUDGET, Reason.WALL_CLOCK)
        return limit

    def next_round_fits(self, last: RoundCost | None, open_rounds: Sequence[RoundCost] = ()) -> Reason | None:
        """Why a round as expensive as ``last`` does not fit any more; None when it fits, or when no round has
        finished yet to compare with. ``open_rounds``: what the rounds that run now have used; each is
        expected to cost as much as ``last`` before it ends."""
        if last is None:
            return self.spent()
        time_left = self.time_left()
        if time_left is not None and last.seconds > time_left:
            return Reason.WALL_CLOCK
        gpu_left = self.gpu_left()
        still_coming = sum(max(0.0, last.gpu_seconds - one.gpu_seconds) for one in open_rounds)
        if gpu_left is not None and last.gpu_seconds + still_coming > gpu_left:
            return Reason.BUDGET
        return self.spent()


__all__ = ["Budget", "RoundCost", "StepLimit"]

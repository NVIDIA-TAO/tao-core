# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The thread of one try of one step: it starts the step, watches it and hands the end to the driver.

The thread never writes to the database and decides nothing: it calls the step's runner and puts what it sees
into the driver's queue.
"""

import logging
import queue
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from khai.core.workflow.names import Cause, StepState
from khai.harness.workflow.steps import StepCall, StepDeferred, StepFailed, StepRunner, StepStatus
from khai.harness.workflow.store import StepKey
from khai.harness.workflow.values import check_outputs

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Progress:
    """A try still runs; ``status`` has the time its program has run, and what it waits for."""

    key: StepKey
    status: StepStatus


@dataclass(frozen=True)
class Ended:
    """A try has ended. ``state``: ``SUCCEEDED``, ``FAILED`` or ``CANCELLED``; ``WAITING`` when it could not
    start now (``waiting_for``). ``status`` is the last one its runner gave."""

    key: StepKey
    state: StepState
    status: StepStatus
    outputs: Mapping[str, Any] | None = None
    error: StepFailed | None = None
    waiting_for: str | None = None


class TryThread(threading.Thread):
    """Runs one try. ``resumed``: it was started before the gateway restarted, so look for it first.
    ``stop`` ends it; ``detach`` leaves it running on its worker and only ends the thread."""

    def __init__(
        self,
        runner: StepRunner,
        call: StepCall,
        events: "queue.Queue[Progress | Ended]",
        *,
        resumed: bool,
        poll_seconds: float,
        grace_seconds: float,
    ) -> None:
        super().__init__(name=f"khai-step {call.key}", daemon=True)
        self.runner, self.events, self.resumed = runner, events, resumed
        self.call = replace(call, say=self._say)
        self.poll_seconds, self.grace_seconds = poll_seconds, grace_seconds
        self._detached = threading.Event()
        self._status = StepStatus(StepState.WAITING)

    def stop(self) -> None:
        """Ask the step to stop; the thread ends once its runner confirms."""
        self.call.stopping.set()

    def detach(self) -> None:
        """End the thread and leave the step as it is: the gateway is closing, and finds it again later."""
        self._detached.set()

    def _say(self, waiting_for: str) -> None:
        self.events.put(Progress(self.call.key, StepStatus(StepState.RUNNING, waiting_for=waiting_for)))

    def run(self) -> None:
        """Drive the try to its end."""
        ended = self._drive()
        if ended is not None:
            self.events.put(ended)

    def _drive(self) -> Ended | None:
        try:
            return self._watch()
        except StepDeferred as deferred:
            return Ended(self.call.key, StepState.WAITING, self._status, waiting_for=deferred.waiting_for)
        except StepFailed as error:
            self._release()
            return Ended(self.call.key, self._state_after(error), self._status, error=error)
        except Exception as error:  # a fault of KHAI itself must end the step, not leave it running for ever
            _LOGGER.exception("The step %s failed inside KHAI", self.call.key)
            self._release()
            fault = StepFailed(
                Cause.PROGRAM_ERROR, f"KHAI failed to run the step: {type(error).__name__}: {error}"
            )
            return Ended(self.call.key, StepState.FAILED, self._status, error=fault)

    def _watch(self) -> Ended | None:
        call, runner = self.call, self.runner
        if self.resumed:
            self._status = runner.poll(call)
        if self._status.state is StepState.WAITING:
            if call.stopping.is_set():
                if self.resumed:
                    self._release()  # files that a gateway which broke off had laid out
                return Ended(call.key, StepState.CANCELLED, self._status)
            runner.start(call)
            self._status = runner.poll(call)
        since = time.monotonic()
        while self._status.state is StepState.RUNNING:
            self.events.put(Progress(call.key, self._status))
            if self._detached.is_set():
                return None
            if call.stopping.wait(self.poll_seconds):
                self._status = runner.cancel(call)
                break
            if time.monotonic() - since > call.limit_seconds + self.grace_seconds:
                self._status = runner.cancel(call)
                raise StepFailed(
                    Cause.TIMEOUT, f"The step ran longer than {call.limit_seconds:.0f} s and was stopped"
                )
            self._status = runner.poll(call)
        return self._end()

    def _end(self) -> Ended:
        """The end of a try whose program does not run any more."""
        call, status = self.call, self._status
        if status.state is StepState.SUCCEEDED:
            outputs = check_outputs(self.runner.outputs(call), call.step.outputs)
            return Ended(call.key, StepState.SUCCEEDED, status, outputs=outputs)
        if status.state is StepState.CANCELLED:
            self._release()
            return Ended(call.key, StepState.CANCELLED, status, error=status.error)
        self._release()
        error = status.error or StepFailed(Cause.PROGRAM_ERROR, "The step failed and gave no reason")
        return Ended(call.key, self._state_after(error), status, error=error)

    def _state_after(self, error: StepFailed) -> StepState:
        """How a try with this ``error`` has ended: it has not failed when it ended because it had to stop."""
        stopped = self.call.stopping.is_set() and error.cause is Cause.CANCELLED
        return StepState.CANCELLED if stopped else StepState.FAILED

    def _release(self) -> None:
        """Let go of what the try holds. A worker that does not answer closes it by itself later."""
        try:
            self.runner.cancel(self.call)
        except (StepFailed, StepDeferred) as error:
            _LOGGER.warning(
                "The step %s ended, but its container may still be open: %s", self.call.key, error
            )
        except Exception:
            _LOGGER.exception("The step %s ended, but releasing it failed", self.call.key)


__all__ = ["Ended", "Progress", "TryThread"]

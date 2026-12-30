# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deletes the large files that no plan needs any more from KHAI's file store.

What a step makes comes back to the gateway's machine and stays in the file store: a step that is tried again
reads it, so does a step on another worker, and so does a plan that goes on from an ended one. Those files are
no longer needed some days after the plan has ended. What the user gets is not among them: the delivery has
copies of its own in the plan's folder.

A file stays while a plan names it that has not ended, or not long ago, or that such a plan builds on. It also
stays when it was used not long ago, whoever used it. Small files always stay: they are the scores, settings
and reports that explain an old plan. When a plan does need a file that is gone, the step that made it runs
again.
"""

import logging
import threading
from collections.abc import Iterator
from typing import Any

from khai.harness.logs import log_event
from khai.harness.workflow.objects import ObjectStore
from khai.harness.workflow.plans.records import Plan
from khai.harness.workflow.plans.store import PlanStore
from khai.harness.workflow.store import WorkflowStore

_LOGGER = logging.getLogger(__name__)

SECONDS_PER_DAY = 86400.0
LARGE_BYTES = 1 << 20  # smaller files always stay


class FileCleanup:
    """Looks through ``objects`` every ``every_seconds`` (work beside the plans: ``driver.Background``).
    ``store`` has the plans and ``runs`` what their steps read and made.
    ``keep_seconds``: how long the files of an ended plan stay."""

    def __init__(
        self,
        objects: ObjectStore,
        store: PlanStore,
        runs: WorkflowStore,
        keep_seconds: float,
        *,
        large_bytes: int = LARGE_BYTES,
        every_seconds: float = 3600.0,
    ) -> None:
        self.objects, self.store, self.runs = objects, store, runs
        self.keep_seconds, self.large_bytes = keep_seconds, large_bytes
        self._every, self._stopping = every_seconds, threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start looking, the first time at once."""
        self._thread = threading.Thread(target=self._run, name="khai-file-cleanup", daemon=True)
        self._thread.start()

    def stop(self, timeout: float) -> None:
        """Stop looking."""
        self._stopping.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def clean(self) -> int:
        """Delete what is not needed any more; how many bytes that were."""
        before = self.store.clock() - self.keep_seconds
        old = self.objects.unused(before, self.large_bytes)
        if not old:
            return 0
        needed = self.objects.named(list(self._needed(before)))
        count = freed = 0
        for sha256, size in old.items():
            if self._stopping.is_set():
                break
            if sha256 not in needed and self.objects.delete(sha256, before):
                count, freed = count + 1, freed + size
        if count:
            log_event(_LOGGER, "files.cleaned", files=count, bytes=freed)
        return freed

    def _needed(self, before: float) -> Iterator[Any]:
        """Everything that is saved of the plans whose files stay."""
        plans = {plan.plan_id: plan for plan in self.store.plans()}
        fresh = [plan_id for plan_id, plan in plans.items() if _is_fresh(plan, before)]
        built_on = [earlier for plan_id in fresh for earlier in self.store.earlier(plan_id)]
        for plan_id in dict.fromkeys((*fresh, *built_on)):
            plan = plans[plan_id]
            yield [plan.spec, plan.prepared, plan.delivery]
            for run in self.runs.runs(plan_id):
                yield [run.handed, run.delivered, self.runs.lock_document(run.run_id)]
                yield [record.variables for record in self.runs.rounds(run.run_id)]
                yield [[one.request, one.outputs] for one in self.runs.tries(run.run_id)]

    def _run(self) -> None:
        while not self._stopping.is_set():
            try:
                self.clean()
            except Exception:  # the plans do not depend on it, and the next look may do better
                _LOGGER.exception("The old files could not be deleted; trying again later")
            self._stopping.wait(self._every)


def _is_fresh(plan: Plan, before: float) -> bool:
    return plan.ended_at is None or plan.ended_at > before


__all__ = ["FileCleanup", "SECONDS_PER_DAY"]

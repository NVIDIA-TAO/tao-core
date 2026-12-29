# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A registered worker's ComputeController for callers on other threads (``RegisteredCompute``)."""

import asyncio
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import GpuInfo, OutdatedWorker, WorkerRegistration
from khai.core.errors import ProviderError
from khai.integrations.compute.backends.registered import ComputeTimings, RegisteredCompute, WorkerComputes
from khai.integrations.compute.transport import RequestNotSentError

SLEEP = "khai.integrations.compute.backends.registered.time.sleep"
REPLY_TIMEOUT = ProviderError(
    "worker_reply_timeout",
    "Worker did not answer get_project within 30 s; the connection is still up and the command's "
    "outcome is unknown",
    {"outcome": "unknown", "action": "get_project", "timeout_seconds": 30},
    retryable=True,
)
BUSY = RequestNotSentError(
    "worker_busy",
    "Worker is still running 1 command the host stopped waiting for",
    {"abandoned": 1},
    retryable=True,
)

JOURNALS = Path(tempfile.gettempdir()) / "journal"
QUICK = ComputeTimings(worker_wait_seconds=0.05, reconnect_seconds=0)


class LoopThread:
    """An event loop on its own thread, standing in for the gateway's."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()
        self.loop.close()


class CallTests(unittest.TestCase):
    """``RegisteredCompute.call``: the controller's calls on the gateway's loop, from other threads."""

    def compute(self, loop=None):
        async def connect():
            return "controller"

        compute = RegisteredCompute(connect)
        if loop is not None:
            compute.start(loop)
        return compute

    def test_a_call_gets_the_controller_and_one_before_the_gateway_runs_is_refused(self):
        with self.assertRaises(ProviderError) as raised:
            self.compute().call(asyncio.sleep)
        self.assertEqual(raised.exception.code, "compute_not_started")
        loop = LoopThread()
        self.addCleanup(loop.stop)

        async def echo(controller):
            return controller

        self.assertEqual(self.compute(loop.loop).call(echo), "controller")

    def test_a_call_on_the_loops_own_thread_is_refused(self):
        async def blocking_call():
            self.compute(asyncio.get_running_loop()).call(asyncio.sleep)

        with self.assertRaises(RuntimeError):
            asyncio.run(blocking_call())

    def test_a_worker_service_that_is_about_to_end_is_waited_out_too(self):
        """It takes no commands any more, or it lost its count of the GPU time and stops its containers."""
        loop = LoopThread()
        self.addCleanup(loop.stop)
        for code in ("worker_unavailable", "worker_accounting_unavailable"):
            answers = [ProviderError(code, "The worker service ends"), "done"]

            async def ends_first(controller, answers=answers):
                answer = answers.pop(0)
                if isinstance(answer, Exception):
                    raise answer
                return answer

            async def connect():
                return "controller"

            compute = RegisteredCompute(connect, ComputeTimings(poll_seconds=0.01, reconnect_seconds=5))
            compute.start(loop.loop)
            self.assertEqual(compute.call(ends_first), "done")

    def test_a_call_past_its_timeout_is_cancelled(self):
        loop = LoopThread()
        self.addCleanup(loop.stop)

        async def slow(controller):
            await asyncio.sleep(5)

        with self.assertRaises(ProviderError) as raised:
            self.compute(loop.loop).call(slow, 0.05)
        self.assertEqual(raised.exception.code, "compute_call_timeout")

    def test_a_lost_worker_connection_is_waited_out_and_the_call_made_again(self):
        """The worker or the gateway restarted: the call is made again until the worker is back, within
        ``reconnect_seconds``; past it (or for another error) the error is the call's."""
        loop = LoopThread()
        self.addCleanup(loop.stop)
        attempts = []

        async def flaky(controller):
            attempts.append(controller)
            if len(attempts) < 3:
                raise ProviderError("worker_connection_unavailable", "The worker is not connected")
            return "done"

        async def connect():
            return "controller"

        waiting = RegisteredCompute(connect, ComputeTimings(poll_seconds=0.01, reconnect_seconds=5))
        waiting.start(loop.loop)
        self.assertEqual(waiting.call(flaky), "done")
        self.assertEqual(len(attempts), 3)

        async def lost(controller):
            raise ProviderError("worker_disconnected", "Worker connection is unavailable")

        impatient = RegisteredCompute(connect, ComputeTimings(poll_seconds=0.01, reconnect_seconds=0))
        impatient.start(loop.loop)
        with self.assertRaises(ProviderError) as raised:
            impatient.call(lost)
        self.assertEqual(raised.exception.code, "worker_disconnected")

        async def refused(controller):
            raise ProviderError("project_not_found", "No such Project")

        with self.assertRaises(ProviderError) as raised:
            waiting.call(refused)  # not a connection loss: no waiting
        self.assertEqual(raised.exception.code, "project_not_found")

    def test_a_slow_worker_is_called_again_after_a_growing_pause_and_not_reported_lost(self):
        """A command without a reply in time, or a worker still running commands the host stopped
        waiting for: the worker is connected, so the log says it is slow, and the call is made again
        after ``poll_seconds``, doubled each time up to ``slow_worker_max_delay_seconds``."""
        loop = LoopThread()
        self.addCleanup(loop.stop)
        failures = [REPLY_TIMEOUT, BUSY, REPLY_TIMEOUT]
        attempts = []

        async def slow(controller):
            attempts.append(controller)
            if failures:
                raise failures.pop(0)
            return "done"

        async def connect():
            return "controller"

        timings = ComputeTimings(poll_seconds=1.0, reconnect_seconds=60, slow_worker_max_delay_seconds=3.0)
        compute = RegisteredCompute(connect, timings)
        compute.start(loop.loop)
        pauses = []
        logger = "khai.integrations.compute.backends.registered"
        with mock.patch(SLEEP, pauses.append), self.assertLogs(logger, "WARNING") as logs:
            self.assertEqual(compute.call(slow), "done")
        self.assertEqual(len(attempts), 4)
        self.assertEqual(pauses, [1.0, 2.0, 3.0])
        self.assertEqual(len(logs.records), 3)
        self.assertFalse([line for line in logs.output if "connection lost" in line])
        self.assertIn(
            "Worker did not answer get_project within 30 s; the connection is still up and the command's "
            "outcome is unknown (worker_reply_timeout); calling again in 1 s (attempt 1)",
            logs.output[0],
        )
        self.assertIn(
            "Worker is still running 1 command the host stopped waiting for (worker_busy); "
            "calling again in 2 s (attempt 2)",
            logs.output[1],
        )
        self.assertIn("calling again in 3 s (attempt 3)", logs.output[2])

    def test_a_slow_worker_is_not_waited_for_past_the_deadline(self):
        loop = LoopThread()
        self.addCleanup(loop.stop)

        async def slow(controller):
            raise REPLY_TIMEOUT

        async def connect():
            return "controller"

        real_sleep, pauses = time.sleep, []

        def sleep(seconds):
            pauses.append(seconds)
            real_sleep(seconds)

        compute = RegisteredCompute(connect, ComputeTimings(poll_seconds=5.0, reconnect_seconds=0.2))
        compute.start(loop.loop)
        with mock.patch(SLEEP, sleep), self.assertRaises(ProviderError) as raised:
            compute.call(slow)
        self.assertEqual(raised.exception.code, "worker_reply_timeout")
        self.assertTrue(pauses)
        self.assertTrue(all(pause <= 0.2 for pause in pauses), pauses)

    def test_a_long_first_attempt_does_not_use_up_the_retry_window(self):
        """``reconnect_seconds`` starts when the first attempt fails: a first attempt longer than the window
        (a first image pull, a Job start) still leaves the whole window for the worker to come back."""
        loop = LoopThread()
        self.addCleanup(loop.stop)
        attempts = []

        async def long_then_lost(controller):
            attempts.append(controller)
            if len(attempts) == 1:
                await asyncio.sleep(0.4)  # twice the window
                raise ProviderError("worker_connection_unavailable", "The worker is not connected")
            return "done"

        async def connect():
            return "controller"

        compute = RegisteredCompute(connect, ComputeTimings(poll_seconds=0.01, reconnect_seconds=0.2))
        compute.start(loop.loop)
        self.assertEqual(compute.call(long_then_lost), "done")
        self.assertEqual(len(attempts), 2)

    def test_a_retry_gets_only_what_is_left_of_the_window(self):
        """A retry runs until the window ends at the latest, not for the caller's whole timeout, and the
        call then fails with the error it was retrying, not ``compute_call_timeout``."""
        loop = LoopThread()
        self.addCleanup(loop.stop)
        attempts = []

        async def lost_then_hangs(controller):
            attempts.append(controller)
            if len(attempts) == 1:
                raise ProviderError("worker_connection_unavailable", "The worker is not connected")
            await asyncio.sleep(30)

        async def connect():
            return "controller"

        compute = RegisteredCompute(connect, ComputeTimings(poll_seconds=0.01, reconnect_seconds=0.3))
        compute.start(loop.loop)
        started = time.monotonic()
        with self.assertRaises(ProviderError) as raised:
            compute.call(lost_then_hangs, timeout_seconds=30)
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(raised.exception.code, "worker_connection_unavailable")
        self.assertEqual(len(attempts), 2)


    def test_no_registered_worker_is_compute_worker_unavailable(self):
        class Listener:
            async def wait_for_any_worker(self, timeout_seconds):
                raise ProviderError("worker_registration_timeout", "none")

        loop = LoopThread()
        self.addCleanup(loop.stop)
        compute = RegisteredCompute.on_listener(Listener(), JOURNALS, timings=QUICK)
        compute.start(loop.loop)
        with self.assertRaises(ProviderError) as raised:
            compute.call(asyncio.sleep)
        self.assertEqual(raised.exception.code, "compute_worker_unavailable")
        self.assertTrue(raised.exception.info.retryable)



def worker(worker_id, *names):
    """A registration of ``worker_id`` with one GPU of each name."""
    return WorkerRegistration(
        worker_id=worker_id,
        instance_id=f"{worker_id}-boot",
        scope=AccessScope(user_id="user", workspace_id="workspace"),
        target_id=f"{worker_id}-host",
        gpus=tuple(GpuInfo(index=index, name=name, memory_mib=81920) for index, name in enumerate(names)),
    )


class Workers:
    """A host listener with these workers connected, in the order they registered (``workers``)."""

    open_enrollment = True

    def __init__(self, *registered):
        self.registered, self.outdated = list(registered), []

    def workers(self):
        return tuple(self.registered)

    def outdated_workers(self):
        return tuple(self.outdated)


class WorkerComputesTests(unittest.TestCase):
    """``WorkerComputes``: the gateway's compute over every registered worker."""

    def computes(self, *registered, worker_id=None):
        timings = ComputeTimings(poll_seconds=0.01, worker_wait_seconds=0.05)
        return WorkerComputes(Workers(*registered), JOURNALS, worker_id, timings)

    def test_a_pinned_gateway_lists_and_uses_only_its_worker(self):
        a100, gb10 = worker("w1", "NVIDIA A100 80GB PCIe"), worker("w2", "NVIDIA GB10")
        computes = self.computes(a100, gb10, worker_id="w2")
        self.assertEqual(computes.workers(), (gb10,))

    def test_outdated_workers_are_listed_apart_and_a_pinned_gateway_sees_only_its_own(self):
        listener = Workers(worker("w1", "NVIDIA GB10"))
        listener.outdated = [OutdatedWorker(worker_id="w2"), OutdatedWorker(worker_id="w3")]
        for pinned, seen in ((None, ["w2", "w3"]), ("w3", ["w3"]), ("w1", [])):
            with self.subTest(pinned=pinned):
                computes = WorkerComputes(listener, JOURNALS, pinned, ComputeTimings())
                self.assertEqual([one.worker_id for one in computes.outdated_workers()], seen)
                self.assertNotIn("w2", [one.worker_id for one in computes.workers()])

    def test_each_worker_has_one_compute_started_on_the_gateways_loop(self):
        computes = self.computes(worker("w1", "NVIDIA A100 80GB PCIe"))
        before = computes.for_worker("w1")
        loop = LoopThread()
        self.addCleanup(loop.stop)
        computes.start(loop.loop)
        after = computes.for_worker("w2")
        self.assertIs(computes.for_worker("w1"), before)
        self.assertIs(before._loop, loop.loop)
        self.assertIs(after._loop, loop.loop)


class ObjectMovesTests(unittest.TestCase):
    def test_the_hosts_object_uploads_and_downloads_are_kept_for_callers_that_move_objects(self):
        async def upload(files):
            pass

        async def download(files):
            pass

        class Listener:
            pass

        compute = RegisteredCompute(lambda: None)
        self.assertEqual((compute.uploads, compute.downloads), (None, None))
        compute = RegisteredCompute.on_listener(Listener(), JOURNALS, uploads=upload, downloads=download)
        self.assertEqual((compute.uploads, compute.downloads), (upload, download))

if __name__ == "__main__":
    unittest.main()

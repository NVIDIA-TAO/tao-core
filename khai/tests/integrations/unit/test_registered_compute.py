# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A registered worker's ComputeController for callers on other threads (``RegisteredCompute``)."""

import asyncio
import tempfile
import threading
import unittest
from pathlib import Path

from khai.core.errors import ProviderError
from khai.integrations.compute.backends.registered import ComputeTimings, RegisteredCompute

JOURNALS = Path(tempfile.gettempdir()) / "journal"
QUICK = ComputeTimings(worker_wait_seconds=0.05)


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

    def test_a_call_past_its_timeout_is_cancelled(self):
        loop = LoopThread()
        self.addCleanup(loop.stop)

        async def slow(controller):
            await asyncio.sleep(5)

        with self.assertRaises(ProviderError) as raised:
            self.compute(loop.loop).call(slow, 0.05)
        self.assertEqual(raised.exception.code, "compute_call_timeout")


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

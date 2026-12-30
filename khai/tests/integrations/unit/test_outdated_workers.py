# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A gateway refuses a worker with another version of the worker service, and knows who has to upgrade."""

import asyncio
import json

import pytest
from channel_support import SCOPE, lines, listening, running, until
from websockets.asyncio.client import connect

from khai.core.contracts.worker_channels import GpuInfo, WorkerRegistration
from khai.core.worker_version import WORKER_SERVICE_VERSION
from khai.integrations.compute import connections
from khai.integrations.compute.channel import encode_message, rpc_request

H200 = GpuInfo(index=0, name="NVIDIA H200", memory_mib=143_771)


def registration(worker_id="old", **changes):
    """What a worker with version v0.9 sends."""
    made = WorkerRegistration(
        worker_id=worker_id, instance_id="1", scope=SCOPE, target_id=f"{worker_id}-host", gpus=(H200,)
    )
    return {**made.to_dict(), "service_version": "v0.9", **changes}


async def register(host, params):
    """Send one registration as a worker does; the error in the answer of the host, or None."""
    async with connect(f"ws://127.0.0.1:{host.bound_port}", proxy=None) as websocket:
        await websocket.send(encode_message(rpc_request("worker.register", params, "register")))
        return json.loads(await websocket.recv()).get("error")


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


def run(scenario, **settings):
    async def go():
        async with listening(**settings) as host:
            return await scenario(host)

    return asyncio.run(go())


def test_a_worker_with_another_version_is_refused_and_remembered(caplog):
    async def scenario(host):
        error = await register(host, registration())
        assert error["data"]["code"] == "worker_outdated" and error["data"]["retryable"] is True
        assert error["data"]["required_version"] == WORKER_SERVICE_VERSION
        assert host.workers() == ()
        await register(host, registration())  # it tries again and again, and is logged once
        return host.outdated_workers()

    (worker,) = run(scenario)
    assert (worker.worker_id, worker.target_id, worker.gpus) == ("old", "old-host", (H200,))
    assert worker.service_version == "v0.9"
    (line,) = lines(caplog, "Refused the worker")
    assert "v0.9" in line and WORKER_SERVICE_VERSION in line and "Upgrade the worker service" in line


@pytest.mark.parametrize("layout", [1, 4, 99, None, "x"])
def test_a_registration_in_another_layout_is_an_outdated_worker_and_no_broken_message(layout):
    async def scenario(host):
        params = {"worker_id": "older", "schema_version": layout, "new_field": [1]}
        error = await register(host, params)
        return error["data"]["code"], host.outdated_workers()

    code, (worker,) = run(scenario)
    assert code == "worker_outdated"
    assert (worker.worker_id, worker.gpus, worker.service_version) == ("older", (), None)


def test_a_malformed_registration_of_the_right_version_keeps_its_own_error():
    async def scenario(host):
        params = registration(service_version=WORKER_SERVICE_VERSION, instance_id="")
        error = await register(host, params)
        return error["data"]["code"], host.outdated_workers()

    code, outdated = run(scenario)
    assert code != "worker_outdated" and outdated == ()


def test_an_outdated_worker_is_forgotten_after_some_minutes_without_a_new_attempt():
    clock = Clock()

    async def scenario(host):
        await register(host, registration())
        clock.now += 299
        assert len(host.outdated_workers()) == 1
        await register(host, registration())
        clock.now += 299
        assert len(host.outdated_workers()) == 1
        clock.now += 2
        assert host.outdated_workers() == ()

    run(scenario, wall_clock=clock)


def test_an_upgraded_worker_is_no_longer_outdated():
    async def scenario(host):
        await register(host, registration("w1"))
        await register(host, registration("w2"))
        async with running(host.bound_port, "w1"):
            await host.wait_for_worker("w1", timeout_seconds=5)
            assert [one.worker_id for one in host.workers()] == ["w1"]
            assert [one.worker_id for one in host.outdated_workers()] == ["w2"]

    run(scenario)


def test_an_outdated_worker_cannot_speak_for_a_connected_one():
    async def scenario(host):
        async with running(host.bound_port, "w1"):
            await host.wait_for_worker("w1", timeout_seconds=5)
            error = await register(host, registration("w1"))
            assert error["data"]["code"] == "worker_outdated"
            assert [one.worker_id for one in host.workers()] == ["w1"]
            assert host.outdated_workers() == ()

    run(scenario)


def test_the_host_remembers_only_so_many_of_them(monkeypatch):
    monkeypatch.setattr(connections, "_MAX_OUTDATED_WORKERS", 3)
    clock = Clock()

    async def scenario(host):
        for number in range(5):
            clock.now += 1
            await register(host, registration(f"w{number}"))
        return [one.worker_id for one in host.outdated_workers()]

    assert run(scenario, wall_clock=clock) == ["w2", "w3", "w4"]


@pytest.mark.parametrize(
    ("needed", "advice"),
    [("v9.9", "run khai/integrations/compute/scripts/setup_worker.sh again"), ("v0.1", "update the gateway")],
)
def test_the_worker_says_what_to_do_once_and_keeps_trying(monkeypatch, caplog, needed, advice):
    """The version of the gateway changes while the worker tries, as after an update of the gateway."""

    async def scenario(host):
        with monkeypatch.context() as patch:
            patch.setattr("khai.core.contracts.worker_channels.WORKER_SERVICE_VERSION", needed)
            patch.setattr(connections, "WORKER_SERVICE_VERSION", needed)
            async with running(host.bound_port, "w1", service_version=WORKER_SERVICE_VERSION) as worker:
                await until(lambda: worker._connect_attempts >= 3)
                assert [one.worker_id for one in host.outdated_workers()] == ["w1"]
                patch.undo()
                await host.wait_for_worker("w1", timeout_seconds=5)

    run(scenario)
    (line,) = lines(caplog, "The host does not use this worker")
    assert advice in line and needed in line

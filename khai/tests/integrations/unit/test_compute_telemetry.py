# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compute diagnostics retain cancellation, remote replay and scoped durable evidence."""

import asyncio
from dataclasses import replace
from uuid import uuid4

import pytest

from khai.core.contracts.compute_projects import ProjectKey
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.telemetry import TelemetryEvent, utc_now
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.contracts.workers import WorkerAction, WorkerReply, WorkerRequest
from khai.core.errors import ProviderError, ValidationError
from khai.core.telemetry import TelemetryRecorder
from khai.integrations.compute.connections import HostWorkerListener, WorkerBinding, WorkerConnection
from khai.integrations.compute.telemetry import observed
from khai.integrations.compute.telemetry_delivery import accept_batch, delivery_consumer
from khai.integrations.telemetry.store import SQLiteTelemetryStore

SCOPE = AccessScope(user_id="user", workspace_id="workspace")
REGISTRATION = WorkerRegistration(worker_id="worker", instance_id="instance", scope=SCOPE, target_id="target")


def event(identity="one"):
    return TelemetryEvent(
        event_id=identity,
        occurred_at=utc_now(),
        scope=SCOPE,
        source_id="worker",
        component="execution_worker",
        category="compute",
        event_name="job.completed",
        outcome="success",
        measurements={"duration_ms": 1.5},
        attributes={"target_id": "target"},
        plan_id="plan",
        project_id="project",
        run_id="run",
        job_id="job",
    )


async def eventually(predicate, timeout=4):
    async def check():
        while not await predicate():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(check(), timeout)


def test_batch_ack_requires_commit_and_checks_worker_partition(tmp_path):
    async def scenario():
        store = await SQLiteTelemetryStore.open(tmp_path / "telemetry.sqlite")
        try:
            item = event()
            assert await accept_batch(store, REGISTRATION, {"events": [item.to_dict()]}) == {
                "event_ids": [item.event_id]
            }
            assert len((await store.query(SCOPE)).records) == 1
            await accept_batch(store, REGISTRATION, {"events": [item.to_dict()]})
            assert len((await store.query(SCOPE)).records) == 1
            for bad in (
                replace(item, source_id="other"),
                replace(item, scope=AccessScope(user_id="other", workspace_id="workspace")),
                replace(item, attributes={"target_id": "another-target"}),
            ):
                with pytest.raises(ValidationError, match="another"):
                    await accept_batch(store, REGISTRATION, {"events": [bad.to_dict()]})
            assert len((await store.query(SCOPE)).records) == 1
        finally:
            await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("slow_ack", [False, True], ids=["ack_in_time", "ack_after_the_worker_gave_up"])
def test_worker_retries_lost_ack_without_duplicates_and_retains_local_history(tmp_path, slow_ack):
    async def scenario():
        remote = await SQLiteTelemetryStore.open(tmp_path / "worker.sqlite")
        host_store = await SQLiteTelemetryStore.open(tmp_path / "host.sqlite")
        item = event()
        await remote.append((item,))

        class LostAck:
            calls = 0
            original_deliveries = 0

            async def append(self, events):
                await host_store.append(events)
                self.original_deliveries += sum(value.event_id == item.event_id for value in events)
                self.calls += 1
                if self.calls == 1:
                    raise ProviderError("lost_ack", "Committed but caller did not get acknowledgement")
                if self.calls == 2 and slow_ack:
                    # A slow commit: acknowledged after the worker stopped waiting (connect_timeout_seconds),
                    # so the worker sends the batch again.
                    await asyncio.sleep(0.3)

        sink = LostAck()
        host = HostWorkerListener(
            "127.0.0.1",
            0,
            workers=(WorkerBinding(worker_id="worker", scope=SCOPE, target_id="target"),),
            telemetry_store=sink,
            heartbeat_timeout_seconds=0.3,
        )
        await host.start()

        async def dispatch(request):
            return WorkerReply(request_id=request.request_id, action=request.action)

        connection = WorkerConnection(
            REGISTRATION,
            "127.0.0.1",
            host.bound_port,
            dispatch=dispatch,
            telemetry_store=remote,
            heartbeat_interval_seconds=0.03,
            connect_timeout_seconds=0.1,
            expected_host_timeout_seconds=0.3,
            reconnect_delay_seconds=0.02,
        )
        stop = asyncio.Event()
        task = asyncio.create_task(connection.run(stop))
        consumer = delivery_consumer("127.0.0.1", host.bound_port, "worker")
        try:

            async def delivered():
                return await remote.get_cursor(consumer, SCOPE) >= 1

            await eventually(delivered, timeout=10)
            # Each delivery the worker saw no acknowledgement for was sent again (a slow host can add one
            # more), and the host kept one copy.
            delivered_before_reconnect = sink.original_deliveries
            assert delivered_before_reconnect >= (3 if slow_ack else 2)
            assert len((await host_store.query(SCOPE, filters={"event_name": "job.completed"})).records) == 1
            assert len((await remote.query(SCOPE, filters={"event_name": "job.completed"})).records) == 1
            assert host.is_connected("worker")
            # Reconnect reads the saved cursor instead of replaying acknowledged events.
            host._connections["worker"].abort()
            await asyncio.sleep(0.3)
            assert sink.original_deliveries == delivered_before_reconnect
        finally:
            stop.set()
            await task
            await host.close()
            await remote.close()
            await host_store.close()
        reopened = await SQLiteTelemetryStore.open(tmp_path / "worker.sqlite")
        try:
            assert await reopened.get_cursor(consumer, SCOPE) >= 1
            assert len((await reopened.query(SCOPE, filters={"event_name": "job.completed"})).records) == 1
        finally:
            await reopened.close()

    asyncio.run(scenario())


def test_slow_host_telemetry_disk_does_not_block_heartbeats_or_compute(tmp_path):
    async def scenario():
        remote = await SQLiteTelemetryStore.open(tmp_path / "worker.sqlite")
        await remote.append((event(),))
        entered, release = asyncio.Event(), asyncio.Event()

        class SlowStore:
            async def append(self, events):
                entered.set()
                await release.wait()

        host = HostWorkerListener("127.0.0.1", 0, telemetry_store=SlowStore(), heartbeat_timeout_seconds=0.15)
        await host.start()

        async def dispatch(request):
            return WorkerReply(request_id=request.request_id, action=request.action)

        connection = WorkerConnection(
            REGISTRATION,
            "127.0.0.1",
            host.bound_port,
            dispatch=dispatch,
            telemetry_store=remote,
            heartbeat_interval_seconds=0.02,
            connect_timeout_seconds=1,
            expected_host_timeout_seconds=0.15,
        )
        stop = asyncio.Event()
        task = asyncio.create_task(connection.run(stop))
        try:
            await asyncio.wait_for(entered.wait(), 1)
            await asyncio.sleep(0.4)
            assert host.is_connected("worker")
            request = WorkerRequest(
                request_id="lookup",
                action=WorkerAction.LOOKUP_PROJECT,
                project_key=ProjectKey(scope=SCOPE, target_id="target", plan_id="plan", project_id="project"),
            )
            answer = await asyncio.wait_for(host.transport("worker").call(request), 0.2)
            assert answer.request_id == "lookup"
        finally:
            release.set()
            stop.set()
            await task
            await host.close()
            await remote.close()

    asyncio.run(scenario())


def test_observation_preserves_failure_and_cancellation_and_never_copies_payload():
    sensitive_value = uuid4().hex

    class Sink:
        events = []

        def emit(self, item):
            self.events.append(item)

    sink = Sink()

    class Controller:
        telemetry = TelemetryRecorder(sink, SCOPE)

        @observed("controller.operation", component="compute_controller")
        async def call(self, value, error):
            raise error

    async def scenario():
        for error in (ProviderError("safe_code", "sensitive details"), asyncio.CancelledError()):
            with pytest.raises(type(error)):
                await Controller().call({"password": sensitive_value}, error)

    asyncio.run(scenario())
    assert [item.outcome for item in sink.events if item.event_name.endswith("completed")] == [
        "error",
        "cancelled",
    ]
    assert sensitive_value not in repr([item.to_dict() for item in sink.events])
    assert "sensitive details" not in repr([item.to_dict() for item in sink.events])

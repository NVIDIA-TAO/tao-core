# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real WebSocket channels, worker registration and failure semantics without Docker."""

import asyncio
import logging
import re
import socket
from dataclasses import replace

import pytest
from websockets.asyncio.client import connect

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.compute_projects import ProjectKey
from khai.core.contracts.jobs import (
    ContainerSpec,
    JobKey,
    JobSpec,
    ObjectTransfer,
    TransferDirection,
    job_handle,
)
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import GpuInfo, WorkerRegistration
from khai.core.contracts.workers import WorkerAction, WorkerReply, WorkerRequest
from khai.core.errors import ConflictError, KhaiError, ProviderError, ValidationError
from khai.integrations.compute.channel import WorkerChannel, rpc_error, rpc_request, rpc_result
from khai.integrations.compute.connections import HostWorkerListener, WorkerBinding, WorkerConnection
from khai.integrations.compute.object_url_messages import (
    CredentialRequest,
    ObjectAccess,
    ObjectUrlReply,
    ObjectUrlRequest,
)
from khai.integrations.compute.transport import (
    MAX_FRAME_BYTES,
    RequestNotSentCancelled,
    RequestNotSentError,
)


def registration(binding):
    return WorkerRegistration(
        worker_id=binding.worker_id,
        instance_id="instance-1",
        scope=binding.scope,
        target_id=binding.target_id,
    )


def request(binding, request_id="request-1"):
    return WorkerRequest(
        request_id=request_id,
        action=WorkerAction.LOOKUP_PROJECT,
        project_key=ProjectKey(
            scope=binding.scope, target_id=binding.target_id, plan_id="p", project_id="q"
        ),
    )


def reply(command):
    return WorkerReply(request_id=command.request_id, action=command.action)


async def wait_until(predicate, timeout=1):
    async def check():
        while not predicate():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(check(), timeout)


def test_worker_connects_to_host_and_multiplexes_heartbeats_and_calls(binding):
    async def scenario():
        calls = []

        async def dispatch(command):
            calls.append(command.request_id)
            await asyncio.sleep(0.03)
            return reply(command)

        host = listener(binding)
        await host.start()
        stop = asyncio.Event()
        connection = worker(binding, host, dispatch)
        task = asyncio.create_task(connection.run(stop))
        try:
            assert await host.wait_for_worker(binding.worker_id) == registration(binding)
            assert host.binding(binding.worker_id) == binding
            result = await asyncio.gather(
                *(host.transport(binding.worker_id).call(request(binding, str(i))) for i in range(6))
            )
            assert [item.request_id for item in result] == [str(i) for i in range(6)]
            assert len(calls) == 6
            await asyncio.sleep(0.12)
            assert host.is_connected(binding.worker_id)
        finally:
            stop.set()
            await task
            await connection.drain()
            await host.close()

    asyncio.run(scenario())


def test_worker_presence_is_not_a_container_start(binding):
    async def scenario():
        calls = []

        async def dispatch(command):
            calls.append(command)
            return reply(command)

        host = listener(binding)
        await host.start()
        stop = asyncio.Event()
        connection = worker(binding, host, dispatch)
        task = asyncio.create_task(connection.run(stop))
        try:
            await host.wait_for_worker(binding.worker_id)
            await asyncio.sleep(0.08)
            assert calls == []
        finally:
            stop.set()
            await task
            await host.close()

    asyncio.run(scenario())


def test_pinned_transport_rejects_changed_registration_before_dispatch(binding):
    async def scenario():
        calls = []

        async def dispatch(command):
            calls.append(command.request_id)
            return reply(command)

        host = listener(binding)
        await host.start()
        stop = asyncio.Event()
        connection = worker(binding, host, dispatch)
        task = asyncio.create_task(connection.run(stop))
        try:
            current = await host.wait_for_worker(binding.worker_id)
            prior = replace(current, instance_id="old-worker")
            transport = host.transport(binding.worker_id, expected=prior)
            with pytest.raises(RequestNotSentError) as error:
                await transport.call(request(binding))
            assert error.value.code == "worker_changed"
            await host.transport(binding.worker_id, expected=current).call(request(binding, "current"))
            assert calls == ["current"]
        finally:
            stop.set()
            await task
            await connection.drain()
            await host.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("field,value", [("worker_id", "other"), ("target_id", "other")])
def test_unconfigured_registration_is_rejected(binding, field, value):
    async def scenario():
        host = listener(binding)
        await host.start()

        async def dispatch(command):
            pytest.fail("Unregistered worker received a command")

        connection = worker(binding, host, dispatch)
        connection.registration = replace(connection.registration, **{field: value})
        try:
            with pytest.raises(KhaiError):
                await connection._connect_and_serve()
            assert not host.is_connected(binding.worker_id)
        finally:
            await host.close()

    asyncio.run(scenario())


def test_scope_mismatch_rejected_before_dispatch(binding):
    async def scenario():
        host = listener(binding)
        await host.start()
        stop = asyncio.Event()
        calls = []

        async def dispatch(command):
            calls.append(command)
            return reply(command)

        connection = worker(binding, host, dispatch)
        task = asyncio.create_task(connection.run(stop))
        try:
            await host.wait_for_worker(binding.worker_id)
            wrong = replace(binding, scope=AccessScope(user_id="other", workspace_id="workspace"))
            with pytest.raises(RequestNotSentError, match="belong"):
                await host.transport(binding.worker_id).call(request(wrong))
            assert calls == []
            assert host.is_connected(binding.worker_id)
        finally:
            stop.set()
            await task
            await host.close()

    asyncio.run(scenario())


def test_duplicate_active_worker_cannot_replace_connection(binding):
    async def scenario():
        host = listener(binding)
        await host.start()
        first = await connected_channel(host, binding)

        async def dispatch(command):
            return reply(command)

        second = worker(binding, host, dispatch)
        second.registration = replace(second.registration, instance_id="instance-2")
        try:
            with pytest.raises(KhaiError):
                await second._connect_and_serve()
            assert await host.wait_for_worker(binding.worker_id) == registration(binding)
        finally:
            await first.close()
            await host.close()

    asyncio.run(scenario())


def test_heartbeat_expiry_marks_worker_unavailable(binding):
    async def scenario():
        host = listener(binding)
        host.heartbeat_timeout_seconds = 0.05
        await host.start()
        channel = await connected_channel(host, binding)
        try:
            await host.wait_for_worker(binding.worker_id)
            await wait_until(lambda: not host.is_connected(binding.worker_id))
            with pytest.raises(RequestNotSentError) as error:
                await host.transport(binding.worker_id).call(request(binding))
            assert error.value.info.retryable
        finally:
            await channel.close()
            await host.close()

    asyncio.run(scenario())


def test_lost_reply_does_not_cancel_dispatch_or_replay_request(binding):
    async def scenario():
        entered, finish = asyncio.Event(), asyncio.Event()
        calls = []

        async def dispatch(command):
            calls.append(command.request_id)
            entered.set()
            await finish.wait()
            return reply(command)

        host = listener(binding)
        await host.start()
        port = host.bound_port
        stop = asyncio.Event()
        connection = worker(binding, host, dispatch)
        running = asyncio.create_task(connection.run(stop))
        replacement = None
        try:
            await host.wait_for_worker(binding.worker_id)
            pending = asyncio.create_task(host.transport(binding.worker_id).call(request(binding)))
            await entered.wait()
            await host.close()
            with pytest.raises(ProviderError) as error:
                await pending
            assert error.value.info.details["outcome"] == "unknown"
            replacement = HostWorkerListener(
                "127.0.0.1",
                port,
                workers=(binding,),
                heartbeat_timeout_seconds=0.5,
                request_timeout_seconds=0.5,
            )
            await replacement.start()
            await replacement.wait_for_worker(binding.worker_id)
            finish.set()
            await connection.drain()
            assert calls == ["request-1"]
            result = await replacement.transport(binding.worker_id).call(request(binding, "reconcile"))
            assert result.request_id == "reconcile"
            assert calls == ["request-1", "reconcile"]
        finally:
            finish.set()
            stop.set()
            await running
            await connection.drain()
            await host.close()
            if replacement:
                await replacement.close()

    asyncio.run(scenario())


def test_request_timeout_preserves_other_calls_and_discards_late_reply(binding):
    async def scenario():
        entered = {name: asyncio.Event() for name in ("slow", "other")}
        finish = {name: asyncio.Event() for name in entered}
        completed = []

        async def dispatch(command):
            if command.request_id in entered:
                entered[command.request_id].set()
                await finish[command.request_id].wait()
            completed.append(command.request_id)
            return reply(command)

        host = listener(binding)
        host.request_timeout_seconds = 0.15
        await host.start()
        stop = asyncio.Event()
        connection = worker(binding, host, dispatch)
        running = asyncio.create_task(connection.run(stop))
        try:
            await host.wait_for_worker(binding.worker_id)
            channel = host._connections[binding.worker_id]
            slow = asyncio.create_task(host.transport(binding.worker_id).call(request(binding, "slow")))
            await entered["slow"].wait()
            await asyncio.sleep(0.08)
            other = asyncio.create_task(
                host.transport(binding.worker_id).call(request(binding, "other"))
            )
            await entered["other"].wait()
            with pytest.raises(ProviderError) as error:
                await slow
            assert error.value.info.details["outcome"] == "unknown"
            assert not other.done()
            finish["other"].set()
            assert await other == reply(request(binding, "other"))
            with pytest.raises(ConflictError):
                await host.transport(binding.worker_id).call(request(binding, "slow"))
            finish["slow"].set()
            await connection.drain()
            await wait_until(lambda: not channel.abandoned)
            assert await host.transport(binding.worker_id).call(request(binding, "after")) == reply(
                request(binding, "after")
            )
            assert host._connections[binding.worker_id] is channel
            assert sorted(completed) == ["after", "other", "slow"]
        finally:
            for event in finish.values():
                event.set()
            stop.set()
            await running
            await connection.drain()
            await host.close()

    asyncio.run(scenario())


def test_cancelled_caller_preserves_other_calls_and_discards_late_reply(binding):
    async def scenario():
        entered = {name: asyncio.Event() for name in ("cancelled", "other")}
        finish = {name: asyncio.Event() for name in entered}
        calls = []

        async def dispatch(command):
            calls.append(command.request_id)
            if command.request_id in entered:
                entered[command.request_id].set()
                await finish[command.request_id].wait()
            return reply(command)

        host = listener(binding)
        await host.start()
        stop = asyncio.Event()
        connection = worker(binding, host, dispatch)
        running = asyncio.create_task(connection.run(stop))
        try:
            await host.wait_for_worker(binding.worker_id)
            channel = host._connections[binding.worker_id]
            cancelled = asyncio.create_task(
                host.transport(binding.worker_id).call(request(binding, "cancelled"))
            )
            other = asyncio.create_task(
                host.transport(binding.worker_id).call(request(binding, "other"))
            )
            await asyncio.gather(*(event.wait() for event in entered.values()))
            cancelled.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancelled
            assert not other.done()
            finish["other"].set()
            assert await other == reply(request(binding, "other"))
            finish["cancelled"].set()
            await connection.drain()
            await wait_until(lambda: not channel.abandoned)
            assert await host.transport(binding.worker_id).call(request(binding, "after")) == reply(
                request(binding, "after")
            )
            assert host._connections[binding.worker_id] is channel
            assert sorted(calls) == ["after", "cancelled", "other"]
        finally:
            for event in finish.values():
                event.set()
            stop.set()
            await running
            await connection.drain()
            await host.close()

    asyncio.run(scenario())


def test_unmatched_reply_closes_connection_and_fails_pending(binding):
    async def scenario():
        host = listener(binding)
        await host.start()
        channel = await connected_channel(host, binding)
        pending = asyncio.create_task(host.transport(binding.worker_id).call(request(binding)))
        try:
            received = await channel.read()
            assert received.value["params"]["request_id"] == "request-1"
            await channel.send(rpc_result("wrong", reply(request(binding, "wrong")).to_dict()))
            with pytest.raises(ProviderError):
                await pending
            await wait_until(lambda: not host.is_connected(binding.worker_id))
        finally:
            await channel.close()
            await host.close()

    asyncio.run(scenario())


def test_pending_requests_bounded_and_duplicate_correlation_rejected(binding, monkeypatch):
    import khai.integrations.compute.connections as module

    monkeypatch.setattr(module, "_MAX_PENDING_REQUESTS", 1)

    async def scenario():
        host = listener(binding)
        await host.start()
        channel = await connected_channel(host, binding)
        pending = asyncio.create_task(host.transport(binding.worker_id).call(request(binding)))
        try:
            await channel.read()
            with pytest.raises(ConflictError):
                await host.transport(binding.worker_id).call(request(binding))
            with pytest.raises(ProviderError) as error:
                await host.transport(binding.worker_id).call(request(binding, "another"))
            assert error.value.info.code == "worker_request_limit"
            await channel.send(
                rpc_result(request(binding).request_id, reply(request(binding)).to_dict())
            )
            assert await pending == reply(request(binding))
        finally:
            await channel.close()
            await host.close()

    asyncio.run(scenario())


def test_worker_inflight_bound_returns_correlated_error(binding):
    async def scenario():
        entered, finish = asyncio.Event(), asyncio.Event()

        async def dispatch(command):
            entered.set()
            await finish.wait()
            return reply(command)

        host = listener(binding)
        await host.start()
        stop = asyncio.Event()
        connection = worker(binding, host, dispatch, max_inflight_requests=1)
        running = asyncio.create_task(connection.run(stop))
        try:
            await host.wait_for_worker(binding.worker_id)
            first = asyncio.create_task(host.transport(binding.worker_id).call(request(binding)))
            await entered.wait()
            rejected = await host.transport(binding.worker_id).call(request(binding, "second"))
            assert rejected.error.code == "worker_request_limit"
            assert rejected.request_id == "second"
            finish.set()
            assert await first == reply(request(binding))
        finally:
            finish.set()
            stop.set()
            await running
            await connection.drain()
            await host.close()

    asyncio.run(scenario())


def test_listener_close_wakes_registration_waiter(binding):
    async def scenario():
        host = listener(binding)
        await host.start()
        pending = asyncio.create_task(host.wait_for_worker(binding.worker_id))
        await asyncio.sleep(0)
        await host.close()
        with pytest.raises(ProviderError):
            await pending
        assert host.bound_port is None

    asyncio.run(scenario())


@pytest.mark.parametrize("value", [True, -1, 65536, "123"])
def test_listener_rejects_invalid_port(binding, value):
    with pytest.raises(ValidationError):
        HostWorkerListener("127.0.0.1", value, workers=(binding,))


def test_duplicate_binding_rejected(binding):
    with pytest.raises(ValidationError):
        HostWorkerListener("127.0.0.1", 0, workers=(binding, binding))


def open_listener(**kwargs):
    settings = {"heartbeat_timeout_seconds": 0.5, "request_timeout_seconds": 0.5}
    settings.update(kwargs)
    return HostWorkerListener("127.0.0.1", 0, **settings)


def test_open_listener_accepts_unconfigured_worker_and_routes_calls(binding):
    async def scenario():
        host = open_listener()
        assert host.open_enrollment
        await host.start()
        stop = asyncio.Event()
        calls = []

        async def dispatch(command):
            calls.append(command.request_id)
            return reply(command)

        task = asyncio.create_task(worker(binding, host, dispatch).run(stop))
        try:
            assert await host.wait_for_worker(binding.worker_id) == registration(binding)
            result = await host.transport(binding.worker_id).call(request(binding))
            assert result.request_id == "request-1"
            assert calls == ["request-1"]
        finally:
            stop.set()
            await task
            await host.close()

    asyncio.run(scenario())


def test_open_listener_wakes_waiter_that_started_before_registration(binding):
    async def scenario():
        host = open_listener()
        await host.start()
        stop = asyncio.Event()

        async def dispatch(command):
            return reply(command)

        waiting = asyncio.create_task(host.wait_for_worker(binding.worker_id, timeout_seconds=2))
        await asyncio.sleep(0.05)
        assert not waiting.done()
        task = asyncio.create_task(worker(binding, host, dispatch).run(stop))
        try:
            assert await waiting == registration(binding)
        finally:
            stop.set()
            await task
            await host.close()

    asyncio.run(scenario())


def test_one_shared_event_wakes_every_waiter_whatever_registers(binding):
    """The single swapped registration event must not lose a wake-up or wake the wrong waiter.

    Each worker once had its own event. One shared event is only correct if a waiter for A is
    released by A's registration even when unrelated workers register first and in between.
    """

    async def scenario():
        host = open_listener()
        await host.start()
        stop = asyncio.Event()

        async def dispatch(command):
            return reply(command)

        others = [
            replace(binding, worker_id=f"other-{index}", target_id=f"t{index}") for index in range(4)
        ]
        last = replace(binding, worker_id="arrives-last", target_id="t-last")
        waiters = {
            item.worker_id: asyncio.create_task(host.wait_for_worker(item.worker_id, timeout_seconds=5))
            for item in (*others, last)
        }
        await asyncio.sleep(0.05)
        assert not any(task.done() for task in waiters.values())

        tasks = []
        try:
            for item in others:
                tasks.append(asyncio.create_task(worker(item, host, dispatch).run(stop)))
                # Each registration swaps the shared event while the other waiters are parked.
                assert await waiters[item.worker_id] == registration(item)
                assert not waiters[last.worker_id].done()
            tasks.append(asyncio.create_task(worker(last, host, dispatch).run(stop)))
            assert await waiters[last.worker_id] == registration(last)
        finally:
            stop.set()
            await asyncio.gather(*tasks, return_exceptions=True)
            await host.close()

    asyncio.run(scenario())


def test_closing_releases_waiters_for_workers_that_never_registered(binding):
    """close() notifies the shared event once; every parked waiter must still be released."""

    async def scenario():
        host = open_listener()
        await host.start()
        waiters = [
            asyncio.create_task(host.wait_for_worker(f"absent-{index}", timeout_seconds=10))
            for index in range(8)
        ]
        await asyncio.sleep(0.05)
        await host.close()
        outcomes = await asyncio.wait_for(asyncio.gather(*waiters, return_exceptions=True), timeout=2)
        assert {error.code for error in outcomes} == {"worker_connection_unavailable"}

    asyncio.run(scenario())


def test_open_listener_routes_each_registered_worker_by_its_own_identity(binding):
    async def scenario():
        host = open_listener()
        await host.start()
        stop = asyncio.Event()
        second = replace(binding, worker_id="worker-2", target_id="other-host")
        received = {binding.worker_id: [], second.worker_id: []}

        def dispatcher(worker_id):
            async def dispatch(command):
                received[worker_id].append(command.request_id)
                return reply(command)

            return dispatch

        tasks = [
            asyncio.create_task(worker(item, host, dispatcher(item.worker_id)).run(stop))
            for item in (binding, second)
        ]
        try:
            for item in (binding, second):
                await host.wait_for_worker(item.worker_id)
            await host.transport(second.worker_id).call(request(second, "to-second"))
            await host.transport(binding.worker_id).call(request(binding, "to-first"))
            # Open enrollment routes purely by worker_id: the host sends to whichever worker
            # is addressed instead of refusing, even when the key names another worker.
            crossed = await host.transport(binding.worker_id).call(request(second, "other-key"))
            assert crossed.error is not None  # refused by the worker, not by the host
            assert received == {binding.worker_id: ["to-first"], second.worker_id: ["to-second"]}
        finally:
            stop.set()
            await asyncio.gather(*tasks)
            await host.close()

    asyncio.run(scenario())


def test_open_listener_delivers_a_request_for_another_scope(binding):
    """Open enrollment applies no scope partitioning: a registered worker takes any request.

    An allowlisted listener still refuses this; see the binding tests above.
    """

    async def scenario():
        host = open_listener()
        await host.start()
        stop = asyncio.Event()
        calls = []

        async def dispatch(command):
            calls.append(command)
            return reply(command)

        task = asyncio.create_task(worker(binding, host, dispatch).run(stop))
        try:
            await host.wait_for_worker(binding.worker_id)
            wrong = replace(binding, scope=AccessScope(user_id="other", workspace_id="workspace"))
            # The host no longer refuses this before sending. The worker still partitions on
            # its own configured scope, so the refusal now arrives as a correlated reply.
            result = await host.transport(binding.worker_id).call(request(wrong))
            assert result.request_id == "request-1"
            assert result.error is not None
            assert calls == []
            assert host.is_connected(binding.worker_id)
        finally:
            stop.set()
            await task
            await host.close()

    asyncio.run(scenario())


def test_an_allowlisted_listener_still_refuses_a_request_for_another_scope(binding):
    """The partitioning that open enrollment drops is still enforced with configured bindings."""

    async def scenario():
        host = listener(binding)
        await host.start()
        stop = asyncio.Event()
        calls = []

        async def dispatch(command):
            calls.append(command)
            return reply(command)

        task = asyncio.create_task(worker(binding, host, dispatch).run(stop))
        try:
            await host.wait_for_worker(binding.worker_id)
            wrong = replace(binding, scope=AccessScope(user_id="other", workspace_id="workspace"))
            with pytest.raises(RequestNotSentError, match="belong") as failure:
                await host.transport(binding.worker_id).call(request(wrong))
            assert failure.value.code == "worker_binding_mismatch"
            assert calls == []
        finally:
            stop.set()
            await task
            await host.close()

    asyncio.run(scenario())


def test_open_listener_call_to_unregistered_worker_is_retryable_and_not_sent(binding):
    async def scenario():
        host = open_listener()
        await host.start()
        try:
            with pytest.raises(RequestNotSentError) as failure:
                await host.transport("never-registered").call(request(binding))
            assert failure.value.code == "worker_connection_unavailable"
            assert failure.value.info.retryable
            assert not host.is_connected("never-registered")
        finally:
            await host.close()

    asyncio.run(scenario())


def test_open_listener_keeps_duplicate_worker_identity_exclusive(binding):
    async def scenario():
        host = open_listener()
        await host.start()
        first = await connected_channel(host, binding)

        async def dispatch(command):
            return reply(command)

        second = worker(binding, host, dispatch)
        second.registration = replace(second.registration, instance_id="instance-2")
        try:
            with pytest.raises(KhaiError):
                await second._connect_and_serve()
            assert await host.wait_for_worker(binding.worker_id) == registration(binding)
        finally:
            await first.close()
            await host.close()

    asyncio.run(scenario())


def test_a_second_worker_with_the_same_target_waits_until_the_first_has_left(binding):
    """A Job names its worker by scope and target, so two such workers could ask for each other's keys."""

    async def scenario():
        host = open_listener()
        await host.start()
        stop = asyncio.Event()

        async def dispatch(command):
            return reply(command)

        first = await connected_channel(host, binding)
        twin = replace(binding, worker_id="twin")
        elsewhere = replace(twin, worker_id="elsewhere", target_id="other-host")
        another_scope = replace(
            twin, worker_id="another-scope", scope=AccessScope(user_id="another", workspace_id="scope")
        )
        tasks = []
        try:
            with pytest.raises(KhaiError) as refused:
                await asyncio.wait_for(worker(twin, host, dispatch)._connect_and_serve(), 2)
            assert refused.value.info.details["reason_code"] == "worker_target_in_use"
            assert refused.value.info.retryable
            tasks = [
                asyncio.create_task(worker(item, host, dispatch).run(stop))
                for item in (twin, elsewhere, another_scope)
            ]
            for item in (elsewhere, another_scope):
                await host.wait_for_worker(item.worker_id, timeout_seconds=2)
            assert not host.is_connected("twin") and host.is_connected(binding.worker_id)
            await first.close()
            assert await host.wait_for_worker("twin", timeout_seconds=2) == registration(twin)
        finally:
            stop.set()
            await asyncio.gather(*tasks)
            await host.close()

    asyncio.run(scenario())


def test_open_listener_still_bounds_registered_workers(binding):
    async def scenario():
        host = open_listener(max_connections=1)
        await host.start()
        first = await connected_channel(host, binding)

        async def dispatch(command):
            return reply(command)

        extra = worker(replace(binding, worker_id="worker-2", target_id="other-host"), host, dispatch)
        try:
            with pytest.raises(KhaiError) as refused:
                await asyncio.wait_for(extra._connect_and_serve(), 2)
            assert refused.value.info.details["reason_code"] == "worker_connection_limit"
            assert host.is_connected(binding.worker_id)
            assert not host.is_connected("worker-2")
        finally:
            await first.close()
            await host.close()

    asyncio.run(scenario())


def test_open_listener_close_wakes_registration_waiter(binding):
    async def scenario():
        host = open_listener()
        await host.start()
        pending = asyncio.create_task(host.wait_for_worker(binding.worker_id, timeout_seconds=30))
        await asyncio.sleep(0)
        await host.close()
        with pytest.raises(ProviderError):
            await asyncio.wait_for(pending, 2)

    asyncio.run(scenario())


def test_open_listener_rejects_worker_identity_it_could_not_address_and_holds_no_slot(binding):
    async def scenario():
        host = open_listener(max_connections=1)
        await host.start()
        stop = asyncio.Event()

        async def dispatch(command):
            return reply(command)

        unaddressable = worker(binding, host, dispatch)
        unaddressable.registration = replace(unaddressable.registration, worker_id="my worker")
        task = None
        try:
            with pytest.raises(KhaiError):
                await asyncio.wait_for(unaddressable._connect_and_serve(), 2)
            task = asyncio.create_task(worker(binding, host, dispatch).run(stop))
            assert await host.wait_for_worker(binding.worker_id) == registration(binding)
        finally:
            stop.set()
            if task is not None:
                await task
            await host.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("worker_id", ["", "has space", None, 7])
def test_open_listener_rejects_invalid_worker_identity_lookup(worker_id):
    host = open_listener()
    for lookup in (host.transport, host.is_connected):
        with pytest.raises(ValidationError):
            lookup(worker_id)
    with pytest.raises(ValidationError):
        asyncio.run(host.wait_for_worker(worker_id))


def test_open_listener_has_no_configured_bindings():
    with pytest.raises(ValidationError) as failure:
        open_listener().binding("worker-1")
    assert failure.value.code == "unknown_worker"


def test_empty_binding_allowlist_is_rejected_instead_of_opening_enrollment():
    with pytest.raises(ValidationError) as failure:
        HostWorkerListener("127.0.0.1", 0, workers=())
    assert failure.value.code == "invalid_worker_bindings"


def test_configured_listener_is_not_open(binding):
    assert not listener(binding).open_enrollment


def test_drain_cancellation_does_not_cancel_accepted_dispatch(binding):
    async def scenario():
        entered, finish = asyncio.Event(), asyncio.Event()
        effects = []

        async def dispatch(command):
            entered.set()
            await finish.wait()
            effects.append(command.request_id)
            return reply(command)

        host = listener(binding)
        await host.start()
        stop = asyncio.Event()
        connection = worker(binding, host, dispatch)
        running = asyncio.create_task(connection.run(stop))
        try:
            await host.wait_for_worker(binding.worker_id)
            pending = asyncio.create_task(host.transport(binding.worker_id).call(request(binding)))
            await entered.wait()
            stop.set()
            await running
            with pytest.raises(ProviderError):
                await pending
            draining = asyncio.create_task(connection.drain())
            await asyncio.sleep(0)
            draining.cancel()
            await asyncio.sleep(0)
            assert not draining.done()
            finish.set()
            with pytest.raises(asyncio.CancelledError):
                await draining
            assert effects == ["request-1"]
        finally:
            finish.set()
            stop.set()
            await running
            await connection.drain()
            await host.close()

    asyncio.run(scenario())


def test_reconnect_continues_after_multiple_disconnects(binding):
    async def scenario():
        async def dispatch(command):
            return reply(command)

        host = listener(binding)
        await host.start()
        stop = asyncio.Event()
        connection = worker(
            binding,
            host,
            dispatch,
            reconnect_delay_seconds=0.6,
        )
        running = asyncio.create_task(connection.run(stop))
        try:
            await host.wait_for_worker(binding.worker_id)
            for _ in range(3):
                old = host._connections[binding.worker_id]
                # Observe a validated heartbeat rather than racing a fixed sleep.
                await wait_until(lambda: connection._healthy_connection)
                old.channel.abort()
                await wait_until(
                    lambda: (
                        host.is_connected(binding.worker_id)
                        and host._connections[binding.worker_id] is not old
                    )
                )
                assert not running.done()
                assert await host.transport(binding.worker_id).call(request(binding)) == reply(
                    request(binding)
                )
        finally:
            stop.set()
            await running
            await host.close()

    asyncio.run(scenario())


def test_registration_and_disconnect_are_logged_with_the_host_address(binding, caplog):
    caplog.set_level(logging.INFO, logger="khai.integrations")

    async def scenario():
        async def dispatch(command):
            return reply(command)

        host = listener(binding)
        await host.start()
        port = host.bound_port
        stop = asyncio.Event()
        connection = worker(binding, host, dispatch)
        running = asyncio.create_task(connection.run(stop))
        try:
            await host.wait_for_worker(binding.worker_id)
            await wait_until(lambda: connection._healthy_connection)
            old = host._connections[binding.worker_id]
            old.channel.abort()
            await wait_until(
                lambda: (
                    host.is_connected(binding.worker_id)
                    and host._connections[binding.worker_id] is not old
                )
            )
        finally:
            stop.set()
            await running
            await host.close()
        return port

    port = asyncio.run(scenario())
    address = f"127.0.0.1:{port}"
    connecting = [m for m in caplog.messages if m.startswith("Connecting")]
    # The count restarts after a healthy connection, so the reconnect is attempt 1 again.
    assert connecting == [f"Connecting to host {address} as worker worker-1 (attempt 1)"] * 2
    registered = f"Registered with host {address} as worker worker-1 (lease 0.5s)"
    assert caplog.messages.count(registered) == 2
    disconnects = [m for m in caplog.messages if m.startswith("Disconnected from host")]
    assert len(disconnects) == 1
    assert disconnects[0].startswith(f"Disconnected from host {address} (")


def unused_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_an_unreachable_host_is_logged_once_with_its_reason_while_retrying(binding, caplog):
    caplog.set_level(logging.INFO, logger="khai.integrations")
    port = unused_port()
    attempts = []

    async def scenario():
        async def dispatch(command):
            return reply(command)

        connection = WorkerConnection(
            registration(binding),
            "127.0.0.1",
            port,
            dispatch=dispatch,
            heartbeat_interval_seconds=0.02,
            connect_timeout_seconds=0.3,
            reconnect_delay_seconds=0.01,
            expected_host_timeout_seconds=0.5,
        )
        connect = connection._connect_and_serve

        async def counted():
            attempts.append(None)
            await connect()

        connection._connect_and_serve = counted
        stop = asyncio.Event()
        running = asyncio.create_task(connection.run(stop))
        await wait_until(lambda: len(attempts) >= 3)
        stop.set()
        await running

    asyncio.run(scenario())
    connecting = [m for m in caplog.messages if m.startswith("Connecting")]
    assert connecting == [
        f"Connecting to host 127.0.0.1:{port} as worker worker-1 (attempt {number})"
        for number in range(1, len(attempts) + 1)
    ]
    failures = [m for m in caplog.messages if m.startswith("Cannot connect")]
    assert failures == [
        f"Cannot connect to host 127.0.0.1:{port} (ECONNREFUSED, attempt 1); retrying in 0.0s"
    ]


def test_reconnect_backoff_outlasts_stale_registration_without_takeover(binding):
    async def scenario():
        async def dispatch(command):
            return reply(command)

        host = listener(binding)
        host.heartbeat_timeout_seconds = 0.35
        await host.start()
        stale = await connected_channel(host, binding)
        old = host._connections[binding.worker_id]
        stop = asyncio.Event()
        connection = worker(binding, host, dispatch)
        connection.registration = replace(connection.registration, instance_id="replacement")
        running = asyncio.create_task(connection.run(stop))
        try:
            await asyncio.sleep(0.1)
            assert host._connections[binding.worker_id] is old
            assert not running.done()
            await wait_until(
                lambda: (
                    host.is_connected(binding.worker_id)
                    and host._connections[binding.worker_id].registration.instance_id == "replacement"
                ),
                timeout=1.5,
            )
            assert await host.transport(binding.worker_id).call(request(binding)) == reply(
                request(binding)
            )
        finally:
            stop.set()
            await running
            await stale.close()
            await host.close()

    asyncio.run(scenario())


def test_late_reply_releases_abandoned_correlation_below_capacity(binding, monkeypatch):
    import khai.integrations.compute.connections as module

    monkeypatch.setattr(module, "_MAX_PENDING_REQUESTS", 2)

    async def scenario():
        finish = asyncio.Event()

        async def dispatch(command):
            await finish.wait()
            return reply(command)

        host = listener(binding)
        host.request_timeout_seconds = 0.05
        await host.start()
        stop = asyncio.Event()
        connection = worker(binding, host, dispatch)
        running = asyncio.create_task(connection.run(stop))
        try:
            await host.wait_for_worker(binding.worker_id)
            with pytest.raises(ProviderError):
                await host.transport(binding.worker_id).call(request(binding))
            channel = host._connections[binding.worker_id]
            assert len(channel.abandoned) == 1
            with pytest.raises(ConflictError):
                await host.transport(binding.worker_id).call(request(binding))
            finish.set()
            await connection.drain()
            await wait_until(lambda: not channel.abandoned)
            assert await host.transport(binding.worker_id).call(request(binding, "next")) == reply(
                request(binding, "next")
            )
        finally:
            finish.set()
            stop.set()
            await running
            await connection.drain()
            await host.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("value", [0, -1, True, float("nan")])
def test_listener_rejects_invalid_registration_deadline(binding, value):
    with pytest.raises(ValidationError):
        listener(binding, registration_timeout_seconds=value)


@pytest.mark.parametrize("value", [0, -1, True, 4097])
def test_listener_rejects_invalid_registration_capacity(binding, value):
    with pytest.raises(ValidationError):
        listener(binding, max_pending_registrations=value)


@pytest.mark.parametrize("interruption", ["cancel", "timeout"])
def test_unsent_interrupted_call_does_not_consume_a_correlation_slot(binding, interruption):
    async def scenario():
        host = listener(binding, heartbeat_timeout_seconds=3, request_timeout_seconds=0.3)
        await host.start()
        channel = await connected_channel(host, binding)
        registered = host._connections[binding.worker_id]
        host_channel = registered.channel
        await host_channel._write_lock.acquire()
        first = asyncio.create_task(host.transport(binding.worker_id).call(request(binding)))
        try:
            await wait_until(lambda: request(binding).request_id in registered.pending)
            if interruption == "cancel":
                first.cancel()
                with pytest.raises(RequestNotSentCancelled):
                    await first
            else:
                with pytest.raises(RequestNotSentError):
                    await first
            host_channel._write_lock.release()
            # The command never reached the writer, so this ID is safe to use.
            retry = asyncio.create_task(host.transport(binding.worker_id).call(request(binding)))
            received = await channel.read()
            assert received.value["params"] == request(binding).to_dict()
            await channel.send(
                rpc_result(request(binding).request_id, reply(request(binding)).to_dict())
            )
            assert await retry == reply(request(binding))
            assert host.is_connected(binding.worker_id)
        finally:
            if host_channel._write_lock.locked():
                host_channel._write_lock.release()
            await channel.close()
            await host.close()

    asyncio.run(scenario())


def test_stream_write_failure_still_fails_all_pending_calls(binding, monkeypatch):
    async def scenario():
        host = listener(binding)
        await host.start()
        channel = await connected_channel(host, binding)
        first = asyncio.create_task(host.transport(binding.worker_id).call(request(binding)))
        try:
            await channel.read()
            host_channel = host._connections[binding.worker_id].channel

            async def broken_write(payload, queued):
                raise ConnectionError("test stream failure")

            monkeypatch.setattr(host_channel, "_write", broken_write)
            with pytest.raises(ProviderError) as error:
                await host.transport(binding.worker_id).call(request(binding, "second"))
            assert error.value.info.details["outcome"] == "unknown"
            with pytest.raises(ProviderError):
                await first
            await wait_until(lambda: not host.is_connected(binding.worker_id))
        finally:
            await channel.close()
            await host.close()

    asyncio.run(scenario())


def test_oversized_local_request_leaves_other_calls_and_channel_usable(binding):
    async def scenario():
        entered, finish = asyncio.Event(), asyncio.Event()
        calls = []

        async def dispatch(command):
            calls.append(command.request_id)
            entered.set()
            await finish.wait()
            return reply(command)

        host = listener(binding)
        await host.start()
        stop = asyncio.Event()
        connection = worker(binding, host, dispatch)
        running = asyncio.create_task(connection.run(stop))
        first = None
        try:
            await host.wait_for_worker(binding.worker_id)
            first = asyncio.create_task(host.transport(binding.worker_id).call(request(binding)))
            await entered.wait()
            oversized = replace(
                request(binding, "oversized"),
                project_key=replace(request(binding).project_key, plan_id="p" * MAX_FRAME_BYTES),
            )
            with pytest.raises(RequestNotSentError) as error:
                await host.transport(binding.worker_id).call(oversized)
            assert error.value.code == "worker_frame_too_large"
            assert not error.value.info.retryable
            assert host.is_connected(binding.worker_id)
            assert calls == ["request-1"]
            finish.set()
            assert await first == reply(request(binding))
            assert await host.transport(binding.worker_id).call(request(binding, "later")) == reply(
                request(binding, "later")
            )
        finally:
            finish.set()
            if first is not None:
                await asyncio.gather(first, return_exceptions=True)
            stop.set()
            await running
            await connection.drain()
            await host.close()

    asyncio.run(scenario())


def test_oversized_escaped_log_reply_is_correlated_and_does_not_disconnect(binding):
    from khai.core.contracts.callbacks import ExecutionRef
    from khai.core.contracts.jobs import JobHandle, JobKey, JobLogs

    async def scenario():
        handle = JobHandle(
            key=JobKey(
                scope=binding.scope,
                target_id=binding.target_id,
                execution=ExecutionRef(plan_id="p", project_id="q", run_id="r", job_id="j"),
            ),
            submission_key="s",
            request_digest="a" * 64,
        )
        entered, finish = asyncio.Event(), asyncio.Event()

        async def dispatch(command):
            if command.action is WorkerAction.LOGS:
                return WorkerReply(
                    request_id=command.request_id,
                    action=command.action,
                    logs=JobLogs(handle=handle, text="\x01" * 262144),
                )
            entered.set()
            await finish.wait()
            return reply(command)

        host = listener(binding)
        await host.start()
        stop = asyncio.Event()
        connection = worker(binding, host, dispatch)
        running = asyncio.create_task(connection.run(stop))
        first = None
        try:
            await host.wait_for_worker(binding.worker_id)
            first = asyncio.create_task(host.transport(binding.worker_id).call(request(binding)))
            await entered.wait()
            logs_request = WorkerRequest(
                request_id="logs", action=WorkerAction.LOGS, handle=handle, max_bytes=262144
            )
            result = await host.transport(binding.worker_id).call(logs_request)
            assert result.request_id == "logs"
            assert result.error.code == "worker_reply_too_large"
            assert result.admission is None
            assert host.is_connected(binding.worker_id)
            finish.set()
            assert await first == reply(request(binding))
        finally:
            finish.set()
            if first is not None:
                await asyncio.gather(first, return_exceptions=True)
            stop.set()
            await running
            await connection.drain()
            await host.close()

    asyncio.run(scenario())


def test_duplicate_and_capacity_refusals_are_logged_with_an_escaped_request_id(binding, caplog):
    caplog.set_level(logging.INFO, logger="khai.integrations")
    forged = "request\nWARNING forged line"

    async def scenario():
        host = listener(binding)
        await host.start()
        replies = []

        async def dispatch(command):
            await asyncio.Event().wait()  # Keeps the first request running.

        class Uplink:
            open = True

            def send(self, frame):
                replies.append(WorkerReply.from_dict(frame.value["result"]))

        connection = worker(binding, host, dispatch, max_inflight_requests=1)
        try:
            await connection._admit(Uplink(), request(binding))
            await connection._admit(Uplink(), request(binding))
            await connection._admit(Uplink(), request(binding, forged))
        finally:
            running = tuple(connection._commands.values())
            for task in running:
                task.cancel()
            await asyncio.gather(*running, return_exceptions=True)
            await host.close()
        return [result.error.code for result in replies]

    assert asyncio.run(scenario()) == ["worker_request_pending", "worker_request_limit"]
    assert [m for m in caplog.messages if m.startswith("Refused")] == [
        "Refused host request 'request-1' (lookup_project): the same request is still running",
        f"Refused host request {forged!r} (lookup_project): "
        "the limit of 1 in-flight requests is reached",
    ]
    assert not any("\n" in message for message in caplog.messages)


def test_capacity_rejection_uses_handler_but_duplicate_identity_does_not(binding):
    async def scenario():
        host = listener(binding)
        await host.start()
        seen = []
        replies = []

        async def dispatch(command):
            return reply(command)

        async def reject(command, error):
            seen.append((command.request_id, error.code))
            return WorkerReply(request_id=command.request_id, action=command.action, error=error)

        class Uplink:
            open = True

            def send(self, frame):
                replies.append(WorkerReply.from_dict(frame.value["result"]))

        connection = worker(binding, host, dispatch)
        connection.set_rejection_handler(reject)
        try:
            await connection._reject(Uplink(), request(binding), "worker_request_limit", admission=True)
            await connection._reject(Uplink(), request(binding), "worker_request_pending")
            assert seen == [("request-1", "worker_request_limit")]
            assert [result.error.code for result in replies] == [
                "worker_request_limit",
                "worker_request_pending",
            ]
            assert all(result.admission is None for result in replies)
        finally:
            await host.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "lease,expected,heartbeat,code",
    [(0.6, 0.5, 0.02, "worker_lease_mismatch"), (0.02, 0.5, 0.03, "invalid_heartbeat_interval")],
)
def test_registration_checks_actual_lease_before_accepting_work(
    binding, lease, expected, heartbeat, code
):
    async def scenario():
        host = listener(binding)
        host.heartbeat_timeout_seconds = lease
        await host.start()

        async def dispatch(command):
            pytest.fail("Invalid lease configuration must not dispatch")

        connection = worker(
            binding,
            host,
            dispatch,
            expected_host_timeout_seconds=expected,
            heartbeat_interval_seconds=heartbeat,
        )
        try:
            with pytest.raises(ValidationError) as error:
                await connection._connect_and_serve()
            assert error.value.code == code
            await wait_until(lambda: not host.is_connected(binding.worker_id))
        finally:
            await host.close()

    asyncio.run(scenario())


def test_integer_host_lease_is_advertised_as_a_valid_registered_frame(binding):
    async def scenario():
        host = listener(binding)
        host.heartbeat_timeout_seconds = 2
        await host.start()
        channel = None
        try:
            channel = await connected_channel(host, binding)
            assert await host.wait_for_worker(binding.worker_id) == registration(binding)
        finally:
            if channel is not None:
                await channel.close()
            await host.close()

    asyncio.run(scenario())


@pytest.fixture
def binding():
    return WorkerBinding(
        worker_id="worker-1",
        scope=AccessScope(user_id="user", workspace_id="workspace"),
        target_id="gpu-host",
    )


def listener(binding, **kwargs):
    settings = {"heartbeat_timeout_seconds": 0.5, "request_timeout_seconds": 0.5}
    settings.update(kwargs)
    return HostWorkerListener("127.0.0.1", 0, workers=(binding,), **settings)


def worker(binding, host, dispatch, **kwargs):
    settings = dict(
        heartbeat_interval_seconds=0.02,
        connect_timeout_seconds=0.3,
        reconnect_delay_seconds=0.02,
        expected_host_timeout_seconds=host.heartbeat_timeout_seconds,
    )
    settings.update(kwargs)
    return WorkerConnection(
        registration(binding), "127.0.0.1", host.bound_port, dispatch=dispatch, **settings
    )


async def connected_channel(host, binding, selected_registration=None):
    websocket = await connect(f"ws://127.0.0.1:{host.bound_port}", proxy=None)
    channel = WorkerChannel(websocket, timeout_seconds=0.5)
    await channel.send(
        rpc_request(
            "worker.register", (selected_registration or registration(binding)).to_dict(), "register"
        )
    )
    ack = await channel.read()
    assert ack.id == "register"
    assert ack.value["result"]["lease_timeout_seconds"] == float(host.heartbeat_timeout_seconds)
    return channel


def test_websocket_ping_pong_does_not_extend_application_lease(binding):
    async def scenario():
        host = listener(binding)
        host.heartbeat_timeout_seconds = 0.08
        await host.start()
        channel = await connected_channel(host, binding)
        try:
            await channel.websocket.ping()
            await wait_until(lambda: not host.is_connected(binding.worker_id))
        finally:
            await channel.close()
            await host.close()

    asyncio.run(scenario())


def test_initial_host_outage_keeps_reconnecting_until_stopped(binding, monkeypatch):
    async def scenario():
        calls = []
        stop = asyncio.Event()

        async def dispatch(command):
            pytest.fail("Disconnected worker must not dispatch")

        connection = WorkerConnection(
            registration(binding),
            "127.0.0.1",
            1,
            dispatch=dispatch,
            reconnect_delay_seconds=0.001,
        )

        async def unavailable():
            calls.append(None)
            if len(calls) == 9:
                stop.set()
            raise ProviderError("offline", "Host unavailable")

        monkeypatch.setattr(connection, "_connect_and_serve", unavailable)
        await asyncio.wait_for(connection.run(stop), 2)
        assert len(calls) == 9

    asyncio.run(scenario())


def test_only_validated_application_ack_calls_durable_contact_hook(binding):
    async def scenario():
        contacts = []

        async def dispatch(command):
            return reply(command)

        async def contact(observed_at):
            contacts.append(None)

        host = listener(binding)
        await host.start()
        stop = asyncio.Event()
        connection = worker(binding, host, dispatch, on_host_contact=contact)
        running = asyncio.create_task(connection.run(stop))
        try:
            await host.wait_for_worker(binding.worker_id)
            await wait_until(lambda: len(contacts) >= 3)
            stop.set()
            await running
            count = len(contacts)
            await asyncio.sleep(0.05)
            assert len(contacts) == count
        finally:
            stop.set()
            await running
            await host.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "raw,code",
    [
        ('{"jsonrpc":"2.0","method":', -32700),
        ('{"jsonrpc":"1.0","method":"worker.register","id":1}', -32600),
        ('[{"jsonrpc":"2.0","method":"worker.register","id":1}]', -32600),
    ],
)
def test_real_channel_reports_safe_jsonrpc_error_before_registration(binding, raw, code):
    async def scenario():
        from khai.integrations.compute.channel import decode_message

        host = listener(binding)
        await host.start()
        try:
            async with connect(f"ws://127.0.0.1:{host.bound_port}", proxy=None) as socket:
                await socket.send(raw)
                message = decode_message(await socket.recv())
                assert message.id is None
                assert message.value["error"]["code"] == code
                assert not host.is_connected(binding.worker_id)
        finally:
            await host.close()

    asyncio.run(scenario())


def test_notifications_never_execute_commands_and_have_no_response(binding):
    async def scenario():
        from khai.integrations.compute.channel import RpcMessage

        host = listener(binding)
        await host.start()
        channel = await connected_channel(host, binding)
        try:
            await channel.send(
                RpcMessage(
                    {"jsonrpc": "2.0", "method": "worker.heartbeat", "params": {"heartbeat_id": 100}}
                )
            )
            # Notification had no effect on heartbeat ordering or a response.
            await channel.send(rpc_request("worker.heartbeat", {"heartbeat_id": 1}, "heartbeat:1"))
            response = await channel.read()
            assert response.id == "heartbeat:1"
            assert response.value["result"] == {"heartbeat_id": 1}
        finally:
            await channel.close()
            await host.close()

    asyncio.run(scenario())


def test_registration_capacity_timeout_preserves_connected_worker(binding):
    async def scenario():
        host = listener(
            binding, max_connections=1, max_pending_registrations=1, registration_timeout_seconds=0.5
        )
        await host.start()
        stop = asyncio.Event()

        async def dispatch(command):
            return reply(command)

        connection = worker(binding, host, dispatch)
        running = asyncio.create_task(connection.run(stop))
        try:
            await host.wait_for_worker(binding.worker_id)
            async with connect(f"ws://127.0.0.1:{host.bound_port}", proxy=None) as socket:
                await wait_until(lambda: len(host._registering) == 1)
                assert await host.transport(binding.worker_id).call(request(binding)) == reply(
                    request(binding)
                )
                from websockets.exceptions import ConnectionClosed

                with pytest.raises(ConnectionClosed):
                    await asyncio.wait_for(socket.recv(), 1)
            await wait_until(lambda: not host._registering)
            assert host.is_connected(binding.worker_id)
        finally:
            stop.set()
            await running
            await host.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "method,request_id,code,logged",
    [
        (
            "worker.nonexistent",
            "request-1",
            -32601,
            "Refused a host message with unknown method 'worker.nonexistent'",
        ),
        (
            "worker.submit",
            "request-1",
            -32602,
            "Refused an invalid worker.submit command from the host (error=worker_request_mismatch)",
        ),
        (
            "worker.lookup_project",
            "different",
            -32602,
            "Refused an invalid worker.lookup_project command from the host "
            "(error=worker_request_mismatch)",
        ),
    ],
)
def test_worker_rejects_method_action_and_id_mismatch_before_effects(
    binding, method, request_id, code, logged, monkeypatch, caplog
):
    caplog.set_level(logging.INFO, logger="khai.integrations")

    async def scenario():
        seen = []
        observed = asyncio.Event()
        responses = []

        async def dispatch(command):
            seen.append(command)
            return reply(command)

        original = WorkerChannel.read

        async def capture(channel):
            message = await original(channel)
            if "error" in message.value:
                responses.append(message)
                observed.set()
            return message

        monkeypatch.setattr(WorkerChannel, "read", capture)
        host = listener(binding)
        await host.start()
        stop = asyncio.Event()
        connection = worker(binding, host, dispatch)
        running = asyncio.create_task(connection.run(stop))
        try:
            await host.wait_for_worker(binding.worker_id)
            channel = host._connections[binding.worker_id].channel
            await channel.send(rpc_request(method, request(binding).to_dict(), request_id))
            await asyncio.wait_for(observed.wait(), 1)
            assert responses[0].id == request_id
            assert responses[0].value["error"]["code"] == code
            assert seen == []
        finally:
            stop.set()
            await running
            await host.close()

    asyncio.run(scenario())
    assert logged in caplog.messages


def test_worker_does_not_execute_notification_even_when_payload_is_valid(binding):
    async def scenario():
        from khai.integrations.compute.channel import RpcMessage

        seen = []

        async def dispatch(command):
            seen.append(command.request_id)
            return reply(command)

        host = listener(binding)
        await host.start()
        stop = asyncio.Event()
        connection = worker(binding, host, dispatch)
        running = asyncio.create_task(connection.run(stop))
        try:
            await host.wait_for_worker(binding.worker_id)
            channel = host._connections[binding.worker_id].channel
            await channel.send(
                RpcMessage(
                    {
                        "jsonrpc": "2.0",
                        "method": "worker.lookup_project",
                        "params": request(binding, "notification").to_dict(),
                    }
                )
            )
            result = await host.transport(binding.worker_id).call(request(binding, "real-call"))
            assert result == reply(request(binding, "real-call"))
            assert seen == ["real-call"]
        finally:
            stop.set()
            await running
            await host.close()

    asyncio.run(scenario())


def test_boolean_heartbeat_ack_cannot_renew_durable_deadline(binding):
    async def scenario():
        from khai.integrations.compute.channel import rpc_result

        callbacks = []
        sent = asyncio.Event()

        async def dispatch(command):
            pytest.fail("No command should be dispatched")

        async def contact(observed_at):
            callbacks.append(None)

        connection = WorkerConnection(
            registration(binding), "127.0.0.1", 1, dispatch=dispatch, on_host_contact=contact
        )

        class Channel:
            active = True

            async def send(self, message):
                sent.set()

            async def read(self):
                await sent.wait()
                return rpc_result("heartbeat:1", {"heartbeat_id": True})

        with pytest.raises(ValidationError, match="heartbeat"):
            await connection._serve(Channel())
        assert callbacks == []

    asyncio.run(scenario())


def test_cancelled_listener_start_finishes_bind_and_closes_owned_server(binding, monkeypatch):
    import khai.integrations.compute.connections as module

    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()
        closed = []

        class Server:
            def close(self):
                closed.append("close")

            async def wait_closed(self):
                closed.append("settled")

        async def serve(*args, **kwargs):
            entered.set()
            await release.wait()
            return Server()

        monkeypatch.setattr(module, "_library", lambda: (None, serve))
        host = listener(binding)
        starting = asyncio.create_task(host.start())
        await entered.wait()
        starting.cancel()
        await asyncio.sleep(0)
        starting.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await starting
        assert closed == ["close", "settled"]
        assert not host.is_listening
        await host.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("address", ["224.0.0.1", "ff02::1", "localhost", "", None])
def test_listener_rejects_multicast_and_non_ip_bind_addresses(binding, address):
    with pytest.raises(ValidationError, match="explicit"):
        HostWorkerListener(address, 0, workers=(binding,))


@pytest.mark.parametrize("address", ["0.0.0.0", "::", "224.0.0.1", "localhost", "", 7])
def test_advertised_address_must_be_an_explicit_reachable_ip(address):
    with pytest.raises(ValidationError, match="explicit"):
        HostWorkerListener("0.0.0.0", 0, advertise_host=address)


@pytest.mark.parametrize(
    "bind,advertise,expected",
    [
        ("192.0.2.10", None, "192.0.2.10"),
        ("0.0.0.0", None, None),
        ("::", None, None),
        ("0.0.0.0", "192.0.2.10", "192.0.2.10"),
        ("::", "2001:db8::10", "2001:db8::10"),
    ],
)
def test_advertised_address_defaults_to_explicit_bind_address_only(bind, advertise, expected):
    assert HostWorkerListener(bind, 0, advertise_host=advertise).advertise_host == expected


def test_wildcard_listener_accepts_registration_and_routes_calls(binding):
    async def scenario():
        host = HostWorkerListener(
            "0.0.0.0", 0, heartbeat_timeout_seconds=0.5, request_timeout_seconds=0.5
        )
        await host.start()
        stop = asyncio.Event()
        calls = []

        async def dispatch(command):
            calls.append(command.request_id)
            return reply(command)

        task = asyncio.create_task(worker(binding, host, dispatch).run(stop))
        try:
            assert host.bind_host == "0.0.0.0"
            assert host.advertise_host is None
            assert await host.wait_for_worker(binding.worker_id) == registration(binding)
            await host.transport(binding.worker_id).call(request(binding))
            assert calls == ["request-1"]
        finally:
            stop.set()
            await task
            await host.close()

    asyncio.run(scenario())


def test_slow_lifecycle_contact_hook_does_not_block_heartbeat_or_cancel_reply(binding):
    async def scenario():
        lifecycle = asyncio.Lock()
        stopping, release, contact_waiting = asyncio.Event(), asyncio.Event(), asyncio.Event()
        host = listener(binding, heartbeat_timeout_seconds=2, request_timeout_seconds=3)
        await host.start()
        stop = asyncio.Event()

        async def dispatch(command):
            async with lifecycle:
                stopping.set()
                await release.wait()
                return reply(command)

        async def contact(observed_at):
            if lifecycle.locked():
                contact_waiting.set()
            async with lifecycle:
                pass

        connection = worker(
            binding,
            host,
            dispatch,
            on_host_contact=contact,
            connect_timeout_seconds=0.1,
            heartbeat_interval_seconds=0.03,
        )
        running = asyncio.create_task(connection.run(stop))
        pending = None
        try:
            await host.wait_for_worker(binding.worker_id)
            original = host._connections[binding.worker_id]
            pending = asyncio.create_task(host.transport(binding.worker_id).call(request(binding)))
            await asyncio.wait_for(stopping.wait(), 2)
            await asyncio.wait_for(contact_waiting.wait(), 2)
            # Simulate Docker stop exceeding the old connect-timeout heartbeat
            # bound while remaining within the negotiated connection lease.
            await asyncio.sleep(0.4)
            assert host.is_connected(binding.worker_id)
            assert host._connections[binding.worker_id] is original
            assert not pending.done()
            release.set()
            assert await pending == reply(request(binding))
        finally:
            release.set()
            if pending is not None:
                await asyncio.gather(pending, return_exceptions=True)
            stop.set()
            await running
            await connection.drain()
            await host.close()

    asyncio.run(scenario())


def test_registration_is_not_blocked_by_contact_persistence(binding):
    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()
        host = listener(binding, heartbeat_timeout_seconds=2)
        await host.start()
        stop = asyncio.Event()

        async def contact(observed_at):
            entered.set()
            await release.wait()

        async def dispatch(command):
            return reply(command)

        connection = worker(
            binding, host, dispatch, on_host_contact=contact, connect_timeout_seconds=0.1
        )
        running = asyncio.create_task(connection.run(stop))
        try:
            await host.wait_for_worker(binding.worker_id)
            await asyncio.wait_for(entered.wait(), 2)
            original = host._connections[binding.worker_id]
            assert await host.transport(binding.worker_id).call(request(binding)) == reply(
                request(binding)
            )
            await asyncio.sleep(0.3)
            assert host._connections[binding.worker_id] is original
            assert connection._healthy_connection
        finally:
            release.set()
            stop.set()
            await running
            await host.close()

    asyncio.run(scenario())


def test_heartbeat_ack_wait_uses_negotiated_lease_not_connect_timeout(binding):
    async def scenario():
        host = listener(binding, heartbeat_timeout_seconds=2)
        await host.start()
        stop = asyncio.Event()
        delayed = asyncio.Event()

        async def dispatch(command):
            return reply(command)

        connection = worker(binding, host, dispatch, connect_timeout_seconds=0.1)
        running = asyncio.create_task(connection.run(stop))
        try:
            await host.wait_for_worker(binding.worker_id)
            original = host._connections[binding.worker_id]
            send = original.channel.send

            async def delayed_send(message, **kwargs):
                if isinstance(message.id, str) and message.id.startswith("heartbeat:"):
                    delayed.set()
                    await asyncio.sleep(0.3)
                await send(message, **kwargs)

            original.channel.send = delayed_send
            await asyncio.wait_for(delayed.wait(), 2)
            await asyncio.sleep(0.45)
            assert host._connections[binding.worker_id] is original
            assert connection._healthy_connection
        finally:
            stop.set()
            await running
            await host.close()

    asyncio.run(scenario())


def test_jsonrpc_error_only_fails_its_correlated_call(binding):
    from khai.integrations.compute.channel import rpc_error

    async def scenario():
        host = listener(binding)
        await host.start()
        channel = await connected_channel(host, binding)
        failed = asyncio.create_task(
            host.transport(binding.worker_id).call(request(binding, "unsupported"))
        )
        healthy = asyncio.create_task(
            host.transport(binding.worker_id).call(request(binding, "supported"))
        )
        try:
            messages = [await channel.read(), await channel.read()]
            assert {m.id for m in messages} == {"unsupported", "supported"}
            await channel.send(rpc_error("unsupported", -32602, "private remote details"))
            result = await failed
            assert result.error.code == "worker_rpc_rejected"
            assert result.error.details == {"rpc_code": -32602, "outcome": "unknown"}
            assert "private" not in str(result.to_dict())
            assert not healthy.done()
            await channel.send(rpc_result("supported", reply(request(binding, "supported")).to_dict()))
            assert await healthy == reply(request(binding, "supported"))
            assert host.is_connected(binding.worker_id)
        finally:
            await channel.close()
            await asyncio.gather(failed, healthy, return_exceptions=True)
            await host.close()

    asyncio.run(scenario())


def test_registration_busy_error_is_correlated_retryable_and_gracefully_closed(binding):
    from websockets.exceptions import ConnectionClosed

    async def scenario():
        host = listener(binding)
        await host.start()
        existing = await connected_channel(host, binding)
        socket = await connect(f"ws://127.0.0.1:{host.bound_port}", proxy=None)
        duplicate = WorkerChannel(socket, timeout_seconds=1)
        try:
            await duplicate.send(
                rpc_request("worker.register", registration(binding).to_dict(), "duplicate")
            )
            error = await duplicate.read()
            assert error.id == "duplicate"
            assert error.value["error"] == {
                "code": -32001,
                "message": "Worker registration was rejected",
                "data": {"code": "worker_already_connected", "retryable": True},
            }
            with pytest.raises(ConnectionClosed):
                await socket.recv()
            assert socket.close_code == 1013
            assert host.is_connected(binding.worker_id)
        finally:
            await duplicate.close()
            await existing.close()
            await host.close()

    asyncio.run(scenario())


def test_registered_protocol_error_is_delivered_before_protocol_close(binding):
    from websockets.exceptions import ConnectionClosed

    async def scenario():
        host = listener(binding)
        await host.start()
        channel = await connected_channel(host, binding)
        try:
            await channel.websocket.send("{")
            error = await channel.read()
            assert error.value["error"]["code"] == -32700
            with pytest.raises(ConnectionClosed):
                await channel.websocket.recv()
            assert channel.websocket.close_code == 1002
        finally:
            await channel.close()
            await host.close()

    asyncio.run(scenario())


def test_protocol_close_with_pending_command_keeps_selected_close_code(binding):
    from websockets.exceptions import ConnectionClosed

    async def scenario():
        host = listener(binding, heartbeat_timeout_seconds=2, request_timeout_seconds=2)
        await host.start()
        channel = await connected_channel(host, binding)
        pending = asyncio.create_task(host.transport(binding.worker_id).call(request(binding)))
        try:
            assert (await channel.read()).id == request(binding).request_id
            await channel.websocket.send("{")
            error = await channel.read()
            assert error.value["error"]["code"] == -32700
            with pytest.raises(ConnectionClosed):
                await channel.websocket.recv()
            assert channel.websocket.close_code == 1002
            with pytest.raises(ProviderError) as failure:
                await pending
            assert failure.value.info.details == {"outcome": "unknown"}
        finally:
            await channel.close()
            await asyncio.gather(pending, return_exceptions=True)
            await host.close()

    asyncio.run(scenario())


def test_exhausted_abandoned_correlations_disconnect_without_replaying(binding, monkeypatch, caplog):
    import khai.integrations.compute.connections as module

    caplog.set_level(logging.WARNING, logger="khai.integrations")

    async def scenario():
        monkeypatch.setattr(module, "_MAX_PENDING_REQUESTS", 2)
        host = listener(binding, heartbeat_timeout_seconds=2, request_timeout_seconds=0.1)
        await host.start()
        channel = await connected_channel(host, binding)
        pending = []
        replacement = None
        try:
            # Both are sent before either is abandoned: once one is, the host holds new commands back.
            identifiers = ("abandoned-1", "abandoned-2")
            for identifier in identifiers:
                pending.append(
                    asyncio.create_task(host.transport(binding.worker_id).call(request(binding, identifier)))
                )
            assert {(await channel.read()).id for _ in identifiers} == set(identifiers)
            for call in pending:
                with pytest.raises(ProviderError) as failure:
                    await call
                assert failure.value.code == "worker_reply_timeout"
                assert failure.value.info.details["outcome"] == "unknown"
            await wait_until(lambda: not host.is_connected(binding.worker_id))
            replacement = await connected_channel(host, binding)
            fresh = request(binding, "fresh")
            call = asyncio.create_task(host.transport(binding.worker_id).call(fresh))
            pending.append(call)
            # Only explicitly submitted new work is sent after reconnect.
            assert (await replacement.read()).id == "fresh"
            await replacement.send(rpc_result("fresh", reply(fresh).to_dict()))
            assert await call == reply(fresh)
        finally:
            await channel.close()
            if replacement is not None:
                await replacement.close()
            await asyncio.gather(*pending, return_exceptions=True)
            await host.close()

    asyncio.run(scenario())
    disconnects = [m for m in caplog.messages if m.startswith("Worker worker-1 disconnected:")]
    assert disconnects[0].startswith(
        "Worker worker-1 disconnected: 2 commands went unanswered (connected "
    )
    assert disconnects[0].endswith(" s, 2 commands without a reply)")


def test_a_reply_timeout_keeps_the_connection_and_says_so(binding):
    """No reply in time is not a lost connection: it has its own code, names the command and the
    timeout, leaves the outcome unknown and keeps the worker registered on the same connection."""

    async def scenario():
        host = listener(binding, heartbeat_timeout_seconds=3, request_timeout_seconds=0.1)
        await host.start()
        channel = await connected_channel(host, binding)
        registered = host._connections[binding.worker_id]
        try:
            call = asyncio.create_task(host.transport(binding.worker_id).call(request(binding, "slow")))
            assert (await channel.read()).id == "slow"
            with pytest.raises(ProviderError) as failure:
                await call
            assert not isinstance(failure.value, RequestNotSentError)  # it was sent
            assert failure.value.code == "worker_reply_timeout"
            assert failure.value.info.retryable
            assert dict(failure.value.info.details) == {
                "outcome": "unknown",
                "action": "lookup_project",
                "timeout_seconds": 0.1,
            }
            assert "lookup_project within 0.1 s" in failure.value.info.message
            assert host.is_connected(binding.worker_id)
            assert host._connections[binding.worker_id] is registered
        finally:
            await channel.close()
            await host.close()

    asyncio.run(scenario())


def test_new_commands_wait_while_the_worker_runs_ones_the_host_stopped_waiting_for(binding):
    """After a reply timeout the worker may still be running the command: nothing more is sent
    (``worker_busy``, provably not sent) until it answers, so retries cannot pile up behind it."""

    async def scenario():
        host = listener(binding, heartbeat_timeout_seconds=3, request_timeout_seconds=0.1)
        await host.start()
        channel = await connected_channel(host, binding)
        registered = host._connections[binding.worker_id]
        transport = host.transport(binding.worker_id)
        try:
            slow = asyncio.create_task(transport.call(request(binding, "slow")))
            assert (await channel.read()).id == "slow"
            with pytest.raises(ProviderError):
                await slow
            with pytest.raises(RequestNotSentError) as held:
                await transport.call(request(binding, "next"))
            assert held.value.code == "worker_busy"
            assert held.value.info.retryable
            assert held.value.info.details["abandoned"] == 1
            assert "next" not in registered.pending
            # The worker answers the abandoned command, so the next one goes out.
            await channel.send(rpc_result("slow", reply(request(binding, "slow")).to_dict()))
            await wait_until(lambda: not registered.abandoned)
            following = asyncio.create_task(transport.call(request(binding, "next")))
            assert (await channel.read()).id == "next"
            await channel.send(rpc_result("next", reply(request(binding, "next")).to_dict()))
            assert await following == reply(request(binding, "next"))
            assert host._connections[binding.worker_id] is registered
        finally:
            await channel.close()
            await host.close()

    asyncio.run(scenario())


def test_commands_abandoned_long_ago_no_longer_hold_new_ones_back(binding, monkeypatch):
    """A command the worker never answers cannot block it for good: past the busy window new
    commands are sent again, and the old command's late reply is still recognized."""
    import khai.integrations.compute.connections as module

    monkeypatch.setattr(module, "_BUSY_ABANDONED_SECONDS", 0.05)

    async def scenario():
        host = listener(binding, heartbeat_timeout_seconds=3, request_timeout_seconds=0.1)
        await host.start()
        channel = await connected_channel(host, binding)
        registered = host._connections[binding.worker_id]
        transport = host.transport(binding.worker_id)
        try:
            slow = asyncio.create_task(transport.call(request(binding, "slow")))
            assert (await channel.read()).id == "slow"
            with pytest.raises(ProviderError):
                await slow
            await asyncio.sleep(0.06)
            following = asyncio.create_task(transport.call(request(binding, "next")))
            assert (await channel.read()).id == "next"
            await channel.send(rpc_result("next", reply(request(binding, "next")).to_dict()))
            assert await following == reply(request(binding, "next"))
            await channel.send(rpc_result("slow", reply(request(binding, "slow")).to_dict()))
            await wait_until(lambda: not registered.abandoned)
            assert host._connections[binding.worker_id] is registered
        finally:
            await channel.close()
            await host.close()

    asyncio.run(scenario())


def test_late_replies_are_logged_with_how_late_they_came(binding, caplog):
    caplog.set_level(logging.WARNING, logger="khai.integrations")

    async def scenario():
        host = listener(binding, heartbeat_timeout_seconds=3, request_timeout_seconds=0.1)
        await host.start()
        channel = await connected_channel(host, binding)
        registered = host._connections[binding.worker_id]
        transport = host.transport(binding.worker_id)
        try:
            identifiers = ("late-result", "late-error")
            calls = [asyncio.create_task(transport.call(request(binding, name))) for name in identifiers]
            assert {(await channel.read()).id for _ in identifiers} == set(identifiers)
            for call in calls:
                with pytest.raises(ProviderError):
                    await call
            await channel.send(rpc_result("late-result", reply(request(binding, "late-result")).to_dict()))
            await channel.send(rpc_error("late-error", -32603, "Internal error"))
            await wait_until(lambda: not registered.abandoned)
            assert host._connections[binding.worker_id] is registered
        finally:
            await channel.close()
            await host.close()

    asyncio.run(scenario())
    late = [m for m in caplog.messages if m.startswith("Worker worker-1 answered")]
    assert len(late) == 2
    for name, line in zip(("late-result", "late-error"), late, strict=True):
        assert line.startswith("Worker worker-1 answered lookup_project ")
        assert line.endswith(f" s after the host stopped waiting (request '{name}')")


def test_a_worker_disconnect_is_logged_with_why(binding, caplog):
    """The host logs each registered worker's disconnect with its reason: here the worker closing its
    WebSocket, then a worker that stops sending heartbeats past its lease."""
    caplog.set_level(logging.WARNING, logger="khai.integrations")

    async def scenario():
        host = listener(binding, heartbeat_timeout_seconds=0.2)
        await host.start()
        try:
            closing = await connected_channel(host, binding)
            await closing.close()
            await wait_until(lambda: not host.is_connected(binding.worker_id))
            silent = await connected_channel(host, binding)
            try:
                await wait_until(lambda: not host.is_connected(binding.worker_id))
            finally:
                await silent.close()
        finally:
            await host.close()

    asyncio.run(scenario())
    disconnects = [m for m in caplog.messages if m.startswith("Worker worker-1 disconnected:")]
    assert len(disconnects) == 2
    assert re.fullmatch(
        r"Worker worker-1 disconnected: the WebSocket closed \(connected \d+ s\)", disconnects[0]
    )
    assert re.fullmatch(
        r"Worker worker-1 disconnected: worker_heartbeat_timeout: No heartbeat from the worker within "
        r"its 0\.2 s lease \(connected \d+ s\)",
        disconnects[1],
    )


def test_the_worker_logs_a_slow_command_with_its_outcome(binding, monkeypatch, caplog):
    import khai.integrations.compute.connections as module

    monkeypatch.setattr(module, "_SLOW_COMMAND_SECONDS", 0.02)
    caplog.set_level(logging.WARNING, logger="khai.integrations")

    async def scenario():
        async def dispatch(command):
            if command.request_id != "fast":
                await asyncio.sleep(0.05)
            if command.request_id == "failing":
                raise ProviderError("project_not_found", "No such Project")
            return reply(command)

        host = listener(binding)
        await host.start()
        stop = asyncio.Event()
        connection = worker(binding, host, dispatch)
        running = asyncio.create_task(connection.run(stop))
        try:
            await host.wait_for_worker(binding.worker_id)
            transport = host.transport(binding.worker_id)
            for name in ("fast", "slow"):
                assert await transport.call(request(binding, name)) == reply(request(binding, name))
            failed = await transport.call(request(binding, "failing"))
            assert failed.error.code == "project_not_found"
        finally:
            stop.set()
            await running
            await connection.drain()
            await host.close()

    asyncio.run(scenario())
    slow = [m for m in caplog.messages if m.startswith("Host request")]
    assert len(slow) == 2
    assert re.fullmatch(r"Host request 'slow' \(lookup_project\) took \d+\.\d s", slow[0])
    assert re.fullmatch(
        r"Host request 'failing' \(lookup_project\) took \d+\.\d s and failed \(project_not_found\)",
        slow[1],
    )


@pytest.mark.parametrize(
    "reason,retryable,rpc_code",
    [("worker_already_connected", True, -32001), ("worker_binding_mismatch", False, -32602)],
)
def test_correlated_registration_rejection_is_diagnostic_and_closes_normally(
    binding, caplog, reason, retryable, rpc_code
):
    from websockets.asyncio.server import serve

    from khai.integrations.compute.channel import rpc_error

    async def scenario():
        closed = asyncio.Event()
        observed_codes = []

        async def reject(websocket):
            channel = WorkerChannel(websocket, timeout_seconds=1)
            message = await channel.read()
            await channel.send(
                rpc_error(
                    message.id,
                    rpc_code,
                    "private remote message must not be logged",
                    data={"code": reason, "retryable": retryable},
                )
            )
            await websocket.wait_closed()
            observed_codes.append(websocket.close_code)
            closed.set()

        async def dispatch(command):
            pytest.fail("Rejected worker cannot dispatch")

        async with serve(reject, "127.0.0.1", 0) as server:
            connection = WorkerConnection(
                registration(binding),
                "127.0.0.1",
                server.sockets[0].getsockname()[1],
                dispatch=dispatch,
            )
            for _ in range(2):
                closed.clear()
                with pytest.raises(ProviderError) as failure:
                    await connection._connect_and_serve()
                assert failure.value.code == "worker_registration_rejected"
                assert failure.value.info.retryable is retryable
                assert failure.value.info.details == {"reason_code": reason, "rpc_code": rpc_code}
                await asyncio.wait_for(closed.wait(), 1)
            assert observed_codes == [1000, 1000]
            assert caplog.text.count("Worker registration rejected:") == 1
            assert reason in caplog.text
            assert "private remote" not in caplog.text

    asyncio.run(scenario())


def test_contact_hook_preserves_pong_observation_times_during_slow_persistence(binding):
    async def scenario():
        observations = iter((10.0, 20.0, 30.0))
        received, release = asyncio.Event(), asyncio.Event()
        sent, saved = [], []
        clock_calls = []

        def clock():
            value = next(observations)
            clock_calls.append(value)
            if value == 30:
                received.set()
            return value

        async def contact(observed_at):
            await release.wait()
            saved.append(observed_at)

        async def dispatch(command):
            pytest.fail("This connection only exchanges heartbeats")

        class Channel:
            active = True

            async def send(self, message):
                sent.append(message)

            async def read(self):
                await wait_until(lambda: bool(sent))
                message = sent.pop(0)
                if message.id == "heartbeat:4":
                    await asyncio.Event().wait()
                return rpc_result(message.id, message.value["params"])

        connection = WorkerConnection(
            registration(binding),
            "127.0.0.1",
            1,
            dispatch=dispatch,
            on_host_contact=contact,
            contact_clock=clock,
            heartbeat_interval_seconds=0.01,
        )
        serving = asyncio.create_task(connection._serve(Channel()))
        try:
            await asyncio.wait_for(received.wait(), 1)
            assert clock_calls == [10.0, 20.0, 30.0]
            assert saved == []
            release.set()
            await wait_until(lambda: len(saved) == 3)
            assert saved == [10.0, 20.0, 30.0]
        finally:
            serving.cancel()
            await asyncio.gather(serving, return_exceptions=True)

    asyncio.run(scenario())


def test_contact_observation_backlog_is_bounded_and_fails_closed(binding, monkeypatch):
    import khai.integrations.compute.connections as module

    async def scenario():
        monkeypatch.setattr(module, "_MAX_PENDING_CONTACTS", 1)
        saved = []
        sent = asyncio.Queue()

        async def contact(observed_at):
            saved.append(observed_at)
            await asyncio.Event().wait()

        async def dispatch(command):
            pytest.fail("No commands are sent")

        class Channel:
            active = True

            async def send(self, message):
                await sent.put(message)

            async def read(self):
                message = await sent.get()
                return rpc_result(message.id, message.value["params"])

        connection = WorkerConnection(
            registration(binding),
            "127.0.0.1",
            1,
            dispatch=dispatch,
            on_host_contact=contact,
            contact_clock=lambda: 123.0,
            heartbeat_interval_seconds=0.01,
        )
        with pytest.raises(ProviderError) as failure:
            await asyncio.wait_for(connection._serve(Channel()), 1)
        assert failure.value.code == "worker_contact_backlog"
        assert saved == [123.0]

    asyncio.run(scenario())


def test_waiting_for_any_worker_returns_the_first_registration(binding):
    async def scenario():
        async def dispatch(command):
            return reply(command)

        host = listener(binding)
        await host.start()
        stop = asyncio.Event()
        connection = worker(binding, host, dispatch)
        try:
            with pytest.raises(ProviderError) as error:
                await host.wait_for_any_worker(timeout_seconds=0.05)
            assert error.value.code == "worker_connection_unavailable"
            waiting = asyncio.create_task(host.wait_for_any_worker())
            running = asyncio.create_task(connection.run(stop))
            assert await asyncio.wait_for(waiting, 2) == connection.registration
            # Once connected, the call returns at once.
            assert await host.wait_for_any_worker(timeout_seconds=0.05) == connection.registration
        finally:
            stop.set()
            await running
            await host.close()

    asyncio.run(scenario())


def test_closing_the_listener_releases_a_wait_for_any_worker(binding):
    async def scenario():
        host = listener(binding)
        await host.start()
        waiting = asyncio.create_task(host.wait_for_any_worker())
        await asyncio.sleep(0.01)
        await host.close()
        with pytest.raises(ProviderError) as error:
            await asyncio.wait_for(waiting, 1)
        assert error.value.code == "worker_connection_unavailable"

    asyncio.run(scenario())


UPLOADED = "http://10.0.0.5:8333/khaibucket/out/b.png"
PRESIGNED = UPLOADED + "?X-Amz-Signature=signed"
SERVED_KEY, OTHER_KEY, UNSET_KEY = "KHAI_TEST_LLM_KEY", "KHAI_TEST_OTHER_KEY", "KHAI_TEST_UNSET_KEY"


def sent_job(binding, target_id=None, name="j", keys=(SERVED_KEY, OTHER_KEY, UNSET_KEY)):
    """A Job that uploads one object and whose operation reads ``keys``."""
    return JobSpec(
        key=JobKey(
            scope=binding.scope,
            target_id=target_id or binding.target_id,
            execution=ExecutionRef(plan_id="p", project_id="q", run_id="r", job_id=name),
        ),
        submission_key=f"transfer-{name}",
        container=ContainerSpec(image="cv@sha256:" + "a" * 64, argv=("operation",), credentials=keys),
        post_transfers=(ObjectTransfer(direction=TransferDirection.UPLOAD, url=UPLOADED),),
    )


class Jobs:
    """The Jobs that a host has sent and that run."""

    def __init__(self, *jobs):
        self.jobs = {job_handle(job): job for job in jobs}

    def running(self, job):
        return self.jobs.get(job)


def object_url_request(
    binding, target_id=None, request_id="object-url:1", *, name="j", url=UPLOADED, access=ObjectAccess.WRITE
):
    job = job_handle(sent_job(binding, target_id, name))
    return ObjectUrlRequest(request_id=request_id, job=job, url=url, access=access)


class SigningAuthority:
    """Sign every request; ``hold`` keeps the first answer back until it is set."""

    def __init__(self, hold=None):
        self.hold = hold
        self.seen = []

    async def resolve(self, worker, request):
        self.seen.append((worker.worker_id, request.request_id))
        if self.hold is not None and len(self.seen) == 1:
            await self.hold.wait()
        return ObjectUrlReply(
            request_id=request.request_id,
            method="PUT",
            url=PRESIGNED,
            expires_at="2026-11-01T00:15:00Z",
        )


async def never_dispatched(command):
    pytest.fail("The host sent no command in this scenario")


def test_workers_get_presigned_urls_from_their_host_over_the_channel(binding):
    async def scenario():
        authority = SigningAuthority()
        host = listener(binding, object_urls=authority, jobs=Jobs(sent_job(binding)))
        await host.start()
        stop = asyncio.Event()
        connection = worker(binding, host, never_dispatched)
        running = asyncio.create_task(connection.run(stop))
        try:
            await host.wait_for_worker(binding.worker_id)
            replies = await asyncio.gather(
                *(
                    connection.resolve_object_url(
                        object_url_request(binding, request_id=f"object-url:{index}")
                    )
                    for index in range(3)
                )
            )
            await asyncio.sleep(0.1)  # Heartbeats keep flowing alongside the requests.
            assert host.is_connected(binding.worker_id)
            return replies, authority.seen
        finally:
            stop.set()
            await running
            await host.close()

    replies, seen = asyncio.run(scenario())
    assert [reply.url for reply in replies] == [PRESIGNED] * 3
    assert sorted(seen) == [(binding.worker_id, f"object-url:{index}") for index in range(3)]


@pytest.mark.parametrize(
    "signing,asked,code",
    [
        (False, {}, "object_urls_unsupported"),
        (True, {"target_id": "another-gpu-host"}, "worker_binding_mismatch"),
        (True, {"name": "ended"}, "job_not_running"),
        (True, {"url": "http://10.0.0.5:8333/khaibucket/out/a.png"}, "object_not_in_job"),
        (True, {"access": ObjectAccess.READ}, "object_not_in_job"),
    ],
)
def test_refused_object_urls_come_back_as_typed_replies(binding, caplog, signing, asked, code):
    async def scenario():
        authority = SigningAuthority()
        jobs = Jobs(sent_job(binding), sent_job(binding, "another-gpu-host"))
        host = listener(binding, object_urls=authority if signing else None, jobs=jobs)
        await host.start()
        stop = asyncio.Event()
        connection = worker(binding, host, never_dispatched)
        running = asyncio.create_task(connection.run(stop))
        try:
            await host.wait_for_worker(binding.worker_id)
            reply = await connection.resolve_object_url(object_url_request(binding, **asked))
            return reply, authority.seen
        finally:
            stop.set()
            await running
            await host.close()

    reply, seen = asyncio.run(scenario())
    assert (reply.url, reply.error.code) == (None, code)
    assert seen == []  # Nothing is signed that is not in a running Job of this worker.
    job = f"Job 'p/q/r/{asked.get('name', 'j')}'"
    assert f"Refused an object URL to worker {binding.worker_id} for {job} (error={code})" in caplog.text
    assert "khaibucket" not in caplog.text


def test_what_a_worker_calls_its_job_cannot_add_lines_to_the_log(binding, caplog):
    async def scenario():
        host = listener(binding, object_urls=SigningAuthority(), jobs=Jobs())
        asked = object_url_request(binding, name="j\nWARNING a made-up line" + "x" * 5000)
        return await host._object_url(registration(binding), asked)

    assert asyncio.run(scenario()).error.code == "job_not_running"
    (record,) = caplog.records
    assert "\n" not in record.getMessage() and len(record.getMessage()) < 500


def test_a_host_that_gives_workers_something_knows_the_jobs_it_sent():
    for given in ({"object_urls": SigningAuthority()}, {"credentials": (SERVED_KEY,)}):
        with pytest.raises(ValidationError) as error:
            HostWorkerListener("127.0.0.1", 0, **given)
        assert error.value.code == "invalid_worker_listener"


def test_object_url_requests_wait_for_a_connection_and_survive_its_loss(binding):
    async def scenario():
        authority = SigningAuthority(hold=asyncio.Event())
        host = listener(binding, object_urls=authority, jobs=Jobs(sent_job(binding)))
        await host.start()
        stop = asyncio.Event()
        connection = worker(binding, host, never_dispatched)
        # Asked before the worker has connected at all.
        asking = asyncio.create_task(
            connection.resolve_object_url(object_url_request(binding), wait_seconds=5)
        )
        running = asyncio.create_task(connection.run(stop))
        try:
            await wait_until(lambda: authority.seen)
            # The connection drops while the host still holds the first answer back.
            host._connections[binding.worker_id].abort()
            reply = await asyncio.wait_for(asking, 5)
            authority.hold.set()
            return reply, len(authority.seen)
        finally:
            stop.set()
            await running
            await host.close()

    reply, attempts = asyncio.run(scenario())
    assert reply.url == PRESIGNED
    assert attempts == 2  # Signing has no side effect, so the request was simply asked again.


def test_object_url_requests_give_up_when_no_host_answers(binding):
    async def scenario():
        host = listener(binding)
        await host.start()
        port = host.bound_port
        await host.close()
        stop = asyncio.Event()
        connection = WorkerConnection(
            registration(binding),
            "127.0.0.1",
            port,
            dispatch=never_dispatched,
            heartbeat_interval_seconds=0.02,
            connect_timeout_seconds=0.1,
            reconnect_delay_seconds=0.02,
            expected_host_timeout_seconds=0.5,
        )
        running = asyncio.create_task(connection.run(stop))
        try:
            with pytest.raises(ProviderError) as caught:
                await connection.resolve_object_url(object_url_request(binding), wait_seconds=0.2)
            return caught.value
        finally:
            stop.set()
            await running

    failure = asyncio.run(scenario())
    assert (failure.code, failure.info.retryable) == ("object_url_unavailable", True)


def credential_request(binding, key=SERVED_KEY, request_id="credential:1", **job):
    return CredentialRequest(request_id=request_id, job=job_handle(sent_job(binding, **job)), name=key)


def test_workers_get_the_credentials_of_their_jobs_and_nothing_else(binding, monkeypatch, caplog):
    monkeypatch.setenv(SERVED_KEY, "served-secret-value")
    monkeypatch.setenv(OTHER_KEY, "other-secret-value")
    monkeypatch.delenv(UNSET_KEY, raising=False)
    caplog.set_level(logging.DEBUG)

    async def scenario():
        modest = {"name": "modest", "keys": (OTHER_KEY,)}
        jobs = Jobs(sent_job(binding), sent_job(binding, "another-gpu-host"), sent_job(binding, **modest))
        host = listener(binding, credentials=(SERVED_KEY, UNSET_KEY), jobs=jobs)
        await host.start()
        stop = asyncio.Event()
        connection = worker(binding, host, never_dispatched)
        running = asyncio.create_task(connection.run(stop))
        try:
            await host.wait_for_worker(binding.worker_id)
            asked = (
                credential_request(binding),
                credential_request(binding, OTHER_KEY, request_id="credential:2"),
                credential_request(binding, UNSET_KEY, request_id="credential:3"),
                credential_request(binding, target_id="another-gpu-host", request_id="credential:4"),
                credential_request(binding, request_id="credential:5", **modest),
                credential_request(binding, name="ended", request_id="credential:6"),
            )
            return await asyncio.gather(*(connection.resolve_credential(item) for item in asked))
        finally:
            stop.set()
            await running
            await host.close()

    given, *refused = asyncio.run(scenario())
    assert (given.value, given.error) == ("served-secret-value", None)
    assert [reply.error.code for reply in refused] == [
        "credential_not_served",
        "credential_unset",
        "worker_binding_mismatch",
        "credential_not_in_job",
        "job_not_running",
    ]
    assert all(reply.value is None for reply in refused)
    assert "secret-value" not in caplog.text  # Only names and codes are logged.


def test_the_keys_of_the_site_s_own_servers_stay_when_the_user_changes_a_model(binding, monkeypatch):
    """``/model`` replaces ``credentials`` while the gateway runs."""
    monkeypatch.setenv(SERVED_KEY, "served-secret-value")

    async def scenario():
        host = listener(binding, credentials=(OTHER_KEY,), jobs=Jobs(sent_job(binding)))
        host.site_credentials = frozenset({SERVED_KEY})
        host.credentials = frozenset()
        return await host._credential(registration(binding), credential_request(binding))

    reply = asyncio.run(scenario())
    assert (reply.value, reply.error) == ("served-secret-value", None)


@pytest.mark.parametrize("credentials", [("bad-name",), ("",), ["KHAI_LLM_API_KEY"]])
def test_a_host_names_the_credentials_it_gives_out_by_environment_variable(credentials):
    with pytest.raises(ValidationError) as error:
        HostWorkerListener("127.0.0.1", 0, credentials=credentials)
    assert error.value.code == "invalid_worker_credentials"


def test_credential_requests_give_up_when_no_host_answers(binding):
    async def scenario():
        host = listener(binding)
        await host.start()
        port = host.bound_port
        await host.close()
        stop = asyncio.Event()
        connection = WorkerConnection(
            registration(binding),
            "127.0.0.1",
            port,
            dispatch=never_dispatched,
            heartbeat_interval_seconds=0.02,
            connect_timeout_seconds=0.1,
            reconnect_delay_seconds=0.02,
            expected_host_timeout_seconds=0.5,
        )
        running = asyncio.create_task(connection.run(stop))
        try:
            with pytest.raises(ProviderError) as caught:
                await connection.resolve_credential(credential_request(binding), wait_seconds=0.2)
            return caught.value
        finally:
            stop.set()
            await running

    failure = asyncio.run(scenario())
    assert (failure.code, failure.info.retryable) == ("credential_unavailable", True)


class HeldChannel:
    """A fake connection whose writes wait for ``release``; records every write and overlap."""

    def __init__(self):
        self.active = True
        self.aborted = False
        self.incoming: asyncio.Queue = asyncio.Queue()
        self.release = asyncio.Event()
        self.sent = []
        self.writing = 0
        self.most_writing = 0

    async def send(self, message):
        self.writing += 1
        self.most_writing = max(self.most_writing, self.writing)
        try:
            await self.release.wait()
            await asyncio.sleep(0)
            self.sent.append(message)
        finally:
            self.writing -= 1

    async def read(self):
        return await self.incoming.get()

    def abort(self):
        self.active = False
        self.aborted = True


def command(binding, request_id):
    message = request(binding, request_id)
    return rpc_request("worker." + message.action.value, message.to_dict(), request_id)


def connection_for(binding, dispatch, **settings):
    return WorkerConnection(registration(binding), "127.0.0.1", 1, dispatch=dispatch, **settings)


def test_one_tx_task_writes_every_message_in_the_order_it_was_queued(binding):
    async def scenario():
        async def dispatch(command):
            return reply(command)

        channel = HeldChannel()
        channel.release.set()
        serving = asyncio.create_task(connection_for(binding, dispatch)._serve(channel))
        try:
            for index in range(1, 6):
                channel.incoming.put_nowait(command(binding, f"request-{index}"))
            await wait_until(lambda: len(channel.sent) == 6)
        finally:
            serving.cancel()
            await asyncio.gather(serving, return_exceptions=True)
        return [message.id for message in channel.sent], channel.most_writing

    sent, most_writing = asyncio.run(scenario())
    assert sent == ["heartbeat:1"] + [f"request-{index}" for index in range(1, 6)]
    assert most_writing == 1


def test_a_held_write_does_not_stop_the_reader_from_dispatching(binding):
    async def scenario():
        dispatched = asyncio.Event()

        async def dispatch(command):
            dispatched.set()
            return reply(command)

        channel = HeldChannel()
        serving = asyncio.create_task(connection_for(binding, dispatch)._serve(channel))
        try:
            channel.incoming.put_nowait(rpc_request("worker.unknown", {}, "unknown-1"))
            channel.incoming.put_nowait(command(binding, "request-1"))
            await asyncio.wait_for(dispatched.wait(), 1)
            held = (channel.writing, list(channel.sent))
            channel.release.set()
            await wait_until(lambda: len(channel.sent) == 3)
        finally:
            serving.cancel()
            await asyncio.gather(serving, return_exceptions=True)
        return held, {message.id: message for message in channel.sent}

    held, sent = asyncio.run(scenario())
    # The first write was still held, and nothing was sent, when the command was dispatched.
    assert held == (1, [])
    assert set(sent) == {"heartbeat:1", "unknown-1", "request-1"}
    assert sent["unknown-1"].value["error"]["code"] == -32601


def test_a_full_send_queue_closes_the_connection(binding, monkeypatch):
    import khai.integrations.compute.connections as module

    async def scenario():
        monkeypatch.setattr(module, "_SEND_QUEUE_HEADROOM", 1)

        async def dispatch(command):
            pytest.fail("Refused messages are never dispatched")

        channel = HeldChannel()
        for index in range(3):
            channel.incoming.put_nowait(rpc_request("worker.unknown", {}, f"unknown-{index}"))
        connection = connection_for(binding, dispatch, max_inflight_requests=1)
        with pytest.raises(ProviderError) as failure:
            await asyncio.wait_for(connection._serve(channel), 1)
        return failure.value.code, channel.aborted, channel.sent

    code, aborted, sent = asyncio.run(scenario())
    # The held heartbeat and two refusals fill the queue; the third refusal has no room.
    assert (code, aborted, sent) == ("worker_send_backlog", True, [])


def test_the_listener_lists_its_connected_workers_with_their_gpus_in_registration_order():
    """``workers``: each connected worker's registration with the GPUs it reported, the first to register
    first; a worker that left is not listed."""
    scope = AccessScope(user_id="user", workspace_id="workspace")
    first, second = (
        WorkerBinding(worker_id=name, scope=scope, target_id=f"{name}-host") for name in ("w1", "w2")
    )

    async def scenario():
        async def dispatch(command):
            return reply(command)

        host = HostWorkerListener(
            "127.0.0.1",
            0,
            workers=(first, second),
            heartbeat_timeout_seconds=0.5,
            request_timeout_seconds=0.5,
        )
        await host.start()
        a100 = GpuInfo(index=0, name="NVIDIA A100 80GB PCIe", memory_mib=81920)
        gb10 = GpuInfo(index=0, name="NVIDIA GB10", memory_mib=122_571, shared_memory=True)
        settings = dict(
            heartbeat_interval_seconds=0.02, connect_timeout_seconds=0.3, reconnect_delay_seconds=0.02
        )
        stops = [asyncio.Event(), asyncio.Event()]
        workers = [
            WorkerConnection(
                replace(registration(binding), gpus=(gpu,)), "127.0.0.1", host.bound_port, dispatch=dispatch,
                expected_host_timeout_seconds=host.heartbeat_timeout_seconds, **settings,
            )
            for binding, gpu in ((second, gb10), (first, a100))
        ]
        assert host.workers() == ()
        runs = [asyncio.create_task(workers[0].run(stops[0]))]
        await wait_until(lambda: len(host.workers()) == 1)
        runs.append(asyncio.create_task(workers[1].run(stops[1])))
        try:
            await wait_until(lambda: len(host.workers()) == 2)
            listed = [(item.worker_id, item.gpus) for item in host.workers()]
            assert listed == [("w2", (gb10,)), ("w1", (a100,))]
            stops[0].set()
            await runs[0]
            await wait_until(lambda: [item.worker_id for item in host.workers()] == ["w1"])
        finally:
            for stop in stops:
                stop.set()
            await asyncio.gather(*runs)
            await host.close()

    asyncio.run(scenario())


def test_the_gateway_logs_slow_and_failed_worker_commands(binding, monkeypatch, caplog):
    """The gateway logs a worker command that took long or failed, with its action."""
    from khai.integrations.compute import connections

    monkeypatch.setattr(connections, "_HOST_SLOW_CALL_SECONDS", 0.05)

    async def scenario():
        async def dispatch(command):
            if command.request_id == "slow":
                await asyncio.sleep(0.1)
            if command.request_id == "refused":
                return WorkerReply(
                    request_id=command.request_id,
                    action=command.action,
                    error=ProviderError("worker_unavailable", "Worker is not accepting commands").info,
                )
            return reply(command)

        host = listener(binding)
        await host.start()
        stop = asyncio.Event()
        connection = worker(binding, host, dispatch)
        running = asyncio.create_task(connection.run(stop))
        try:
            await host.wait_for_worker(binding.worker_id)
            for request_id in ("quick", "slow", "refused"):
                await host.transport(binding.worker_id).call(request(binding, request_id))
        finally:
            stop.set()
            await running
            await connection.drain()
            await host.close()

    with caplog.at_level(logging.WARNING, logger=connections.__name__):
        asyncio.run(scenario())

    messages = [record.getMessage() for record in caplog.records if " command '" in record.getMessage()]
    assert not any("'quick'" in message for message in messages), messages
    assert any("'slow'" in message and "answered after" in message for message in messages), messages
    assert any("'refused'" in message and "failed (worker_unavailable)" in message for message in messages)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Only a worker that logs in with the site's token can connect to the gateway."""

import asyncio
import logging
from contextlib import asynccontextmanager
from functools import partial

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from khai.core.contracts.compute_projects import ProjectKey
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.contracts.workers import WorkerAction, WorkerReply, WorkerRequest
from khai.core.errors import KhaiError, ProviderError, ValidationError
from khai.integrations.compute import connections
from khai.integrations.compute.connections import HostWorkerListener, WorkerConnection
from khai.integrations.compute.logins import SharedToken, read_token
from khai.integrations.compute.workers.settings import SettingsError, login_token

SCOPE = AccessScope(user_id="user", workspace_id="workspace")
OTHER_TOKEN = "another-token-of-the-right-length-0000"
REFUSED_BY_HOST = "Refused a connection"
WHAT_TO_DO = "Set the worker up again with KHAI_WORKER_TOKEN"


@pytest.fixture
def site(tmp_path):
    """The gateway's token, made at its first start."""
    token = SharedToken(tmp_path / "gateway" / "worker-token")
    token.ensure()
    return token


@asynccontextmanager
async def listening(logins, **settings):
    host = HostWorkerListener(
        "127.0.0.1", 0, heartbeat_timeout_seconds=2, request_timeout_seconds=2, logins=logins, **settings
    )
    await host.start()
    try:
        yield host
    finally:
        await host.close()


async def answer(command):
    return WorkerReply(request_id=command.request_id, action=command.action)


@asynccontextmanager
async def running(host, token, worker_id="worker-1"):
    """A worker that keeps trying to connect, and logs in with what ``token()`` gives."""
    connection = WorkerConnection(
        WorkerRegistration(worker_id=worker_id, instance_id="1", scope=SCOPE, target_id=worker_id + "-host"),
        "127.0.0.1",
        host.bound_port,
        dispatch=answer,
        heartbeat_interval_seconds=0.05,
        connect_timeout_seconds=2,
        reconnect_delay_seconds=0.01,
        expected_host_timeout_seconds=host.heartbeat_timeout_seconds,
        token=token,
    )
    stop = asyncio.Event()
    task = asyncio.create_task(connection.run(stop))
    try:
        yield connection
    finally:
        stop.set()
        await task


async def until(check, timeout=5):
    async def wait():
        while not check():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(wait(), timeout)


def lines(caplog, text):
    return [record.getMessage() for record in caplog.records if text in record.getMessage()]


def test_a_worker_with_the_token_registers_and_answers_commands(site):
    async def scenario():
        async with listening(site) as host, running(host, site.read):
            worker = await host.wait_for_worker("worker-1", timeout_seconds=5)
            key = ProjectKey(scope=SCOPE, target_id=worker.target_id, plan_id="p", project_id="q")
            command = WorkerRequest(request_id="r1", action=WorkerAction.LOOKUP_PROJECT, project_key=key)
            assert (await host.transport("worker-1").call(command)).request_id == "r1"

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "headers",
    [
        lambda token: [],
        lambda token: [("Authorization", f"Bearer {OTHER_TOKEN}")],
        lambda token: [("Authorization", "Bearer ")],
        lambda token: [("Authorization", token)],
        lambda token: [("Authorization", f"Basic {token}")],
        lambda token: [("Authorization", f"Bearer {token} {token}")],
        lambda token: [("Authorization", f"Bearer {token[:-1]}")],
        lambda token: [("Authorization", f"Bearer {'é' * 40}")],
        lambda token: [("Authorization", f"Bearer {token}"), ("Authorization", f"Bearer {OTHER_TOKEN}")],
    ],
    ids=["none", "other", "empty", "no scheme", "basic", "twice", "too short", "not ascii", "two headers"],
)
def test_a_peer_without_the_token_is_refused_before_it_can_send_a_message(site, caplog, headers):
    async def scenario():
        async with listening(site) as host:
            for _ in range(3):
                with pytest.raises(InvalidStatus) as refused:
                    await connect(
                        f"ws://127.0.0.1:{host.bound_port}",
                        proxy=None,
                        additional_headers=headers(site.read()),
                    )
                assert refused.value.response.status_code == 401
                assert refused.value.response.headers["WWW-Authenticate"] == "Bearer"
            assert host.workers() == ()

    asyncio.run(scenario())
    # One line, not one for each try: a worker that keeps trying must not fill the gateway's log.
    (line,) = lines(caplog, REFUSED_BY_HOST)
    assert "127.0.0.1" in line and "khai worker token" in line


def test_a_refused_worker_says_once_what_to_do_and_connects_when_its_token_fits(site, tmp_path, caplog):
    own = tmp_path / "worker" / "worker-token"
    own.parent.mkdir()
    own.write_text(OTHER_TOKEN)

    async def scenario():
        async with listening(site) as host, running(host, partial(read_token, own)) as worker:
            await until(lambda: worker._connect_attempts >= 4)
            assert not host.is_connected("worker-1")
            assert len(lines(caplog, WHAT_TO_DO)) == 1
            assert lines(caplog, "(worker_login_refused, attempt 1)")
            own.write_text(site.read() + "\n")  # the admin set the worker up again
            await host.wait_for_worker("worker-1", timeout_seconds=5)

    asyncio.run(scenario())


def test_a_worker_without_a_token_is_told_to_get_one(site, caplog):
    """A worker that was set up before workers logged in."""

    async def scenario():
        async with listening(site) as host, running(host, None) as worker:
            await until(lambda: worker._connect_attempts >= 2)
            assert not host.is_connected("worker-1")

    asyncio.run(scenario())
    assert len(lines(caplog, WHAT_TO_DO)) == 1


def test_a_worker_that_cannot_read_its_token_keeps_trying(site, tmp_path, caplog):
    own = tmp_path / "worker-token"

    async def scenario():
        async with listening(site) as host, running(host, partial(read_token, own)) as worker:
            await until(lambda: worker._connect_attempts >= 2)
            assert lines(caplog, "(worker_token_unavailable, attempt 1)")
            own.write_text(site.read())
            await host.wait_for_worker("worker-1", timeout_seconds=5)

    asyncio.run(scenario())


def test_a_new_token_counts_without_a_restart_and_connected_workers_stay(site, monkeypatch):
    monkeypatch.setattr(connections, "LOGIN_RELOAD_SECONDS", 0.02)

    async def scenario():
        before = site.read()
        async with listening(site) as host, running(host, lambda: before):
            await host.wait_for_worker("worker-1", timeout_seconds=5)
            assert SharedToken(site.path).renew() != before  # as another process does it
            await until(lambda: not site.accepts(before))
            async with (
                running(host, lambda: before, "worker-2") as late,
                running(host, site.read, "worker-3"),
            ):
                await host.wait_for_worker("worker-3", timeout_seconds=5)
                await until(lambda: late._connect_attempts >= 2)
                assert [worker.worker_id for worker in host.workers()] == ["worker-1", "worker-3"]

    asyncio.run(scenario())


def test_the_reading_of_the_token_ends_with_the_listener(site, monkeypatch):
    monkeypatch.setattr(connections, "LOGIN_RELOAD_SECONDS", 0.001)

    async def scenario():
        async with listening(site):
            await asyncio.sleep(0.01)
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(scenario())


def test_peers_without_the_token_take_no_place_of_a_worker(site):
    """Each place for a registration is held for up to ``registration_timeout_seconds``."""

    async def scenario():
        async with listening(site, max_pending_registrations=1, registration_timeout_seconds=30) as host:
            strangers = [
                connect(f"ws://127.0.0.1:{host.bound_port}", proxy=None, close_timeout=0.1) for _ in range(3)
            ]
            opened = await asyncio.gather(*strangers, return_exceptions=True)
            async with running(host, site.read):
                await host.wait_for_worker("worker-1", timeout_seconds=5)
            assert all(isinstance(item, InvalidStatus) for item in opened)

    asyncio.run(scenario())


def test_a_listener_does_not_start_without_a_readable_token(tmp_path):
    async def scenario():
        with pytest.raises(ProviderError) as error:
            async with listening(SharedToken(tmp_path / "worker-token")):
                pass
        assert error.value.code == "worker_token_unavailable"

    asyncio.run(scenario())
    assert not SharedToken(tmp_path / "worker-token").accepts("")


def test_a_token_that_can_no_longer_be_read_stays_valid_and_the_log_says_so_once(site, caplog, monkeypatch):
    monkeypatch.setattr(connections, "LOGIN_RELOAD_SECONDS", 0.005)
    token = site.read()
    text = "The logins known before stay valid"

    async def scenario():
        async with listening(site) as host:
            site.path.unlink()
            await until(lambda: lines(caplog, text))
            async with running(host, lambda: token):
                await host.wait_for_worker("worker-1", timeout_seconds=5)
            await asyncio.sleep(0.05)
            site.path.write_text(OTHER_TOKEN)
            await until(lambda: site.accepts(OTHER_TOKEN))

    asyncio.run(scenario())
    (line,) = lines(caplog, text)
    assert "worker_token_unavailable" in line and str(site.path) in line


def test_a_peer_that_leaves_at_once_leaves_no_error_in_the_log(site, caplog):
    """The WebSocket library logs an internal error when a peer leaves while its login is checked."""

    async def scenario():
        async with listening(site) as host:
            for _ in range(20):
                _, writer = await asyncio.open_connection("127.0.0.1", host.bound_port)
                writer.write(
                    b"GET / HTTP/1.1\r\nHost: h\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                    b"Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
                )
                await writer.drain()
                await asyncio.sleep(0)
                writer.close()
            await asyncio.sleep(0.05)

    asyncio.run(scenario())
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]


def test_no_log_holds_a_token(site, caplog):
    """The WebSocket library writes every header to its debug log, unless it is told not to."""
    caplog.set_level(logging.DEBUG)
    for name in ("websockets", "websockets.client", "websockets.server", "khai", "asyncio"):
        caplog.set_level(logging.DEBUG, logger=name)

    async def scenario():
        async with (
            listening(site) as host,
            running(host, site.read),
            running(host, lambda: OTHER_TOKEN, "w2") as w2,
        ):
            await host.wait_for_worker("worker-1", timeout_seconds=5)
            await until(lambda: w2._connect_attempts >= 2)

    asyncio.run(scenario())
    assert lines(caplog, "Registered with host") and lines(caplog, REFUSED_BY_HOST)
    for token in (site.read(), OTHER_TOKEN):
        assert token not in caplog.text
        assert not any(token in repr(vars(record)) for record in caplog.records)


def test_the_first_start_makes_a_token_that_only_the_gateways_account_can_read(tmp_path):
    token = SharedToken(tmp_path / "work" / "worker-token")
    assert token.ensure()
    first = token.read()
    assert login_token(first) == first
    assert token.path.stat().st_mode & 0o777 == 0o600
    token.path.chmod(0o644)
    assert not token.ensure()
    assert token.read() == first
    assert token.path.stat().st_mode & 0o777 == 0o600
    assert [item.name for item in token.path.parent.iterdir()] == ["worker-token"]
    assert SharedToken(tmp_path / "other" / "worker-token").renew() != first


@pytest.mark.parametrize("content", ["", "short", "with a space " * 4, "x" * 257, "ä" * 40])
def test_a_token_file_that_holds_no_token_is_refused_without_quoting_it(tmp_path, content):
    path = tmp_path / "worker-token"
    path.write_text(content)
    with pytest.raises(KhaiError) as error:
        SharedToken(path).ensure()
    assert error.value.code in ("invalid_worker_token", "worker_token_unavailable")
    assert str(path) in error.value.info.message
    assert not content or content.strip() not in error.value.info.message
    assert path.read_text() == content  # never replaced by itself: the workers may have the right one


def test_a_token_file_that_cannot_be_written_is_a_clear_error(tmp_path):
    (tmp_path / "file").write_text("")
    with pytest.raises(ProviderError) as error:
        SharedToken(tmp_path / "file" / "worker-token").ensure()
    assert error.value.code == "worker_token_unavailable"


@pytest.mark.parametrize(
    "text", ["", "a" * 31, "a" * 257, "a" * 20 + " " + "a" * 20, "a" * 40 + "\nb", "é" * 40]
)
def test_a_login_token_has_one_form(text):
    with pytest.raises(SettingsError) as error:
        login_token(text)
    assert "khai worker token" in str(error.value)
    assert not text or text not in str(error.value)
    assert login_token(f"  {'a' * 32}\n") == "a" * 32


def test_a_token_must_be_given_as_a_function(site):
    async def scenario():
        async with listening(site) as host:
            with pytest.raises(ValidationError):
                async with running(host, "a token"):
                    pass

    asyncio.run(scenario())

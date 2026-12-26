# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The encrypted worker channel: a worker gives its key only to its own host, and never as plain text."""

import asyncio
import logging
import shutil
import ssl
from contextlib import asynccontextmanager

import pytest
from channel_support import SCOPE, certificate, lines, listening, locked_key, running, until
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from khai.core.contracts.compute_projects import ProjectKey
from khai.core.contracts.workers import WorkerAction, WorkerRequest
from khai.core.errors import KhaiError, ValidationError
from khai.integrations.compute.logins import SharedToken, WorkerKeys
from khai.integrations.compute.tls import HostCertificate, HostTls

NAME = "gateway.example"


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """Certificates by what is special about them; ``host`` is the right one."""
    folder = tmp_path_factory.mktemp("certificates")
    return {
        "host": certificate(folder / "host", "127.0.0.1", NAME),
        "other": certificate(folder / "other", "127.0.0.1", NAME),
        "only a name": certificate(folder / "name", NAME),
        "ended": certificate(folder / "ended", "127.0.0.1", days=-1),
    }


@pytest.fixture
def keys(tmp_path):
    return WorkerKeys(tmp_path / "gateway" / "worker-keys.json")


@pytest.fixture
def key(keys):
    """The key of the worker worker-1."""
    return keys.add("worker-1")


def knows(one: HostCertificate, **more) -> HostTls:
    return HostTls(ca_file=one.certificate, **more)


@asynccontextmanager
async def recording(**options):
    """A server that only writes down what it gets: its port, and the bytes."""
    received = bytearray()

    async def record(reader, writer):
        try:
            while part := await reader.read(65536):
                received.extend(part)
        finally:
            writer.close()

    server = await asyncio.start_server(record, "127.0.0.1", 0, **options)
    async with server:
        yield server.sockets[0].getsockname()[1], received


@pytest.mark.parametrize("name", [None, NAME], ids=["by its address", "by a name"])
def test_a_worker_with_a_key_works_over_the_encrypted_channel(keys, key, made, name):
    async def scenario():
        tls = knows(made["host"], name=name)
        async with (
            listening(keys, certificate=made["host"]) as host,
            running(host.bound_port, lambda: key, tls=tls),
        ):
            worker = await host.wait_for_worker("worker-1", timeout_seconds=5)
            project = ProjectKey(scope=SCOPE, target_id=worker.target_id, plan_id="p", project_id="q")
            command = WorkerRequest(request_id="r1", action=WorkerAction.LOOKUP_PROJECT, project_key=project)
            assert (await host.transport("worker-1").call(command)).request_id == "r1"

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("shown", "tls", "why"),
    [
        ("host", lambda made: knows(made["other"]), "self-signed certificate"),
        ("host", lambda made: HostTls(), "self-signed certificate"),
        ("host", lambda made: knows(made["host"], name="other.example"), "not valid for 'other.example'"),
        ("only a name", lambda made: knows(made["only a name"]), "not valid for '127.0.0.1'"),
        ("ended", lambda made: knows(made["ended"]), "certificate has expired"),
    ],
    ids=["another certificate", "unknown to the machine", "another name", "without the address", "ended"],
)
def test_a_host_that_is_not_the_right_one_never_gets_the_key(key, made, caplog, shown, tls, why):
    async def scenario():
        context = made[shown].context()
        async with (
            recording(ssl=context) as (port, received),
            running(port, lambda: key, tls=tls(made)) as worker,
        ):
            await until(lambda: worker._connect_attempts >= 3)
        assert not received

    asyncio.run(scenario())
    (line,) = lines(caplog, "does not accept the certificate of the host")  # said once, not at each attempt
    assert why in line and "KHAI_HOST_CA_FILE" in line and "KHAI_HOST_CERTIFICATE_NAME" in line
    assert lines(caplog, "(host_certificate_refused, attempt 1)")


@pytest.mark.parametrize("known", [["host"], ["other", "host"]], ids=["alone", "after the one before"])
def test_a_worker_connects_as_soon_as_it_has_the_right_certificate(keys, key, made, tmp_path, known):
    """A worker may know several certificates, so a host can get a new one without losing its workers."""
    own = tmp_path / "host-ca.pem"
    shutil.copy(made["other"].certificate, own)

    async def scenario():
        async with (
            listening(keys, certificate=made["host"]) as host,
            running(host.bound_port, lambda: key, tls=HostTls(ca_file=own)) as worker,
        ):
            await until(lambda: worker._connect_attempts >= 2)
            assert not host.is_connected("worker-1")
            # the admin set the worker up again
            own.write_text("".join(made[name].certificate.read_text() for name in known))
            await host.wait_for_worker("worker-1", timeout_seconds=5)

    asyncio.run(scenario())


@pytest.mark.parametrize("content", [None, "", "no certificate"], ids=["no file", "empty", "other text"])
def test_a_worker_without_a_usable_certificate_does_not_connect(key, tmp_path, caplog, content):
    own = tmp_path / "host-ca.pem"
    if content is not None:
        own.write_text(content)
    with pytest.raises(KhaiError) as error:
        HostTls(ca_file=own).context()
    assert error.value.code == "host_ca_unavailable" and str(own) in error.value.info.message

    async def scenario():
        async with (
            recording() as (port, received),
            running(port, lambda: key, tls=HostTls(ca_file=own)) as worker,
        ):
            await until(lambda: worker._connect_attempts >= 3)
            assert not received

    asyncio.run(scenario())
    assert lines(caplog, "(host_ca_unavailable, attempt 1)")


def test_a_key_never_goes_over_the_plain_channel(key, made, caplog):
    async def scenario():
        async with recording() as (port, received):
            async with running(port, lambda: key, tls=knows(made["host"])) as worker:
                await until(lambda: worker._connect_attempts >= 1)
                await until(lambda: received)
            assert received.startswith(b"\x16\x03") and key.encode() not in received  # the start of TLS
            received.clear()
            async with running(port, lambda: key) as worker:  # as if someone had changed its worker.json
                await until(lambda: worker._connect_attempts >= 3)
            assert not received

    asyncio.run(scenario())
    (line,) = lines(caplog, "The login of this worker and its channel do not fit")
    assert "Set the worker up again" in line
    assert lines(caplog, "(worker_channel_mismatch, attempt 1)")


def test_the_token_of_a_site_never_goes_over_the_encrypted_channel(tmp_path, made):
    """There every worker needs a key of its own: no worker may be told to use one login for all."""
    site = SharedToken(tmp_path / "worker-token")
    site.ensure()

    async def scenario():
        async with (
            listening(site, certificate=made["host"]) as host,
            running(host.bound_port, site.read, tls=knows(made["host"])) as worker,
        ):
            await until(lambda: worker._connect_attempts >= 2)
            assert host.workers() == ()

    asyncio.run(scenario())


def test_an_encrypted_host_answers_no_plain_worker(keys, tmp_path, made, caplog):
    site = SharedToken(tmp_path / "worker-token")
    site.ensure()

    async def scenario():
        async with (
            listening(keys, certificate=made["host"]) as host,
            running(host.bound_port, site.read) as worker,
        ):
            await until(lambda: worker._connect_attempts >= 3)
            assert host.workers() == ()

    asyncio.run(scenario())
    (line,) = lines(caplog, "The host gave no WebSocket answer")
    assert "khai worker add" in line
    assert lines(caplog, "(host_answer_invalid, attempt 1)")


def test_both_logs_say_what_a_worker_with_a_key_needs_from_a_plain_host(key, tmp_path, made, caplog):
    site = SharedToken(tmp_path / "worker-token")
    site.ensure()

    async def scenario():
        async with (
            # Such a host often waits for the end of a line that never comes.
            listening(site, registration_timeout_seconds=0.1) as host,
            running(host.bound_port, lambda: key, tls=knows(made["host"])),
        ):
            await until(lambda: lines(caplog, "The host opened no encrypted channel"))
            await until(lambda: lines(caplog, "it sent no WebSocket request"))
            await asyncio.sleep(0.3)
            assert host.workers() == ()

    asyncio.run(scenario())
    (line,) = lines(caplog, "The host opened no encrypted channel")
    assert "KHAI_WORKER_LISTENER_CERTIFICATE" in line
    (line,) = lines(caplog, "it sent no WebSocket request")
    assert "127.0.0.1" in line and "KHAI_WORKER_LISTENER_CERTIFICATE" in line
    assert not [record for record in caplog.records if record.exc_info]  # no traceback at each attempt


def test_a_peer_without_a_key_is_refused_before_it_can_send_a_message(keys, key, made, caplog):
    async def scenario():
        async with listening(keys, certificate=made["host"]) as host:
            for headers in ([], [("Authorization", f"Bearer {key[:-1]}")], [("Authorization", key)]):
                with pytest.raises(InvalidStatus) as refused:
                    await connect(
                        f"wss://127.0.0.1:{host.bound_port}",
                        proxy=None,
                        ssl=knows(made["host"]).context(),
                        additional_headers=headers,
                    )
                assert refused.value.response.status_code == 401

    asyncio.run(scenario())
    (line,) = lines(caplog, "Refused a connection")
    assert "khai worker add <worker ID>" in line


def test_neither_side_takes_an_older_tls(keys, key, made, caplog):
    older = made["host"].context()
    older.minimum_version, older.maximum_version = ssl.TLSVersion.TLSv1_2, ssl.TLSVersion.TLSv1_2

    async def scenario():
        async with listening(keys, certificate=made["host"]) as host:
            context = ssl.create_default_context(cafile=str(made["host"].certificate))
            context.maximum_version = ssl.TLSVersion.TLSv1_2
            with pytest.raises((ssl.SSLError, ConnectionResetError)):
                await asyncio.open_connection("127.0.0.1", host.bound_port, ssl=context)
        async with (
            recording(ssl=older) as (port, received),
            running(port, lambda: key, tls=knows(made["host"])) as worker,
        ):
            await until(lambda: worker._connect_attempts >= 2)
            assert not received

    asyncio.run(scenario())
    assert lines(caplog, "(host_tls_failed, attempt 1)")


def test_a_silent_peer_is_dropped_and_takes_no_place_of_a_worker(keys, key, made):
    async def scenario():
        async with listening(
            keys, certificate=made["host"], max_pending_registrations=1, registration_timeout_seconds=0.5
        ) as host:
            silent = [await asyncio.open_connection("127.0.0.1", host.bound_port) for _ in range(3)]
            async with running(host.bound_port, lambda: key, tls=knows(made["host"])):
                await host.wait_for_worker("worker-1", timeout_seconds=5)
            for reader, writer in silent:
                assert await asyncio.wait_for(reader.read(), 5) == b""
                writer.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("files", "code", "text"),
    [
        (lambda made, folder: {"certificate": folder / "none.pem"}, "worker_certificate_unavailable", "none"),
        (lambda made, folder: {"key": folder / "none.pem"}, "worker_certificate_unavailable", "none"),
        (lambda made, folder: {"key": made["other"].key}, "invalid_worker_certificate", "key.pem"),
        (lambda made, folder: {"certificate": made["host"].key}, "invalid_worker_certificate", "key.pem"),
        (
            lambda made, folder: {"key": locked_key(folder / "locked.pem")},
            "invalid_worker_certificate",
            "has a passphrase",
        ),
    ],
    ids=["no certificate", "no key", "another key", "no certificate in it", "passphrase"],
)
def test_a_listener_does_not_start_with_a_certificate_that_it_cannot_use(
    keys, made, tmp_path, files, code, text
):
    host = {"certificate": made["host"].certificate, "key": made["host"].key}
    unusable = HostCertificate(**{**host, **files(made, tmp_path)})

    async def scenario():
        with pytest.raises(KhaiError) as error:
            async with listening(keys, certificate=unusable):
                pass
        assert error.value.code == code and text in error.value.info.message

    asyncio.run(scenario())


@pytest.mark.parametrize("name", ["", "two words", "-gateway", "gateway.", "a/b", "x" * 254, 7])
def test_the_name_in_a_certificate_has_the_form_of_a_name(name):
    with pytest.raises(ValidationError):
        HostTls(name=name)


def test_no_log_holds_a_key(keys, key, made, caplog):
    other = keys.add("worker-2")[:-3] + "abc"
    for name in ("websockets", "websockets.client", "websockets.server", "khai", "asyncio"):
        caplog.set_level(logging.DEBUG, logger=name)

    async def scenario():
        async with (
            listening(keys, certificate=made["host"]) as host,
            running(host.bound_port, lambda: key, tls=knows(made["host"])),
            running(host.bound_port, lambda: other, "worker-2", tls=knows(made["host"])) as refused,
        ):
            await host.wait_for_worker("worker-1", timeout_seconds=5)
            await until(lambda: refused._connect_attempts >= 2)

    asyncio.run(scenario())
    assert lines(caplog, "Registered with host") and lines(caplog, "Refused a connection")
    for secret in (key, other):
        assert secret not in caplog.text
        assert not any(secret in repr(vars(record)) for record in caplog.records)

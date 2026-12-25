# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On the encrypted channel each worker has a key of its own, and the key says which worker it is."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import pytest
from channel_support import SCOPE, certificate, lines, listening, running, until

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.errors import KhaiError, NotFoundError
from khai.integrations.compute import connections
from khai.integrations.compute.logins import WorkerKeys, WorkerLogin
from khai.integrations.compute.tls import HostTls
from khai.integrations.compute.workers.settings import WORKER_KEY_PREFIX, is_worker_key, login_token


@pytest.fixture
def keys(tmp_path):
    return WorkerKeys(tmp_path / "gateway" / "worker-keys.json")


@pytest.fixture(scope="module")
def host_certificate(tmp_path_factory):
    return certificate(tmp_path_factory.mktemp("certificate"), "127.0.0.1")


@pytest.fixture
def encrypted(host_certificate):
    """A host with this certificate, and a worker that knows it."""
    return partial(listening, certificate=host_certificate), partial(
        running, tls=HostTls(ca_file=host_certificate.certificate)
    )


def registration(worker_id="worker-1", target_id="machine-1", scope=SCOPE):
    return WorkerRegistration(worker_id=worker_id, instance_id="1", scope=scope, target_id=target_id)


def login(keys, key) -> WorkerLogin:
    keys.load()
    return keys.login(key)


def refused(code, action, *arguments) -> str:
    """The message of the refusal ``code``."""
    with pytest.raises(KhaiError) as error:
        action(*arguments)
    assert error.value.code == code
    return error.value.info.message


def test_each_worker_gets_a_key_and_the_file_holds_only_digests(keys):
    first, second = keys.add("worker-1"), keys.add("worker-2")
    assert first != second
    for key in (first, second):
        assert is_worker_key(key) and login_token(key) == key
        assert key.removeprefix(WORKER_KEY_PREFIX) not in keys.path.read_text()
    assert keys.path.stat().st_mode & 0o777 == 0o600
    assert list(keys.workers()) == ["worker-1", "worker-2"]
    assert login(keys, first).worker_id == "worker-1"
    assert login(keys, second).worker_id == "worker-2"
    for wrong in ("", first[:-1], first + "a", "a" * 40, "é" * 40, "\udce9" * 40):
        assert keys.login(wrong) is None


def test_a_key_counts_until_its_worker_is_removed(keys):
    key = keys.add("worker-1")
    before = login(keys, key)
    assert keys.valid(before)
    assert "khai worker remove worker-1" in refused("worker_exists", keys.add, "worker-1")

    keys.remove("worker-1")
    assert login(keys, key) is None and not keys.valid(before)
    with pytest.raises(NotFoundError):
        keys.remove("worker-1")

    newer = keys.add("worker-1")
    assert newer != key and login(keys, newer).worker_id == "worker-1"
    assert keys.login(key) is None and not keys.valid(before)


def test_no_key_counts_before_the_file_was_read(keys):
    key = keys.add("worker-1")
    assert WorkerKeys(keys.path).login(key) is None
    empty = WorkerKeys(keys.path.with_name("none-yet.json"))
    empty.load()
    assert empty.workers() == {} and empty.login(key) is None
    assert not empty.valid(WorkerLogin())


def test_a_key_stands_for_one_worker_id(keys):
    first = login(keys, keys.add("worker-1"))
    keys.add("worker-2")
    said = refused("worker_key_mismatch", keys.register, first, registration("worker-2"))
    assert "worker-1" in said and "KHAI_WORKER_ID" in said
    assert keys.workers()["worker-1"].target is None and keys.workers()["worker-2"].target is None


def test_the_first_registration_fixes_the_target_of_a_worker(keys):
    first = login(keys, keys.add("worker-1"))
    keys.register(first, registration())
    keys.register(first, registration())
    assert keys.workers()["worker-1"].target == ("user", "workspace", "machine-1")

    said = refused("worker_target_changed", keys.register, first, registration(target_id="machine-2"))
    assert "machine-1" in said
    other_scope = AccessScope(user_id="other", workspace_id="workspace")
    refused("worker_target_changed", keys.register, first, registration(scope=other_scope))
    assert keys.workers()["worker-1"].target == ("user", "workspace", "machine-1")


def test_no_worker_takes_the_target_of_another_one(keys):
    """A Job names its worker by the target, so it would go to the wrong machine."""
    first, second = keys.add("worker-1"), keys.add("worker-2")
    keys.register(login(keys, first), registration())
    said = refused("worker_target_taken", keys.register, login(keys, second), registration("worker-2"))
    assert "machine-1" in said and "worker worker-1" in said

    other_scope = AccessScope(user_id="other", workspace_id="workspace")
    keys.register(login(keys, second), registration("worker-2", scope=other_scope))  # another target
    keys.remove("worker-1")
    third = keys.add("worker-3")
    keys.register(login(keys, third), registration("worker-3"))  # free again


def test_a_worker_that_is_removed_while_it_connects_does_not_register(keys):
    before = login(keys, keys.add("worker-1"))
    keys.remove("worker-1")
    refused("worker_key_removed", keys.register, before, registration())
    keys.add("worker-1")
    refused("worker_key_removed", keys.register, before, registration())
    assert keys.workers()["worker-1"].target is None


@pytest.mark.parametrize("worker_id", ["", " ", "two words", "a\nb", "x" * 257])
def test_a_worker_id_has_the_form_that_a_registration_takes(keys, worker_id):
    refused("invalid_worker_id", keys.add, worker_id)
    assert not keys.path.exists()


def test_several_processes_may_change_the_file_at_the_same_time(keys):
    names = [f"worker-{number}" for number in range(24)]
    with ThreadPoolExecutor(8) as pool:
        made = dict(zip(names, pool.map(lambda name: WorkerKeys(keys.path).add(name), names), strict=True))
    keys.load()
    assert {name: keys.login(key).worker_id for name, key in made.items()} == {name: name for name in names}


@pytest.mark.parametrize(
    ("content", "code"),
    [
        ("", "invalid_worker_keys"),
        ("[]", "invalid_worker_keys"),
        ('{"schema_version": 1, "workers": {"worker-1": {"key_sha256": "abc"}}}', "invalid_worker_keys"),
        ('{"schema_version": 1, "workers": {}, "more": 1}', "invalid_worker_keys"),
        ('{"schema_version": 2, "workers": []}', "unsupported_schema_version"),
        ("[" * 100_000, "invalid_worker_keys"),
    ],
)
def test_a_file_that_cannot_be_used_is_never_replaced(keys, content, code):
    keys.path.parent.mkdir()
    keys.path.write_text(content)
    for action in (keys.load, partial(keys.add, "worker-2"), partial(keys.remove, "worker-1")):
        assert str(keys.path) in refused(code, action)
    assert keys.path.read_text() == content


def test_a_file_that_cannot_be_read_or_written_is_a_clear_error(keys, tmp_path):
    keys.path.mkdir(parents=True)
    refused("worker_keys_unavailable", keys.load)
    (tmp_path / "file").write_text("")
    refused("worker_keys_unavailable", WorkerKeys(tmp_path / "file" / "worker-keys.json").add, "worker-1")


def test_the_file_of_this_version_stays_readable(keys):
    digest = "b0e6c4a4a8b1ba8ba4b54bd5ef08bf9ed28e7b8f3f3cf1e8c7ae1b4a5fef4c0d"
    keys.path.parent.mkdir()
    keys.path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "workers": {
                    "new": {"key_sha256": digest[::-1], "added_at": "2026-12-25T08:00:00Z"},
                    "known": {
                        "key_sha256": digest,
                        "added_at": "2026-12-25T08:00:00Z",
                        "user_id": "local",
                        "workspace_id": "default",
                        "target_id": "machine-1",
                    },
                },
            }
        )
    )
    assert keys.workers()["known"].target == ("local", "default", "machine-1")
    assert keys.workers()["new"].target is None


def test_a_worker_registers_with_its_key_and_keeps_its_place_while_it_is_away(keys, encrypted, caplog):
    first, second = keys.add("worker-1"), keys.add("worker-2")
    host_with, worker = encrypted

    async def scenario():
        async with host_with(keys) as host:
            async with worker(host.bound_port, lambda: first, "worker-1", target_id="machine-1"):
                await host.wait_for_worker("worker-1", timeout_seconds=5)
            await until(lambda: not host.is_connected("worker-1"))
            async with worker(
                host.bound_port, lambda: second, "worker-2", target_id="machine-1"
            ) as pretender:
                await until(lambda: pretender._connect_attempts >= 3)
                assert host.workers() == ()
            async with worker(host.bound_port, lambda: first, "worker-1", target_id="machine-1"):
                await host.wait_for_worker("worker-1", timeout_seconds=5)

    asyncio.run(scenario())
    (line,) = lines(caplog, "Refused the registration of worker")  # one line, not one for each attempt
    assert "'worker-2'" in line and "worker_target_taken" in line and "machine-1" in line


def test_a_worker_with_the_key_of_another_one_is_refused(keys, encrypted, caplog):
    first = keys.add("worker-1")
    host_with, worker = encrypted

    async def scenario():
        async with host_with(keys) as host, worker(host.bound_port, lambda: first, "worker-2") as other:
            await until(lambda: other._connect_attempts >= 2)
            assert host.workers() == ()

    asyncio.run(scenario())
    (line,) = lines(caplog, "Refused the registration of worker")
    assert "'worker-2'" in line and "worker_key_mismatch" in line


def test_a_removed_worker_is_disconnected_and_the_others_stay(keys, encrypted, caplog, monkeypatch):
    monkeypatch.setattr(connections, "LOGIN_RELOAD_SECONDS", 0.02)
    caplog.set_level("INFO")
    first, second = keys.add("worker-1"), keys.add("worker-2")
    host_with, worker = encrypted

    async def scenario():
        async with (
            host_with(keys) as host,
            worker(host.bound_port, lambda: first) as removed,
            worker(host.bound_port, lambda: second, "worker-2") as other,
        ):
            await host.wait_for_worker("worker-1", timeout_seconds=5)
            await host.wait_for_worker("worker-2", timeout_seconds=5)
            attempts = other._connect_attempts
            WorkerKeys(keys.path).remove("worker-1")  # as another process does it
            await until(lambda: not host.is_connected("worker-1"))
            await until(lambda: removed._connect_attempts >= 2)
            assert [one.worker_id for one in host.workers()] == ["worker-2"]
            assert other._connect_attempts == attempts

            late = WorkerKeys(keys.path).add("worker-3")  # counts without a restart
            async with worker(host.bound_port, lambda: late, "worker-3"):
                await host.wait_for_worker("worker-3", timeout_seconds=5)

    asyncio.run(scenario())
    assert lines(caplog, "its key was removed")
    assert lines(caplog, "The host refused the login of this worker")


def test_a_damaged_file_keeps_the_known_workers_connected(keys, encrypted, caplog, monkeypatch):
    monkeypatch.setattr(connections, "LOGIN_RELOAD_SECONDS", 0.01)
    key = keys.add("worker-1")
    host_with, worker = encrypted

    async def scenario():
        async with host_with(keys) as host, worker(host.bound_port, lambda: key) as connected:
            await host.wait_for_worker("worker-1", timeout_seconds=5)
            keys.path.write_text("damaged")
            await until(lambda: lines(caplog, "The logins known before stay valid"))
            await asyncio.sleep(0.05)
            assert host.is_connected("worker-1") and connected._connect_attempts <= 1

    asyncio.run(scenario())
    (line,) = lines(caplog, "The logins known before stay valid")
    assert "invalid_worker_keys" in line

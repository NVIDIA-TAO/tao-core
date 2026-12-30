# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Files that go over the worker channel: from a worker to its host and on to another worker, over real
connections."""

import asyncio
import hashlib
from contextlib import asynccontextmanager

import pytest

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.jobs import (
    ContainerSpec,
    JobKey,
    JobSpec,
    ObjectTransfer,
    TransferDirection,
    job_handle,
)
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.errors import CapabilityError, KhaiError, ProviderError, ValidationError
from khai.integrations.compute.connections import HostWorkerListener, WorkerConnection
from khai.integrations.compute.object_part_messages import PART_BYTES, ObjectPartRequest
from khai.integrations.compute.object_url_messages import ObjectAccess
from khai.integrations.compute.relay import GatewayFiles
from khai.integrations.compute.workers.transfers import WorkerTransfers

SCOPE = AccessScope(user_id="user", workspace_id="workspace")
PREFIX = "khai://gateway/khai/steps/one/"
URL = f"{PREFIX}result.bin"
CONTENT = bytes(range(256)) * (5 * PART_BYTES // 512)  # two parts and a half
LEASE_SECONDS = 1.0  # a worker without a heartbeat for so long is lost
UPLOAD, DOWNLOAD = TransferDirection.UPLOAD, TransferDirection.DOWNLOAD


def job(worker="w1", name="job", url=URL, direction=UPLOAD, **expected):
    """A Job of ``worker`` that moves one object."""
    return JobSpec(
        key=JobKey(
            scope=SCOPE,
            target_id=f"{worker}-host",
            execution=ExecutionRef(plan_id="p", project_id="q", run_id="r", job_id=name),
        ),
        submission_key=f"submit-{name}",
        container=ContainerSpec(image="cv@sha256:" + "a" * 64, argv=("operation",)),
        pre_transfers=(ObjectTransfer(direction=direction, url=url, **expected),),
    )


class Jobs:
    """The Jobs that the host has sent and that run. ``asked``: how often it was asked for one."""

    def __init__(self):
        self.jobs, self.asked = {}, 0

    def add(self, spec):
        self.jobs[job_handle(spec)] = spec
        return spec

    def running(self, handle):
        self.asked += 1
        return self.jobs.get(handle)


class Site:
    """A host and the workers ``w1`` and ``w2``, each with a data directory of its own."""

    def __init__(self, folder, *, moves_files=True):
        self.folder, self.jobs = folder, Jobs()
        self.files = GatewayFiles(folder / "relay", spare_bytes=0)
        self.host = HostWorkerListener(
            "127.0.0.1",
            0,
            jobs=self.jobs,
            files=self.files if moves_files else None,
            heartbeat_timeout_seconds=LEASE_SECONDS,
        )
        self.connections, self.transfers = {}, {}

    @asynccontextmanager
    async def running(self):
        await self.host.start()
        stop, tasks = asyncio.Event(), []
        for name in ("w1", "w2"):
            (self.folder / name).mkdir()
            connection = self.connections[name] = WorkerConnection(
                WorkerRegistration(worker_id=name, instance_id="1", scope=SCOPE, target_id=f"{name}-host"),
                "127.0.0.1",
                self.host.bound_port,
                dispatch=lambda command: pytest.fail("The host sends no command here"),
                heartbeat_interval_seconds=0.02,
                reconnect_delay_seconds=0.02,
                expected_host_timeout_seconds=LEASE_SECONDS,
            )
            self.transfers[name] = WorkerTransfers(self.folder / name)
            self.transfers[name].bind(connection.resolve_object_url, connection.move_object_part)
            tasks.append(asyncio.create_task(connection.run(stop)))
            await self.host.wait_for_worker(name, timeout_seconds=5)
        try:
            yield self
        finally:
            stop.set()
            await asyncio.gather(*tasks)
            await self.host.close()

    async def move(self, worker, spec):
        transfers = self.transfers[worker]
        transfers.check(spec)
        return await transfers.run(job_handle(self.jobs.add(spec)), spec.pre_transfers)

    def on(self, worker, url=URL):
        """Where the worker keeps the object."""
        return self.folder / worker / url.removeprefix("khai://gateway/")

    def in_transit(self):
        folder = self.files.folder
        return list(folder.iterdir()) if folder.exists() else []

    def leftovers(self):
        """Temporary files on the workers."""
        return [path for name in ("w1", "w2") for path in (self.folder / name).rglob(".khai-transfer-*")]


def put(path, content=CONTENT):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


@pytest.mark.parametrize("content", [CONTENT, CONTENT[:PART_BYTES], b"small", b""])
def test_a_file_goes_from_one_worker_to_the_other(tmp_path, content):
    async def scenario():
        async with Site(tmp_path / "site").running() as site:
            put(site.on("w1"), content)
            site.files.accept(PREFIX)
            (sent,) = await site.move("w1", job())
            here = tmp_path / "here.bin"
            site.files.take({URL: here})
            site.files.discard(PREFIX)
            assert here.read_bytes() == content
            assert (sent.uri, sent.size_bytes, sent.storage_binding) == (URL, len(content), "gateway")
            assert sent.sha256 == hashlib.sha256(content).hexdigest()

            site.files.offer({URL: here})
            expected = {"sha256": sent.sha256, "size_bytes": len(content)}
            await site.move("w2", job("w2", direction=DOWNLOAD, **expected))
            site.files.withdraw([URL])
            assert site.on("w2").read_bytes() == content
            assert site.in_transit() == site.leftovers() == []

    (tmp_path / "site").mkdir()
    asyncio.run(scenario())


def test_a_lost_connection_does_not_start_the_file_again(tmp_path, monkeypatch):
    async def scenario():
        async with Site(tmp_path).running() as site:
            put(site.on("w1"))
            site.files.accept(PREFIX)
            offsets, answer = [], site.files.answer

            def cut_off(request):
                offsets.append(request.offset)
                reply = answer(request)
                if len(offsets) == 2:  # the gateway has the part, and its answer is lost
                    site.host._connections["w1"].channel.abort()
                return reply

            loop = asyncio.get_running_loop()
            monkeypatch.setattr(
                site.files,
                "answer",
                lambda request: asyncio.run_coroutine_threadsafe(called(cut_off, request), loop).result(),
            )
            await site.move("w1", job())
            assert offsets == [0, PART_BYTES, PART_BYTES, 2 * PART_BYTES]
            site.files.take({URL: tmp_path / "here"})
            assert (tmp_path / "here").read_bytes() == CONTENT

    async def called(do, request):
        return do(request)

    asyncio.run(scenario())


def test_heartbeats_pass_while_large_files_move(tmp_path):
    """A worker whose heartbeats wait behind its files would be taken for lost."""
    content = CONTENT * 24  # 30 MiB

    async def scenario():
        async with Site(tmp_path).running() as site:
            urls = [f"{PREFIX}{number}" for number in range(4)]
            site.files.accept(PREFIX)
            for url in urls:
                put(site.on("w1", url), content)
            moves = [site.move("w1", job(name=url[-1], url=url)) for url in urls]
            await asyncio.wait_for(asyncio.gather(*moves), 60)
            assert site.host.is_connected("w1")
            assert site.jobs.asked < 0.2 * 4 * len(content) / PART_BYTES  # not once for each part
            site.files.discard(PREFIX)
            assert site.in_transit() == []

    asyncio.run(scenario())


def part(spec, url=URL, access=ObjectAccess.READ):
    sent = {} if access is ObjectAccess.READ else {"data": "", "total_bytes": 0, "sha256": "a" * 64}
    size = 1 if access is ObjectAccess.READ else 0
    return ObjectPartRequest(
        request_id="part", job=job_handle(spec), url=url, access=access, offset=0, size=size, **sent
    )


@pytest.mark.parametrize(
    "moves_files, asked, code",
    [
        (False, lambda: part(job()), "object_parts_unsupported"),
        (True, lambda: part(job("w2")), "worker_binding_mismatch"),
        (True, lambda: part(job(name="ended")), "job_not_running"),
        (True, lambda: part(job()), "object_not_in_job"),  # the Job uploads it and does not read it
        (True, lambda: part(job(), f"{PREFIX}other", ObjectAccess.WRITE), "object_not_in_job"),
        (True, lambda: part(job(), access=ObjectAccess.WRITE), "object_not_expected"),
    ],
)
def test_a_worker_moves_only_the_files_of_its_own_jobs(tmp_path, caplog, moves_files, asked, code):
    async def scenario():
        async with Site(tmp_path, moves_files=moves_files).running() as site:
            for worker in ("w1", "w2"):
                site.jobs.add(job(worker))
            reply = await site.connections["w1"].move_object_part(asked())
            assert (reply.data, reply.received, reply.error.code) == (None, None, code)
            assert site.in_transit() == []

    asyncio.run(scenario())
    assert "Refused a part of a file to worker w1 for Job 'p/q/r/" in caplog.text
    assert PREFIX not in caplog.text


def test_a_job_that_has_ended_moves_nothing_more(tmp_path, monkeypatch):
    """The host remembers for a moment what a Job may move, and not for longer."""
    from khai.integrations.compute import connections

    monkeypatch.setattr(connections, "_JOB_KNOWN_SECONDS", 0.05)

    async def scenario():
        async with Site(tmp_path).running() as site:
            (tmp_path / "here").write_bytes(b"x")
            site.files.offer({URL: tmp_path / "here"})
            spec = site.jobs.add(job(direction=DOWNLOAD))
            assert (await site.connections["w1"].move_object_part(part(spec))).total_bytes == 1
            site.jobs.jobs.clear()
            await asyncio.sleep(0.1)
            reply = await site.connections["w1"].move_object_part(part(spec))
            assert reply.error.code == "job_not_running"

    asyncio.run(scenario())


def test_a_download_that_goes_wrong_leaves_the_worker_as_it_was(tmp_path):
    async def scenario():
        async with Site(tmp_path).running() as site:
            put(site.on("w1"), b"an older one")
            (tmp_path / "here").write_bytes(CONTENT)
            with pytest.raises(KhaiError) as missing:
                await site.move("w1", job(name="1", direction=DOWNLOAD))
            site.files.offer({URL: tmp_path / "here"})
            with pytest.raises(ProviderError) as damaged:
                await site.move("w1", job(name="2", direction=DOWNLOAD, sha256="a" * 64))
            moving = asyncio.create_task(site.move("w1", job(name="3", direction=DOWNLOAD)))
            while not site.leftovers():
                await asyncio.sleep(0.001)
            moving.cancel()
            with pytest.raises(asyncio.CancelledError):
                await moving
            assert missing.value.code == "object_not_offered"
            assert damaged.value.code == "storage_integrity_mismatch"
            assert site.on("w1").read_bytes() == b"an older one" and site.leftovers() == []

    asyncio.run(scenario())


def test_a_file_that_changes_while_it_is_sent_is_refused(tmp_path):
    async def scenario():
        async with Site(tmp_path).running() as site:
            put(site.on("w1"))
            site.files.accept(PREFIX)
            answer = site.files.answer

            def changed(request):
                put(site.on("w1"), CONTENT + b"more")
                return answer(request)

            site.files.answer = changed
            with pytest.raises(ProviderError) as error:
                await site.move("w1", job())
            assert error.value.code == "worker_file_changed"
            site.files.discard(PREFIX)
            assert site.in_transit() == []

    asyncio.run(scenario())


def test_a_folder_cannot_be_downloaded_from_the_gateway(tmp_path):
    """The gateway lists no files, so a Job names each one."""
    with pytest.raises(ValidationError) as error:
        WorkerTransfers(tmp_path).check(job(url=PREFIX, direction=DOWNLOAD))
    assert error.value.code == "transfer_prefix_unsupported"
    WorkerTransfers(tmp_path).check(job(url=PREFIX))  # a folder can be uploaded


def test_a_worker_without_a_way_to_its_host_says_so(tmp_path):
    transfers = WorkerTransfers(tmp_path)
    transfers.bind(lambda request: None)
    put(tmp_path / "khai/steps/one/result.bin")
    with pytest.raises(CapabilityError) as error:
        asyncio.run(transfers.run(job_handle(job()), job().pre_transfers))
    assert error.value.code == "object_parts_unavailable"


def test_a_host_that_moves_files_knows_the_jobs_it_sent(tmp_path):
    with pytest.raises(ValidationError) as error:
        HostWorkerListener("127.0.0.1", 0, files=GatewayFiles(tmp_path / "relay"))
    assert error.value.code == "invalid_worker_listener"

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The gateway between two workers: what it gives, what it takes, and that it keeps nothing of it."""

import hashlib
import shutil
from types import SimpleNamespace

import pytest

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.jobs import JobKey, JobSpec, ObjectTransfer, TransferDirection, job_handle
from khai.core.contracts.scope import AccessScope
from khai.core.errors import KhaiError
from khai.integrations.compute import relay
from khai.integrations.compute.object_part_messages import ObjectPartRequest, decoded, encoded
from khai.integrations.compute.object_url_messages import ObjectAccess
from khai.integrations.compute.relay import GatewayFiles

PREFIX = "khai://gateway/khai/steps/one/"
URL = f"{PREFIX}part-0"
JOB = job_handle(
    JobSpec(
        key=JobKey(
            scope=AccessScope(user_id="user", workspace_id="workspace"),
            target_id="target",
            execution=ExecutionRef(plan_id="p", project_id="project", run_id="run", job_id="job"),
        ),
        submission_key="submission",
        pre_transfers=(ObjectTransfer(direction=TransferDirection.UPLOAD, url=PREFIX),),
    )
)


@pytest.fixture
def files(tmp_path):
    return GatewayFiles(tmp_path / "relay", spare_bytes=0)


def read(files, url=URL, offset=0, size=4):
    reply = files.answer(
        ObjectPartRequest(
            request_id="r", job=JOB, url=url, access=ObjectAccess.READ, offset=offset, size=size
        )
    )
    return decoded(reply.data), reply.total_bytes


def write(files, content, offset, end, *, url=URL, sha256=None):
    """Bring ``content[offset:end]``; how much the gateway has then."""
    own = hashlib.sha256(content).hexdigest() if end == len(content) else None
    part = content[offset:end]
    return files.answer(
        ObjectPartRequest(
            request_id="r",
            job=JOB,
            url=url,
            access=ObjectAccess.WRITE,
            offset=offset,
            size=len(part),
            data=encoded(part),
            total_bytes=len(content),
            sha256=sha256 or own,
        )
    ).received


def refused(do, *arguments, **options):
    with pytest.raises(KhaiError) as error:
        do(*arguments, **options)
    return error.value.code


def left(files):
    """What is in the relay folder."""
    return sorted(files.folder.iterdir()) if files.folder.exists() else []


# ---- to a worker -------------------------------------------------------------------------------------------
def test_an_offered_file_is_read_where_it_is(files, tmp_path):
    model = tmp_path / "model.pth"
    model.write_bytes(b"0123456789")
    assert refused(read, files) == "object_not_offered"
    files.offer({URL: model})
    assert read(files) == (b"0123", 10)
    assert read(files, offset=8) == (b"89", 10)
    assert read(files, offset=10) == (b"", 10)
    assert left(files) == []  # no copy was made
    files.withdraw([URL])
    assert refused(read, files) == "object_not_offered"


def test_a_file_that_two_steps_offer_stays_until_both_are_done(files, tmp_path):
    model = tmp_path / "model.pth"
    model.write_bytes(b"01")
    files.offer({URL: model})
    files.offer({URL: model})
    files.withdraw([URL])
    assert read(files) == (b"01", 2)
    files.withdraw([URL])
    files.withdraw([URL])  # once more does no harm
    assert refused(read, files) == "object_not_offered"


def test_a_file_that_is_gone_is_no_answer(files, tmp_path):
    files.offer({URL: tmp_path / "gone"})
    assert refused(read, files) == "gateway_file_unavailable"


# ---- from a worker -----------------------------------------------------------------------------------------
def test_a_file_arrives_part_by_part_and_leaves_nothing_behind(files, tmp_path):
    content, target = b"0123456789", tmp_path / "result.bin"
    files.accept(PREFIX)
    assert [write(files, content, start, min(start + 4, 10)) for start in (0, 4, 8)] == [4, 8, 10]
    files.take({URL: target})
    assert target.read_bytes() == content
    assert left(files) == []
    files.discard(PREFIX)
    assert target.read_bytes() == content


def test_an_empty_file_arrives_too(files, tmp_path):
    files.accept(PREFIX)
    assert write(files, b"", 0, 0) == 0
    files.take({URL: tmp_path / "empty"})
    assert (tmp_path / "empty").read_bytes() == b""


def test_a_part_may_come_twice(files, tmp_path):
    """The answer was lost with the connection, so the worker sends the part again."""
    content = b"0123456789"
    files.accept(PREFIX)
    for start, end in ((0, 4), (0, 4), (4, 8), (4, 8), (8, 10), (8, 10)):
        assert write(files, content, start, end) == end
    files.take({URL: tmp_path / "result"})
    assert (tmp_path / "result").read_bytes() == content


def test_a_whole_file_that_comes_twice_in_one_part_stays_whole(files, tmp_path):
    files.accept(PREFIX)
    assert write(files, b"01", 0, 2) == write(files, b"01", 0, 2) == 2
    files.take({URL: tmp_path / "result"})
    assert (tmp_path / "result").read_bytes() == b"01"


def test_a_file_whose_beginning_is_gone_must_come_again(files, tmp_path):
    """For example because the gateway has started again."""
    content = b"0123456789"
    files.accept(PREFIX)
    assert refused(write, files, content, 4, 8) == "object_part_lost"
    write(files, content, 0, 4)
    assert refused(write, files, content, 8, 10) == "object_part_lost"
    assert refused(files.take, {URL: tmp_path / "result"}) == "object_not_received"
    for start, end in ((0, 8), (8, 10)):  # from the beginning, in other parts
        write(files, content, start, end)
    files.take({URL: tmp_path / "result"})
    assert (tmp_path / "result").read_bytes() == content


def test_a_file_that_arrives_damaged_is_deleted(files, tmp_path):
    files.accept(PREFIX)
    assert refused(write, files, b"01", 0, 2, sha256="b" * 64) == "storage_integrity_mismatch"
    assert left(files) == []
    assert refused(files.take, {URL: tmp_path / "result"}) == "object_not_received"


def test_only_expected_files_are_taken(files):
    assert refused(write, files, b"01", 0, 2) == "object_not_expected"
    files.accept(PREFIX)
    other = "khai://gateway/khai/steps/two/part-0"
    assert refused(write, files, b"01", 0, 2, url=other) == "object_not_expected"
    assert left(files) == []


def test_a_name_in_a_url_is_no_path_on_the_gateway(files):
    files.accept("khai://gateway/")
    write(files, b"01", 0, 1, url="khai://gateway/etc/passwd")
    (one,) = left(files)
    assert one.parent == files.folder and len(one.name) == 64


# ---- nothing stays -----------------------------------------------------------------------------------------
def test_discard_deletes_what_has_arrived(files):
    files.accept(PREFIX)
    write(files, b"0123", 0, 2)
    write(files, b"01", 0, 2, url=f"{PREFIX}part-1")
    assert len(left(files)) == 2
    files.discard(PREFIX)
    assert left(files) == []
    assert refused(write, files, b"0123", 2, 4) == "object_not_expected"
    assert left(files) == []


def test_a_new_gateway_deletes_what_the_last_one_left(files):
    files.accept(PREFIX)
    write(files, b"0123", 0, 2)
    assert len(left(files)) == 1
    assert left(GatewayFiles(files.folder)) == []


def test_a_gateway_without_room_says_so_before_it_takes_anything(tmp_path, monkeypatch):
    files = GatewayFiles(tmp_path / "relay", spare_bytes=10)
    monkeypatch.setattr(
        relay, "shutil", SimpleNamespace(disk_usage=lambda _: SimpleNamespace(free=11), rmtree=shutil.rmtree)
    )
    files.accept(PREFIX)
    assert refused(write, files, b"01", 0, 1) == "gateway_disk_full"
    assert left(files) == []
    assert write(files, b"0", 0, 1) == 1

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A Job's downloads and links on the worker: each object is fetched and kept once, and a Job sees it
under names of its own, inside the data directory only."""

import asyncio
import errno
import hashlib
import json
import os
import time

import pytest

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.jobs import (
    ContainerSpec,
    JobKey,
    JobSpec,
    ObjectLinks,
    ObjectTransfer,
    TransferDirection,
    job_handle,
)
from khai.core.contracts.scope import AccessScope
from khai.core.errors import KhaiError, ValidationError
from khai.integrations.compute.object_url_messages import ObjectAccess, ObjectUrlReply
from khai.integrations.compute.workers.transfers import WorkerTransfers

PREFIX = "s3://bucket/khai/"


def sha256(content):
    return hashlib.sha256(content).hexdigest()


class Bucket:
    """Object storage behind presigned URLs."""

    def __init__(self):
        self.objects = {}
        self.downloads = []

    async def resolve(self, request):
        assert request.access is ObjectAccess.READ
        return ObjectUrlReply(
            request_id=request.request_id,
            url=request.url.replace("s3://", "https://storage.invalid/"),
            method="GET",
            expires_at="2026-12-24T12:00:00Z",
        )

    def download(self, url, destination, cancel):
        name = url.replace("https://storage.invalid/", "s3://")
        self.downloads.append(name)
        destination.write(self.objects[name])

    def close(self):
        pass


@pytest.fixture
def bucket():
    return Bucket()


@pytest.fixture
def transfers(tmp_path, bucket):
    (tmp_path / "data").mkdir()
    worker = WorkerTransfers(tmp_path / "data", http_factory=lambda: bucket)
    worker.bind(bucket.resolve)
    return worker


def linking_job(bucket, files, *, name="step", listing=None, sent=None):
    """A Job that reads ``files`` (name -> content) in its own folder ``steps/<name>/inputs/``. ``sent``:
    the contents it downloads (all of them unless given). ``listing``: other names to link."""
    contents = {sha256(content): content for content in files.values()}
    names = listing or {file: sha256(content) for file, content in files.items()}
    listing_url = f"{PREFIX}steps/{name}/inputs.json"
    bucket.objects[listing_url] = json.dumps(names).encode()
    downloads = [ObjectTransfer(direction=TransferDirection.DOWNLOAD, url=listing_url)]
    for digest, content in contents.items():
        bucket.objects[f"{PREFIX}objects/{digest}"] = content
        if sent is None or content in sent:
            downloads.append(
                ObjectTransfer(
                    direction=TransferDirection.DOWNLOAD,
                    url=f"{PREFIX}objects/{digest}",
                    sha256=digest,
                    size_bytes=len(content),
                )
            )
    return JobSpec(
        key=JobKey(
            scope=AccessScope(user_id="user", workspace_id="workspace"),
            target_id="target",
            execution=ExecutionRef(plan_id="plan", project_id="project", run_id="run", job_id=name),
        ),
        submission_key=f"submission-{name}",
        container=ContainerSpec(image="cv@sha256:" + "a" * 64, argv=("operation",)),
        pre_transfers=tuple(downloads),
        links=ObjectLinks(
            listing=listing_url, source=f"{PREFIX}objects/", destination=f"{PREFIX}steps/{name}/inputs/"
        ),
    )


def run(transfers, spec):
    transfers.check(spec)
    return asyncio.run(transfers.run(job_handle(spec), spec.pre_transfers, spec.links))


def refused(transfers, spec):
    with pytest.raises(KhaiError) as error:
        run(transfers, spec)
    return error.value


def test_a_job_reads_each_object_under_its_own_names_without_another_copy(tmp_path, transfers, bucket):
    files = {"dataset/images/a.jpg": b"same", "dataset/images/b.jpg": b"same", "model.pth": b"weights"}
    run(transfers, linking_job(bucket, files))
    folder, objects = tmp_path / "data/khai/steps/step/inputs", tmp_path / "data/khai/objects"
    found = {path.relative_to(folder).as_posix(): path for path in folder.rglob("*") if path.is_file()}
    assert {name: path.read_bytes() for name, path in found.items()} == files
    assert all(path.samefile(objects / sha256(files[name])) for name, path in found.items())
    assert len(list(objects.iterdir())) == 2


def test_a_second_job_does_not_fetch_an_object_again_unless_it_changed_on_the_worker(
    tmp_path, transfers, bucket
):
    run(transfers, linking_job(bucket, {"a.jpg": b"image"}, name="first"))
    held = f"{PREFIX}objects/{sha256(b'image')}"
    assert bucket.downloads.count(held) == 1
    run(transfers, linking_job(bucket, {"b.jpg": b"image"}, name="second"))
    assert bucket.downloads.count(held) == 1
    damaged = tmp_path / "data/khai/objects" / sha256(b"image")
    damaged.unlink()
    damaged.write_bytes(b"other")  # of the same length
    run(transfers, linking_job(bucket, {"c.jpg": b"image"}, name="third"))
    assert bucket.downloads.count(held) == 2
    assert (tmp_path / "data/khai/steps/third/inputs/c.jpg").read_bytes() == b"image"


def test_objects_that_no_job_has_read_for_two_weeks_are_deleted(tmp_path, transfers, bucket):
    """The host sends one again when a Job needs it after all (the next test)."""
    objects, now = tmp_path / "data/khai/objects", time.time()
    contents = {"old": b"old", "recent": b"recent", "read": b"read"}
    run(transfers, linking_job(bucket, contents, name="first"))
    (objects / "notes.txt").write_bytes(b"not an object")
    ages = {sha256(b"old"): 15, sha256(b"recent"): 13, sha256(b"read"): 15, "notes.txt": 99}
    for name, days in ages.items():
        os.utime(objects / name, (now - days * 86400, now - days * 86400))
    run(transfers, linking_job(bucket, {"a": b"read"}, name="second", sent=[]))
    left = {path.name for path in objects.iterdir()}
    assert left == {sha256(b"recent"), sha256(b"read"), "notes.txt"}
    assert (objects / sha256(b"read")).stat().st_mtime >= now - 1  # used just now
    assert (tmp_path / "data/khai/steps/first/inputs/old").read_bytes() == b"old"  # a Job keeps what it reads


def test_a_job_whose_object_is_not_on_the_worker_fails_before_it_links_anything(tmp_path, transfers, bucket):
    """The host believed the worker still holds an object; it can send all of them and try again."""
    error = refused(transfers, linking_job(bucket, {"a.jpg": b"sent", "b.jpg": b"not sent"}, sent=[b"sent"]))
    assert (error.code, error.info.retryable, error.info.details) == (
        "linked_object_missing",
        True,
        {"missing": 1},
    )
    assert list((tmp_path / "data/khai/steps/step/inputs").iterdir()) == []


@pytest.mark.parametrize(
    "listing",
    [
        {"../outside.jpg": sha256(b"image")},
        {"/etc/outside.jpg": sha256(b"image")},
        {"a//b.jpg": sha256(b"image")},
        {"./a.jpg": sha256(b"image")},
        {"": sha256(b"image")},
        {"a\x00.jpg": sha256(b"image")},
        {"a.jpg": "../../../secret"},
        {"a.jpg": sha256(b"image").upper()},
        {"a.jpg": None},
        [sha256(b"image")],
    ],
)
def test_a_listing_that_leads_out_of_the_folders_is_refused(tmp_path, transfers, bucket, listing):
    error = refused(transfers, linking_job(bucket, {"a.jpg": b"image"}, listing=listing))
    assert error.code == "object_links_invalid"
    assert not list(tmp_path.rglob("outside.jpg"))


def test_a_folder_that_links_out_of_the_data_directory_is_refused(tmp_path, transfers, bucket):
    (tmp_path / "outside").mkdir()
    (tmp_path / "data/khai/steps/step/inputs").mkdir(parents=True)
    (tmp_path / "data/khai/steps/step/inputs/images").symlink_to(tmp_path / "outside")
    error = refused(transfers, linking_job(bucket, {"images/a.jpg": b"image"}))
    assert error.code == "worker_path_not_allowed"
    assert list((tmp_path / "outside").iterdir()) == []


def test_a_file_system_without_hard_links_gets_a_copy(tmp_path, transfers, bucket, monkeypatch):
    def no_link(source, target, **options):
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(os, "link", no_link)
    run(transfers, linking_job(bucket, {"a.jpg": b"image"}))
    copy = tmp_path / "data/khai/steps/step/inputs/a.jpg"
    assert copy.read_bytes() == b"image"
    assert not copy.samefile(tmp_path / "data/khai/objects" / sha256(b"image"))
    assert [path.name for path in copy.parent.iterdir()] == ["a.jpg"]  # no temporary file is left


def test_links_never_lie_in_the_folder_of_the_objects(transfers, bucket):
    spec = linking_job(bucket, {"a.jpg": b"image"})
    for destination in (f"{PREFIX}objects/", f"{PREFIX}objects/step/", PREFIX):
        links = ObjectLinks(listing=spec.links.listing, source=spec.links.source, destination=destination)
        with pytest.raises(ValidationError) as error:
            transfers.check(
                JobSpec(
                    key=spec.key,
                    submission_key=spec.submission_key,
                    container=spec.container,
                    pre_transfers=spec.pre_transfers,
                    links=links,
                )
            )
        assert error.value.code == "duplicate_transfer_destination"

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The messages that carry a file between a worker and its host, part by part."""

import json

import pytest

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.jobs import JobKey, JobSpec, ObjectTransfer, TransferDirection, job_handle
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.workers import WORKER_MESSAGE_VERSION
from khai.core.errors import NotFoundError, SchemaVersionError, ValidationError
from khai.integrations.compute.object_part_messages import (
    PART_BYTES,
    ObjectPartReply,
    ObjectPartRequest,
    decoded,
    encoded,
)
from khai.integrations.compute.object_url_messages import ObjectAccess
from khai.integrations.compute.transport import MAX_FRAME_BYTES
from khai.integrations.storage.s3_urls import parse_object_url, parse_transfer_url

URL = "khai://gateway/khai/objects/abc"
READ, WRITE, LIST = ObjectAccess.READ, ObjectAccess.WRITE, ObjectAccess.LIST
SHA256 = "a" * 64
MOVES = (ObjectTransfer(direction=TransferDirection.DOWNLOAD, url=URL),)
JOB = job_handle(
    JobSpec(
        key=JobKey(
            scope=AccessScope(user_id="user", workspace_id="workspace"),
            target_id="target",
            execution=ExecutionRef(plan_id="p", project_id="project", run_id="run", job_id="job"),
        ),
        submission_key="submission",
        pre_transfers=MOVES,
    )
)


def reads(**changes):
    asked = {"request_id": "part:1", "job": JOB, "url": URL, "access": READ, "offset": 0, "size": PART_BYTES}
    return ObjectPartRequest(**{**asked, **changes})


def writes(**changes):
    last = {"access": WRITE, "size": 5, "data": encoded(b"hello"), "total_bytes": 5, "sha256": SHA256}
    return reads(**{**last, **changes})


def test_the_messages_round_trip_in_the_schema_of_the_worker_channel():
    refusal = NotFoundError("object_not_offered", "Not now").info
    records = (
        reads(offset=PART_BYTES),
        writes(),
        writes(total_bytes=9, sha256=None),
        writes(size=0, data="", total_bytes=0),  # an empty file
        ObjectPartReply(request_id="part:1", data=encoded(b"hello"), total_bytes=5),
        ObjectPartReply(request_id="part:1", received=5),
        ObjectPartReply(request_id="part:1", error=refusal),
    )
    for record in records:
        payload = record.to_dict()
        assert payload["schema_version"] == WORKER_MESSAGE_VERSION
        assert type(record).from_dict(payload) == record
        with pytest.raises(SchemaVersionError):
            type(record).from_dict({**payload, "schema_version": WORKER_MESSAGE_VERSION - 1})


def test_the_largest_part_fits_into_one_frame_of_the_channel():
    whole = encoded(b"\xff" * PART_BYTES)
    request = writes(size=PART_BYTES, data=whole, total_bytes=PART_BYTES)
    reply = ObjectPartReply(request_id="r" * 256, data=whole, total_bytes=1 << 50)
    for record in (request, reply):
        assert len(json.dumps(record.to_dict())) < 0.8 * MAX_FRAME_BYTES


def test_the_data_stays_out_of_repr():
    assert encoded(b"hello") not in repr(writes())
    assert encoded(b"hello") not in repr(
        ObjectPartReply(request_id="part:1", data=encoded(b"hello"), total_bytes=5)
    )


@pytest.mark.parametrize(
    "wrong",
    [
        {"url": "s3://bucket/key"},
        {"url": "khai://gateway/khai/"},  # a folder
        {"url": "khai://elsewhere/key"},
        {"access": LIST},
        {"offset": -1},
        {"size": 0},
        {"size": PART_BYTES + 1},
        {"data": ""},
        {"total_bytes": 5},
        {"sha256": SHA256},
        {"request_id": ""},
    ],
)
def test_a_worker_that_reads_asks_for_one_part_of_one_file(wrong):
    with pytest.raises(ValidationError):
        reads(**wrong)


@pytest.mark.parametrize(
    "wrong",
    [
        {"data": None},
        {"total_bytes": None},
        {"total_bytes": 4},
        {"sha256": None},  # the last part has it
        {"total_bytes": 9},  # and only the last one
        {"sha256": "A" * 64},
        {"size": 0, "data": "", "total_bytes": 5, "sha256": None},
    ],
)
def test_a_part_that_a_worker_brings_fits_into_its_file(wrong):
    with pytest.raises(ValidationError):
        writes(**wrong)


@pytest.mark.parametrize(
    "wrong",
    [{}, {"data": ""}, {"total_bytes": 1}, {"received": -1}, {"data": "", "total_bytes": 0, "received": 0}],
)
def test_an_answer_is_one_thing(wrong):
    with pytest.raises(ValidationError):
        ObjectPartReply(request_id="part:1", **wrong)


@pytest.mark.parametrize("text", ["%%%", "aGVsbG8", "é", encoded(b"x" * (PART_BYTES + 1))])
def test_data_that_is_no_part_is_refused(text):
    with pytest.raises(ValidationError):
        decoded(text)


# ---- the URLs ----------------------------------------------------------------------------------------------
def test_a_url_of_the_gateway_is_no_s3_url():
    """Whoever signs URLs or opens a bucket never takes one for a bucket named ``gateway``."""
    target = parse_transfer_url("khai://gateway/khai/steps/")
    assert (target.key, target.is_prefix, target.text) == ("khai/steps/", True, "khai://gateway/khai/steps/")
    assert target.child("a/b.json").text == "khai://gateway/khai/steps/a/b.json"
    assert not target.covers(parse_transfer_url("s3://gateway/khai/steps/a"))
    with pytest.raises(ValidationError):
        parse_object_url("khai://gateway/khai/steps/")
    assert parse_transfer_url("s3://bucket/key") == parse_object_url("s3://bucket/key")


@pytest.mark.parametrize(
    "url", ["khai://other/a", "khai://gateway", "khai://gateway/a/../b", "khai://gateway/a%2f"]
)
def test_other_urls_of_that_kind_are_refused(url):
    with pytest.raises(ValidationError):
        parse_transfer_url(url)

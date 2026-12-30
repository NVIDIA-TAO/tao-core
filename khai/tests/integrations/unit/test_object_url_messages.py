# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The worker's object URL and credential messages: versioned, matched to object or prefix, never
leaking URLs or credential values."""

import pytest

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.jobs import ContainerSpec, JobKey, JobSpec, job_handle
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.workers import WORKER_MESSAGE_VERSION
from khai.core.errors import NotFoundError, SchemaVersionError, ValidationError
from khai.integrations.compute.object_url_messages import (
    CredentialReply,
    CredentialRequest,
    ObjectAccess,
    ObjectUrlReply,
    ObjectUrlRequest,
)

PRESIGNED = "http://10.86.83.44:8333/khaibucket/out/b.png?X-Amz-Signature=secret-signature"


@pytest.fixture
def spec():
    return JobSpec(
        key=JobKey(
            scope=AccessScope(user_id="user", workspace_id="workspace"),
            target_id="target",
            execution=ExecutionRef(plan_id="p", project_id="project", run_id="run", job_id="job"),
        ),
        submission_key="submission",
        container=ContainerSpec(image="cv@sha256:" + "a" * 64, argv=("operation",)),
    )


def _url_request(spec, **changes):
    return ObjectUrlRequest(
        **{
            "request_id": "object-url:1",
            "job": job_handle(spec),
            "url": "http://10.86.83.44:8333/khaibucket/out/b.png",
            "access": ObjectAccess.WRITE,
            **changes,
        }
    )


def _url_reply(**changes):
    return ObjectUrlReply(
        **{
            "request_id": "object-url:1",
            "method": "PUT",
            "url": PRESIGNED,
            "expires_at": "2026-11-01T00:15:00Z",
            **changes,
        }
    )


def test_object_url_messages_round_trip_in_schema_two(spec):
    listing = _url_request(
        spec, url="s3://khaibucket/datasets/", access=ObjectAccess.LIST, continuation="token=="
    )
    refusal = ObjectUrlReply(
        request_id="object-url:1",
        error=NotFoundError("storage_endpoint_unknown", "No credentials for this endpoint").info,
    )
    for record in (_url_request(spec), listing, _url_reply(), refusal):
        payload = record.to_dict()
        assert payload["schema_version"] == 2
        assert type(record).from_dict(payload) == record
        for version in (1, 3):
            with pytest.raises(SchemaVersionError):
                type(record).from_dict({**payload, "schema_version": version})
        with pytest.raises(ValidationError):
            type(record).from_dict({**payload, "extra": True})


def test_presigned_urls_stay_out_of_repr_but_travel_on_the_wire():
    reply = _url_reply()
    assert "secret-signature" not in repr(reply)
    assert reply.to_dict()["url"] == PRESIGNED


@pytest.mark.parametrize(
    "change",
    [
        {"url": "s3://khaibucket/datasets/"},
        {"url": "s3://khaibucket/in/a.png", "access": ObjectAccess.LIST},
        {"url": "gs://khaibucket/in/a.png"},
        {"url": "s3://Not_A_Bucket/in/a.png"},
        {"continuation": "token"},
        {"url": "s3://khaibucket/d/", "access": ObjectAccess.LIST, "continuation": " "},
        {"url": "s3://khaibucket/d/", "access": ObjectAccess.LIST, "continuation": "t\x00"},
        {"url": "s3://khaibucket/d/", "access": ObjectAccess.LIST, "continuation": "t" * 1025},
        {"url": "s3://khaibucket/in/a.png?x"},
        {"access": "delete"},
        {"request_id": ""},
        {"request_id": "r" * 257},
    ],
)
def test_object_url_requests_name_an_s3_object_or_prefix_matching_their_access(spec, change):
    with pytest.raises(ValidationError):
        _url_request(spec, **change)


@pytest.mark.parametrize(
    "change",
    [
        {"method": "DELETE"},
        {"method": None},
        {"url": None},
        {"url": "ftp://host/bucket/key"},
        {"url": "http://host/bucket/key\nInjected: header"},
        {"url": "http://host/" + "k" * 8192},
        {"expires_at": None},
        {"expires_at": "2026-11-01T00:15:00"},
        {"error": NotFoundError("storage_endpoint_unknown", "Refused").info},
    ],
)
def test_object_url_replies_are_a_complete_presigned_request_or_only_an_error(change):
    with pytest.raises(ValidationError):
        _url_reply(**change)


SECRET = "nvapi-secret-credential-value"


def test_credential_messages_round_trip_in_the_worker_channel_schema(spec):
    request = CredentialRequest(request_id="credential:1", job=job_handle(spec), name="KHAI_LLM_API_KEY")
    refusal = CredentialReply(
        request_id="credential:1", error=NotFoundError("credential_not_served", "Not given out").info
    )
    for record in (request, CredentialReply(request_id="credential:1", value=SECRET), refusal):
        payload = record.to_dict()
        assert payload["schema_version"] == WORKER_MESSAGE_VERSION == 10
        assert type(record).from_dict(payload) == record
        for version in (9, 11):
            with pytest.raises(SchemaVersionError):
                type(record).from_dict({**payload, "schema_version": version})
        with pytest.raises(ValidationError):
            type(record).from_dict({**payload, "extra": True})


def test_a_credential_value_stays_out_of_repr_and_errors_but_travels_on_the_wire():
    reply = CredentialReply(request_id="credential:1", value=SECRET)
    assert SECRET not in repr(reply)
    assert reply.to_dict()["value"] == SECRET
    with pytest.raises(ValidationError) as error:
        CredentialReply(request_id="credential:1", value=SECRET + "\x00")
    assert SECRET not in str(error.value.info.to_dict())


@pytest.mark.parametrize("name", ["", "1KEY", "KEY-NAME", "KEY NAME", "K\x00"])
def test_a_credential_is_named_by_an_environment_variable(spec, name):
    with pytest.raises(ValidationError) as error:
        CredentialRequest(request_id="credential:1", job=job_handle(spec), name=name)
    assert error.value.code in ("invalid_credential_request", "invalid_value")


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"value": ""},
        {"value": "v" * 16385},
        {"value": SECRET, "error": NotFoundError("credential_not_served", "Refused").info},
    ],
)
def test_credential_replies_carry_a_bounded_value_or_only_an_error(change):
    with pytest.raises(ValidationError):
        CredentialReply(request_id="credential:1", **change)

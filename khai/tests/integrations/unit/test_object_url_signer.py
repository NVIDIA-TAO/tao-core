# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The host signs presigned URLs for any object a worker asks for, with its own credentials."""

import asyncio
from urllib.parse import parse_qs, urlsplit

import pytest

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.jobs import JobKey, JobSpec, ObjectTransfer, TransferDirection, job_handle
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.errors import ValidationError
from khai.integrations.compute.object_url_messages import ObjectAccess, ObjectUrlRequest
from khai.integrations.compute.object_urls import ObjectUrlSigner
from khai.integrations.storage.s3_endpoints import S3Endpoint, S3EndpointRegistry

SCOPE = AccessScope(user_id="user", workspace_id="workspace")
READ, WRITE, LIST = ObjectAccess.READ, ObjectAccess.WRITE, ObjectAccess.LIST
WORKER = WorkerRegistration(worker_id="worker-1", instance_id="i", scope=SCOPE, target_id="gpu-1")
# The Job declares one download only; the host signs whatever its worker asks for anyway.
JOB = job_handle(
    JobSpec(
        key=JobKey(
            scope=SCOPE,
            target_id="gpu-1",
            execution=ExecutionRef(plan_id="plan", project_id="project", run_id="run", job_id="job"),
        ),
        submission_key="submission",
        pre_transfers=(
            ObjectTransfer(direction=TransferDirection.DOWNLOAD, url="s3://khaibucket/in/a.png"),
        ),
    )
)


def registry(*urls):
    endpoints = S3EndpointRegistry()
    for url in urls or ("http://10.0.0.5:8333",):
        endpoints.put(S3Endpoint(endpoint_url=url, access_key_id="KEYID", secret_access_key="SECRET"))
    return endpoints


def ask(signer, url, access, continuation=None):
    request = ObjectUrlRequest(
        request_id="object-url:1", job=JOB, url=url, access=access, continuation=continuation
    )
    return asyncio.run(signer.resolve(WORKER, request))


@pytest.mark.parametrize(
    "url,access,method,bucket",
    [
        ("s3://khaibucket/in/a.png", READ, "GET", "khaibucket"),
        ("s3://khaibucket/results/run1/ckpt-0042.bin", WRITE, "PUT", "khaibucket"),
        ("s3://otherbucket/anywhere.txt", WRITE, "PUT", "otherbucket"),
        ("http://10.0.0.5:8333/khaibucket/out/b.png", WRITE, "PUT", "khaibucket"),
        ("HTTP://10.0.0.5:8333/khaibucket/out/b.png", READ, "GET", "khaibucket"),
        ("s3://khaibucket/datasets/", LIST, "GET", "khaibucket"),
        ("s3://khaibucket/", LIST, "GET", "khaibucket"),
    ],
)
def test_any_object_is_signed_in_the_requested_direction(url, access, method, bucket):
    reply = ask(ObjectUrlSigner(registry(), expires_seconds=600), url, access)

    assert reply.error is None and reply.method == method
    signed = urlsplit(reply.url)
    assert (signed.netloc, signed.path.split("/")[1]) == ("10.0.0.5:8333", bucket)
    assert "X-Amz-Expires=600" in signed.query
    assert "SECRET" not in reply.url


def test_a_listing_page_carries_its_continuation_token():
    reply = ask(ObjectUrlSigner(registry()), "s3://khaibucket/datasets/", LIST, continuation="page-2")
    assert parse_qs(urlsplit(reply.url).query)["continuation-token"] == ["page-2"]


def test_s3_urls_use_the_default_endpoint_when_they_are_signed():
    endpoints = registry("http://10.0.0.5:8333", "http://10.0.0.6:8333")
    signer = ObjectUrlSigner(endpoints)

    before = ask(signer, "s3://khaibucket/in/a.png", READ)
    endpoints.make_default("http://10.0.0.6:8333")
    after = ask(signer, "s3://khaibucket/in/a.png", READ)

    assert (urlsplit(before.url).netloc, urlsplit(after.url).netloc) == (
        "10.0.0.5:8333",
        "10.0.0.6:8333",
    )


@pytest.mark.parametrize(
    "endpoints,url,code",
    [
        (S3EndpointRegistry(), "s3://khaibucket/in/a.png", "storage_default_endpoint_missing"),
        (registry(), "http://10.0.0.9:8333/khaibucket/a.png", "storage_endpoint_unknown"),
    ],
)
def test_an_object_whose_endpoint_has_no_credentials_is_refused(endpoints, url, code):
    reply = ask(ObjectUrlSigner(endpoints), url, WRITE)
    assert (reply.url, reply.error.code) == (None, code)


@pytest.mark.parametrize(
    "endpoints,settings",
    [
        (registry(), {"expires_seconds": 59}),
        (registry(), {"expires_seconds": 604801}),
        (registry(), {"expires_seconds": 600.0}),
        ({}, {}),
    ],
)
def test_lifetime_and_endpoints_are_validated(endpoints, settings):
    with pytest.raises(ValidationError) as caught:
        ObjectUrlSigner(endpoints, **settings)
    assert caught.value.code == "invalid_object_url_signer"

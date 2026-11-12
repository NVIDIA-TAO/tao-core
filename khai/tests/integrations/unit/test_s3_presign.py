# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Presigned S3 requests are signed locally, path style, and never reveal the secret."""

import asyncio
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qs, urlsplit

import pytest

from khai.core.errors import KhaiError, ProviderError, ValidationError
from khai.integrations.storage.s3 import S3Storage, S3StorageConfig, build_boto3_client
from khai.integrations.storage.s3_presign import (
    LIST_PAGE_KEYS,
    MAX_PRESIGN_SECONDS,
    PresignOperation,
    PresignRequest,
    S3Presigner,
)

SECRET = "presign-secret-value"


def config():
    return S3StorageConfig(
        endpoint_url="http://10.0.0.5:8333",
        bucket="khaibucket",
        access_key_id="PRESIGNKEYID",
        secret_access_key=SECRET,
        region="eu-west-1",
    )


def request(operation, key, **changes):
    return PresignRequest(operation=operation, key=key, expires_seconds=900, **changes)


def query(url):
    return {name: values[0] for name, values in parse_qs(urlsplit(url).query).items()}


@pytest.mark.parametrize(
    "operation,method,path",
    [
        (PresignOperation.GET_OBJECT, "GET", "/khaibucket/out/b%20c.png"),
        (PresignOperation.PUT_OBJECT, "PUT", "/khaibucket/out/b%20c.png"),
    ],
)
def test_objects_are_signed_path_style_for_their_method(operation, method, path):
    signed = S3Presigner(config()).presign(request(operation, "out/b c.png"))

    parts = urlsplit(signed.url)
    assert (signed.method, parts.scheme, parts.netloc, parts.path) == (
        method,
        "http",
        "10.0.0.5:8333",
        path,
    )
    parameters = query(signed.url)
    assert parameters["X-Amz-Expires"] == "900"
    assert parameters["X-Amz-Credential"].startswith("PRESIGNKEYID/")
    assert "/eu-west-1/s3/" in parameters["X-Amz-Credential"]
    assert SECRET not in signed.url
    assert signed.url not in repr(signed)
    expires = datetime.fromisoformat(signed.expires_at.replace("Z", "+00:00"))
    assert abs(expires - datetime.now(timezone.utc) - timedelta(seconds=900)) < timedelta(seconds=5)


def test_listing_pages_carry_the_prefix_page_size_and_continuation():
    presigner = S3Presigner(config())
    first = presigner.presign(request(PresignOperation.LIST_OBJECTS, "datasets/coco/"))
    later = presigner.presign(
        request(PresignOperation.LIST_OBJECTS, "datasets/coco/", continuation="next==")
    )
    whole = presigner.presign(request(PresignOperation.LIST_OBJECTS, ""))

    assert first.method == "GET" and urlsplit(first.url).path == "/khaibucket"
    assert query(first.url)["prefix"] == "datasets/coco/"
    assert query(first.url)["max-keys"] == str(LIST_PAGE_KEYS)
    assert "continuation-token" not in query(first.url)
    assert query(later.url)["continuation-token"] == "next=="
    assert "prefix" not in query(whole.url)


@pytest.mark.parametrize(
    "change",
    [
        {"operation": PresignOperation.GET_OBJECT, "key": "out/../b"},
        {"operation": PresignOperation.GET_OBJECT, "key": "out/"},
        {"operation": PresignOperation.PUT_OBJECT, "key": "out/b", "continuation": "t"},
        {"operation": PresignOperation.LIST_OBJECTS, "key": "datasets"},
        {"operation": PresignOperation.LIST_OBJECTS, "key": "d/", "continuation": " "},
        {"operation": PresignOperation.GET_OBJECT, "key": "b", "expires_seconds": 0},
        {
            "operation": PresignOperation.GET_OBJECT,
            "key": "b",
            "expires_seconds": MAX_PRESIGN_SECONDS + 1,
        },
        {"operation": PresignOperation.GET_OBJECT, "key": "b", "expires_seconds": 1.5},
        {"operation": "delete_object", "key": "b"},
    ],
)
def test_malformed_requests_are_refused_before_signing(change):
    with pytest.raises(ValidationError):
        PresignRequest(**{"expires_seconds": 900, **change})


def test_the_client_is_built_once_and_released_on_close():
    built = []

    def factory(settings):
        built.append(settings)
        return build_boto3_client(settings)

    presigner = S3Presigner(config(), client_factory=factory)
    for _ in range(2):
        presigner.presign(request(PresignOperation.GET_OBJECT, "b"))
    presigner.close()
    presigner.presign(request(PresignOperation.GET_OBJECT, "b"))
    assert len(built) == 2


def test_sdk_refusals_become_a_safe_provider_error():
    class RefusingClient:
        def generate_presigned_url(self, *args, **kwargs):
            from botocore.exceptions import ParamValidationError

            raise ParamValidationError(report="secret detail " + SECRET)

    presigner = S3Presigner(config(), client_factory=lambda settings: RefusingClient())
    with pytest.raises(ProviderError) as caught:
        presigner.presign(request(PresignOperation.GET_OBJECT, "b"))
    assert caught.value.code == "storage_presign_failed"
    assert SECRET not in str(caught.value.info.to_dict())


def test_an_opened_storage_signs_for_its_bucket_until_closed():
    storage = S3Storage(build_boto3_client(config()), config())

    async def scenario():
        signed = await storage.presign(request(PresignOperation.PUT_OBJECT, "out/b.png"))
        await storage.shutdown()
        with pytest.raises(KhaiError) as closed:
            await storage.presign(request(PresignOperation.PUT_OBJECT, "out/b.png"))
        return signed, closed.value.code

    signed, code = asyncio.run(scenario())
    assert (signed.method, urlsplit(signed.url).path) == ("PUT", "/khaibucket/out/b.png")
    assert code == "storage_closed"

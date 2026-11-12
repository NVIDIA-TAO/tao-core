# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""In-memory S3 endpoint credentials: normalization, the default endpoint and presigner reuse."""

import pytest

from khai.core.errors import NotFoundError, ValidationError
from khai.integrations.storage.s3_endpoints import S3Endpoint, S3EndpointRegistry
from khai.integrations.storage.s3_urls import parse_object_url

SECRET = "endpoint-secret-value"


def endpoint(url="http://10.0.0.5:8333", key_id="ENDPOINTKEY1234", **changes):
    return S3Endpoint(endpoint_url=url, access_key_id=key_id, secret_access_key=SECRET, **changes)


class FakePresigner:
    def __init__(self, config):
        self.config = config
        self.closed = False

    def close(self):
        self.closed = True


def test_endpoints_are_normalized_and_never_show_their_secret():
    added = endpoint("HTTP://Storage.Example:8333/", region="eu-west-1")
    assert added.endpoint_url == "http://storage.example:8333"
    assert added.describe() == {
        "endpoint_url": "http://storage.example:8333",
        "region": "eu-west-1",
        "access_key_id": "…1234",
    }
    assert SECRET not in repr(added) and "ENDPOINTKEY" not in repr(added)
    config = added.storage_config("khaibucket")
    assert (config.bucket, config.addressing_style, config.region) == ("khaibucket", "path", "eu-west-1")


@pytest.mark.parametrize(
    "change,field",
    [
        ({"url": "ftp://host"}, "endpoint_url"),
        ({"url": "http://host/path"}, "endpoint_url"),
        ({"key_id": "has space"}, "access_key_id"),
        ({"region": "Not A Region"}, "region"),
    ],
)
def test_invalid_endpoints_name_the_field_without_echoing_it(change, field):
    with pytest.raises(ValidationError) as caught:
        endpoint(**change)
    assert caught.value.info.details == {"field": field}
    assert SECRET not in str(caught.value.info.to_dict())


def test_the_first_endpoint_is_the_default_until_another_is_chosen_or_it_is_removed():
    registry = S3EndpointRegistry(presigner_factory=FakePresigner)
    s3_url = parse_object_url("s3://khaibucket/a.png")
    with pytest.raises(NotFoundError) as caught:
        registry.endpoint_for(s3_url)
    assert caught.value.code == "storage_default_endpoint_missing"

    registry.put(endpoint())
    registry.put(endpoint("https://s3.example.com"))
    assert registry.default_endpoint == "http://10.0.0.5:8333"
    assert registry.endpoint_for(s3_url) == "http://10.0.0.5:8333"
    registry.make_default("https://S3.example.com/")
    assert registry.endpoint_for(s3_url) == "https://s3.example.com"
    assert registry.endpoint_for(parse_object_url("http://10.0.0.5:8333/bkt/k")) == "http://10.0.0.5:8333"

    registry.remove("https://s3.example.com")
    assert registry.default_endpoint is None
    assert [item.endpoint_url for item in registry.endpoints()] == ["http://10.0.0.5:8333"]
    for unknown in ("http://10.0.0.9:8333/bkt/k", "https://s3.example.com/bkt/k"):
        with pytest.raises(NotFoundError) as caught:
            registry.endpoint_for(parse_object_url(unknown))
        assert caught.value.code == "storage_endpoint_unknown"
    with pytest.raises(NotFoundError):
        registry.remove("https://s3.example.com")
    with pytest.raises(NotFoundError):
        registry.make_default("not a url")


def test_presigners_are_reused_per_bucket_and_closed_when_credentials_change():
    registry = S3EndpointRegistry(presigner_factory=FakePresigner)
    registry.put(endpoint())
    first = registry.presigner("http://10.0.0.5:8333", "khaibucket")
    assert registry.presigner("HTTP://10.0.0.5:8333", "khaibucket") is first
    other = registry.presigner("http://10.0.0.5:8333", "otherbucket")
    assert other is not first and first.config.bucket == "khaibucket"

    registry.put(endpoint(key_id="REPLACEDKEY9999"))
    assert first.closed and other.closed
    renewed = registry.presigner("http://10.0.0.5:8333", "khaibucket")
    assert renewed.config.access_key_id.reveal() == "REPLACEDKEY9999"

    registry.close()
    assert renewed.closed
    registry.remove("http://10.0.0.5:8333")
    with pytest.raises(NotFoundError):
        registry.presigner("http://10.0.0.5:8333", "khaibucket")

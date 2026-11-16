# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Object URLs name S3 objects and prefixes without credentials and never echo rejected text."""

from uuid import uuid4

import pytest

from khai.core.errors import ValidationError
from khai.integrations.storage.s3_urls import ObjectUrl, normalize_endpoint_url, parse_object_url


@pytest.mark.parametrize(
    "text,expected",
    [
        ("s3://khaibucket/out/b.png", ObjectUrl("s3", None, "khaibucket", "out/b.png", False)),
        (
            "http://10.86.83.44:8333/khaibucket/out/b.png",
            ObjectUrl("http", "http://10.86.83.44:8333", "khaibucket", "out/b.png", False),
        ),
        (
            "HTTPS://Storage.Example.com/data.set/a b/c",
            ObjectUrl("https", "https://storage.example.com", "data.set", "a b/c", False),
        ),
        (
            "http://[::1]:9000/bucket/key",
            ObjectUrl("http", "http://[::1]:9000", "bucket", "key", False),
        ),
        ("s3://khaibucket/datasets/coco/", ObjectUrl("s3", None, "khaibucket", "datasets/coco/", True)),
        ("s3://khaibucket/", ObjectUrl("s3", None, "khaibucket", "", True)),
        ("http://host:1/bucket/", ObjectUrl("http", "http://host:1", "bucket", "", True)),
    ],
)
def test_object_and_prefix_urls_parse_into_their_parts(text, expected):
    parsed = parse_object_url(text)
    assert parsed == expected
    assert parse_object_url(parsed.text) == parsed


@pytest.mark.parametrize(
    "text,field",
    [
        ("", "url"),
        ("ftp://host/bucket/key", "url"),
        ("bucket/key", "url"),
        ("s3://khaibucket", "key"),
        ("http://host:1/khaibucket", "key"),
        ("http://host:1", "bucket"),
        ("s3://Upper/key", "bucket"),
        ("s3://kh_bucket/key", "bucket"),
        ("s3://a..b/key", "bucket"),
        ("s3://ab/key", "bucket"),
        ("s3://user@bucket/key", "url"),
        ("http://host:99999/bucket/key", "endpoint"),
        ("s3://bucket/key?versionId=1", "url"),
        ("s3://bucket/key#fragment", "url"),
        ("s3://bucket/a%2Fb", "url"),
        ("s3://bucket/a\\b", "url"),
        ("s3://bucket/a\x00b", "url"),
        ("s3://bucket/a/../b", "key"),
        ("s3://bucket/a//b", "key"),
        ("s3://bucket//", "key"),
        ("s3://bucket/" + "k" * 2048, "url"),
        (None, "url"),
    ],
)
def test_malformed_urls_name_the_part_but_never_echo_the_value(text, field):
    with pytest.raises(ValidationError) as error:
        parse_object_url(text)
    assert error.value.code == "invalid_object_url"
    assert error.value.info.details == {"field": field}
    if isinstance(text, str) and text:
        assert text not in str(error.value.info.to_dict())


def test_object_url_userinfo_is_rejected_without_echoing_credentials():
    # Synthetic credentials exist only for this test's execution.
    password = uuid4().hex
    url = f"http://user:{password}@host/bucket/key"
    with pytest.raises(ValidationError) as error:
        parse_object_url(url)
    assert error.value.code == "invalid_object_url"
    assert error.value.info.details == {"field": "endpoint"}
    rendered = str(error.value) + repr(error.value.info.to_dict())
    assert password not in rendered
    assert url not in rendered


def test_endpoints_normalize_case_and_a_trailing_slash_only():
    assert normalize_endpoint_url("HTTP://Storage.Example:8333/") == "http://storage.example:8333"
    assert normalize_endpoint_url("https://[::1]") == "https://[::1]"
    for text in ("http://host/path", "s3://bucket", "http://host?x=1", "host:1"):
        with pytest.raises(ValidationError):
            normalize_endpoint_url(text)


def test_children_of_a_prefix_are_validated_objects_under_it():
    prefix = parse_object_url("http://host:1/bucket/data/")
    child = prefix.child("train/0001.png")
    assert child == parse_object_url("http://host:1/bucket/data/train/0001.png")
    assert prefix.covers(child)
    for unnamable in ("../escape", "100%.txt", "a?b", "sub/", ""):
        with pytest.raises(ValidationError) as error:
            prefix.child(unnamable)
        assert error.value.code == "invalid_object_url"
    with pytest.raises(ValidationError):
        child.child("not-a-prefix")


def test_coverage_requires_the_same_place_and_an_object():
    prefix = parse_object_url("s3://bucket/data/")
    single = parse_object_url("s3://bucket/data/a.png")
    assert prefix.covers(single)
    assert single.covers(single)
    assert not single.covers(parse_object_url("s3://bucket/data/a.png.bak"))
    assert not prefix.covers(parse_object_url("s3://bucket/database"))
    assert not prefix.covers(parse_object_url("s3://bucket/data/sub/"))
    assert not prefix.covers(parse_object_url("s3://other/data/a.png"))
    assert not prefix.covers(parse_object_url("http://host:1/bucket/data/a.png"))
    assert parse_object_url("s3://bucket/").covers(single)

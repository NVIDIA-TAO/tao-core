# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""S3 storage settings given per call (CLI flags or a request body), never from the environment."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager

from khai.core.errors import ValidationError

REQUIRED_S3_FIELDS = ("endpoint_url", "bucket", "access_key_id", "secret_access_key")
OPTIONAL_S3_FIELDS = ("region", "addressing_style")

# What the provider accepts, for the fields people most often get wrong.
_FIELD_RULES = {
    "bucket": (
        "3-63 lowercase letters, digits, dots and hyphens,"
        " starting and ending with a letter or digit"
    ),
    "endpoint_url": "an http:// or https:// URL with a host and an optional port, and no path",
    "region": "lowercase letters, digits and hyphens",
}


ENDPOINT_FIELDS = ("endpoint_url", "access_key_id", "secret_access_key")


def s3_config(values: Mapping[str, str | None]):
    """Build an ``S3StorageConfig`` from field values; unset optional fields keep provider defaults.

    A rejected field is named in the error, with the rule it breaks; its value never is.
    """
    from khai.integrations.storage.s3 import S3StorageConfig

    required = {field: values[field] for field in REQUIRED_S3_FIELDS}
    optional = {field: values[field] for field in OPTIONAL_S3_FIELDS if values.get(field)}
    with _named_field_errors():
        return S3StorageConfig(**required, **optional)


def s3_endpoint(values: Mapping[str, str | None]):
    """Build the gateway-held ``S3Endpoint`` credentials from field values; errors as ``s3_config``."""
    from khai.integrations.storage.s3_endpoints import S3Endpoint

    required = {field: values[field] for field in ENDPOINT_FIELDS}
    region = {"region": values["region"]} if values.get("region") else {}
    with _named_field_errors():
        return S3Endpoint(**required, **region)


@contextmanager
def _named_field_errors() -> Iterator[None]:
    try:
        yield
    except ValidationError as error:
        field = error.info.details.get("field")
        if field is None:
            raise
        rule = _FIELD_RULES.get(field)
        message = f"Invalid S3 {field}" + (f": use {rule}" if rule else "")
        raise ValidationError(error.code, message, dict(error.info.details)) from None

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""S3 endpoints and their credentials, held in memory by a host that signs URLs for others.

The registry maps a normalized endpoint (``scheme://host[:port]``) to its credentials. One
endpoint is the default, used for ``s3://`` object URLs; the first endpoint added becomes the
default. Nothing is persisted: credentials are lost when the process ends. Credentials never
appear in ``repr``, descriptions or errors.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from khai.core.errors import NotFoundError, ValidationError
from khai.core.telemetry import TelemetryRecorder, observe
from khai.integrations.storage.s3_config import (
    _REGION,
    RedactedSecret,
    S3StorageConfig,
    _normalized_endpoint,
    _require_ca_bundle,
    _require_matching,
)
from khai.integrations.storage.s3_presign import S3Presigner
from khai.integrations.storage.s3_urls import ObjectUrl, normalize_endpoint_url

_SHOWN_KEY_CHARS = 4
_PATH_STYLE = "path"


@dataclass(frozen=True, kw_only=True)
class S3Endpoint:
    """Credentials for one S3-compatible endpoint; signing always uses path-style URLs.

    ``endpoint_url`` is normalized to ``scheme://host[:port]`` with a lower-case host, the
    form object URLs are matched against.
    """

    endpoint_url: str
    access_key_id: RedactedSecret | str = field(repr=False)
    secret_access_key: RedactedSecret | str = field(repr=False)
    region: str = "us-east-1"
    ca_bundle: Path | None = None

    def __post_init__(self) -> None:
        _normalized_endpoint(self.endpoint_url)
        try:
            normalized = normalize_endpoint_url(self.endpoint_url)
        except ValidationError:
            raise ValidationError(
                "invalid_storage_config", "Invalid S3 storage configuration", {"field": "endpoint_url"}
            ) from None
        object.__setattr__(self, "endpoint_url", normalized)
        for name in ("access_key_id", "secret_access_key"):
            value = getattr(self, name)
            if not isinstance(value, RedactedSecret):
                object.__setattr__(self, name, RedactedSecret(value, name))
        _require_matching(self.region, _REGION, "region")
        _require_ca_bundle(self.ca_bundle)

    def describe(self) -> dict[str, str]:
        """Endpoint, region and the last characters of the access key ID; never the secret."""
        key_id = self.access_key_id.reveal()
        return {
            "endpoint_url": self.endpoint_url,
            "region": self.region,
            "access_key_id": "…" + key_id[-_SHOWN_KEY_CHARS:] if len(key_id) > _SHOWN_KEY_CHARS else "…",
        }

    def storage_config(self, bucket: str) -> S3StorageConfig:
        """The configuration of ``bucket`` on this endpoint."""
        return S3StorageConfig(
            endpoint_url=self.endpoint_url,
            bucket=bucket,
            access_key_id=self.access_key_id,
            secret_access_key=self.secret_access_key,
            region=self.region,
            addressing_style=_PATH_STYLE,
            ca_bundle=self.ca_bundle,
        )


def _unknown_endpoint() -> NotFoundError:
    return NotFoundError(
        "storage_endpoint_unknown", "No credentials are registered for the object's S3 endpoint"
    )


class S3EndpointRegistry:
    """In-memory map of S3 endpoints to credentials, with a default endpoint for ``s3://`` URLs.

    Use it from one event loop thread. The presigners it hands out may be used from worker
    threads; replacing or removing an endpoint closes its presigners.
    """

    def __init__(
        self,
        *,
        presigner_factory: Callable[[S3StorageConfig], S3Presigner] = S3Presigner,
        telemetry: TelemetryRecorder | None = None,
    ) -> None:
        self._telemetry = telemetry
        self._endpoints: dict[str, S3Endpoint] = {}
        self._default: str | None = None
        self._presigners: dict[tuple[str, str], S3Presigner] = {}
        self._presigner_factory = presigner_factory

    @property
    def default_endpoint(self) -> str | None:
        return self._default

    def endpoints(self) -> tuple[S3Endpoint, ...]:
        return tuple(self._endpoints.values())

    def put(self, endpoint: S3Endpoint) -> None:
        """Add ``endpoint``, or replace the credentials of an endpoint already registered.

        The first endpoint added becomes the default.
        """
        with observe(
            self._telemetry,
            "storage.endpoint_put",
            component="storage_registry",
            category="storage",
            attributes={"backend": "s3"},
        ):
            if not isinstance(endpoint, S3Endpoint):
                raise ValidationError("invalid_storage_config", "Expected an S3Endpoint")
            self._forget_presigners(endpoint.endpoint_url)
            self._endpoints[endpoint.endpoint_url] = endpoint
            if self._default is None:
                self._default = endpoint.endpoint_url

    def make_default(self, endpoint_url: str) -> None:
        """Use the registered ``endpoint_url`` for ``s3://`` object URLs."""
        with observe(
            self._telemetry,
            "storage.endpoint_make_default",
            component="storage_registry",
            category="storage",
            attributes={"backend": "s3"},
        ):
            self._default = self._registered(endpoint_url)

    def remove(self, endpoint_url: str) -> None:
        """Forget an endpoint's credentials; removing the default leaves no default."""
        with observe(
            self._telemetry,
            "storage.endpoint_remove",
            component="storage_registry",
            category="storage",
            attributes={"backend": "s3"},
        ):
            normalized = self._registered(endpoint_url)
            self._forget_presigners(normalized)
            del self._endpoints[normalized]
            if self._default == normalized:
                self._default = None

    def endpoint_for(self, url: ObjectUrl) -> str:
        """The registered endpoint an object URL refers to; ``s3://`` URLs use the default."""
        if url.endpoint is None:
            if self._default is None:
                raise NotFoundError(
                    "storage_default_endpoint_missing",
                    "s3:// object URLs need a default S3 endpoint; add one first",
                )
            return self._default
        if url.endpoint not in self._endpoints:
            raise _unknown_endpoint()
        return url.endpoint

    def endpoint(self, endpoint_url: str) -> S3Endpoint:
        """The credentials registered for ``endpoint_url``."""
        return self._endpoints[self._registered(endpoint_url)]

    def presigner(self, endpoint_url: str, bucket: str) -> S3Presigner:
        """A presigner for ``bucket`` on a registered endpoint, reused until the endpoint changes."""
        with observe(
            self._telemetry,
            "storage.endpoint_presigner",
            component="storage_registry",
            category="storage",
            attributes={"backend": "s3"},
        ):
            normalized = self._registered(endpoint_url)
            cached = self._presigners.get((normalized, bucket))
            if cached is None:
                cached = self._presigner_factory(self._endpoints[normalized].storage_config(bucket))
                self._presigners[(normalized, bucket)] = cached
            return cached

    def close(self) -> None:
        """Release every presigner's client; the credentials stay registered."""
        for presigner in self._presigners.values():
            presigner.close()
        self._presigners.clear()

    def _registered(self, endpoint_url: str) -> str:
        try:
            normalized = normalize_endpoint_url(endpoint_url)
        except ValidationError:
            raise _unknown_endpoint() from None
        if normalized not in self._endpoints:
            raise _unknown_endpoint()
        return normalized

    def _forget_presigners(self, endpoint_url: str) -> None:
        for key in [key for key in self._presigners if key[0] == endpoint_url]:
            self._presigners.pop(key).close()

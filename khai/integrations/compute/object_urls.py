# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sign the presigned object URLs workers ask for while they run Jobs' transfers.

The host signs a GET, PUT or LIST URL for any object a registered worker asks for, with the
credentials of the endpoint the URL names (``s3://`` URLs use the default endpoint at the time
of signing). It does not check the object against the Job's declared transfers: a worker may
read, list and write anywhere the host's credentials reach. Storage credentials never leave
the host; the worker gets only the short-lived URL.
"""

import asyncio
import logging

from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.errors import KhaiError, ValidationError
from khai.integrations.compute.object_url_messages import ObjectAccess, ObjectUrlReply, ObjectUrlRequest
from khai.integrations.storage.s3_endpoints import S3EndpointRegistry
from khai.integrations.storage.s3_presign import (
    MAX_PRESIGN_SECONDS,
    PresignOperation,
    PresignRequest,
)
from khai.integrations.storage.s3_urls import parse_object_url

_LOGGER = logging.getLogger(__name__)
DEFAULT_URL_EXPIRY_SECONDS = 900
MIN_URL_EXPIRY_SECONDS = 60

_OPERATIONS = {
    ObjectAccess.READ: PresignOperation.GET_OBJECT,
    ObjectAccess.WRITE: PresignOperation.PUT_OBJECT,
    ObjectAccess.LIST: PresignOperation.LIST_OBJECTS,
}


class ObjectUrlSigner:
    """Sign the object URLs workers ask for with the host's own credentials.

    ``endpoints`` holds the credentials; ``expires_seconds`` is the lifetime of every URL.
    """

    def __init__(
        self, endpoints: S3EndpointRegistry, *, expires_seconds: int = DEFAULT_URL_EXPIRY_SECONDS
    ) -> None:
        if not isinstance(endpoints, S3EndpointRegistry):
            raise ValidationError("invalid_object_url_signer", "An S3EndpointRegistry is required")
        if type(expires_seconds) is not int or not (
            MIN_URL_EXPIRY_SECONDS <= expires_seconds <= MAX_PRESIGN_SECONDS
        ):
            raise ValidationError(
                "invalid_object_url_signer",
                f"URL lifetime must be {MIN_URL_EXPIRY_SECONDS}..{MAX_PRESIGN_SECONDS} seconds",
            )
        self._endpoints = endpoints
        self._expires_seconds = expires_seconds

    async def resolve(self, worker: WorkerRegistration, request: ObjectUrlRequest) -> ObjectUrlReply:
        """Sign the requested object URL, or reply why not; never raises for a refusal.

        A refusal names an endpoint without credentials (``storage_endpoint_unknown``) or an
        ``s3://`` URL while no default endpoint is set (``storage_default_endpoint_missing``).
        """
        try:
            target = parse_object_url(request.url)
            presigner = self._endpoints.presigner(self._endpoints.endpoint_for(target), target.bucket)
            signed = await asyncio.to_thread(
                presigner.presign,
                PresignRequest(
                    operation=_OPERATIONS[request.access],
                    key=target.key,
                    expires_seconds=self._expires_seconds,
                    continuation=request.continuation,
                ),
            )
        except KhaiError as error:
            _LOGGER.info("Refused an object URL for worker %s (error=%s)", worker.worker_id, error.code)
            return ObjectUrlReply(request_id=request.request_id, error=error.info)
        return ObjectUrlReply(
            request_id=request.request_id,
            method=signed.method,
            url=signed.url,
            expires_at=signed.expires_at,
        )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build boto3 S3 clients purely from an explicit configuration.

boto3 is imported only when a client is built. Each client gets its own botocore
session whose settings come from the configuration alone: AWS profiles, the shared
config and credentials files, ``AWS_*`` environment settings and customer service
models under ``~/.aws/models`` are not consulted. Proxy environment variables
(``HTTP_PROXY``, ``HTTPS_PROXY``, ``NO_PROXY``) are still honored.
"""

import logging
import os
from typing import Any

from khai.core.errors import CapabilityError
from khai.integrations.storage.s3_config import S3StorageConfig

_logger = logging.getLogger(__name__)
_SIGNATURE_VERSION = "s3v4"
_RETRY_MODE = "standard"


def build_boto3_client(config: S3StorageConfig) -> Any:
    """Build a boto3 S3 client from ``config`` alone; blocking.

    Credentials, region, endpoint, addressing style, timeouts, the total number of
    attempts per request and certificate verification all come from ``config``.
    ``verify`` is always passed, so ``AWS_CA_BUNDLE`` cannot change verification.
    Raises ``storage_dependency_missing`` when boto3 is not installed.
    """
    try:
        import boto3  # optional: s3
        from botocore.config import Config  # optional: s3
    except ImportError:
        boto3 = None
    if boto3 is None:
        raise CapabilityError(
            "storage_dependency_missing", "Install the S3 storage extra: khai[s3]"
        )
    session = boto3.session.Session(
        aws_access_key_id=config.access_key_id.reveal(),
        aws_secret_access_key=config.secret_access_key.reveal(),
        region_name=config.region,
        botocore_session=_isolated_botocore_session(),
    )
    settings = Config(
        signature_version=_SIGNATURE_VERSION,
        s3={"addressing_style": config.addressing_style},
        connect_timeout=config.connect_timeout_seconds,
        read_timeout=config.read_timeout_seconds,
        retries={"total_max_attempts": config.max_attempts, "mode": _RETRY_MODE},
    )
    verify: bool | str = str(config.ca_bundle) if config.ca_bundle is not None else True
    return session.client("s3", endpoint_url=config.endpoint_url, verify=verify, config=settings)


def close_client(client: Any) -> None:
    """Close an SDK client; a socket error while closing is logged, not raised."""
    try:
        client.close()
    except OSError:
        _logger.debug("Closing an S3 client failed; its connections were dropped")


def _isolated_botocore_session() -> Any:
    """Return a botocore session that resolves no setting from the environment or ``~/.aws``."""
    from botocore.loaders import Loader  # optional: s3
    from botocore.session import Session  # optional: s3

    defaults_only = {
        name: (None, None, default, conversion)
        for name, (_config_key, _variable, default, conversion) in Session.SESSION_VARIABLES.items()
    }
    defaults_only.update(
        config_file=(None, None, os.devnull, None),
        credentials_file=(None, None, os.devnull, None),
        s3=(None, None, None, None),
    )
    session = Session(session_vars=defaults_only)
    session.register_component(
        "data_loader",
        Loader(extra_search_paths=[Loader.BUILTIN_DATA_PATH], include_default_search_paths=False),
    )
    return session

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Async object-storage ports: a lifecycle controller and the Storage it hands out.

Core defines contracts only. Concrete clients, credential handling and backend
behavior live in provider packages (khai.integrations).
"""

import abc
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol, runtime_checkable

from khai.core.contracts.storage_objects import StorageListing, StorageListQuery, StorageObject


class StorageConfig(abc.ABC):
    """Base for provider-specific storage configuration.

    Concrete configurations may hold credentials, so this is deliberately not a wire
    record: core never serializes, logs or compares configurations. Providers
    validate their own fields and raise ``invalid_storage_config`` without echoing
    secrets or full endpoints.
    """

    @abc.abstractmethod
    def describe(self) -> Mapping[str, str]:
        """Return a secret-free summary that is safe for diagnostics and logs."""


@runtime_checkable
class Storage(Protocol):
    """Transfer and enumerate objects in one configured storage location.

    Keys are "/"-separated and a directory is a key prefix ending in "/"; no
    directory object exists. Transfers are file based and streamed by the provider;
    they never hold a whole object in memory. Every operation may raise
    ``storage_closed`` after its controller is closed, and the provider errors
    ``storage_access_denied``, ``storage_unavailable`` and ``storage_transfer_failed``.
    Cancelling a call stops the transfer cooperatively where the provider can, but a
    request already in flight may still complete remotely; cancellation is never
    proof that nothing was stored. Providers document their residual limits.
    """

    async def upload(self, source: Path, key: str) -> StorageObject:
        """Store the regular file ``source`` under ``key``, replacing any existing object.

        Returns metadata of the stored object. Invalid ``key`` raises
        ``invalid_storage_key``; a missing or non-regular ``source`` raises
        ``invalid_storage_path``; a configured size limit raises
        ``storage_limit_exceeded``. A failed upload does not claim success; the
        remote state after an uncertain failure is unknown until listed again.
        """
        ...

    async def download(self, key: str, destination: Path) -> StorageObject:
        """Write the object ``key`` to the local file ``destination`` atomically.

        Data goes to a temporary file in the destination directory, then replaces
        ``destination``. A failure or cancellation never leaves a partial
        destination and removes the temporary file. ``destination``'s parent
        directory must already exist (``invalid_storage_path``). A missing object
        raises ``storage_object_not_found``. Returns metadata of the downloaded object.
        """
        ...

    async def list(self, query: StorageListQuery) -> StorageListing:
        """Return one bounded page of entries under ``query.prefix``.

        A non-recursive query returns immediate child objects plus sub-directory
        prefixes; a recursive query returns every object under the prefix. Continue
        with ``listing.next_cursor`` in a query of the same directory and recursion
        mode; ``None`` means the listing is complete. A malformed cursor, or one reused
        for another scope, raises ``invalid_storage_cursor``. An edited cursor never
        returns entries outside the queried directory; whether other edits are
        detected is provider-defined. Order and consistency are those of the
        provider, which documents any eventual consistency; core promises none.
        """
        ...


@runtime_checkable
class StorageController(Protocol):
    """Create the Storage of one backing resource from a configuration, and release it.

    Lifecycle: ``create_storage(config)`` -> use the returned Storage -> ``close``.
    ``create_storage`` validates the configuration, provisions the backing resource
    when it is absent and then rechecks readiness, so a Storage is handed out only
    once it is usable. Calls are serialized per controller. Each coroutine honors
    cancellation, and providers bound network waits with explicit timeouts; a
    cancelled call leaves the controller able to try again.

    A Storage that cannot be created is reported by returning ``None``, never by
    raising. Providers log the stable failure code without credentials or endpoints:
    ``invalid_storage_config``, ``storage_already_initialized``,
    ``storage_bucket_missing``, ``storage_access_denied``, ``storage_unavailable``
    (retryable), ``storage_transfer_failed`` or ``storage_dependency_missing``
    (optional SDK not installed). Cancellation is never reported as ``None``.
    """

    async def create_storage(self, config: StorageConfig) -> Storage | None:
        """Validate ``config``, provision its resource if absent, verify it, return the Storage.

        Returns ``None`` when the Storage cannot be created; the controller then holds
        nothing and a later call may succeed. Provisioning never modifies an existing
        resource's contents or settings, and a resource owned by someone else is a
        failure. While a Storage exists, an equal configuration returns that same
        Storage and a different one returns ``None`` until ``close``.
        """
        ...

    async def close(self) -> None:
        """Release provider clients. Idempotent.

        A Storage obtained earlier then raises ``storage_closed``; ``create_storage``
        may be called again to obtain a new one.
        """
        ...

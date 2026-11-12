# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""User/session remembering and recall, separate from curated knowledge publication."""

from typing import Protocol, runtime_checkable

from khai.core.contracts.memory import MemoryItem, MemoryQuery, MemoryRecord, MemoryRef


@runtime_checkable
class MemoryPort(Protocol):
    """Providers enforce configured ownership/consent; labels alone grant no permission."""

    async def remember(self, record: MemoryRecord) -> MemoryRef:
        """Persist reviewed remembered context, returning its immutable reference.

        An identical reference/payload retry is idempotent; a changed payload for
        that reference raises ConflictError. Validate the source session under the
        configured access/consent policy. Do not automatically ingest transcripts,
        private invocation/tool history, opaque replay state or user secrets.
        Shared memory requires explicit opt-in, not inference from record text.
        """
        ...

    async def recall(self, query: MemoryQuery) -> tuple[MemoryItem, ...]:
        """Return at most query.limit unique records matching query.require_matches.

        Default recall stays within one conversation; cross-session recall needs
        both query opt-in and the record's sharing flag within the same scope.
        Apply keyword/metadata retrieval and deterministic ordering as declared
        by the provider. Empty results are an empty tuple, never invented memory.
        Return source/version provenance. Propagate cancellation and safe typed
        provider failures; never interpret a query as authenticated authorization.
        """
        ...

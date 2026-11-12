# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit ownership carried across conversation and persistence boundaries."""

from dataclasses import dataclass

from khai.core.contracts._wire import WireRecord
from khai.core.validation import require_non_empty


@dataclass(frozen=True, kw_only=True)
class AccessScope(WireRecord):
    """Ownership/partition labels, not a login, identity proof or permission grant.

    Trusted single-user composition supplies stable explicit local identifiers.
    Future authenticated composition can bind them to verified principals and
    permissions without changing the key shape. Scope/key checks are useful now
    for separating records; no end-user authentication is implemented here.
    """

    user_id: str
    workspace_id: str

    def _validate(self) -> None:
        require_non_empty("user_id", self.user_id)
        require_non_empty("workspace_id", self.workspace_id)


@dataclass(frozen=True, kw_only=True)
class SessionKey(WireRecord):
    """Conversation-session identity qualified by configured owner/workspace labels."""

    session_id: str
    scope: AccessScope

    def _validate(self) -> None:
        require_non_empty("session_id", self.session_id)


@dataclass(frozen=True, kw_only=True)
class InvocationKey(WireRecord):
    """An agent invocation within a conversation's configured ownership scope."""

    session: SessionKey
    invocation_id: str

    def _validate(self) -> None:
        require_non_empty("invocation_id", self.invocation_id)


@dataclass(frozen=True, kw_only=True)
class ExchangeKey(WireRecord):
    """Identity of one immutable internal exchange, scoped to a session."""

    session: SessionKey
    exchange_id: str

    def _validate(self) -> None:
        require_non_empty("exchange_id", self.exchange_id)

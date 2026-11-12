# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""User-facing harness requests. CV task/catalog contracts remain separate work."""

from dataclasses import dataclass

from khai.core.contracts._wire import WireRecord
from khai.core.contracts.artifacts import ArtifactRef
from khai.core.contracts.scope import ExchangeKey, SessionKey
from khai.core.errors import ValidationError
from khai.core.validation import require_non_empty


@dataclass(frozen=True, kw_only=True)
class UserRequest(WireRecord):
    """One user turn (request_id) within a continuing task (task_id).

    Apps assign task correlation; clarification answers retain it and explicitly
    name the question in reply_to. Repeated transport delivery reuses request_id.
    """

    request_id: str
    task_id: str
    session: SessionKey
    text: str
    attachments: tuple[ArtifactRef, ...] = ()
    target: str | None = None
    reply_to: ExchangeKey | None = None

    def _validate(self) -> None:
        require_non_empty("request_id", self.request_id)
        require_non_empty("task_id", self.task_id)
        if not self.text.strip() and not self.attachments:
            raise ValidationError("empty_request", "A request needs text or attachments")
        if self.target is not None:
            require_non_empty("target", self.target)
        if self.reply_to is not None and self.reply_to.session != self.session:
            raise ValidationError("invalid_reply", "Clarification reference belongs to another session")

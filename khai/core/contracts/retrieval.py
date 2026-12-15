# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Passive source provenance and validation shared by memory and curated knowledge."""

import re
from dataclasses import dataclass
from datetime import date, datetime

from khai.core.contracts._wire import WireRecord
from khai.core.contracts.artifacts import ArtifactRef
from khai.core.errors import ValidationError
from khai.core.validation import require_non_empty

DEFAULT_RETRIEVAL_LIMIT = 5
MAX_RETRIEVAL_LIMIT = 100
MAX_CITATION_HEADING_DEPTH = 6
MAX_CITATION_HEADING_CHARS = 512
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True, kw_only=True)
class CitationLocation(WireRecord):
    """Locate evidence in one extracted page or document without embedding its text.

    PDF pages are one-based. Character offsets are zero-based half-open ranges in
    the canonical extracted text of that page, or the document when no page is
    supplied. Ingestion retains that text and parser configuration; these are not
    byte offsets into the original source. A heading path records document structure,
    bounded to six headings of at most 512 characters each.
    """

    page_number: int | None = None
    heading_path: tuple[str, ...] = ()
    char_start: int | None = None
    char_end: int | None = None

    def _validate(self) -> None:
        if self.page_number is not None and self.page_number < 1:
            raise ValidationError("invalid_citation_location", "Page number must be positive")
        if len(self.heading_path) > MAX_CITATION_HEADING_DEPTH:
            raise ValidationError("invalid_citation_location", "Citation heading depth exceeds limit")
        for heading in self.heading_path:
            require_non_empty("heading_path", heading)
            if len(heading) > MAX_CITATION_HEADING_CHARS:
                raise ValidationError("invalid_citation_location", "Citation heading exceeds character limit")
        if (self.char_start is None) != (self.char_end is None):
            raise ValidationError("invalid_citation_location", "Citation offsets must be supplied together")
        if self.char_start is not None and (self.char_start < 0 or self.char_end <= self.char_start):
            raise ValidationError("invalid_citation_location", "Citation range must be nonempty and ordered")


@dataclass(frozen=True, kw_only=True)
class RetrievalProvenance(WireRecord):
    """Identify the original versioned source, independently of a derived chunk.

    source_sha256 hashes the original source, not necessarily the record content.
    When supplied, artifact references that same immutable source object. These
    fields record evidence; they do not authenticate a source or approve content.
    """

    source_id: str
    source_version: str
    source_sha256: str
    artifact: ArtifactRef | None = None
    # Where the source came from and which exact revision was read (a Git commit or tag, a Hub commit,
    # an NGC version), and when it was fetched (ISO 8601 date or date-time). Recorded, not verified.
    source_url: str | None = None
    source_revision: str | None = None
    fetched_at: str | None = None

    def to_dict(self) -> dict:
        """As every wire record, except that the source location fields are left out while unset: records,
        knowledge ids and manifests of sources without them are the same as before those fields existed."""
        data = super().to_dict()
        for name in ("source_url", "source_revision", "fetched_at"):
            if data.get(name) is None:
                data.pop(name, None)
        return data

    def _validate(self) -> None:
        require_non_empty("source_id", self.source_id)
        require_non_empty("source_version", self.source_version)
        for name in ("source_url", "source_revision"):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, str) or not value or any(c.isspace() or ord(c) < 32 for c in value)
            ):
                raise ValidationError("invalid_source_provenance", f"{name} must be text without spaces")
        if self.fetched_at is not None and not is_iso_time(self.fetched_at):
            raise ValidationError("invalid_source_provenance", "fetched_at must be an ISO 8601 date or time")
        if _SHA256.fullmatch(self.source_sha256) is None:
            raise ValidationError("invalid_source_checksum", "Expected a lowercase SHA-256 source checksum")
        if self.artifact is not None and self.artifact.sha256 != self.source_sha256:
            raise ValidationError("source_checksum_mismatch", "Source artifact checksum does not match")


def is_iso_time(value: object) -> bool:
    """True for an ISO 8601 date (2026-12-09) or date-time string."""
    if not isinstance(value, str):
        return False
    for parse in (date.fromisoformat, datetime.fromisoformat):
        try:
            parse(value)
            return True
        except ValueError:
            continue
    return False


def require_retrieval_limit(limit: int) -> None:
    """Reject unbounded retrieval and reject booleans rather than treating them as integers."""
    if type(limit) is not int or not 1 <= limit <= MAX_RETRIEVAL_LIMIT:
        raise ValidationError("invalid_retrieval_limit", "Retrieval limit must be between 1 and 100")


def require_filter_values(name: str, values: tuple[str, ...]) -> None:
    """Require explicit nonempty unique filter values; an empty tuple means unrestricted."""
    for value in values:
        require_non_empty(name, value)
    if len(values) != len(set(values)):
        raise ValidationError(
            "duplicate_retrieval_filter", "Retrieval filters must be unique", {"field": name}
        )

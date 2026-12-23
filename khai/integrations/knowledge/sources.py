# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded source reads and deterministic text extraction; never execute source content."""

from __future__ import annotations

import asyncio
import hashlib
import io
import unicodedata
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path

from khai.core.errors import CapabilityError, ProviderError, ValidationError

MAX_SOURCE_BYTES = 20 * 1024 * 1024
MAX_EXTRACTED_CHARS = 2_000_000
MAX_PDF_PAGES = 500


@dataclass(frozen=True, kw_only=True)
class SourceInput:
    """Explicit source identity plus immutable original bytes, separate from storage identity."""

    source_id: str
    source_version: str
    name: str
    data: bytes = field(repr=False)

    def __post_init__(self) -> None:
        for value in (self.source_id, self.source_version, self.name):
            if not isinstance(value, str) or not value.strip():
                raise ValidationError("invalid_knowledge_source", "Source identity fields are required")
        if not isinstance(self.data, bytes) or not 0 < len(self.data) <= MAX_SOURCE_BYTES:
            raise ValidationError("invalid_knowledge_source", "Source is empty or exceeds byte limit")

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()


@dataclass(frozen=True, kw_only=True)
class TextPage:
    """Canonical NFC text, retaining whitespace and line boundaries for citation offsets."""

    text: str = field(repr=False)
    page_number: int | None = None


@dataclass(frozen=True, kw_only=True)
class ParsedSource:
    source: SourceInput = field(repr=False)
    parser: str
    pages: tuple[TextPage, ...] = field(repr=False)
    markdown: bool = False


def normalize_text(text: str) -> str:
    """Normalize Unicode/newlines without collapsing paragraphs or rewriting source claims."""
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))


async def read_local_source(
    path: Path, source_id: str, source_version: str | None = None
) -> SourceInput:
    """Read a named regular local file with a hard byte bound; no recursive discovery."""

    def read() -> SourceInput:
        failure = None
        try:
            if not path.is_file():
                raise OSError("Not a regular file")
            with path.open("rb") as stream:
                data = stream.read(MAX_SOURCE_BYTES + 1)
        except OSError:
            failure = ProviderError(
                "knowledge_source_unavailable", "Configured source could not be read"
            )
        if failure:
            raise failure
        return SourceInput(
            source_id=source_id,
            source_version=hashlib.sha256(data).hexdigest()
            if source_version is None
            else source_version,
            name=path.name,
            data=data,
        )

    return await asyncio.to_thread(read)


def parse_source(source: SourceInput) -> ParsedSource:
    """Extract UTF-8 text/Markdown or text-bearing PDF; no OCR, links or embedded programs."""
    suffix = Path(source.name).suffix.casefold()
    if suffix in (".txt", ".md", ".markdown"):
        failure = None
        try:
            text = normalize_text(source.data.decode("utf-8-sig"))
        except UnicodeDecodeError:
            failure = ValidationError("knowledge_source_encoding", "Text source must use UTF-8")
        if failure:
            raise failure
        pages = (TextPage(text=text),)
        parser = "utf8-nfc-lines-v1"
    elif suffix == ".pdf":
        pages, parser = _parse_pdf(source.data)
    else:
        raise CapabilityError(
            "knowledge_source_format", "Supported source formats: txt, md, markdown, pdf"
        )
    if not any(page.text.strip() for page in pages):
        raise CapabilityError(
            "knowledge_source_no_text", "Source has no extractable text; OCR is not enabled"
        )
    if sum(len(page.text) for page in pages) > MAX_EXTRACTED_CHARS:
        raise CapabilityError("knowledge_source_text_limit", "Extracted source exceeds character limit")
    if any("\x00" in page.text for page in pages):
        raise ValidationError("knowledge_source_encoding", "Source contains binary text data")
    return ParsedSource(
        source=source, parser=parser, pages=pages, markdown=suffix in (".md", ".markdown")
    )


def _parse_pdf(data: bytes) -> tuple[tuple[TextPage, ...], str]:
    failure = None
    try:
        from pypdf import PdfReader  # optional: rag-pdf
    except ImportError:
        failure = ProviderError(
            "knowledge_parser_unavailable", "Install the rag-pdf extra for PDF sources"
        )
    if failure:
        raise failure
    try:
        reader = PdfReader(io.BytesIO(data), strict=True)
        if reader.is_encrypted:
            raise CapabilityError(
                "knowledge_source_encrypted", "Encrypted PDF sources are not supported"
            )
        if len(reader.pages) > MAX_PDF_PAGES:
            raise CapabilityError("knowledge_source_page_limit", "PDF exceeds page limit")
        pages = []
        total = 0
        for number, page in enumerate(reader.pages, 1):
            text = normalize_text(page.extract_text() or "")
            total += len(text)
            if total > MAX_EXTRACTED_CHARS:
                raise CapabilityError("knowledge_source_text_limit", "PDF exceeds character limit")
            pages.append(TextPage(text=text, page_number=number))
        return tuple(pages), "pypdf-" + version("pypdf") + "-nfc-v1"
    except CapabilityError:
        raise
    except Exception:
        failure = ValidationError("knowledge_source_invalid_pdf", "PDF could not be parsed")
    raise failure

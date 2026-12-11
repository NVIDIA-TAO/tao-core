# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded source reads and deterministic text extraction; never execute source content."""

from __future__ import annotations

import asyncio
import hashlib
import io
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from importlib.metadata import version
from pathlib import Path
from types import MappingProxyType

from khai.core.contracts.retrieval import is_iso_time
from khai.core.errors import CapabilityError, ProviderError, ValidationError

MAX_SOURCE_BYTES = 20 * 1024 * 1024
MAX_EXTRACTED_CHARS = 2_000_000
MAX_PDF_PAGES = 500
MAX_FRONT_MATTER_CHARS = 4096
# Keys a Markdown source's YAML front-matter may set. task/model/stage become the record's exact filters,
# source_url/source_revision/fetched_at its provenance; verified_at, title and licence are read by the
# knowledge commands (staleness, listings) and kept out of the indexed text.
RECORD_KEYS = ("task", "model", "stage")
PROVENANCE_KEYS = ("source_url", "source_revision", "fetched_at")
FRONT_MATTER_KEYS = frozenset((*RECORD_KEYS, *PROVENANCE_KEYS, "verified_at", "title", "licence"))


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
    metadata: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))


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
        metadata: Mapping[str, str] = MappingProxyType({})
        parser = "utf8-nfc-lines-v1"
        if suffix != ".txt":
            metadata, text = split_front_matter(text)
            parser = "utf8-nfc-front-matter-lines-v2"  # Markdown: the text after the front-matter
        pages = (TextPage(text=text),)
    elif suffix == ".pdf":
        pages, parser = _parse_pdf(source.data)
    elif suffix in (".html", ".htm"):
        failure = None
        try:
            html = source.data.decode("utf-8-sig")
        except UnicodeDecodeError:
            failure = ValidationError("knowledge_source_encoding", "HTML source must use UTF-8")
        if failure:
            raise failure
        pages = (TextPage(text=normalize_text(html_text(html))),)
        parser = "html-text-v1"
    else:
        raise CapabilityError(
            "knowledge_source_format", "Supported source formats: txt, md, markdown, pdf, html"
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
        source=source,
        parser=parser,
        pages=pages,
        markdown=suffix in (".md", ".markdown", ".html", ".htm"),
        metadata=metadata if suffix in (".md", ".markdown") else MappingProxyType({}),
    )


def html_text(html: str) -> str:
    """The readable text of an HTML page as Markdown-like lines: headings as ``#``, list items as ``-``,
    table cells joined by `` | ``; scripts, styles, navigation and other markup dropped. Nothing is fetched
    or run."""
    from html.parser import HTMLParser

    skipped = {"script", "style", "nav", "footer", "noscript", "svg", "head"}
    blocks = {"p", "div", "section", "article", "br", "tr", "pre", "blockquote", "dt", "dd"}

    class Text(HTMLParser):
        def __init__(self) -> None:
            super().__init__(convert_charrefs=True)
            self.lines: list[str] = []
            self.line: list[str] = []
            self.skip = 0
            self.prefix = ""
            self.cells: list[str] | None = None

        def flush(self) -> None:
            text = " ".join("".join(self.line).split())
            if text:
                self.lines.append(self.prefix + text)
            self.line, self.prefix = [], ""

        def handle_starttag(self, tag: str, attrs: list) -> None:
            if tag == "body":  # a page may leave </head> out
                self.skip = 0
            elif tag in skipped:
                self.skip += 1
            elif self.skip:
                return
            elif self.cells is not None and tag not in ("td", "th", "tr"):
                if tag in blocks or tag in ("li", "h1", "h2", "h3", "h4", "h5", "h6"):
                    self.line.append(" ")  # a paragraph or list inside a table cell stays in that cell
            elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
                self.flush()
                self.prefix = "#" * int(tag[1]) + " "
            elif tag == "li":
                self.flush()
                self.prefix = "- "
            elif tag == "tr":
                self.flush()
                self.cells = []
            elif tag in ("td", "th") and self.cells is not None:
                if "".join(self.line).strip():  # the previous cell left without </td>
                    self.cells.append(" ".join("".join(self.line).split()))
                self.line = []
            elif tag in blocks:
                self.flush()

        def handle_endtag(self, tag: str) -> None:
            if tag in skipped:
                self.skip = max(0, self.skip - 1)
            elif self.skip:
                return
            elif self.cells is not None and tag not in ("td", "th", "tr", "table"):
                if tag in blocks or tag == "li":
                    self.line.append(" ")
            elif tag in ("td", "th") and self.cells is not None:
                self.cells.append(" ".join("".join(self.line).split()))
                self.line = []
            elif tag in ("tr", "table") and self.cells is not None:
                if "".join(self.line).strip():
                    self.cells.append(" ".join("".join(self.line).split()))
                    self.line = []
                row = " | ".join(cell for cell in self.cells if cell)
                if row:
                    self.lines.append(row)
                self.cells = None
            elif tag in ("h1", "h2", "h3", "h4", "h5", "h6", "li", *blocks):
                self.flush()

        def handle_data(self, data: str) -> None:
            if not self.skip:
                self.line.append(data)

    reader = Text()
    reader.feed(html)
    reader.close()
    reader.flush()
    return "\n\n".join(reader.lines) + "\n"


def split_front_matter(text: str) -> tuple[Mapping[str, str], str]:
    """Split a leading ``---`` YAML block from Markdown; return its checked values and the body."""
    if not text.startswith("---\n"):
        return MappingProxyType({}), text
    end = text.find("\n---\n", 3)
    if end < 0 and text.endswith("\n---"):
        end = len(text) - 4
    if end < 0 or end > MAX_FRONT_MATTER_CHARS:
        raise _front_matter("The front-matter block is not closed with ---")
    import yaml

    try:
        # BaseLoader keeps every scalar as written: a revision 007 or 1.10 is not turned into a number
        values = yaml.load(text[4:end], Loader=yaml.BaseLoader)
    except yaml.YAMLError:
        raise _front_matter("The front-matter is not valid YAML") from None
    if values is None:
        values = {}
    if not isinstance(values, dict):
        raise _front_matter("The front-matter must be a mapping")
    unknown = sorted(str(key) for key in values if key not in FRONT_MATTER_KEYS)
    if unknown:
        raise _front_matter(f"Unknown front-matter keys: {', '.join(unknown)}")
    checked = {}
    for key, value in values.items():
        if isinstance(value, (date, datetime)):
            value = value.isoformat()
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            value = str(value)
        if not isinstance(value, str) or not value.strip():
            raise _front_matter(f"Front-matter {key} must be nonempty text")
        if key in ("source_url", "source_revision") and any(c.isspace() for c in value):
            raise _front_matter(f"Front-matter {key} must not contain spaces")
        if key in ("fetched_at", "verified_at") and not is_iso_time(value):
            raise _front_matter(f"Front-matter {key} must be an ISO 8601 date")
        checked[key] = value.strip()
    body = text[end + 5 :] if end + 5 <= len(text) else ""
    return MappingProxyType(checked), body


def _front_matter(message: str) -> ValidationError:
    return ValidationError("knowledge_source_front_matter", message)


def _parse_pdf(data: bytes) -> tuple[tuple[TextPage, ...], str]:
    failure = None
    try:
        from pypdf import PdfReader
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

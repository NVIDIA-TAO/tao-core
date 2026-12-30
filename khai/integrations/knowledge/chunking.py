# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic chunks with exact page/text offsets and heading breadcrumbs.

A chunk is embedded under its heading breadcrumb (``embedding_text``): a table row cut away from its card
still carries the card and section it belongs to. The stored text and its offsets stay exactly the source's.
A chunk stays inside one section; a longer section is cut into chunks that end at a line break when one is in
their second half, so a list item or table row is not cut in two. Chunks do not overlap unless the
configuration asks for it.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from khai.core.contracts.knowledge import CitationLocation
from khai.core.contracts.retrieval import MAX_CITATION_HEADING_CHARS
from khai.core.errors import CapabilityError, ValidationError
from khai.integrations.knowledge.sources import ParsedSource

MAX_SOURCE_CHUNKS = 10000
HEADING_SEPARATOR = " › "
_HEADING = re.compile(r"^(#{1,6})[ \t]+")
HeadingPath = tuple[str, ...]


def embedding_text(heading_path: tuple[str, ...], content: str) -> str:
    """The text a chunk's vector is computed from: its heading breadcrumb on a line of its own, then the
    chunk. A chunk without headings is embedded as it is."""
    return f"{HEADING_SEPARATOR.join(heading_path)}\n\n{content}" if heading_path else content


@dataclass(frozen=True, kw_only=True)
class ChunkingConfig:
    """At most ``max_chars`` per chunk (about 150 tokens at the default) and ``overlap_chars`` repeated from
    the chunk before. KHAI's cards are short and structured, and the CV agent's pre-retrieval searches them
    with a whole intent: passages of one section of at most 600 characters ranked a plan's cards best (merged
    into 2,000-character passages, the composed-workflow card fell from first to sixth); overlap added records
    and no recall."""

    max_chars: int = 600
    overlap_chars: int = 0

    def __post_init__(self) -> None:
        if (
            type(self.max_chars) is not int
            or not 16 <= self.max_chars <= 16000
            or type(self.overlap_chars) is not int
            or not 0 <= self.overlap_chars < self.max_chars
        ):
            raise ValidationError(
                "invalid_chunk_config", "Require 16..16000 characters and smaller overlap"
            )


@dataclass(frozen=True, kw_only=True)
class TextChunk:
    text: str = field(repr=False)
    citation: CitationLocation


def chunk_source(
    source: ParsedSource, config: ChunkingConfig, fits_document: Callable[[str], bool] | None = None
) -> tuple[TextChunk, ...]:
    """Fit every chunk to both character and optional model-specific token budgets.

    A Markdown chunk stays inside one section (it never runs across a heading), so its heading breadcrumb
    names what it holds. The fitting hook includes embedding prefixes/special tokens and is asked about the
    chunk as it is embedded, under that breadcrumb. No text is discarded to fit the model; smaller
    overlapping chunks cover each section.
    """
    chunks: list[TextChunk] = []
    for page in source.pages:
        text = page.text
        headings = _headings(text) if source.markdown else []
        for first, last, path in _sections(text, headings):
            for start, end in _windows(text, first, last, config, _fitting(fits_document, path)):
                content = text[start:end]
                if not content.strip():
                    continue
                if len(chunks) >= MAX_SOURCE_CHUNKS:
                    raise ValidationError("knowledge_build_limit", "Source exceeds chunk limit")
                chunks.append(
                    TextChunk(
                        text=content,
                        citation=CitationLocation(
                            page_number=page.page_number, char_start=start, char_end=end, heading_path=path
                        ),
                    )
                )
    return tuple(chunks)


def _fitting(
    fits_document: Callable[[str], bool] | None, path: tuple[str, ...]
) -> Callable[[str], bool] | None:
    if fits_document is None:
        return None
    return lambda content: fits_document(embedding_text(path, content))


def _windows(
    text: str, first: int, last: int, config: ChunkingConfig, fits: Callable[[str], bool] | None
) -> list[tuple[int, int]]:
    """[start, end) windows covering text[first:last], overlapping by ``config.overlap_chars``."""
    windows, start = [], first
    while start < last:
        end = min(last, start + config.max_chars)
        if fits is not None:
            while end > start and not fits(text[start:end]):
                end = start + (end - start) // 2
            if end == start:
                raise CapabilityError("embedding_input_limit", "Model cannot embed even one source character")
        # Prefer a line break, then a space, only when it does not discard most of the chunk.
        if end < last:
            half = start + (end - start) // 2
            cut = text.rfind("\n", half, end)
            if cut < 0:
                cut = text.rfind(" ", half, end)
            # Tokenizers are not monotone over prefixes: a shorter whitespace
            # cut can tokenize to more tokens than the already fitted window.
            if cut > start and (fits is None or fits(text[start : cut + 1])):
                end = cut + 1
        windows.append((start, end))
        if end == last:
            break
        start = max(start + 1, end - min(config.overlap_chars, (end - start) // 2))
    return windows


def _sections(text: str, headings: list[tuple[int, HeadingPath]]) -> list[tuple[int, int, HeadingPath]]:
    """(start, end, heading path) of each section. A heading starts a new section, except while the current
    one holds nothing but headings (a title directly over its first subheading): that one takes the deeper
    path instead, so no chunk is a bare heading."""
    opened: list[tuple[int, HeadingPath]] = [(0, ())]
    for offset, path in headings:
        if _only_headings(text[opened[-1][0] : offset]):
            opened[-1] = (opened[-1][0], path)
        else:
            opened.append((offset, path))
    ends = [offset for offset, _ in opened[1:]] + [len(text)]
    return [(offset, end, path) for (offset, path), end in zip(opened, ends)]


def _only_headings(segment: str) -> bool:
    return all(not line.strip() or _HEADING.match(line) for line in segment.splitlines())


def _headings(text: str) -> list[tuple[int, tuple[str, ...]]]:
    headings, stack, offset = [], [], 0
    fence = None
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            marker = stripped[:3]
            fence = None if fence == marker else marker if fence is None else fence
        if fence is None:
            match = _HEADING.match(line)
            if match:
                level, title = len(match[1]), line[match.end() :].rstrip().rstrip("#").rstrip()
                if not title:
                    offset += len(line)
                    continue
                # Validate once before attaching this title to potentially thousands
                # of chunks. Retain source text, but reject oversized citation metadata.
                if len(title) > MAX_CITATION_HEADING_CHARS:
                    raise ValidationError(
                        "knowledge_heading_limit", "Source heading exceeds citation character limit"
                    )
                stack = [(n, t) for n, t in stack if n < level] + [(level, title)]
                headings.append((offset, tuple(title for _, title in stack)))
        offset += len(line)
    return headings

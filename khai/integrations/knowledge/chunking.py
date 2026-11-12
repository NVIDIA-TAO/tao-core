# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic overlapping chunks with exact page/text offsets and heading breadcrumbs."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from khai.core.contracts.knowledge import CitationLocation
from khai.core.contracts.retrieval import MAX_CITATION_HEADING_CHARS
from khai.core.errors import CapabilityError, ValidationError
from khai.integrations.knowledge.sources import ParsedSource

MAX_SOURCE_CHUNKS = 10000


@dataclass(frozen=True, kw_only=True)
class ChunkingConfig:
    max_chars: int = 600
    overlap_chars: int = 80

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

    The fitting hook includes embedding prefixes/special tokens. No text is
    discarded to fit the model; smaller overlapping chunks cover the source.
    """
    chunks = []
    for page in source.pages:
        text, start = page.text, 0
        headings = _headings(text) if source.markdown else []
        heading_index = 0
        path: tuple[str, ...] = ()
        while start < len(text):
            end = min(len(text), start + config.max_chars)
            if fits_document is not None:
                while end > start and not fits_document(text[start:end]):
                    end = start + (end - start) // 2
                if end == start:
                    raise CapabilityError(
                        "embedding_input_limit", "Model cannot embed even one source character"
                    )
            # Prefer a whitespace break only when it does not discard most of the chunk.
            if end < len(text):
                cut = max(
                    text.rfind("\n", start + (end - start) // 2, end),
                    text.rfind(" ", start + (end - start) // 2, end),
                )
                # Tokenizers are not monotone over prefixes: a shorter whitespace
                # cut can tokenize to more tokens than the already fitted window.
                if cut > start and (fits_document is None or fits_document(text[start : cut + 1])):
                    end = cut + 1
            content = text[start:end]
            if content.strip():
                if len(chunks) >= MAX_SOURCE_CHUNKS:
                    raise ValidationError("knowledge_build_limit", "Source exceeds chunk limit")
                while heading_index < len(headings) and headings[heading_index][0] <= start:
                    path = headings[heading_index][1]
                    heading_index += 1
                chunks.append(
                    TextChunk(
                        text=content,
                        citation=CitationLocation(
                            page_number=page.page_number,
                            char_start=start,
                            char_end=end,
                            heading_path=path,
                        ),
                    )
                )
            if end == len(text):
                break
            start = max(start + 1, end - min(config.overlap_chars, (end - start) // 2))
    return tuple(chunks)


def _headings(text: str) -> list[tuple[int, tuple[str, ...]]]:
    headings, stack, offset = [], [], 0
    fence = None
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            marker = stripped[:3]
            fence = None if fence == marker else marker if fence is None else fence
        if fence is None:
            match = re.match(r"^(#{1,6})[ \t]+", line)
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

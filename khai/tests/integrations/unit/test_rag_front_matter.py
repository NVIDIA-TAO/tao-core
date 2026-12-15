# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""QA edge cases: Markdown YAML front-matter in knowledge sources."""

import pytest

from khai.core.contracts.embeddings import EmbeddingSpace
from khai.core.contracts.scope import AccessScope
from khai.core.errors import KhaiError, ValidationError
from khai.integrations.knowledge.sources import (
    MAX_FRONT_MATTER_CHARS,
    SourceInput,
    parse_source,
    split_front_matter,
)
from khai.integrations.knowledge.workflow import prepare_snapshot

SPACE = EmbeddingSpace(provider="p", model="m", revision="1", dimensions=3, configuration_sha256="a" * 64)
SCOPE = AccessScope(user_id="u", workspace_id="w")


def parsed(data: bytes, name="card.md"):
    return parse_source(SourceInput(source_id="s", source_version="v", name=name, data=data))


def records(data: bytes, name="card.md"):
    return prepare_snapshot(
        [SourceInput(source_id="s", source_version="v", name=name, data=data)],
        scope=SCOPE,
        collection="docs",
        snapshot="s1",
        approved_by="qa",
        embedding_space=SPACE,
    ).records


def test_crlf_front_matter_is_read():
    source = parsed(b"---\r\ntask: t1\r\nstage: mining\r\n---\r\n# H\r\nbody\r\n")
    assert dict(source.metadata) == {"task": "t1", "stage": "mining"}
    assert source.pages[0].text == "# H\nbody\n"


def test_bom_before_front_matter_is_read():
    source = parsed(b"\xef\xbb\xbf---\ntask: t1\n---\n# H\nbody")
    assert source.metadata["task"] == "t1" and source.pages[0].text.startswith("# H")


def test_empty_front_matter_block_is_accepted_as_no_metadata():
    source = parsed(b"---\n---\n# H\nbody")
    assert dict(source.metadata) == {} and source.pages[0].text == "# H\nbody"


def test_body_with_thematic_breaks_keeps_them():
    source = parsed(b"---\ntask: t\n---\n# H\npara\n\n---\n\nmore\n---\nend")
    assert source.metadata["task"] == "t"
    assert source.pages[0].text == "# H\npara\n\n---\n\nmore\n---\nend"


def test_front_matter_longer_than_the_limit_is_refused_with_the_front_matter_code():
    long = b"---\ntitle: " + b"x" * (MAX_FRONT_MATTER_CHARS + 10) + b"\n---\n# H\nbody"
    with pytest.raises(ValidationError) as error:
        parsed(long)
    assert error.value.info.code == "knowledge_source_front_matter"


def test_unicode_values_are_kept_and_nfc_normalized():
    source = parsed("---\ntitle: Đánh giá Café\n---\n# H\nbody".encode())
    assert source.metadata["title"] == "Đánh giá Café"


def test_markdown_suffix_and_upper_case_md_read_front_matter():
    assert parsed(b"---\ntask: t\n---\n# H\nbody", name="x.markdown").metadata["task"] == "t"
    assert parsed(b"---\ntask: t\n---\n# H\nbody", name="X.MD").metadata["task"] == "t"


def test_txt_starting_with_dashes_is_plain_text():
    source = parsed(b"---\ntask: t\n---\nbody", name="x.txt")
    assert dict(source.metadata) == {} and source.pages[0].text.startswith("---\ntask: t")


def test_front_matter_closed_at_end_of_file_without_body_is_no_text():
    with pytest.raises(KhaiError) as error:
        parsed(b"---\ntask: t\n---")
    assert error.value.info.code == "knowledge_source_no_text"


def test_citation_offsets_index_the_stripped_body():
    body = "# Heading\nSome text about budgets.\n\n## Sub\nMore text.\n"
    data = ("---\ntask: t\nsource_revision: abc\n---\n" + body).encode()
    for record in records(data):
        citation = record.citation
        assert body[citation.char_start : citation.char_end] == record.content
        assert record.task == "t" and record.provenance.source_revision == "abc"


@pytest.mark.parametrize("revision", ["0123456", "1.10", "007"])
def test_numeric_looking_revisions_keep_their_exact_text(revision):
    # A Git short SHA of digits, an NGC version "1.10": YAML would read them as octal / float numbers.
    metadata, _ = split_front_matter(f"---\nsource_revision: {revision}\n---\nbody")
    assert metadata["source_revision"] == revision


def test_an_impossible_yaml_date_is_a_front_matter_validation_error():
    # PyYAML raises ValueError (not YAMLError) while constructing 2026-13-45 as a date.
    with pytest.raises(ValidationError) as error:
        split_front_matter("---\nverified_at: 2026-13-45\n---\nbody")
    assert error.value.info.code == "knowledge_source_front_matter"


def test_datetime_fetched_at_with_timezone_is_accepted():
    metadata, _ = split_front_matter("---\nfetched_at: 2026-12-09T10:00:00Z\n---\nbody")
    assert metadata["fetched_at"].startswith("2026-12-09T10:00:00")


def test_boolean_like_task_keeps_its_exact_text_not_a_converted_value():
    assert split_front_matter("---\ntask: yes\n---\nbody")[0]["task"] == "yes"

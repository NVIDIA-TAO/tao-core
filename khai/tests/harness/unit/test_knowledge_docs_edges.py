# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""QA edge cases: generated knowledge cards parse, fit and build, also with a site registry layer."""

import re

import pytest
import yaml

from khai.core.contracts.embeddings import EmbeddingSpace
from khai.core.contracts.scope import AccessScope
from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.cv.knowledge import load_registry
from khai.harness.cv.knowledge_docs import generate
from khai.integrations.knowledge.sources import (
    MAX_EXTRACTED_CHARS,
    MAX_FRONT_MATTER_CHARS,
    SourceInput,
    parse_source,
)
from khai.integrations.knowledge.workflow import prepare_snapshot

SPACE = EmbeddingSpace(provider="p", model="m", revision="1", dimensions=3, configuration_sha256="a" * 64)
SCOPE = AccessScope(user_id="u", workspace_id="w")


def _parse(doc):
    return parse_source(
        SourceInput(source_id=doc.source_id, source_version="v", name=doc.name, data=doc.markdown.encode())
    )


def _site_registry(tmp_path, **lists):
    directory = tmp_path / "k"
    directory.mkdir()
    (directory / "site.yaml").write_text(yaml.safe_dump({"schema_version": 1, **lists}))
    return load_registry(directory)


def _field(**changes):
    return {
        "id": "site_field",
        "model": "siglip2-pas",
        "data_format": "retrieval.identities",
        "field": "camera_id",
        "type": "string",
        "required": False,
        "description": "Camera | id",
        "verified_at": "2026-12-09",
        "verified_by": "site",
        "source": {"kind": "experiment", "ref": "khai/notes.md"},
        **changes,
    }


def _check_all(docs):
    for doc in docs:
        parsed = _parse(doc)
        text = parsed.pages[0].text
        assert text.strip(), doc.source_id
        assert len(doc.markdown) < MAX_EXTRACTED_CHARS, doc.source_id
        if doc.markdown.startswith("---\n"):
            assert doc.markdown.index("\n---\n", 3) <= MAX_FRONT_MATTER_CHARS, doc.source_id


def test_every_shipped_card_parses_is_nonempty_and_within_limits():
    _check_all(generate(load_cv_defaults(), load_registry()))


def test_every_collection_of_shipped_cards_prepares_as_one_snapshot():
    docs = generate(load_cv_defaults(), load_registry())
    for collection in sorted({doc.collection for doc in docs}):
        sources = [
            SourceInput(
                source_id=doc.source_id,
                source_version="v",
                name=doc.name.rsplit("/", 1)[-1],
                data=doc.markdown.encode(),
            )
            for doc in docs
            if doc.collection == collection
        ]
        prepared = prepare_snapshot(
            sources, scope=SCOPE, collection=collection, snapshot="g", approved_by="qa", embedding_space=SPACE
        )
        assert prepared.records, collection


def test_markdown_tables_have_a_constant_number_of_unescaped_pipes():
    for doc in generate(load_cv_defaults(), load_registry()):
        table: list[int] = []
        for line in _parse(doc).pages[0].text.splitlines() + [""]:
            if line.startswith("|"):
                table.append(len(re.findall(r"(?<!\\)\|", line)))
            elif table:
                assert len(set(table)) == 1, (doc.source_id, table)
                table = []


def test_a_site_format_field_whose_source_ref_has_spaces_still_makes_a_parseable_card(tmp_path):
    # Source.ref is free text ("site legal review" is used for licences); the card puts it in source_url,
    # which the front-matter parser refuses when it contains spaces.
    registry = _site_registry(
        tmp_path, format_fields=[_field(source={"kind": "experiment", "ref": "PAS team notes"})]
    )
    _check_all(generate(load_cv_defaults(), registry))


def test_a_site_format_field_for_an_existing_row_schema_field_keeps_source_ids_unique(tmp_path):
    registry = _site_registry(tmp_path, format_fields=[_field(field="identity")])
    docs = generate(load_cv_defaults(), registry)
    ids = [doc.source_id for doc in docs]
    names = [(doc.collection, doc.name) for doc in docs]
    assert len(ids) == len(set(ids)) and len(names) == len(set(names))


@pytest.mark.parametrize("field", ["../../escape", "a/b"])
def test_a_site_format_field_name_cannot_steer_the_card_path(tmp_path, field):
    # the registry refuses a field name that is not an identifier, so no card path can be steered by it
    with pytest.raises(ValueError):
        _site_registry(tmp_path, format_fields=[_field(field=field)])


def test_site_facts_with_pipes_and_newlines_keep_cards_parseable(tmp_path):
    registry = _site_registry(
        tmp_path,
        benchmarks=[
            {
                "id": "site_b",
                "model": "siglip2-pas",
                "dataset": "d|x",
                "split": "s",
                "metric": "m",
                "value": 0.5,
                "conditions": "line one\n---\nline | two",
                "source": {"kind": "experiment", "ref": "r"},
                "verified_at": "2026-12-09",
                "verified_by": "v",
            }
        ],
    )
    _check_all(generate(load_cv_defaults(), registry))

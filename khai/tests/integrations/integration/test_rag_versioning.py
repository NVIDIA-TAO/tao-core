# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned knowledge: source provenance from front-matter, rollback, snapshot telemetry, tool thresholds."""

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from khai.core.contracts.embeddings import EmbeddingResult, EmbeddingSpace
from khai.core.contracts.knowledge import KnowledgeQuery, KnowledgeRecord
from khai.core.contracts.knowledge_collections import CollectionKey, SnapshotKey, SnapshotStatus
from khai.core.contracts.retrieval import RetrievalProvenance
from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.errors import ConflictError, NotFoundError, ValidationError
from khai.core.telemetry import TelemetryRecorder
from khai.integrations.knowledge.chunking import ChunkingConfig
from khai.integrations.knowledge.sources import SourceInput
from khai.integrations.knowledge.store import SQLiteRAGConfig, SQLiteRAGStore
from khai.integrations.knowledge.workflow import build_snapshot, prepare_snapshot, stage_snapshot

SPACE = EmbeddingSpace(
    provider="controlled", model="three-topics", revision="v1", dimensions=3, configuration_sha256="a" * 64
)
SCOPE = AccessScope(user_id="fixture-user", workspace_id="fixture-workspace")


class Embedder:
    """Budget words on axis 0, cancellation words on axis 1, everything else on axis 2."""

    space = SPACE

    async def embed(self, request):
        vectors = []
        for text in request.texts:
            lowered = text.lower()
            if any(word in lowered for word in ("budget", "time", "quota")):
                vectors.append((1.0, 0.0, 0.0))
            elif any(word in lowered for word in ("cancel", "stop")):
                vectors.append((0.0, 1.0, 0.0))
            else:
                vectors.append((0.0, 0.0, 1.0))
        return EmbeddingResult(space=SPACE, vectors=tuple(vectors))


def prepared(snapshot="s1"):
    return prepare_snapshot(
        [
            SourceInput(
                source_id="budget-guide",
                source_version="v1",
                name="budget.md",
                data=b"# Project budgets\nBudget measures Job execution time; idle gaps do not count.",
            ),
            SourceInput(
                source_id="cancel-guide",
                source_version="v1",
                name="cancel.md",
                data=b"# Cancellation\nCancel the Project to stop its persistent container.",
            ),
        ],
        scope=SCOPE,
        collection="docs",
        snapshot=snapshot,
        approved_by="fixture-curator",
        embedding_space=SPACE,
    )


CARD = b"""---
task: embedding.retrieval.v1
model: siglip2-pas
stage: gap_analysis
source_url: https://gitlab.example/tao-khai/-/blob/abc/khai/core/cv/schema/methods/gap_analysis.py
source_revision: abc123
fetched_at: 2026-12-09
title: astra_attribute
---
# astra_attribute
Attribute-group failures verified by a VLM; the budget allows 800 calls.
"""


def card_snapshot(snapshot="cards", data=CARD):
    return prepare_snapshot(
        [
            SourceInput(
                source_id="khai:gears/data/gap_analysis/astra_attribute",
                source_version="v1",
                name="a.md",
                data=data,
            )
        ],
        scope=SCOPE,
        collection="docs",
        snapshot=snapshot,
        approved_by="generator",
        embedding_space=SPACE,
    )


def query(text, snapshots=(), **changes):
    return KnowledgeQuery(
        session=SessionKey(scope=SCOPE, session_id="test-session"),
        text=text,
        collections=("docs",),
        snapshots=snapshots,
        limit=2,
        **changes,
    )


async def opened(tmp_path, telemetry=None):
    config = SQLiteRAGConfig(path=tmp_path / "rag.sqlite", scope=SCOPE, embedding_space=SPACE)
    return await SQLiteRAGStore.open(config, Embedder(), telemetry=telemetry)


def test_front_matter_fills_record_metadata_and_provenance_and_is_not_indexed():
    record = card_snapshot().records[0]
    assert (record.task, record.model, record.stage) == (
        "embedding.retrieval.v1",
        "siglip2-pas",
        "gap_analysis",
    )
    provenance = record.provenance
    assert provenance.source_revision == "abc123" and provenance.fetched_at == "2026-12-09"
    assert provenance.source_url.endswith("gap_analysis.py")
    assert "source_revision" not in record.content and record.content.startswith("# astra_attribute")
    assert record.citation.heading_path == ("astra_attribute",)


def test_a_source_without_front_matter_keeps_empty_metadata():
    record = prepared().records[0]
    assert record.task is record.model is record.stage is None
    assert record.provenance.source_url is record.provenance.source_revision is None


@pytest.mark.parametrize(
    "front",
    [
        b"---\nowner: me\n---\n# x\nbody",  # unknown key
        b"---\n- a list\n---\n# x\nbody",  # not a mapping
        b"---\nfetched_at: yesterday\n---\n# x\nbody",  # not an ISO date
        b"---\ntask: [1, 2]\n---\n# x\nbody",  # not text
        b"---\ntask: a\n# x\nbody",  # never closed
        b"---\nsource_url: has space\n---\n# x\nbody",
    ],
)
def test_invalid_front_matter_is_refused(front):
    with pytest.raises(ValidationError) as error:
        card_snapshot(data=front)
    assert error.value.info.code == "knowledge_source_front_matter"


def test_records_stored_before_the_provenance_fields_still_load():
    record = card_snapshot().records[0].to_dict()
    for name in ("source_url", "source_revision", "fetched_at"):
        record["provenance"].pop(name)
    loaded = KnowledgeRecord.from_dict(record)
    assert loaded.provenance.source_url is None


def test_provenance_rejects_a_bad_fetch_date():
    with pytest.raises(ValidationError):
        RetrievalProvenance(
            source_id="s", source_version="v", source_sha256="a" * 64, fetched_at="12/09/2026"
        )


def test_restore_points_the_head_back_at_an_earlier_published_snapshot(tmp_path):
    async def scenario():
        store = await opened(tmp_path)
        first, second = prepared("s1"), prepared("s2")
        await build_snapshot(store, first, operation_id="p1", expected_generation=0)
        await build_snapshot(store, second, operation_id="p2", expected_generation=1)
        receipt = await store.collections.restore(first.spec.key, operation_id="r1", expected_generation=2)
        assert receipt.head.current_snapshot == "s1" and receipt.head.generation == 3
        assert receipt.snapshot.status is SnapshotStatus.PUBLISHED
        assert (await store.collections.get_head(first.spec.key.collection)).current_snapshot == "s1"
        assert (await store.knowledge.retrieve(query("quota")))[0].record.ref.snapshot == "s1"
        # the same operation returns its first receipt; other arguments under it conflict
        assert (
            await store.collections.restore(first.spec.key, operation_id="r1", expected_generation=2)
            == receipt
        )
        with pytest.raises(ConflictError):
            await store.collections.restore(second.spec.key, operation_id="r1", expected_generation=3)
        await store.close()

    asyncio.run(scenario())


def test_restore_refuses_the_current_a_building_a_retired_or_a_missing_snapshot_and_a_stale_generation(
    tmp_path,
):
    async def scenario():
        store = await opened(tmp_path)
        first, second = prepared("s1"), prepared("s2")
        await build_snapshot(store, first, operation_id="p1", expected_generation=0)
        with pytest.raises(ConflictError, match="current"):
            await store.collections.restore(first.spec.key, operation_id="a", expected_generation=1)
        await stage_snapshot(store, second)
        with pytest.raises(ConflictError):
            await store.collections.restore(second.spec.key, operation_id="b", expected_generation=1)
        await store.collections.publish(second.spec.key, operation_id="p2", expected_generation=1)
        await store.collections.retire(first.spec.key, operation_id="t1", expected_generation=2)
        with pytest.raises(ConflictError):
            await store.collections.restore(first.spec.key, operation_id="c", expected_generation=3)
        with pytest.raises(ConflictError):
            await store.collections.restore(second.spec.key, operation_id="d", expected_generation=0)
        missing = SnapshotKey(collection=CollectionKey(scope=SCOPE, collection="docs"), snapshot="nope")
        with pytest.raises(NotFoundError):
            await store.collections.restore(missing, operation_id="e", expected_generation=3)
        await store.close()

    asyncio.run(scenario())


def test_retrieval_telemetry_names_the_snapshots_that_answered_without_content(tmp_path):
    events = []
    recorder = TelemetryRecorder(SimpleNamespace(emit=events.append), SCOPE)

    async def scenario():
        store = await opened(tmp_path, recorder)
        await build_snapshot(store, prepared("s1"), operation_id="p1", expected_generation=0)
        await store.knowledge.retrieve(query("quota"))
        await store.close()

    asyncio.run(scenario())
    retrieve = [event for event in events if event.event_name == "knowledge.retrieve"][-1]
    assert retrieve.attributes["snapshot_id"] == "docs:s1"
    assert "quota" not in json.dumps(retrieve.to_dict())


def test_a_query_similarity_floor_returns_nothing_when_no_passage_is_close(tmp_path):
    async def scenario():
        store = await opened(tmp_path)
        await build_snapshot(store, prepared("s1"), operation_id="p1", expected_generation=0)
        # "project" matches both passages by keyword but embeds on the third axis, far from both
        assert await store.knowledge.retrieve(query("project"))
        assert await store.knowledge.retrieve(query("project", min_similarity=0.9)) == ()
        assert await store.knowledge.retrieve(query("quota", min_similarity=0.9))
        await store.close()

    asyncio.run(scenario())


def test_a_chunk_is_embedded_under_its_headings_and_stored_as_the_source_text(tmp_path):
    """A table row far below its heading names no topic itself; its vector comes from the breadcrumb, so a
    floored query for the card's subject still finds it. The stored text and FTS entry stay the source's."""
    table = "\n".join(f"| field_{n} | value_{n} |" for n in range(12))
    data = f"# Budget\n## Fields\n{table}".encode()
    card = SourceInput(source_id="budget-card", source_version="v1", name="card.md", data=data)

    async def scenario():
        store = await opened(tmp_path)
        built = prepare_snapshot(
            [card],
            scope=SCOPE,
            collection="docs",
            snapshot="s1",
            approved_by="t",
            embedding_space=SPACE,
            chunking=ChunkingConfig(max_chars=60, overlap_chars=10),
        )
        last = built.records[-1]
        assert "Budget" not in last.content and last.citation.heading_path == ("Budget", "Fields")
        await build_snapshot(store, built, operation_id="p1", expected_generation=0)
        found = await store.knowledge.retrieve(replace(query("quota", min_similarity=0.9), limit=10))
        assert last.ref in {item.record.ref for item in found}
        assert {item.record.content for item in found} == {record.content for record in built.records}
        await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(("cap", "short_card_found"), [(2, True), (0, False)])
def test_a_long_card_holds_at_most_its_share_of_a_result(tmp_path, cap, short_card_found):
    """A model's configuration card (many passages, all about the model) filled the top five and pushed
    out its preset card; with a cap per source the other card is returned."""
    long_card = "# Budget settings\n" + "".join(f"Budget setting {n} limits the time.\n" for n in range(40))
    sources = [
        SourceInput(source_id="settings", source_version="v1", name="settings.md", data=long_card.encode()),
        SourceInput(source_id="quota", source_version="v1", name="quota.md", data=b"# Quota\nQuota time."),
    ]

    async def scenario():
        config = SQLiteRAGConfig(
            path=tmp_path / "rag.sqlite", scope=SCOPE, embedding_space=SPACE, max_passages_per_source=cap
        )
        store = await SQLiteRAGStore.open(config, Embedder())
        built = prepare_snapshot(
            sources,
            scope=SCOPE,
            collection="docs",
            snapshot="s1",
            approved_by="t",
            embedding_space=SPACE,
            chunking=ChunkingConfig(max_chars=60, overlap_chars=10),
        )
        assert sum(record.provenance.source_id == "settings" for record in built.records) > 5
        await build_snapshot(store, built, operation_id="p1", expected_generation=0)
        found = await store.knowledge.retrieve(replace(query("budget time quota"), limit=5))
        await store.close()
        return [item.record.provenance.source_id for item in found]

    sources_found = asyncio.run(scenario())
    assert ("quota" in sources_found) is short_card_found
    if cap:
        assert sources_found.count("settings") == cap and len(sources_found) == 3
    else:
        assert len(sources_found) == 5


@pytest.mark.parametrize("value", [1.5, -2.0, float("nan")])
def test_query_similarity_floor_must_be_a_cosine(value):
    with pytest.raises(ValidationError):
        query("quota", min_similarity=value)


def test_a_complete_staged_snapshot_can_be_evaluated_before_it_is_published(tmp_path):
    async def scenario():
        store = await opened(tmp_path)
        staged = prepared("s1")
        await stage_snapshot(store, staged)
        assert await store.knowledge.retrieve(query("quota")) == ()  # nothing published
        found = await store.knowledge.retrieve_snapshot(query("quota"), staged.spec.key)
        assert found[0].record.provenance.source_id == "budget-guide"
        other = KnowledgeQuery(
            session=SessionKey(scope=SCOPE, session_id="s"), text="quota", collections=("x",)
        )
        with pytest.raises(ValidationError):
            await store.knowledge.retrieve_snapshot(other, staged.spec.key)
        partial = prepared("s2")
        await store.collections.begin(partial.spec)
        await store.knowledge.ingest(partial.records[0])
        with pytest.raises(ConflictError, match="not complete"):
            await store.knowledge.retrieve_snapshot(query("quota"), partial.spec.key)
        await store.close()

    asyncio.run(scenario())


def test_update_requests_are_kept_capped_and_listed_newest_first(tmp_path):
    async def scenario():
        store = await opened(tmp_path)
        await store.record_request(
            question="INT8 on Orin?",
            collections=("khai-models",),
            model="siglip2-pas",
            task=None,
            stage=None,
        )
        await store.record_request(
            question="x" * 500, collections=("tao-models",), model=None, task=None, stage=None
        )
        listed = await store.requests(limit=10)
        assert [len(item["question"]) for item in listed] == [200, 13]
        assert listed[1]["model"] == "siglip2-pas" and listed[1]["collections"] == ["khai-models"]
        await store.close()
        reopened = await opened(tmp_path)  # the table survives a reopen (same schema version)
        assert len(await reopened.requests(limit=1)) == 1
        await reopened.close()

    asyncio.run(scenario())


HTML = (
    b"""<!doctype html><html><head><title>Data Annotation Format</title><style>p{color:red}</style>
<script>alert("x")</script></head><body><nav>Home | Docs</nav>
<h1>Data Annotation Format</h1><p>TAO supports these formats.</p>
<p>"""
    + b"Formats differ by task and by tool. " * 30
    + b"""</p>
<h2>KITTI</h2><p>Each line has <b>15</b> fields.</p><ul><li>class name</li><li>truncation</li></ul>
<h2>ODVG</h2><table><tr><th>key</th><th>meaning</th></tr><tr><td>grounding</td><td>phrases</td></tr></table>
</body></html>"""
)


def test_an_html_page_becomes_text_with_its_headings_and_no_scripts():
    from khai.integrations.knowledge.sources import parse_source

    parsed = parse_source(
        SourceInput(source_id="tao:docs/annotation", source_version="v1", name="page.html", data=HTML)
    )
    text = parsed.pages[0].text
    assert parsed.markdown and parsed.parser.startswith("html-text")
    assert "# Data Annotation Format" in text and "## KITTI" in text and "## ODVG" in text
    assert "15 fields" in text and "- class name" in text and "grounding | phrases" in text
    assert "alert" not in text and "color:red" not in text and "Home | Docs" not in text
    record = prepare_snapshot(
        [SourceInput(source_id="tao:docs/annotation", source_version="v1", name="page.html", data=HTML)],
        scope=SCOPE,
        collection="docs",
        snapshot="h",
        approved_by="t",
        embedding_space=SPACE,
    ).records
    assert any("## KITTI" in r.content for r in record)
    assert all(r.citation.heading_path[0] == "Data Annotation Format" for r in record)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CV model catalog as curated knowledge in the structured store, and the policy to retrieve it.

Each site binding of the catalog becomes one approved ``KnowledgeRecord`` in collection
``cv-catalog``: its id, name, architecture, task profiles, operations, the tasks' metrics with their
directions, the workflows it can run and its fit evidence, with the record's ``task`` and ``model``
set for exact filtering. Records are versioned by the digest of the
model's summary and grouped under one snapshot, the digest of the whole catalog, so retrieval sees
only the current catalog. Ingestion goes through ``KnowledgePort`` only (the structured store
today; a graph provider can take the same records), and is idempotent: an unchanged record is
stored once.
"""

import json
from collections.abc import Sequence
from typing import Any

from khai.core.contracts.knowledge import KnowledgeRecord, KnowledgeRef
from khai.core.contracts.retrieval import RetrievalProvenance
from khai.core.contracts.scope import AccessScope
from khai.core.interfaces.knowledge import KnowledgePort
from khai.harness.agents.retrieval import (
    KnowledgeRetrieval,
    RetrievalFailureMode,
    RetrievalPolicy,
    RetrievalQuery,
)
from khai.harness.cv.planner.model_catalog import CvModelCatalog
from khai.harness.cv.schema import digest

CATALOG_COLLECTION = "cv-catalog"
APPROVED_BY = "khai.harness CV catalog"
# The structured store matches the query text inside each record; every catalog record has it.
CATALOG_QUERY = "task profile"
RETRIEVAL_LIMIT = 5
RETRIEVAL_TIMEOUT_SECONDS = 2.0
MAX_CONTENT_CHARS = 20_000


def catalog_records(catalog: CvModelCatalog, scope: AccessScope) -> list[KnowledgeRecord]:
    """One record per catalog model, all in the snapshot of the current catalog."""
    summaries = catalog.summaries()
    snapshot = catalog_snapshot(summaries)
    return [_record(summary, scope, snapshot) for summary in summaries]


def catalog_snapshot(summaries: Sequence[dict[str, Any]]) -> str:
    """The snapshot id of a catalog: the digest of all its model summaries."""
    return digest(list(summaries))


async def ingest_catalog(knowledge: KnowledgePort, catalog: CvModelCatalog, scope: AccessScope) -> str:
    """Store the catalog's records (unchanged ones are kept as they are); return the snapshot."""
    records = catalog_records(catalog, scope)
    for record in records:
        await knowledge.ingest(record)
    return catalog_snapshot(catalog.summaries())


def catalog_policy(snapshot: str) -> RetrievalPolicy:
    """Retrieve up to ``RETRIEVAL_LIMIT`` catalog models of ``snapshot``; when the store is
    unavailable, the agent runs without them."""
    return RetrievalPolicy(
        timeout_seconds=RETRIEVAL_TIMEOUT_SECONDS,
        max_content_chars=MAX_CONTENT_CHARS,
        knowledge=KnowledgeRetrieval(
            query=RetrievalQuery(text=CATALOG_QUERY),
            collections=(CATALOG_COLLECTION,),
            snapshots=(snapshot,),
            limit=RETRIEVAL_LIMIT,
        ),
        failure_mode=RetrievalFailureMode.OMIT_UNAVAILABLE,
    )


def _record(summary: dict[str, Any], scope: AccessScope, snapshot: str) -> KnowledgeRecord:
    model_id, profile = summary["id"], summary["task_profiles"][0]
    content = json.dumps(
        {
            "model": model_id,
            "name": summary.get("name"),
            "architecture": summary.get("model"),
            "task profiles": summary.get("task_profiles"),
            "operations": summary.get("capabilities"),
            "metrics": summary.get("metrics"),
            "workflows": summary.get("workflows"),
            "fit evidence": summary.get("fit_evidence"),
            "performance evidence": summary.get("performance_evidence"),
            "licence": summary.get("licence"),
        },
        sort_keys=True,
    )
    version = digest(summary)
    return KnowledgeRecord(
        ref=KnowledgeRef(
            knowledge_id=f"model:{model_id}",
            scope=scope,
            collection=CATALOG_COLLECTION,
            snapshot=snapshot,
            version=version,
        ),
        content=content,
        provenance=RetrievalProvenance(
            source_id=f"cv-catalog/{model_id}", source_version=version, source_sha256=version
        ),
        approved_by=APPROVED_BY,
        task=profile,
        model=model_id,
    )

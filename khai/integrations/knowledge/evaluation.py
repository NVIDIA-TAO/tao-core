# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reproducible retrieval scorecards against an explicit held-out question set."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from khai.core.contracts.knowledge import KnowledgeQuery
from khai.core.errors import ValidationError
from khai.core.interfaces.knowledge import KnowledgePort
from khai.core.telemetry import TelemetryRecorder


@dataclass(frozen=True, kw_only=True)
class RetrievalCase:
    """Expected source IDs; an empty set explicitly marks an unanswerable question."""

    case_id: str
    query: KnowledgeQuery
    relevant_sources: frozenset[str]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.case_id, str)
            or not self.case_id.strip()
            or not isinstance(self.query, KnowledgeQuery)
            or not isinstance(self.relevant_sources, frozenset)
        ):
            raise ValidationError(
                "invalid_retrieval_case", "Use a case ID and a frozen set of source IDs"
            )
        if any(not isinstance(value, str) or not value.strip() for value in self.relevant_sources):
            raise ValidationError("invalid_retrieval_case", "Expected source IDs must be nonempty")


async def evaluate_retrieval(
    provider: KnowledgePort, cases: tuple[RetrievalCase, ...], telemetry: TelemetryRecorder | None = None
) -> dict:
    """Measure source recall@k, MRR@k, no-answer accuracy and p50/p95 retrieval latency.

    Queries carry explicit snapshot/source-version filters for reproducible runs.
    This evaluates retrieval, not generated-answer correctness or DEFT model quality.
    Output contains case IDs and metrics; it never serializes query or chunk text.
    """
    if not cases or len(cases) > 10000 or len({c.case_id for c in cases}) != len(cases):
        raise ValidationError("invalid_retrieval_cases", "Use 1..10000 uniquely identified cases")
    rows = []
    for case in cases:
        started = time.monotonic()
        evidence = await provider.retrieve(case.query)
        elapsed = time.monotonic() - started
        if not isinstance(evidence, tuple) or len(evidence) > case.query.limit:
            raise ValidationError("invalid_retrieval_result", "Provider exceeded bounded result contract")
        for item in evidence:
            case.query.require_matches(item)
        retrieved = [item.record.provenance.source_id for item in evidence]
        relevant = case.relevant_sources
        hits = len(set(retrieved) & relevant)
        reciprocal_rank = next(
            (1.0 / (i + 1) for i, source in enumerate(retrieved) if source in relevant), 0.0
        )
        rows.append(
            {
                "case_id": case.case_id,
                "k": case.query.limit,
                "recall_at_k": hits / len(relevant) if relevant else None,
                "reciprocal_rank": reciprocal_rank if relevant else None,
                "no_answer_correct": not evidence if not relevant else None,
                "latency_seconds": elapsed,
                "result_count": len(evidence),
                "citation_count": sum(item.record.citation is not None for item in evidence),
            }
        )
    if telemetry is not None:
        for row in rows:
            telemetry.record(
                "knowledge.benchmark_case",
                component="retrieval_evaluator",
                category="benchmark",
                outcome="success",
                attributes={"benchmark_case_id": row["case_id"]},
                measurements={
                    key: (int(value) if isinstance(value, bool) else value)
                    for key, value in row.items()
                    if key != "case_id"
                },
            )
    answerable = [row for row in rows if row["recall_at_k"] is not None]
    empty = [row for row in rows if row["no_answer_correct"] is not None]
    latency = sorted(row["latency_seconds"] for row in rows)
    return {
        "case_count": len(rows),
        "mean_recall_at_k": (
            sum(row["recall_at_k"] for row in answerable) / len(answerable) if answerable else None
        ),
        "mrr_at_k": (
            sum(row["reciprocal_rank"] for row in answerable) / len(answerable) if answerable else None
        ),
        "no_answer_accuracy": (
            sum(row["no_answer_correct"] for row in empty) / len(empty) if empty else None
        ),
        "latency_p50_seconds": latency[math.ceil(len(latency) * 0.50) - 1],
        "latency_p95_seconds": latency[math.ceil(len(latency) * 0.95) - 1],
        "cases": rows,
    }

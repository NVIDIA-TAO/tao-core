# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""embedding.retrieval.v1: the shared evaluation. Every model serving this task is scored by this code.

A gallery item is relevant to a query when both have the same identity. PAS rows carry metadata instead (the query's
``text_attr_values`` and ``text_accessory_ids``, the image's ``image_attr_values`` and ``image_accessory_ids``): a query
whose row has ``text_attr_values``, scored against a gallery whose rows all have ``image_attr_values``, takes the PAS
relevance (``scalar_plus_accessories``): every non-negative query attribute equals the image's, and every positive
query accessory id is among the image's (zero pads).

``score`` measures one sample and ``metrics`` aggregates a dataset. KHAI recomputes the metrics from the
saved measurements with the plan's scoring options, so results stay comparable across models and runs.
"""
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from khai.op.tasks.base import ScoringContext, Task, task_profile_of
from khai.op.tasks.common import Record, mean

TASK_PROFILE = task_profile_of(__name__)   # khai.core catalog: tasks/embedding/retrieval.yaml

DEFAULT_ROLE = TASK_PROFILE.protocol_params["default_role"]   # a row without a role is a query and a gallery item
GALLERY_ROLES = TASK_PROFILE.protocol_params["gallery_roles"]
RECALL_DEPTH = TASK_PROFILE.protocol_params["recall_depth"]   # recall_at_5: a relevant item among this many nearest neighbours
TRACE_DEPTH = "trace_depth"   # scoring option: how many ranked ids per query the measurement also carries (0: none)


def _role(row: Record) -> str:
    """A row's retrieval role (``query``, ``gallery`` or ``both``); ``DEFAULT_ROLE`` when it names none."""
    return row.get("role", DEFAULT_ROLE)


def _unit_embeddings(predictions: Sequence[Record]) -> np.ndarray:
    """The predicted embeddings as rows of unit length; raises ValueError for a non-finite or zero vector."""
    vectors = np.stack([np.asarray(p["embedding"], dtype=np.float64) for p in predictions])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or np.any(norms == 0):
        raise ValueError("Embeddings must be finite nonzero vectors")
    return vectors / norms


@dataclass(frozen=True)
class _Metadata:
    """The gallery's PAS metadata: each row's image attributes (rows outside the gallery are unused) and, per row, the
    accessory ids its image has (a row of the matrix by id).
    """

    attributes: np.ndarray
    accessories: np.ndarray

    @classmethod
    def of(cls, rows: Sequence[Record], members: list[int]) -> "_Metadata | None":
        """The gallery's metadata, or None unless every gallery row carries ``image_attr_values`` of one width."""
        if not members or any("image_attr_values" not in rows[i] for i in members):
            return None
        widths = {len(rows[i]["image_attr_values"]) for i in members}
        if len(widths) != 1:
            raise ValueError("Gallery rows must carry the same number of image attributes")
        attributes = np.full((len(rows), widths.pop()), -1, dtype=np.int64)
        ids = {i: [int(a) for a in rows[i].get("image_accessory_ids", ())] for i in members}
        if any(a < 0 for values in ids.values() for a in values):
            raise ValueError("Accessory ids must be nonnegative")
        accessories = np.zeros((len(rows), 1 + max((a for values in ids.values() for a in values), default=0)), bool)
        for i in members:
            attributes[i] = rows[i]["image_attr_values"]
            accessories[i, ids[i]] = True
        return cls(attributes, accessories)

    def relevant(self, query: Record, candidates: np.ndarray) -> np.ndarray:
        """Which ``candidates`` (row indexes) are relevant to the PAS ``query`` row."""
        texts = np.asarray(query["text_attr_values"], dtype=np.int64)
        if texts.shape != (self.attributes.shape[1],):
            raise ValueError("A query must carry as many text attributes as the gallery has image attributes")
        needed = [int(a) for a in query.get("text_accessory_ids", ()) if int(a) != 0]
        if any(a < 0 for a in needed):
            raise ValueError("Accessory ids must be nonnegative")
        mask = ((texts < 0) | (texts == self.attributes[candidates])).all(axis=1)
        if needed:
            if max(needed) >= self.accessories.shape[1]:
                return np.zeros(len(candidates), bool)  # an accessory no gallery image has
            mask &= self.accessories[candidates][:, needed].all(axis=1)
        return mask


@dataclass(frozen=True)
class _Gallery:
    """Every row's identity and unit embedding, which rows the gallery holds and, for PAS rows, its metadata."""

    rows: Sequence[Record]
    ids: list[str]
    vectors: np.ndarray
    members: list[int]
    metadata: "_Metadata | None" = None
    trace_depth: int = 0

    def relevant_to(self, query: int, candidates: list[int]) -> set[int]:
        """The candidates relevant to ``query``: by PAS metadata when the query row carries it and the gallery does,
        else by identity.
        """
        row = self.rows[query]
        if self.metadata is not None and "text_attr_values" in row:
            found = np.asarray(candidates, dtype=np.int64)
            return set(found[self.metadata.relevant(row, found)].tolist())
        return {j for j in candidates if str(self.rows[j]["identity"]) == str(row["identity"])}

    def measure(self, query: int) -> dict[str, Any]:
        """One query's cosine ranking of the gallery (itself excluded): AP, recall at 1 and 5, the margin and the
        nearest identity; ``evaluable`` is False for a gallery-only row or a query without a relevant item. With
        ``trace_depth`` it also names the ranking: ``top_ids`` (the nearest gallery items, nearest first) and ``gt_ids``
        (the relevant items, in ranking order, so ``gt_ids[0]`` is the best-ranked correct answer).
        """
        row = self.rows[query]
        base = {"sample_id": self.ids[query], "identity": str(row["identity"])}
        candidates = [j for j in self.members if j != query]
        relevant = self.relevant_to(query, candidates)
        if _role(row) == "gallery" or not relevant:
            return {**base, "evaluable": False}
        scores = self.vectors[candidates] @ self.vectors[query]
        ranked = sorted(zip(scores.tolist(), candidates), key=lambda pair: (-pair[0], self.ids[pair[1]]))
        hits = [j in relevant for _, j in ranked]
        ap = sum(sum(hits[:k + 1]) / (k + 1) for k, hit in enumerate(hits) if hit) / len(relevant)
        positives = [s for s, j in ranked if j in relevant]
        negatives = [s for s, j in ranked if j not in relevant]
        measurement = {**base, "evaluable": True, "average_precision": ap, "recall_at_1": bool(hits[0]),
                       "recall_at_5": any(hits[:RECALL_DEPTH]), "margin": max(positives) - max(negatives) if negatives else None,
                       "nearest_identity": str(self.rows[ranked[0][1]]["identity"])}
        if self.trace_depth:
            measurement["top_ids"] = [self.ids[j] for _, j in ranked[:self.trace_depth]]
            measurement["gt_ids"] = [self.ids[j] for _, j in ranked if j in relevant][:self.trace_depth]
        return measurement


class RetrievalTask(Task):
    """embedding.retrieval.v1: each query's cosine ranking of the gallery, scored by AP and recall."""

    profile = TASK_PROFILE

    def score(self, row: Record, prediction: Record, context: ScoringContext = ScoringContext()) -> dict[str, Any]:
        """Refused: retrieval ranks each query against the whole gallery (``score_all``)."""
        raise ValueError("Retrieval ranks each query against the whole gallery; use score_all")

    def score_all(self, rows: Sequence[Record], predictions: Sequence[Record],
                  context: ScoringContext = ScoringContext()) -> list[dict[str, Any]]:
        """One measurement per row, in row order: each query ranked against the gallery (sample ids must be unique)."""
        ids = [self.sample_id(row) for row in rows]
        if len(set(ids)) != len(ids):
            raise ValueError("Retrieval needs unique sample ids")
        members = [i for i, row in enumerate(rows) if _role(row) in GALLERY_ROLES]
        depth = self.options(context.options)[TRACE_DEPTH]
        gallery = _Gallery(rows, ids, _unit_embeddings(predictions), members, _Metadata.of(rows, members), depth)
        return [gallery.measure(i) for i in range(len(rows))]

    def metrics(self, measurements: Sequence[Record], context: ScoringContext = ScoringContext()) -> dict[str, float]:
        """``retrieval_map``, ``recall_at_1`` and ``recall_at_5`` over the evaluable queries (at least one)."""
        evaluable = [m for m in measurements if m.get("evaluable")]
        if not evaluable:
            raise ValueError("No query has a relevant gallery item")
        return {"retrieval_map": mean(m["average_precision"] for m in evaluable),
                "recall_at_1": mean(m["recall_at_1"] for m in evaluable),
                "recall_at_5": mean(m["recall_at_5"] for m in evaluable)}


TASK = RetrievalTask()

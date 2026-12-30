# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PAS text-to-image retrieval, scored from embeddings. Written apart from KHAI's own scorer, so that a bug there
shows up as a difference instead of being repeated here.

The rules (KHAI protocol ``khai-retrieval-cosine-map.v2``):
- A query ranks only the gallery of its own ``dataset``, by cosine. Equal scores are ordered by ``sample_id``.
- An image is relevant when every text attribute the query names (>= 0) equals the image's, and every accessory
  the query names (not 0) is on the image.
- Query rows with the same dataset, query type and caption are one query: the first row's embedding, and the
  images relevant to any of them.
- A query with no relevant image is left out. A row never finds itself.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from khai_eval.errors import GraderError

METRICS = ("retrieval_map", "recall_at_1", "recall_at_5")
BLOCK = 256


def score(rows: Sequence[Mapping[str, Any]], embeddings: Mapping[str, Any]) -> dict[str, float]:
    """The metrics and ``queries`` (how many were measured) for one embedding per ``sample_id``."""
    precisions = list(per_query(rows, embeddings).values())
    if not precisions:
        raise GraderError("the hidden test has no query with a relevant image")
    table = np.array(precisions, dtype=np.float64)
    return {**dict(zip(METRICS, table.mean(axis=0).tolist())), "queries": len(precisions)}


def per_query(rows: Sequence[Mapping[str, Any]], embeddings: Mapping[str, Any]) -> dict[str, tuple[float, bool, bool]]:
    """(average precision, hit at 1, hit at 5) of every measured query, by the ``sample_id`` of its first row."""
    ids = [str(row["sample_id"]) for row in rows]
    if len(set(ids)) != len(ids):
        raise GraderError("the hidden test repeats a sample_id")
    vectors = _unit_vectors(ids, embeddings)
    datasets: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        datasets[str(row["dataset"])].append(index)
    found: dict[str, tuple[float, bool, bool]] = {}
    for members in datasets.values():
        gallery = sorted((i for i in members if rows[i].get("role", "both") != "query"), key=ids.__getitem__)
        if gallery:
            found.update(_one_dataset(rows, ids, vectors, members, gallery))
    return found


def relevance(queries: Sequence[Mapping[str, Any]], gallery: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """Which ``gallery`` images are relevant to at least one of ``queries``."""
    attributes = np.array([row["image_attr_values"] for row in gallery])
    worn = [set(map(int, row.get("image_accessory_ids", ()))) for row in gallery]
    relevant = np.zeros(len(gallery), bool)
    for query in queries:
        wanted = np.array(query["text_attr_values"])
        named = wanted >= 0
        match = (attributes[:, named] == wanted[named]).all(axis=1)
        accessories = {int(a) for a in query.get("text_accessory_ids", ())} - {0}
        if accessories:
            for position in np.flatnonzero(match):
                match[position] = accessories <= worn[position]
        relevant |= match
    return relevant


def _one_dataset(rows, ids, vectors, members, gallery) -> dict[str, tuple[float, bool, bool]]:
    asked: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index in members:
        if rows[index].get("role", "both") != "gallery":
            asked[str(rows[index].get("query_type")), str(rows[index]["caption"])].append(index)
    images = [rows[i] for i in gallery]
    place = {index: position for position, index in enumerate(gallery)}
    against = vectors[gallery].T
    groups = list(asked.values())
    found = {}
    for start in range(0, len(groups), BLOCK):
        block = groups[start:start + BLOCK]
        scores = vectors[[group[0] for group in block]] @ against
        for group, row_scores in zip(block, scores):
            relevant = relevance([rows[i] for i in group], images)
            order = np.argsort(-row_scores, kind="stable")
            own = place.get(group[0])
            if own is not None:
                order = order[order != own]
            ranks = np.flatnonzero(relevant[order]) + 1
            if len(ranks):
                average = float((np.arange(1, len(ranks) + 1) / ranks).mean())
                found[ids[group[0]]] = (average, bool(ranks[0] == 1), bool(ranks[0] <= 5))
    return found


def _unit_vectors(ids: Sequence[str], embeddings: Mapping[str, Any]) -> np.ndarray:
    missing = [name for name in ids if name not in embeddings]
    if missing:
        raise GraderError(f"{len(missing)} of {len(ids)} rows have no embedding (first: {missing[0]})")
    try:
        vectors = np.array([embeddings[name] for name in ids], dtype=np.float64)
    except (TypeError, ValueError):
        raise GraderError("the embeddings are not number vectors of one length") from None
    if vectors.ndim != 2:
        raise GraderError("the embeddings are not number vectors of one length")
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or not (lengths > 0).all():
        raise GraderError("an embedding is zero or not finite")
    return vectors / lengths

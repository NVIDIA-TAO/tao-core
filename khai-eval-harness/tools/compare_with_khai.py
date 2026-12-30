# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the harness's scorer against KHAI's, on real PAS data and embeddings already on disk.

    <khai>/.venv/bin/python tools/compare_with_khai.py PROXY_FOLDER [--rankings rankings.json]

Run it with KHAI's own Python and KHAI's ``khai/..`` folder on PYTHONPATH. ``--rankings``: a recorded KHAI run on
the same rows; its ``gt_ids`` and ``average_precision`` are checked against this scorer's relevance.
Prints numbers only, no captions or images.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from khai_eval.scorer import METRICS, per_query, relevance  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--rankings", type=Path)
    options = parser.parse_args()
    with open(options.folder / "annotations.jsonl", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    vectors = {row["sample_id"]: np.load(options.folder / row["embedding"]["path"]).ravel() for row in rows}
    print(f"{len(rows)} rows, vectors of {len(next(iter(vectors.values())))}")
    same = compare_scores(rows, vectors)
    if options.rankings:
        same &= compare_recorded(rows, json.loads(options.rankings.read_text(encoding="utf-8")))
    print("SAME" if same else "DIFFERENT")
    return 0 if same else 1


def compare_scores(rows, vectors) -> bool:
    from khai.op.resolved import Resolved
    from khai.op.tasks.base import ScoringContext
    from khai.op.tasks.embedding.retrieval.evaluation import RetrievalTask

    started = time.monotonic()
    ours = per_query(rows, vectors)
    our_total = dict(zip(METRICS, np.mean(list(ours.values()), axis=0)))
    middle = time.monotonic()
    task = RetrievalTask()
    context = ScoringContext(resolved=Resolved(scoring={"retrieval": {"block_scores": 8_388_608}}))  # KHAI's default
    measured = task.score_all(rows, [{"embedding": vectors[row["sample_id"]]} for row in rows], context)
    total = task.metrics(measured)
    print(f"harness {middle - started:.0f} s, KHAI {time.monotonic() - middle:.0f} s")
    theirs = {m["sample_id"]: (m["average_precision"], m["recall_at_1"], m["recall_at_5"])
              for m in measured if m["evaluable"]}
    for name in METRICS:
        print(f"{name:14} harness {our_total[name]:.10f}  KHAI {total[name]:.10f}")
    print(f"queries        harness {len(ours)}  KHAI {len(theirs)}  same set: {ours.keys() == theirs.keys()}")
    both = ours.keys() & theirs.keys()
    apart = [name for name in both
             if abs(ours[name][0] - theirs[name][0]) > 1e-9 or ours[name][1:] != tuple(theirs[name][1:])]
    print(f"queries that differ: {len(apart)}")
    return ours.keys() == theirs.keys() and not apart


def compare_recorded(rows, recorded) -> bool:
    """The recorded run kept only its first ranked ids, so a query's AP is checked where all relevant images are in
    them, and its relevant set wherever ``gt_ids`` was not cut."""
    by_id = {row["sample_id"]: row for row in rows}
    asked, galleries = defaultdict(list), defaultdict(list)
    for row in rows:
        if row["role"] != "gallery":
            asked[row["dataset"], row.get("query_type"), row["caption"]].append(row)
        if row["role"] != "query":
            galleries[row["dataset"]].append(row)
    first = {group[0]["sample_id"]: group for group in asked.values()}
    evaluable = [m for m in recorded if m["evaluable"]]
    depth = max(len(m["gt_ids"]) for m in evaluable)
    wrong = cut = checked = wrong_precision = 0
    for m in evaluable:
        group = first.get(m["sample_id"])
        if group is None:
            wrong += 1
            continue
        gallery = galleries[by_id[m["sample_id"]]["dataset"]]
        mask = relevance(group, gallery)
        names = {gallery[i]["sample_id"] for i in np.flatnonzero(mask)} - {m["sample_id"]}
        full = len(m["gt_ids"]) < depth
        cut += not full
        wrong += names != set(m["gt_ids"]) if full else not set(m["gt_ids"]) <= names
        if names <= set(m["top_ids"]):
            ranks = [i + 1 for i, name in enumerate(m["top_ids"]) if name in names]
            checked += 1
            wrong_precision += abs(np.mean([(k + 1) / r for k, r in enumerate(ranks)]) - m["average_precision"]) > 1e-9
    print(f"recorded run: {len(evaluable)} queries, relevant set differs in {wrong} ({cut} lists were cut at {depth})")
    print(f"recorded run: AP recomputed for {checked} queries, differs in {wrong_precision}")
    print(f"recorded run: mean AP {np.mean([m['average_precision'] for m in evaluable]):.10f}")
    return not wrong and not wrong_precision


if __name__ == "__main__":
    sys.exit(main())

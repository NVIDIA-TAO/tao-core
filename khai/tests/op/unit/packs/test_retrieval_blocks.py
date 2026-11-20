# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``embedding.retrieval.v1`` ranks the gallery for blocks of searches at once: the measurements do not depend on
the block size, ties rank by sample id, a row never finds itself, and PAS relevance holds over the whole gallery."""
import unittest

import numpy as np
from op_support import resolved

from khai.op import tasks
from khai.op.context import ScoringContext
from khai.op.resolved import Resolved

RETRIEVAL = tasks.get("embedding.retrieval.v1")
TRACE = ScoringContext(options=RETRIEVAL.options({"trace_depth": 4}), resolved=resolved())


def blocks_of(scores):
    """``TRACE`` with the Job's retrieval block size set to ``scores``."""
    overrides = {"packs": {"scoring": {"retrieval": {"block_scores": scores}}}}
    return ScoringContext(options=TRACE.options, resolved=resolved(overrides))


def tied_dataset():
    """Role-less rows (each a search and a gallery item) on few one-hot directions: many exact score ties."""
    rng = np.random.default_rng(3)
    rows = [{"sample_id": f"s{i:03d}", "file_name": f"{i}.jpg", "identity": int(rng.integers(0, 6))}
            for i in rng.permutation(40)]
    vectors = np.eye(4)[rng.integers(0, 4, len(rows))]
    return rows, [{"embedding": v} for v in vectors.tolist()]


def accessory_dataset():
    gallery = [{"sample_id": f"g{i}", "role": "gallery", "file_name": f"g{i}.jpg", "identity": f"id{i}",
                "image_attr_values": [1], "image_accessory_ids": ids} for i, ids in enumerate(([], [2], [2, 3]))]
    queries = [{"sample_id": f"q{i}", "role": "query", "file_name": f"q{i}.jpg", "identity": f"q{i}",
                "text_attr_values": [1], "text_accessory_ids": ids} for i, ids in enumerate(([2, 0], [3], [9], [0]))]
    vectors = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0.1, 0], [1, 0, 0.1], [1, 0, 0], [0, 0, 1]]
    return gallery + queries, [{"embedding": v} for v in vectors]


class BlockTests(unittest.TestCase):
    def test_the_measurements_do_not_depend_on_the_block_size(self):
        rows, predictions = tied_dataset()
        whole = RETRIEVAL.score_all(rows, predictions, TRACE)
        for scores in (1, 7, 40 * 3):  # one search per block, a last partial block, several searches per block
            with self.subTest(scores=scores):
                self.assertEqual(RETRIEVAL.score_all(rows, predictions, blocks_of(scores)), whole)

    def test_a_block_size_that_is_not_positive_fails_the_job(self):
        rows, predictions = tied_dataset()
        bad = ScoringContext(resolved=Resolved({}, {"retrieval": {"block_scores": 0}}))
        with self.assertRaisesRegex(ValueError, "block_scores"):
            RETRIEVAL.score_all(rows, predictions, bad)

    def test_equal_scores_rank_by_sample_id_and_a_row_never_finds_itself(self):
        rows, predictions = tied_dataset()
        vectors = {row["sample_id"]: tuple(p["embedding"]) for row, p in zip(rows, predictions)}
        for measurement in RETRIEVAL.score_all(rows, predictions, TRACE):
            me = measurement["sample_id"]
            self.assertNotIn(me, measurement["top_ids"])
            twins = sorted(s for s, v in vectors.items() if v == vectors[me] and s != me)   # score 1.0
            others = sorted(s for s, v in vectors.items() if v != vectors[me])             # score 0.0
            self.assertEqual(measurement["top_ids"], (twins + others)[:4])

    def test_accessories_must_all_be_on_the_image_zero_pads_are_ignored(self):
        rows, predictions = accessory_dataset()
        measured = {m["sample_id"]: m for m in RETRIEVAL.score_all(rows, predictions, TRACE)}
        self.assertEqual(measured["q0"]["gt_ids"], ["g1", "g2"])   # accessory 2 (the 0 is a pad)
        self.assertEqual(measured["q1"]["gt_ids"], ["g2"])         # accessory 3
        self.assertEqual(measured["q3"]["gt_ids"], ["g2", "g0", "g1"])   # no accessory needed; g0 and g1 tie at 0
        self.assertFalse(measured["q2"]["evaluable"])              # no gallery image has accessory 9
        self.assertNotIn("top_ids", measured["q2"])
        for gallery in ("g0", "g1", "g2"):
            self.assertFalse(measured[gallery]["evaluable"])

    def test_the_ranking_metrics_follow_the_hits(self):
        rows, predictions = accessory_dataset()
        q1 = next(m for m in RETRIEVAL.score_all(rows, predictions, TRACE) if m["sample_id"] == "q1")
        self.assertEqual(q1["top_ids"], ["g0", "g2", "g1"])        # g2, the only relevant item, ranks second
        self.assertEqual((q1["recall_at_1"], q1["recall_at_5"], q1["average_precision"]), (False, True, 0.5))
        self.assertAlmostEqual(q1["margin"], 0.1 / np.linalg.norm([1, 0, 0.1]) - 1 / np.linalg.norm([1, 0, 0.1]))
        self.assertEqual(q1["nearest_identity"], "id0")


if __name__ == "__main__":
    unittest.main()

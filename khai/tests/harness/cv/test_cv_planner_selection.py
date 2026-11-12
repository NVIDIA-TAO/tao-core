# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

from khai.core.cv.defaults import load
from khai.core.cv.planning import Candidate
from khai.core.errors import KhaiError
from khai.harness.cv.planner.selection import Selection, select_candidates


class SelectionTests(unittest.TestCase):
    def test_family_diversity_precedes_second_variant_and_ties_are_stable(self):
        candidates = [
            Candidate(candidate_id="a2", family="a", details={}),
            Candidate(candidate_id="b1", family="b", details={}),
            Candidate(candidate_id="a1", family="a", details={}),
        ]
        priors = {"a1": {"metric": 0.9}, "a2": {"metric": 0.8}, "b1": {"metric": 0.7}}
        self.assertEqual(
            [
                c.candidate_id
                for c in select_candidates(candidates, Selection(k=2, priors=priors), defaults=load())
            ],
            ["a1", "b1"],
        )
        self.assertEqual(
            [
                c.candidate_id
                for c in select_candidates(reversed(candidates), Selection(k=3), defaults=load())
            ],
            ["a1", "b1", "a2"],
        )
        with self.assertRaises(KhaiError):
            select_candidates(
                candidates, Selection(priors={"a1": {"metric": float("nan")}}), defaults=load()
            )

    def test_k_and_its_bound_come_from_the_khai_core_defaults(self):
        candidates = [Candidate(candidate_id=f"m{i}", family=f"f{i}", details={}) for i in range(5)]
        self.assertEqual(
            len(select_candidates(candidates, defaults=load())), load()["planner"]["selection"]["k"]
        )
        tuned = load({"planner": {"selection": {"k": 1}}, "limits": {"candidates": 2}})
        self.assertEqual(len(select_candidates(candidates, defaults=tuned)), 1)
        with self.assertRaises(KhaiError):
            select_candidates(candidates, Selection(k=3), defaults=tuned)

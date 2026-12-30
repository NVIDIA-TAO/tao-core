# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fixed rules that KHAI knows by name, whatever skill they come from.

A rule is a function in the folder of a skill. Its step card can say with ``rule:`` which of the rules below
it is. Then KHAI connects what the rule needs from the plan (``khai.harness.cv.kit``), checks the data that it
gets (``roles``), and shows its result in the report. A rule that has none of these names works too: it gets
what its card and the workflow file say, and the report shows its outputs.
"""

ROUTE, ACCUMULATE = "deft.route", "deft.accumulate"
CHECK_TARGET, KEEP_BEST = "deft.check_target", "deft.keep_best"
PROPOSE = "hpo.propose"
NEXT_PRECISION, JUDGE_PRECISION = "model.next_precision", "model.judge_precision"
RULES = frozenset({ROUTE, ACCUMULATE, CHECK_TARGET, KEEP_BEST, PROPOSE, NEXT_PRECISION, JUDGE_PRECISION})

OWN_STEP = "site.own"  # in a routing: where the failures go that a step of the site makes rows for

__all__ = [
    "ACCUMULATE",
    "CHECK_TARGET",
    "JUDGE_PRECISION",
    "KEEP_BEST",
    "NEXT_PRECISION",
    "OWN_STEP",
    "PROPOSE",
    "ROUTE",
    "RULES",
]

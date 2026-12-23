# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A stored checker verdict (``{branch, cause, reasons, unmet: {objectives, guards}}``) reads as
the concerns shape the loop matches gears on (``verdict_of``), and its branch is what
``branch_of`` gives back — including the earlier branch names (``BRANCH_READ_AS``).
"""

import pytest

from khai.core.cv.vocab import Branch
from khai.harness.cv.targets import branch_of, concerns, verdict_of

GEARS = {  # a plan's KPI: one accuracy objective, a deployment guard, a task guard
    "kpi": {
        "objectives": [{"task": "segmentation.semantic.v1", "metric": "miou", "target": 0.9}],
        "guards": [
            {"task": "system", "metric": "latency_ms", "max": 30},
            {"task": "segmentation.semantic.v1", "metric": "recall", "min": 0.5},
        ],
    },
    "deployment": {"device": "orin"},
}


@pytest.mark.parametrize(
    ("carried", "branch", "unmet"),
    [
        (
            {
                "branch": "task_unmet",
                "cause": "",
                "reasons": ["KPI not met; another round is allowed"],
                "unmet": {"objectives": ["miou"], "guards": []},
            },
            Branch.TASK_UNMET,
            {"task"},
        ),
        (
            {
                "branch": "system_unmet",
                "cause": "kpi_target_reached",
                "reasons": ["limits to meet"],
                "unmet": {"objectives": [], "guards": ["latency_ms"]},
            },
            Branch.SYSTEM_UNMET,
            {"system"},
        ),
        (
            {
                "branch": "task_unmet",
                "cause": "",
                "reasons": ["KPI not met; another round is allowed"],
                "unmet": {"objectives": ["miou"], "guards": ["latency_ms"]},
            },
            Branch.TASK_UNMET,
            {"task", "system"},
        ),
        (
            {  # an unmet task guard is a task miss, not a deployment limit
                "branch": "task_unmet",
                "cause": "",
                "reasons": ["KPI not met"],
                "unmet": {"objectives": [], "guards": ["recall"]},
            },
            Branch.TASK_UNMET,
            {"task"},
        ),
        (
            {
                "branch": "stop",
                "cause": "kpi_target_reached",
                "reasons": ["KPI met and no deployment limit to meet"],
                "unmet": {"objectives": [], "guards": []},
            },
            Branch.STOP,
            set(),
        ),
        (  # stored under the branches' earlier names
            {
                "branch": "model_gear",
                "cause": "kpi_target_reached",
                "reasons": ["limits to meet"],
                "unmet": {"objectives": [], "guards": ["latency_ms"]},
            },
            Branch.SYSTEM_UNMET,
            {"system"},
        ),
        (
            {
                "branch": "data_gear",
                "cause": "",
                "reasons": ["KPI not met"],
                "unmet": {"objectives": ["miou"], "guards": []},
            },
            Branch.TASK_UNMET,
            {"task"},
        ),
    ],
)
def test_a_stored_checker_verdict_reads_to_the_concerns_shape_with_its_branch(
    carried, branch, unmet
):
    """``verdict_of`` reads the stored verdict as ``{met, unmet: [{target, metric, concern,
    value, bound}], reasons}`` and ``branch_of`` of it is the branch it was stored under."""
    found = verdict_of(carried, GEARS)

    assert found["met"] is (branch is Branch.STOP)
    assert branch_of(found) is branch
    assert concerns(found) == unmet
    assert found["reasons"] == carried["reasons"]


def test_a_stored_verdicts_unmet_entries_name_target_metric_concern_and_bound():
    carried = {
        "branch": "task_unmet",
        "cause": "",
        "reasons": ["KPI not met"],
        "unmet": {"objectives": ["miou"], "guards": ["latency_ms"]},
    }

    assert verdict_of(carried, GEARS)["unmet"] == [
        {
            "target": "kpi",
            "metric": "miou",
            "concern": "task",
            "value": None,
            "bound": 0.9,
        },
        {
            "target": "latency",
            "metric": "latency_ms",
            "concern": "system",
            "value": None,
            "bound": 30,
        },
    ]


def test_a_verdict_already_in_the_read_shape_passes_through():
    found = {
        "met": False,
        "unmet": [{"target": "kpi", "metric": "miou", "concern": "data_quality"}],
        "reasons": ["the stage's values miss miou"],
    }

    assert verdict_of(found, GEARS) == found
    assert concerns(found) == {"data_quality"}
    assert branch_of(found) is Branch.TASK_UNMET  # any non-system concern: a task miss to meet


@pytest.mark.parametrize("carried", [{}, {"unmet": None}, {"cause": "x"}, None])
def test_something_that_is_no_stored_verdict_reads_as_none(carried):
    assert verdict_of(carried, GEARS) is None

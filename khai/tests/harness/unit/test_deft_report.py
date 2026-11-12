# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The DEFT loop's per-iteration record: root causes, the action taken, its effect on the metric."""

from khai.harness.cv.runner.report import iteration_records, round_table


def _query(sample_id, identity, hit, nearest=None):
    return {
        "sample_id": sample_id,
        "identity": identity,
        "evaluable": True,
        "recall_at_1": hit,
        "nearest_identity": identity if hit else nearest,
    }


ARTIFACTS = {
    "before": [
        {"sample_id": "gallery-1", "identity": "a", "evaluable": False},
        _query("q1", "a", False, "b"),
        _query("q2", "a", False, "b"),
        _query("q3", "c", True),
    ],
    "after": [_query("q1", "a", True), _query("q2", "a", False, "b"), _query("q3", "c", True)],
    "selection": {"matches": [{"similarity": 0.12}, {"similarity": 0.18}]},
}
RESULTS = {
    "baseline": {"metrics": {"retrieval_map": 0.80}, "predictions": {"key": "before"}},
    "i1_gap": {
        "failures": [
            {"kind": "retrieval.miss_at_1", "slice": None, "affected_count": 2, "support": 3},
            {"kind": "retrieval.miss_at_1", "slice": "identity=a", "affected_count": 2, "support": 2},
        ]
    },
    "i1_select": {
        "count": 2,
        "provenance": {
            "method": "failure-neighbors-uncertainty.v1",
            "policy": {"min_similarity": 0.1, "max_samples": 2},
            "query_sample_ids": ["q1", "q2"],
            "selection": {"key": "selection"},
        },
    },
    "i1_train_accumulate": {"count": 2},
    "i1_train": {"provenance": {"epochs": 1}},
    "i1_evaluate": {"metrics": {"retrieval_map": 0.85}, "predictions": {"key": "after"}},
    "i1_best": {"accepted": True},
    "i1_check": {"cause": "graph_completed", "reasons": ["round 1 was the last of 1"]},
}


def test_an_iteration_record_traces_root_causes_actions_and_their_effect():
    (record,) = iteration_records(RESULTS, lambda ref: ARTIFACTS[ref["key"]])

    assert record["root_causes"] == {
        "failures": [{"kind": "retrieval.miss_at_1", "failing": 2, "of": 3}],
        "top_confusions": [{"identity": "a", "confused_with": "b", "count": 2}],
    }
    action = record["action"]
    assert (action["seeds"], action["selected"], action["training_rows"], action["epochs"]) == (
        2,
        2,
        2,
        1,
    )
    assert action["similarity"] == {"min": 0.12, "max": 0.18}
    effect = record["effect"]
    assert (effect["metric_before"], effect["metric_after"]) == (
        {"retrieval_map": 0.80},
        {"retrieval_map": 0.85},
    )
    assert (effect["miss_at_1_before"], effect["miss_at_1_after"]) == (
        {"missed": 2, "of": 3},
        {"missed": 1, "of": 3},
    )
    assert (effect["seeds_fixed"], effect["kept"]) == ({"fixed": 1, "of": 2}, True)
    assert "retrieval_map 0.8000 -> 0.8500" in round_table([record])[2]


def test_decisions_outside_an_iteration_are_kept_as_iteration_zero():
    decisions = [
        {"point": "next_branch", "step": "baseline_check"},
        {"point": "routing", "step": "i1_route"},
    ]

    records = iteration_records(RESULTS, lambda ref: ARTIFACTS[ref["key"]], decisions)

    assert [(r["iteration"], [d["point"] for d in r["decisions"]]) for r in records] == [
        (0, ["next_branch"]),
        (1, ["routing"]),
    ]
    assert len(round_table(records)) == 3  # header, separator and iteration 1 only

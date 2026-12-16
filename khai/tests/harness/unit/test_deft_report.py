# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The DEFT loop's per-iteration record: root causes, the action taken, its effect on the metric."""

from khai.harness.cv.runner.report import iteration_records


def _query(sample_id, identity, hit, nearest=None, ap=None):
    return {
        "sample_id": sample_id,
        "identity": identity,
        "evaluable": True,
        "recall_at_1": hit,
        "nearest_identity": identity if hit else nearest,
        **({"average_precision": ap} if ap is not None else {}),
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
        "sample_count": 3,
        "gap_report": {"bad_sample_count": 2},
        "failures": [
            {"kind": "retrieval.miss_at_1", "slice": None, "affected_count": 2, "support": 3},
            {"kind": "retrieval.miss_at_1", "slice": "identity=a", "affected_count": 2, "support": 2},
        ],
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
        "failures": [
            {"kind": "retrieval.miss_at_1", "failing": 2, "of": 3},
            {
                "kind": "retrieval.miss_at_1",
                "failing": 2,
                "of": 2,
                "id": None,
                "group": "identity=a",
                "examples": [],
                "group_map": {"before": None, "after": None, "of": 0},
            },
        ],
        "failed_queries": 2,
        "analyzed_queries": 3,
        "failed_map": {"before": None, "after": None},
        "grouped_queries": 2,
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
    assert (effect["map_change"], record["cost"]) == (  # no AP, no usage
        None,
        {"gpu_seconds": None, "execution_seconds": None},
    )


def test_a_round_counts_the_training_set_its_train_job_read_and_the_synthetic_images_in_it():
    generated = [{"dataset": {"key": "g1"}, "count": 2}, {"dataset": {"key": "g2"}, "count": 1}]
    trained = {
        "trained_sample_ids": ["p1", "p2", "s1", "s2", "s3"],
        "provenance": {"epochs": 1, "generated": generated},
    }
    untrained = {key: value for key, value in RESULTS.items() if key != "i1_train"}

    (record,) = iteration_records({**RESULTS, "i1_train": trained}, lambda ref: ARTIFACTS[ref["key"]])
    (plain,) = iteration_records(RESULTS, lambda ref: ARTIFACTS[ref["key"]])
    (none,) = iteration_records(untrained, lambda ref: ARTIFACTS[ref["key"]])

    # the pool rows mined so far and the synthetic images generated so far
    assert (record["action"]["trained_rows"], record["action"]["trained_synthetic"]) == (5, 3)
    # a train result that lists no ids and trained on no synthetic set
    assert (plain["action"]["trained_rows"], plain["action"]["trained_synthetic"]) == (None, 0)
    # a round that trained nothing
    assert (none["action"]["trained_rows"], none["action"]["trained_synthetic"]) == (None, None)


def test_a_round_records_how_it_split_its_failures_and_what_it_generated():
    chosen = [{"cause": "RC-01", "name": "top outer type=shirt", "failures": 30}]
    split = {"actions": ["mine", "generate"], "share": 0.75, "reason": "RC-01 holds 75%", "causes": chosen}
    results = {
        **RESULTS,
        "i1_route": {"choice": split},
        "i1_generate": {"count": 40, "provenance": {"causes": ["RC-01"]}},
    }

    (record,) = iteration_records(results, lambda ref: ARTIFACTS[ref["key"]])
    (plain,) = iteration_records(RESULTS, lambda ref: ARTIFACTS[ref["key"]])

    action = record["action"]
    assert (action["choice"], action["choice_share"], action["choice_reason"]) == (
        ["mine", "generate"],
        0.75,
        "RC-01 holds 75%",
    )
    # the failure groups it generated for, by name: the run record matches them to its own causes
    assert (action["generated"], action["choice_causes"]) == (40, ["top outer type=shirt"])
    # a round with no router choice (a fixed DEFT workflow) records none
    assert (plain["action"]["choice"], plain["action"]["generated"]) == (None, None)
    assert plain["action"]["choice_causes"] == []


def test_a_route_result_from_before_a_round_could_mine_and_generate_reads_as_its_one_step():
    earlier = {"action": "generate", "share": 0.75, "reason": "RC-01 holds 75%", "causes": []}
    results = {**RESULTS, "i1_route": {"choice": earlier}}

    (record,) = iteration_records(results, lambda ref: ARTIFACTS[ref["key"]])

    assert record["action"]["choice"] == ["generate"]


def test_a_round_records_what_its_verifier_judged_and_how_long_its_generate_step_took():
    run = {"images": 2, "attempts": 10, "pass_rate": 0.2, "verified": 5, "verifier_pass_rate": 0.4}
    made = {"count": 6, "provenance": {"causes": ["RC-01"], "run": run}}
    nothing = {"count": 0, "provenance": {"reason": "the round's routing chose no generation"}}

    def records(generate, seconds):
        results = {**RESULTS, "i1_generate": generate} if generate else RESULTS
        (record,) = iteration_records(results, lambda ref: ARTIFACTS[ref["key"]], generation=seconds)
        action = record["action"]
        return action["verifier_judged"], action["verifier_pass_rate"], action["generation_seconds"]

    assert records(made, {"i1_generate": 312.5}) == (5, 0.4, 312.5)
    # a generate step that made nothing (its round mined) ran no verifier; its time is its own
    assert records(nothing, {"i1_generate": 4.0}) == (None, None, 4.0)
    # a round without a generate step has no generation time, whatever the caller passes
    assert records(None, {"i1_generate": 9.0}) == (None, None, None)
    assert records(made, None) == (5, 0.4, None)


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
    assert "effect" not in records[0]


def test_a_failure_group_carries_its_failed_searches_map_and_the_change_its_range_and_cost():
    gap = {
        "sample_count": 4,
        "gap_report": {"bad_sample_count": 2},
        "failures": [
            {
                "kind": "attribute.violation",
                "id": "failure_x",
                "slice": "bottom color=grey",
                "affected_count": 2,
                "support": 4,
                "sample_ids": ["q1", "q2"],
            }
        ],
    }
    artifacts = {
        **ARTIFACTS,
        "before": [
            _query("q1", "a", False, "b", 0.1),
            _query("q2", "a", False, "b", 0.3),
            _query("q3", "c", True, ap=1.0),
        ],
        "after": [
            _query("q1", "a", True, ap=0.5),
            _query("q2", "a", False, "b", 0.5),
            _query("q3", "c", True, ap=1.0),
        ],
    }
    results = {**RESULTS, "i1_gap": gap}
    usage = {"baseline": 60.0, "i1_select": 30.0, "i1_train": 90.0}

    (record,) = iteration_records(results, lambda ref: artifacts[ref["key"]], (), usage)

    (group,) = record["root_causes"]["failures"]
    assert (group["id"], group["group"], group["examples"]) == (
        "failure_x",
        "bottom color=grey",
        ["q1", "q2"],
    )
    assert group["group_map"] == {"before": 0.2, "after": 0.5, "of": 2}
    assert record["root_causes"]["failed_map"] == {"before": 0.2, "after": 0.5}
    assert record["root_causes"]["grouped_queries"] == 2
    change = record["effect"]["map_change"]
    assert (round(change["change"], 6), change["of"]) == (0.2, 3)  # (0.4 + 0.2 + 0) / 3
    assert 0 < change["ci95"] <= 0.2 + 1e-9  # at most half the range of the differences (0 to 0.4)
    # the baseline is not round 1's; without execution times, the round's is unknown
    assert record["cost"] == {"gpu_seconds": 120.0, "execution_seconds": None}


def test_capped_group_ids_and_mining_seeds_do_not_define_the_failure_population():
    gap = {
        "sample_count": 100,
        "gap_report": {"bad_sample_count": 40},
        "failures": [
            {
                "kind": "attribute.violation",
                "slice": color,
                "affected_count": count,
                "support": 60,
                "sample_ids": ["q1", "q2"],
            }
            for color, count in (("grey", 30), ("blue", 15))
        ],
    }
    (record,) = iteration_records({**RESULTS, "i1_gap": gap}, lambda ref: ARTIFACTS[ref["key"]])
    causes = record["root_causes"]
    assert (causes["failed_queries"], causes["analyzed_queries"], record["action"]["seeds"]) == (40, 100, 2)
    assert causes["failures"][0]["failing"] == 30
    assert causes["grouped_queries"] is None

    gap["gap_report"]["threshold"] = 0.5
    (thresholded,) = iteration_records({**RESULTS, "i1_gap": gap}, lambda ref: ARTIFACTS[ref["key"]])
    assert thresholded["root_causes"]["failed_queries"] is None


def test_a_rounds_cost_keeps_the_time_its_gpu_jobs_ran_apart_from_their_gpu_seconds():
    usage = {"baseline": 80.0, "i1_select": 0.0, "i1_train": 800.0}  # training on 8 GPUs, selecting on none
    execution = {"baseline": 10.0, "i1_select": 0.0, "i1_train": 100.0}

    (record,) = iteration_records(RESULTS, lambda ref: ARTIFACTS[ref["key"]], (), usage, execution)

    assert record["cost"] == {"gpu_seconds": 800.0, "execution_seconds": 100.0}
    # A step with a Job that ended before its run time was kept: the round's is unknown, not undercounted.
    unknown = {**execution, "i1_train": None}
    (record,) = iteration_records(RESULTS, lambda ref: ARTIFACTS[ref["key"]], (), usage, unknown)
    assert record["cost"] == {"gpu_seconds": 800.0, "execution_seconds": None}

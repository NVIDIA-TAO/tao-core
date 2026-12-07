# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A plan's run record (report.json) and report.md: built by rules from its records, checked, printed."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from harness_support import judgment

from khai.harness.cv.loop import run_record
from khai.harness.cv.loop.store import LoopStore

DATA = {
    "proxy": {"uri": "/data/pas/proxy/"},
    "mining_pool": {"uri": "/data/pas/mining_pool/"},
    "benchmark": {"uri": "/data/pas/benchmark/", "sealed": True},
}


def _group(identity, label, failing, before, after):
    return {
        "kind": "attribute.violation",
        "failing": failing,
        "of": failing * 2,
        "id": identity,
        "group": label,
        "examples": ["q1", "q2"],
        "group_map": {"before": before, "after": after, "of": failing},
    }


def _round(n, groups, before, after, kept=True, failed_map=(0.2, 0.3), execution_seconds=1800.0, gpus=1):
    return {
        "iteration": n,
        "root_causes": {
            "failures": [{"kind": "retrieval.miss_at_1", "failing": 40, "of": 100}, *groups],
            "failed_queries": 40,
            "analyzed_queries": 100,
            "failed_map": {"before": failed_map[0], "after": failed_map[1]},
            "grouped_queries": 30,
            "top_confusions": [],
        },
        "action": {"max_samples": 1000, "selected": 600, "training_rows": 600, "epochs": 1},
        "effect": {
            "metric_before": {"retrieval_map": before},
            "metric_after": {"retrieval_map": after},
            "miss_at_1_before": {"missed": 40, "of": 100},
            "map_change": {"change": after - before, "ci95": 0.01, "of": 100},
            "kept": kept,
        },
        "cost": {"gpu_seconds": execution_seconds * gpus, "execution_seconds": execution_seconds},
        "decisions": [],
    }


def _plan(rounds, status="exhausted", value=0.62, met=False, used=1.2, card=True):
    return {
        "plan_id": "plan-1",
        "status": status,
        "resumable": status == "failed",
        "reason": "the model's own words",
        "generated_at": "2026-11-18T00:00:00Z",
        "data": DATA,
        "kpi": {
            "metric": "retrieval_map",
            "target": 0.9,
            "direction": "maximize",
            "value": value,
            "met": met,
        },
        "budget": {"gpu_hours": 2, "gpu_hours_used": used, "max_teachers": 1, "teachers_used": 1},
        "attempts": [
            {
                "number": 1,
                "teacher": "siglip2-pas",
                "methods": {"gap_analysis": {"name": "astra_attribute"}, "mining": {"name": "knn_embedding"}},
                "rounds": rounds,
            }
        ],
        "planning_model": {"calls": 9, "input_tokens": 35077, "output_tokens": 900},
        "wall_seconds": 5400.0,
        "progress": None if card else {"running": "i1_train", "steps_done": 7, "steps_total": 12, "round": 1},
        "delivered": {
            "file": "siglip2-pas.model",
            "sha256": "ab12",
            "model": "siglip2-pas",
            "teacher": "siglip2-pas",
            "from": {"attempt": 1, "stage": "data"},
            "source": "hf://google/siglip2",
        }
        if card
        else None,
    }


SHIRT, GREY = ("failure_shirt", "top outer type=shirt"), ("failure_grey", "bottom color=grey")


def test_a_final_record_answers_the_first_screen_from_rules_and_measurements():
    rounds = [
        {"iteration": 0, "decisions": [{"point": "next_branch", "step": "baseline_check"}]},
        _round(1, [_group(*SHIRT, 20, 0.1, 0.3), _group(*GREY, 10, 0.2, 0.22)], 0.60, 0.62),
    ]

    record = run_record.build(_plan(rounds), run_record.FINAL)

    header = record["header"]
    assert (header["record_state"], header["stop"]["case"], header["target_met"]) == (
        "final",
        "teachers_tried",
        False,
    )
    assert header["stop"]["planner_note"] == "the model's own words"  # labelled, never the stop reason
    headline = header["headline"]
    assert (headline["start"], headline["end"], headline["end_is"]) == (0.60, 0.62, "r1")
    assert headline["gap"] == pytest.approx(0.28) and headline["data_role"] == "tuning"
    assert record["final"]["test"] is None and "not scored" in header["test_set"]
    # a cause's verdict is its gain over every failed search (0.3 - 0.2 = 0.1): shirt +0.1, grey -0.08
    shirt, grey = record["root_causes"]["RC-01"], record["root_causes"]["RC-02"]
    assert (shirt["name"], shirt["share"], shirt["status"]) == ("top outer type=shirt", 0.5, "improved")
    assert grey["attempts"][0]["gain_over_failed"] == pytest.approx(-0.08)
    assert (grey["attempts"][0]["verdict"], grey["status"]) == ("hurt", "open")
    assert record["failure_base"] == {"data_role": "tuning", "round": "r1", "failed": 40, "of": 100}
    assert record["unexplained_share"] == pytest.approx(0.25)  # 30 of 40 failed searches are in a group
    assert record["iterations"]["r1"]["gpu_hours"] == 0.5
    assert record["constraints"]["budget"] == {"unit": "GPU-hours", "limit": 2, "spent": 1.2, "left": 0.8}
    assert "uri" not in str(record["constraints"])  # no paths to the user's data
    assert [a["what"] for a in record["next_actions"]] == [
        "another round on bottom color=grey",
        "allow another teacher or more rounds",
    ]
    assert record["constraints"]["data_sent_off_site"] == [
        {
            "method": "gap_analysis.astra_attribute",
            "sends": "tuning-set images and attribute claims, to its VLM endpoint (verification)",
        }
    ]
    cost = record["cost"]
    assert (cost["wall_hours"], cost["planning_model"]["calls"], cost["images_added"]) == (1.5, 9, 600)
    report = run_record.render(record)
    assert report.startswith("# KHAI run plan-1: short of the target")
    assert "planning model: 9 calls, 35,077 input and 900 output tokens" in report
    assert "0.600 → 0.620 (+0.020 ± 0.010, 100 searches); target ≥ 0.900, short by 0.280" in report
    row = "| RC-01 | top outer type=shirt | 50% (20 of 40 in r1) | 0.100 → 0.300 | +0.100 | improved |"
    assert row in report


def test_a_cause_keeps_its_id_across_rounds_and_pauses_after_two_unclear_attempts():
    rounds = [
        _round(1, [_group(*GREY, 10, 0.2, 0.32)], 0.60, 0.61),
        _round(2, [_group(*SHIRT, 8, 0.1, 0.4), _group(*GREY, 9, 0.3, 0.41)], 0.61, 0.60, kept=False),
    ]

    record = run_record.build(_plan(rounds, value=0.61), run_record.FINAL)

    grey = record["root_causes"]["RC-01"]
    assert [a["round"] for a in grey["attempts"]] == ["r1", "r2"]
    assert (grey["status"], record["root_causes"]["RC-02"]["name"]) == ("paused", "top outer type=shirt")
    assert record["header"]["headline"]["end_is"] == "r1"  # the last kept round
    assert record["do_not_retry"] == [
        {"cause": "RC-01", "route": "search the data pool (every failed search)", "reason": "paused"}
    ]
    assert {
        "who": "you",
        "what": "add labelled images of bottom color=grey",
        "from_cause": "RC-01",
    } in record["next_actions"]


def test_a_running_record_names_no_model_and_suggests_nothing():
    record = run_record.build(
        _plan([_round(1, [], 0.6, 0.62)], status="awaiting_decision", card=False), "running"
    )

    assert (record["header"]["stop"]["case"], record["final"], record["next_actions"]) == (
        "running",
        None,
        [],
    )
    report = run_record.render(record)
    assert "not chosen yet" in report
    assert "**Running now:** step i1_train, 7 of 12 steps done, round 1" in report


@pytest.mark.parametrize(
    ("status", "met", "used", "case"),
    [
        ("candidate_found", True, 1.0, "target_met"),
        ("stopped", False, 1.0, "user_stop"),
        ("failed", False, 0.0, "worker_failed"),
        ("exhausted", False, 2.0, "budget"),
        ("exhausted", False, 1.0, "teachers_tried"),
        ("running", False, 1.0, "running"),
    ],
)
def test_the_stop_case_comes_from_the_plan_status_and_the_budget(status, met, used, case):
    assert run_record.stop_case(status, met, {"gpu_hours": 2, "gpu_hours_used": used}) == case


def test_failure_shares_use_the_analyzers_population_even_without_retrieval_metrics():
    segmentation = _round(1, [_group(*SHIRT, 20, 0.1, 0.3)], 0.60, 0.62)
    del segmentation["effect"]["miss_at_1_before"]

    record = run_record.build(_plan([segmentation]), run_record.FINAL)

    assert record["failure_base"]["of"] == 100 and record["root_causes"]["RC-01"]["share"] == 0.5


@pytest.mark.parametrize("state", [run_record.RUNNING, run_record.FINAL])
def test_a_saved_round_with_only_the_mining_count_can_still_be_reported(state):
    old = _round(1, [_group(*SHIRT, 30, 0.1, 0.3)], 0.60, 0.62)
    del old["root_causes"]["analyzed_queries"]
    old["root_causes"]["failed_queries"] = 2  # earlier harness stored the number of mining seeds
    record = run_record.build(_plan([old], card=state == run_record.FINAL), state)

    cause = record["root_causes"]["RC-01"]
    assert cause["failing"] == 30 and cause["share"] is None
    assert record["failure_base"] is None and record["unexplained_share"] is None
    assert "n/a (30 affected in r1)" in run_record.render(record)


def test_a_cause_first_seen_in_a_later_round_shows_that_rounds_denominator():
    first = _round(1, [_group(*SHIRT, 30, 0.1, 0.3)], 0.60, 0.61)
    second = _round(2, [_group(*GREY, 8, 0.2, 0.3)], 0.61, 0.62)
    second["root_causes"].update(failed_queries=10, grouped_queries=8)
    record = run_record.build(_plan([first, second]), run_record.FINAL)

    assert record["failure_base"]["failed"] == 40
    assert "80% (8 of 10 in r2)" in run_record.render(record)


def test_finish_delivers_a_report_after_restart_with_a_legacy_stage_outcome(harness):
    plan_id = harness.create()
    status = harness.reconcile_until_decision(plan_id)
    store = LoopStore(harness.root / "loop.sqlite")
    (stage,) = store.stages(plan_id)
    old = _round(1, [_group(*GREY, 30, 0.1, 0.3)], 0.60, 0.62, execution_seconds=0)
    del old["root_causes"]["analyzed_queries"]
    old["root_causes"]["failed_queries"] = 2
    outcome = {**stage.outcome, "signals": {**stage.outcome["signals"], "rounds": [old]}}
    with store.transaction():
        store.update_stage(replace(stage, outcome=outcome))

    service = harness.reopen(harness.execution)
    decision = {"kind": "exhausted", "judgment": judgment(status), "reason": "done"}
    result = service.finish("finish-1", plan_id, decision)
    assert service.finish("finish-1", plan_id, decision) == result
    record = json.loads(Path(result["delivery"]["record"]).read_text())
    assert record["header"]["record_state"] == "final" and record["root_causes"]["RC-01"]["share"] is None
    assert "n/a (30 affected in r1)" in Path(result["delivery"]["report"]).read_text()


def test_group_count_exceeding_a_known_population_is_still_rejected():
    row = _round(1, [_group(*SHIRT, 41, 0.1, 0.3)], 0.60, 0.62)
    with pytest.raises(ValueError, match="RC-01"):
        run_record.build(_plan([row]), run_record.FINAL)


def test_zero_failures_is_a_measured_population_with_no_percentage():
    row = _round(1, [], 0.60, 0.62)
    row["root_causes"].update(failures=[], failed_queries=0, grouped_queries=0)
    record = run_record.build(_plan([row]), run_record.FINAL)
    assert record["failure_base"]["failed"] == 0 and record["unexplained_share"] is None


def test_a_record_that_contradicts_itself_is_refused():
    with pytest.raises(ValueError, match="target_met"):
        run_record.build(_plan([_round(1, [], 0.6, 0.95)], value=0.95, met=False), run_record.FINAL)
    with pytest.raises(ValueError, match="GPU-hours"):
        run_record.build(
            _plan([_round(1, [], 0.6, 0.62, execution_seconds=7200.0)], used=1.0), run_record.FINAL
        )


def test_a_rounds_gpu_hours_are_the_hours_its_gpu_jobs_ran_as_the_budget_counts_them():
    # A round on an 8-GPU worker: its Jobs ran 0.5 h (4 h of wall time x GPUs) and the plan's budget
    # counts the 0.5 h; the plan spent 1.2 h in all.
    eight_gpus = _round(1, [], 0.6, 0.62, execution_seconds=1800.0, gpus=8)

    record = run_record.build(_plan([eight_gpus], used=1.2), run_record.FINAL)

    assert record["cost"]["gpu_hours_by_round"] == {"r1": 0.5}
    assert record["iterations"]["r1"]["gpu_hours"] == 0.5


def test_a_round_recorded_before_its_jobs_run_time_was_kept_has_no_gpu_hours():
    # Its cost is only GPU-seconds (wall time x 8 GPUs: 4 h), which is not the budget's unit.
    earlier = _round(1, [], 0.6, 0.62, execution_seconds=1800.0, gpus=8)
    del earlier["cost"]["execution_seconds"]

    record = run_record.build(_plan([earlier], used=1.2), run_record.FINAL)

    assert record["cost"]["gpu_hours_by_round"] == {"r1": None}
    row = (
        "| r1 | all failed searches | 1,000 | 600 | 0.600 → 0.620 (+0.020 ± 0.010, 100 searches)"
        " | n/a | yes |"
    )
    assert row in run_record.render(record)


def test_a_workflow_that_trains_nothing_reports_the_start_checkpoints_score_as_start_and_end():
    plan = {**_plan([], status="completed", value=0.78), "unjudged": True}

    record = run_record.build(plan, "final")

    headline = record["header"]["headline"]
    assert (headline["start"], headline["end"], headline["end_is"]) == (0.78, 0.78, run_record.START)
    assert record["final"]["checkpoints"]["selection_rule"] == run_record.NOTHING_TRAINED_RULE
    assert record["header"]["main_caveat"] == run_record.TEST_NOT_SCORED  # no training run to repeat
    assert not any("run-to-run" in item for item in record["not_checked"])


def test_a_model_line_names_only_what_the_plan_has():
    plan = {**_plan([], status="completed", value=0.78), "unjudged": True}
    plan["delivered"] = {**plan["delivered"], "file": None, "sha256": None}

    report = run_record.render(run_record.build(plan, "final"))

    assert "None" not in report and "no local file (round start, teacher " in report


def test_a_workflow_that_judges_no_candidate_delivers_its_trained_round_not_the_start():
    trained = _round(1, [], 0.0, 0.795, kept=None)
    trained["effect"]["metric_before"] = {}  # training only: the start checkpoint is not scored
    plan = {**_plan([trained], status="completed", value=0.795), "unjudged": True}

    record = run_record.build(plan, "final")

    headline = record["header"]["headline"]
    assert headline["end_is"] != run_record.START and headline["start"] is None
    assert record["final"]["checkpoints"] == {
        "delivered": headline["end_is"],
        "selection_rule": run_record.KEEP_TRAINED_RULE,
    }
    (round_,) = record["iterations"].values()
    assert round_["how"] == "trained on the user's training set"  # not a search of the data pool


def test_a_run_given_no_benchmark_says_the_test_set_was_not_given():
    plan = _plan([_round(1, [], 0.6, 0.62)])
    plan["data"] = {role: location for role, location in DATA.items() if role != "benchmark"}

    record = run_record.build(plan, run_record.FINAL)

    assert record["header"]["test_set"] == run_record.TEST_NOT_GIVEN
    assert record["header"]["main_caveat"].endswith(run_record.TEST_NOT_GIVEN)
    assert "the test set: " + run_record.TEST_NOT_GIVEN in record["not_checked"]


def test_a_skipped_if_present_benchmark_reads_as_not_given():
    data = {
        **DATA,
        "benchmark": {"uri": "s3://root/benchmark", "if_present": True},
    }
    effective = run_record.data_of(data, {"benchmark"})
    assert "benchmark" not in effective
    record = run_record.build({**_plan([]), "data": effective}, run_record.FINAL)
    assert record["header"]["test_set"] == run_record.TEST_NOT_GIVEN
    # A benchmark that was not skipped stays given even when if_present was set.
    kept = run_record.data_of(data, set())
    assert "benchmark" in kept

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A plan's run record (report.json) and report.md: built by rules from its records, checked, printed."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from harness_support import LATENCY_GUARD, MODEL_A, Harness, judgment, scenario, task

from khai.harness.cv.loop.store import LoopStore
from khai.harness.cv.report import record as run_record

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
            "sends": "tuning-set images and attribute claims, to its VLM endpoint (verification); the "
            "failure groups' names and error rates by round, to the same endpoint (advice on mining or "
            "generating)",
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


def test_a_v0_3_record_with_the_gear_agents_decision_provenance_renders_without_it():
    """v0.4 dropped ``provenance.decision_provenance``: a saved v0.3 record that carries it is read as
    before, the field ignored."""
    rounds = [_round(1, [_group(*SHIRT, 20, 0.1, 0.3)], 0.60, 0.62)]
    record = run_record.build(_plan(rounds), run_record.FINAL)
    assert set(record["provenance"]) == {"teachers", "checkpoint_source"}
    decision = {"attempt": 1, "stage": "data", "step": "i1_route", "answered_by": "default"}
    saved = {
        **record,
        "header": {**record["header"], "schema_version": "khai.run-record.v0.3"},
        "provenance": {
            **record["provenance"],
            "decision_provenance": {
                "schema_version": 1,
                "llm_decisions": 0,
                "default_decisions": 1,
                "decisions": [decision],
            },
        },
    }
    assert run_record.render(saved) == run_record.render(record)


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
        {"cause": "RC-01", "route": "search the data pool (its failed searches)", "reason": "paused"}
    ]
    assert {
        "who": "you",
        "what": "add labelled images of bottom color=grey",
        "from_cause": "RC-01",
    } in record["next_actions"]


def test_a_round_that_mines_and_generates_is_reported_with_both_and_each_cause_routed():
    mine = {
        "choice": ["mine"],
        "choice_share": 0.0,
        "choice_reason": "no cause is advised generate: every failure goes to mining",
    }
    both = {
        "choice": ["mine", "generate"],
        "choice_share": 0.6,
        "choice_reason": "RC-02, advised generate and made by the generator, hold 60% of the open failures: "
        "the round generates for them and mines the others",
        "choice_causes": ["top outer type=shirt"],
        "selected": 120,
        "generated": 40,
    }
    first = _round(1, [_group(*GREY, 10, 0.2, 0.32)], 0.60, 0.61)
    second = _round(2, [_group(*SHIRT, 8, 0.1, 0.4), _group(*GREY, 9, 0.3, 0.41)], 0.61, 0.60, kept=False)
    first["action"] = {**first["action"], **mine, "generated": 0}
    second["action"] = {"training_rows": 760, "epochs": 1, **both}
    plan = _plan([first, second], value=0.61)
    plan["attempts"][0]["methods"]["synthetic"] = {"name": "zimage_t2i_v2"}

    record = run_record.build(plan, run_record.FINAL)

    one, two = record["iterations"]["r1"], record["iterations"]["r2"]
    assert (one["aimed_at"], one["how"], one["added"]) == (
        "all failed searches",
        "searched the data pool",
        600,
    )
    assert (two["aimed_at"], two["how"], two["added"]) == (
        "top outer type=shirt; the other failed searches",
        "generated synthetic images; searched the data pool",
        160,
    )
    assert two["choice"] == {"actions": ["mine", "generate"], "share": 0.6, "reason": both["choice_reason"]}
    # grey was not generated for: the round mined its failed searches too
    grey, shirt = record["root_causes"]["RC-01"], record["root_causes"]["RC-02"]
    assert [a["route"] for a in grey["attempts"]] == [run_record.MINE_ROUTE, run_record.MINE_ROUTE]
    assert [a["route"] for a in shirt["attempts"]] == [run_record.GENERATE_ROUTE]
    assert record["do_not_retry"] == [{"cause": "RC-01", "route": run_record.MINE_ROUTE, "reason": "paused"}]
    assert record["cost"]["images_added"] == 760
    assert [d["method"] for d in record["constraints"]["data_sent_off_site"]] == [
        "gap_analysis.astra_attribute",
        "synthetic.zimage_t2i_v2",
    ]
    report = run_record.render(record)
    assert f"- r1: mine; {mine['choice_reason']}" in report
    assert f"- r2: mine + generate; {both['choice_reason']}" in report
    assert "| r2 | mine + generate | 120 | 40 | 160 |" in report
    # rows, not images: a synthetic image has several captioned rows, as a pool image can
    assert "760 samples (rows) added to training;" in report
    assert "images added" not in report


def test_a_round_that_only_generates_sends_its_other_groups_nowhere():
    only = {
        "choice": ["generate"],
        "choice_share": 1.0,
        "choice_reason": "the round generates for them and has none to mine",
        "choice_causes": ["top outer type=shirt"],
        "selected": 0,
        "generated": 40,
    }
    rounds = [_round(1, [_group(*SHIRT, 8, 0.1, 0.4), _group(*GREY, 9, 0.3, 0.41)], 0.61, 0.60)]
    rounds[0]["action"] = {"training_rows": 40, "epochs": 1, **only}

    record = run_record.build(_plan(rounds, value=0.61), run_record.FINAL)

    it = record["iterations"]["r1"]
    assert (it["aimed_at"], it["how"]) == ("top outer type=shirt", "generated synthetic images")
    shirt, grey = record["root_causes"]["RC-01"], record["root_causes"]["RC-02"]
    assert (shirt["attempts"][0]["route"], grey["attempts"][0]["route"]) == (
        run_record.GENERATE_ROUTE,
        run_record.OTHER_GROUPS,
    )
    assert f"- r1: generate; {only['choice_reason']}" in run_record.render(record)


def test_a_round_without_a_router_choice_reports_no_choice():
    rounds = [_round(1, [_group(*SHIRT, 20, 0.1, 0.3)], 0.60, 0.62)]
    record = run_record.build(_plan(rounds), run_record.FINAL)

    assert "choice" not in record["iterations"]["r1"]
    assert record["root_causes"]["RC-01"]["attempts"][0]["route"] == run_record.MINE_ROUTE
    assert "split its failures between mining and generating" not in run_record.render(record)


def test_the_report_tabulates_each_rounds_new_samples_its_training_set_and_its_scores_after_training():
    first = _round(1, [_group(*GREY, 10, 0.2, 0.32)], 0.60, 0.62)
    second = _round(2, [_group(*SHIRT, 8, 0.1, 0.4)], 0.62, 0.61, kept=False)
    # a mining round's generate step ran too (it made nothing): its seconds are not generation time
    mined = {
        "choice": ["mine"],
        "generated": 0,
        "trained_rows": 600,
        "trained_synthetic": 0,
        "generation_seconds": 6.0,
    }
    first["action"] = {**first["action"], **mined}
    second["action"] = {
        "training_rows": 600,
        "epochs": 1,
        "choice": ["generate"],
        "selected": 0,
        "generated": 40,
        "trained_rows": 640,
        "trained_synthetic": 40,
        "verifier_judged": 25,
        "verifier_pass_rate": 0.4,
        "generation_seconds": 750.0,
    }
    after_one = {"retrieval_map": 0.62, "recall_at_1": 0.72, "recall_at_5": 0.91}
    first["effect"].update(
        metric_before={"retrieval_map": 0.60, "recall_at_1": 0.70, "recall_at_5": 0.90, "passed": True},
        metric_after=after_one,
    )
    after_two = {"retrieval_map": 0.61, "recall_at_1": 0.71, "recall_at_5": 0.92}
    second["effect"].update(metric_before=after_one, metric_after=after_two)

    record = run_record.build(_plan([first, second], value=0.62), run_record.FINAL)

    one, two = record["iterations"]["r1"], record["iterations"]["r2"]
    assert (two["mined"], two["generated"], two["added"], two["training_set"], two["training_synthetic"]) == (
        0,
        40,
        40,
        640,
        40,
    )
    sdg = ("verifier_pass_rate", "verifier_judged", "generation_seconds")
    assert [two[key] for key in sdg] == [0.4, 25, 750.0]
    assert [one[key] for key in sdg] == [None, None, None]
    assert run_record.rounds(record) == [
        # the checkpoint the rounds started from; its scores are the numbers its evaluation reported
        {"round": "start", "scores": {"retrieval_map": 0.60, "recall_at_1": 0.70, "recall_at_5": 0.90}},
        {
            "round": "r1",
            "choice": ["mine"],
            "mined": 600,
            "generated": 0,
            "added": 600,
            "training_set": 600,
            "synthetic": 0,
            "verifier_pass_rate": None,
            "verifier_judged": None,
            "generation_minutes": None,
            "scores": after_one,
            "kept": True,
        },
        {
            "round": "r2",
            "choice": ["generate"],
            "mined": 0,
            "generated": 40,
            "added": 40,
            "training_set": 640,
            "synthetic": 40,
            "verifier_pass_rate": 0.4,
            "verifier_judged": 25,
            "generation_minutes": 12.5,
            "scores": after_two,
            "kept": False,
        },
    ]
    report = run_record.render(record)
    assert (
        "| Round | Choice | Mined | Generated | Added | Training set | Synthetic in it | Verifier pass "
        "| SDG time | mAP | rank-1 | rank-5 | Kept |" in report
    )
    assert "| start |  |  |  |  |  |  |  |  | 0.600 | 0.700 | 0.900 |  |" in report
    assert "| r1 | mine | 600 | 0 | 600 | 600 | 0 | n/a | n/a | 0.620 | 0.720 | 0.910 | yes |" in report
    sdg_cells = "40% of 25 judged | 12.5 min"
    assert f"| r2 | generate | 0 | 40 | 40 | 640 | 40 | {sdg_cells} | 0.610 | 0.710 | 0.920 | no |" in report


def test_the_report_says_how_many_rows_an_agent_let_each_round_mine_and_why():
    said = [
        {"max_samples": 5700, "note": "480 failed queries in 30 groups.\nSo 12 rows for each of them."},
        {"max_samples": None, "note": "The review did not finish: no limit."},
    ]
    rounds = [_round(number, [], 0.60, 0.62, execution_seconds=60.0) for number in (1, 2, 3)]
    for one, review in zip(rounds, said):  # the third round had none
        one["review"] = review

    record = run_record.build(_plan(rounds), run_record.FINAL)

    assert [record["iterations"][key]["review"] for key in ("r1", "r2", "r3")] == [*said, None]
    assert [row.get("review", "-") for row in run_record.rounds(record)] == ["-", *said, "-"]
    lines = run_record.render(record).splitlines()
    first = "- r1: at most 5,700 rows. 480 failed queries in 30 groups. So 12 rows for each of them."
    at = lines.index(first)
    assert lines[at + 1 : at + 3] == ["- r2: no limit. The review did not finish: no limit.", ""]
    assert "An agent looked at the failures" in lines[at - 2]
    assert [one["method"] for one in record["constraints"]["data_sent_off_site"]] == [
        "gap_analysis.astra_attribute",
        "deft-review",
    ]


def test_a_report_of_rounds_that_no_agent_has_looked_at_names_none():
    record = run_record.build(_plan([_round(1, [], 0.60, 0.62)]), run_record.FINAL)
    del record["iterations"]["r1"]["review"]  # as in a record from before there were such agents
    assert "agent looked at the failures" not in run_record.render(record)
    assert "review" not in run_record.rounds(record)[1]


def test_a_round_without_a_router_that_generated_rows_reports_its_verifier_and_generation_time():
    rounds = [_round(1, [_group(*SHIRT, 20, 0.1, 0.3)], 0.60, 0.62)]
    sdg = {"generated": 30, "verifier_judged": 12, "verifier_pass_rate": 0.75, "generation_seconds": 90.0}
    rounds[0]["action"].update(sdg)

    one = run_record.build(_plan(rounds), run_record.FINAL)["iterations"]["r1"]

    assert (one["verifier_pass_rate"], one["verifier_judged"], one["generation_seconds"]) == (0.75, 12, 90.0)


def test_each_attempts_rounds_follow_a_start_row_of_their_own_and_a_plan_without_rounds_has_none():
    iterations = {
        "t1.r1": {"scores_before": {"miou": 0.5}, "scores": {"miou": 0.6}},
        "t1.r2": {"scores_before": {"miou": 0.6}, "scores": {"miou": 0.65}},
        "t2.r1": {"scores_before": {"miou": 0.4}, "scores": {"miou": 0.45}},
    }

    table = run_record.rounds({"iterations": iterations})

    assert [(row["round"], row["scores"]["miou"]) for row in table] == [
        ("t1.start", 0.5),
        ("t1.r1", 0.6),
        ("t1.r2", 0.65),
        ("t2.start", 0.4),
        ("t2.r1", 0.45),
    ]
    assert run_record.rounds({"iterations": {}}) == []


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
    ("status", "met", "used", "seconds_left", "case"),
    [
        ("candidate_found", True, 1.0, None, "target_met"),
        ("stopped", False, 1.0, None, "user_stop"),
        ("failed", False, 0.0, None, "worker_failed"),
        ("exhausted", False, 2.0, 0, "budget"),
        ("exhausted", False, 1.0, 0, "wall_time"),
        ("exhausted", False, 1.0, 60, "teachers_tried"),
        ("exhausted", False, 1.0, None, "teachers_tried"),
        ("running", False, 1.0, None, "running"),
    ],
)
def test_the_stop_case_comes_from_the_plan_status_and_the_budget(status, met, used, seconds_left, case):
    """An ``exhausted`` plan ran out of GPU hours, else of its maximum runtime (none left), else of
    teachers (QAA-165: a wall-time stop is not a user's stop or a teacher cap)."""
    budget = {"gpu_hours": 2, "gpu_hours_used": used}
    if seconds_left is not None:
        budget["seconds_left"] = seconds_left
    assert run_record.stop_case(status, met, budget) == case


@pytest.mark.parametrize(
    ("case", "observed", "first", "goes_on"),
    [
        ("max_rounds", "1 round ran; 1.20 of 2 GPU-hours used", "allow more rounds", True),
        (
            "no_gain",
            "1 round ran; 1.20 of 2 GPU-hours used",
            "add other images to the data pool, or allow another model",
            False,
        ),
        (
            "no_failures",
            "1 round ran; 1.20 of 2 GPU-hours used",
            "check the target and the tuning set: the gap analysis finds nothing left to fix",
            False,
        ),
        (
            "needs_review",
            "no rule for the failures of the kind new.kind; 1 round ran; 1.20 of 2 GPU-hours used",
            "look at the failures in the gap report: no rule for the failures of the kind new.kind",
            False,
        ),
        (
            "no_data_left",
            "1 round ran; 1.20 of 2 GPU-hours used",
            "add new images to the data pool",
            False,
        ),
        ("supervisor", "1.20 of 2 GPU-hours used", "another round on top outer type=shirt", True),
    ],
)
def test_the_workflow_engine_says_itself_why_a_plan_stopped(case, observed, first, goes_on):
    """Every one of these was ``teachers_tried`` before. KHAI offers another round only where it can help."""
    ran = _round(1, [_group(*SHIRT, 20, 0.1, 0.11)], 0.60, 0.62)
    ran["effect"]["check"] = {"cause": case, "reasons": ["no rule for the failures of the kind new.kind"]}
    record = run_record.build({**_plan([ran]), "stop": case}, run_record.FINAL)

    stop, actions = record["header"]["stop"], [action["what"] for action in record["next_actions"]]
    assert (stop["case"], stop["rule"], stop["observed"]) == (case, run_record.STOP_RULES[case], observed)
    assert actions[0] == first
    assert ("another round on top outer type=shirt" in actions) is goes_on
    assert f"- **Why it stopped:** {case.replace('_', ' ')} (" in run_record.render(record)


def test_a_plan_that_could_not_be_repaired_can_be_resumed():
    problem = "baseline: no image could be read (program_error)"
    failed = {**_plan([], status="failed", value=None, card=False), "stop": "not_repaired"}
    record = run_record.build({**failed, "problem": problem}, run_record.FINAL)
    assert [one["what"] for one in record["next_actions"]] == [
        "fix what the error names, then ask KHAI to resume the plan"
    ]
    assert record["resume"] == {"possible": True, "how": "ask KHAI to resume plan-1", "new_plan": None}
    assert record["header"]["stop"]["problem"] == problem
    assert f"- **What went wrong:** {problem}" in run_record.render(record).splitlines()


def test_a_problem_of_several_lines_stays_one_item_of_the_report():
    failed = {**_plan([], status="failed", value=None, card=False), "stop": "not_repaired"}
    problem = "the file was wrong too often. The last problems:\n- no step scores\n- no such output"
    lines = run_record.render(run_record.build({**failed, "problem": problem}, run_record.FINAL)).splitlines()
    first = lines.index("- **What went wrong:** the file was wrong too often. The last problems:")
    assert lines[first + 1 : first + 3] == ["  - no step scores", "  - no such output"]


SPEED = {"metric": "latency_ms", "target": 40, "direction": "minimize"}
MET, NO_GOAL = {"value": 0.95, "met": True}, {"target": None, "met": None}


@pytest.mark.parametrize(
    ("kpi", "others", "title"),
    [
        (MET, [], "reached the target"),
        ({}, [], "short of the target"),
        ({"value": None}, [], "not measured against the target"),
        (NO_GOAL, [], "no target given"),
        (MET, [{**SPEED, "value": 31.5, "met": True}], "reached the target"),
        (MET, [{**SPEED, "value": None, "met": False}], "not every target is reached"),
        (NO_GOAL, [{**SPEED, "value": 31.5, "met": True}], "reached the target"),
    ],
    ids=["met", "missed", "not measured", "none", "all met", "one not measured", "only another one"],
)
def test_the_title_says_how_the_plan_stands_with_all_its_targets(kpi, others, title):
    plan = _plan([_round(1, [], 0.60, 0.62)])
    plan = {**plan, "kpi": {**plan["kpi"], **kpi}, "other_targets": others, "stop": "max_rounds"}
    report = run_record.render(run_record.build(plan, run_record.FINAL)).splitlines()
    assert report[0] == f"# KHAI run plan-1: {title}"
    assert not any("short by n/a" in line for line in report)
    shown = [line for line in report if line.startswith("- **latency_ms:**")]
    values = ["not measured" if one["value"] is None else "31.500" for one in others]
    assert shown == [f"- **latency_ms:** {value}; target ≤ 40" for value in values]


def test_a_plan_without_a_problem_says_nothing_of_one():
    record = run_record.build(_plan([_round(1, [], 0.60, 0.62)]), run_record.FINAL)
    assert record["header"]["stop"]["problem"] is None
    assert "What went wrong" not in run_record.render(record)


def test_a_step_card_can_stop_a_plan_for_a_reason_of_its_own():
    """A skill that is added later may bring a stop rule that this report has never heard of."""
    ran = _round(1, [], 0.60, 0.62)
    record = run_record.build({**_plan([ran]), "stop": "license_expired"}, run_record.FINAL)
    stop = record["header"]["stop"]
    assert (stop["case"], stop["rule"]) == ("license_expired", run_record.STEP_STOPS)
    assert "- **Why it stopped:** license expired (" in run_record.render(record)


def test_a_round_of_the_workflow_engine_says_its_gpu_hours_itself():
    ran = {**_round(1, [], 0.60, 0.62), "cost": {"gpu_hours": 0.75}}
    record = run_record.build(_plan([ran]), run_record.FINAL)
    assert record["cost"]["gpu_hours_by_round"] == {"r1": 0.75}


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


def test_a_rounds_gpu_hours_count_the_gpus_its_plans_budget_counts_and_the_record_shows_the_limits():
    # A plan on 2 GPUs whose GPU-hours count them: 0.5 h of Jobs are 1 GPU-hour; the record shows the
    # GPUs the budget counts and the maximum runtime beside the GPU-hours.
    counted = _round(1, [], 0.6, 0.62, execution_seconds=1800.0, gpus=2)
    counted["cost"]["gpus"] = 2
    plan = _plan([counted], used=1.2)
    plan["budget"].update(gpu_count=2, gpu_count_basis="gpu_count", wall_clock_s=21600)

    record = run_record.build(plan, run_record.FINAL)

    assert record["cost"]["gpu_hours_by_round"] == {"r1": 1.0}
    assert record["constraints"]["budget"] == {
        "unit": "GPU-hours",
        "limit": 2,
        "spent": 1.2,
        "left": 0.8,
        "gpu_count": 2,
        "gpu_count_basis": "gpu_count",
        "wall_clock_s": 21600,
    }


def test_a_round_recorded_before_its_jobs_run_time_was_kept_has_no_gpu_hours():
    # Its cost is only GPU-seconds (wall time x 8 GPUs: 4 h), which is not the budget's unit.
    earlier = _round(1, [], 0.6, 0.62, execution_seconds=1800.0, gpus=8)
    del earlier["cost"]["execution_seconds"]

    record = run_record.build(_plan([earlier], used=1.2), run_record.FINAL)

    assert record["cost"]["gpu_hours_by_round"] == {"r1": None}
    row = (
        "| r1 | all failed searches | 1,000 | 600 | 0.600 → 0.620 (+0.020 ± 0.010, 100 searches)"
        " | +0.020 (+3.3%) | n/a | yes |"
    )
    assert row in run_record.render(record)


def test_a_workflow_that_trains_nothing_reports_the_start_checkpoints_score_as_start_and_end():
    plan = {**_plan([], status="completed", value=0.78), "unjudged": True}

    record = run_record.build(plan, "final")

    headline = record["header"]["headline"]
    assert (headline["start"], headline["end"], headline["end_is"]) == (0.78, 0.78, run_record.START)
    assert record["final"]["checkpoints"]["selection_rule"] == run_record.NOTHING_TRAINED_RULE
    assert record["header"]["main_caveat"] == run_record.TEST_NOT_RECORDED  # no training run to repeat
    assert not any("run-to-run" in item for item in record["not_checked"])


def test_a_final_record_without_a_benchmark_score_says_not_scored_under_its_earlier_name_too():
    """QAA-184 reads ``TEST_NOT_SCORED``, the name ``header.test_set`` had before the benchmark was
    scored: it is still there, with the words a record without a benchmark score shows."""
    rounds = [_round(1, [_group(*SHIRT, 20, 0.1, 0.3)], 0.60, 0.62)]
    record = run_record.build(_plan(rounds), run_record.FINAL)

    assert record["header"]["test_set"] == run_record.TEST_NOT_SCORED == run_record.TEST_NOT_RECORDED
    lines = run_record.render(record).splitlines()
    test_line = [line for line in lines if line.startswith("- **Test set:**")]
    assert len(test_line) == 1 and "not scored" in test_line[0]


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
        "made_from": None,  # it is no small copy of another model
    }
    (round_,) = record["iterations"].values()
    assert round_["how"] == "trained on the user's training set"  # not a search of the data pool


def test_a_training_on_the_users_own_rows_is_no_round_of_the_loop():
    """It trains, and keeps its model only when that is the better one. It searched for no failure, and it
    cannot have more rounds."""
    trained = _round(1, [], 0.60, 0.62)
    trained["action"] = {"selected": None, "generated": None, "trained_rows": 5_000, "trained_synthetic": 0}
    work = {"id": "user_train", "title": "Training (composed)", "steps": ["evaluate", "train", "keep_best"]}
    plan = {**_plan([trained]), "stop": "max_rounds", "outcome": {"workflow": work, "metrics": {}}}

    record = run_record.build(plan, run_record.FINAL)

    (round_,) = record["iterations"].values()
    assert (round_["aimed_at"], round_["training_set"]) == ("the whole training set", 5_000)
    assert [one["what"] for one in record["next_actions"]] == [
        "train longer or on more data, or run the DEFT loop"
    ]


# --- the KPI's change from the baseline (US-032)


def test_the_kpis_change_from_the_baseline_is_given_absolute_and_relative():
    """The spec's example: a baseline of 0.70 and a candidate of 0.77 are +0.07, +10%."""
    record = run_record.build(_plan([_round(1, [], 0.70, 0.77)], value=0.77), run_record.FINAL)

    headline = record["header"]["headline"]
    assert (headline["start"], headline["end"]) == (0.70, 0.77)
    assert headline["absolute_change"] == pytest.approx(0.07)
    assert headline["relative_change"] == pytest.approx(0.10)
    iteration = record["iterations"]["r1"]
    assert (iteration["absolute_change"], iteration["relative_change"]) == pytest.approx((0.07, 0.10))
    change = run_record.kpi_change(record)
    assert change == {
        "metric": "retrieval_map",
        "data_role": "tuning",
        "baseline": 0.70,
        "candidate": 0.77,
        "absolute_change": pytest.approx(0.07),
        "relative_change": pytest.approx(0.10),
    }
    report = run_record.render(record)
    assert "- **Change from the baseline:** +0.070 (+10.0%)" in report
    assert "| 0.700 → 0.770 (+0.070 ± 0.010, 100 searches) | +0.070 (+10.0%) |" in report
    assert {"absolute_change", "relative_change", "change", "gain_over_failed"} <= set(record["vocabulary"])


def test_a_change_from_a_baseline_of_zero_has_no_relative_change():
    record = run_record.build(_plan([_round(1, [], 0.0, 0.62)]), run_record.FINAL)

    headline = record["header"]["headline"]
    assert (headline["absolute_change"], headline["relative_change"]) == (pytest.approx(0.62), None)
    assert "- **Change from the baseline:** +0.620 (relative change n/a: the earlier score is 0)" in (
        run_record.render(record)
    )


def test_a_change_needs_both_scores():
    trained_only = _round(1, [], 0.0, 0.795, kept=None)
    trained_only["effect"]["metric_before"] = {}  # the start checkpoint is not scored
    plan = {**_plan([trained_only], status="completed", value=0.795), "unjudged": True}

    record = run_record.build(plan, run_record.FINAL)

    headline = record["header"]["headline"]
    assert headline["start"] is None and headline["absolute_change"] is None
    assert run_record.kpi_change(record)["candidate"] == 0.795  # a trained candidate, with no baseline
    assert "Change from the baseline" not in run_record.render(record)


def test_a_plan_that_trains_nothing_has_no_candidate_to_compare_with_the_baseline():
    plan = {**_plan([], status="completed", value=0.78), "unjudged": True, "trains": False}

    record = run_record.build(plan, run_record.FINAL)

    headline = record["header"]["headline"]
    assert (headline["start"], headline["end"]) == (0.78, 0.78)  # the start checkpoint's own score
    assert (headline["absolute_change"], headline["relative_change"]) == (None, None)
    assert run_record.kpi_change(record) == {
        "metric": "retrieval_map",
        "data_role": "tuning",
        "baseline": 0.78,
        "candidate": None,
        "absolute_change": None,
        "relative_change": None,
    }
    assert "Change from the baseline" not in run_record.render(record)


def test_a_mining_only_round_trains_nothing_so_the_start_checkpoint_is_what_was_scored():
    mined = _round(1, [], 0.60, 0.60, kept=None)
    mined["effect"]["metric_after"], mined["effect"]["map_change"] = {}, None
    plan = {**_plan([mined], status="completed", value=0.60), "unjudged": True, "trains": False}

    record = run_record.build(plan, run_record.FINAL)

    assert record["header"]["headline"]["end_is"] == run_record.START
    assert record["final"]["checkpoints"]["selection_rule"] == run_record.NOTHING_TRAINED_RULE
    assert record["iterations"]["r1"]["how"] == "searched the data pool"  # not "trained on ..."
    assert record["header"]["main_caveat"] == run_record.TEST_NOT_RECORDED  # no training run to repeat
    assert not any("run-to-run" in item for item in record["not_checked"])


# --- the outcome of a plan that runs one workflow

GAP_REPORT = Path(__file__).resolve().parents[2] / "system" / "cv" / "fixtures" / "referring_analysis.json"
GAP_ANALYSIS = {"id": "user_gap", "title": "Gap analysis (composed)", "steps": ["evaluate", "analyze"]}
MINING = {"id": "user_mine", "title": "Gap analysis and mining (composed)",
          "steps": ["evaluate", "analyze", "route", "mine"]}


def _single(workflow=GAP_ANALYSIS, rounds=(), metrics=None, gap_report=None, files=None, mined=None, **kpi):
    """A completed plan that runs one workflow and trains nothing, as the loop service assembles it."""
    plan = {**_plan(list(rounds), status="completed", value=0.6), "unjudged": True, "trains": False}
    plan["kpi"] = {**plan["kpi"], **kpi}
    plan["delivered"] = {
        **plan["delivered"],
        "file": None,
        "sha256": None,
        **({"files": files} if files else {}),
        **({"mined": mined} if mined else {}),
    }
    plan["outcome"] = {"workflow": workflow, "metrics": metrics or {}, "gap_report": gap_report}
    return plan


@pytest.mark.parametrize(
    ("trains", "analysed", "whose"),
    [
        (True, "ab12", ", as scored with the checkpoint of round r1"),
        (True, "00ff", ", as scored with the start checkpoint"),
        (False, "00ff", ""),  # the plan has only that one
    ],
    ids=["trained model", "start model", "no training"],
)
def test_a_gap_analysis_beside_a_training_says_whose_failures_it_lists(trains, analysed, whose):
    gaps = {"sample_count": 5, "failures": [], "context": {"checkpoint": {"sha256": analysed}}}
    rounds = [_round(1, [], 0.60, 0.62)] if trains else []
    plan = {**_single(rounds=rounds, gap_report=gaps), "trains": trains}
    plan["delivered"]["sha256"] = "ab12" if trains else None
    report = run_record.render(run_record.build(plan, run_record.FINAL))
    assert f"5 tuning-set samples analysed{whose}. The analyzer found no failure." in report


def test_the_outcome_of_a_gap_analysis_summarizes_the_analyzers_report():
    report = json.loads(GAP_REPORT.read_text())

    record = run_record.build(
        _single(gap_report=report, files={"gap_report": "gap_report.json"}), run_record.FINAL
    )

    gap = record["outcome"]["gap_analysis"]
    assert (gap["analyzed"], gap["failed"], gap["failed_share"]) == (5, 3, 0.6)
    assert (gap["file"], gap["data_role"], gap["failure_groups"]) == ("gap_report.json", "tuning", 9)
    assert (gap["analyzer_version"], gap["model"]) == ("1.1.0", "mask-grounding-dino")
    assert gap["analyzer"].endswith(":ReferringGapAnalyzer")
    # each kind: three groups (the kind as a whole and two slices) over the same one sample
    assert gap["by_kind"] == [
        {"kind": kind, "groups": 3, "affected": 1, "at_least": False}
        for kind in ("referring.false_absence", "referring.false_presence", "referring.low_mask_iou")
    ]
    assert [row["rank"] for row in gap["top"]] == [1, 2, 3, 4, 5]
    assert gap["top"][0] == {
        "rank": 1,
        "kind": "referring.false_presence",
        "group": None,
        "affected": 1,
        "of": 2,
        "share": 0.5,
        "priority": 0.2,
        "examples": ["[10, 1, 0]"],
    }
    assert gap["ranking"].startswith("affected-hardness") and len(gap["limitations"]) == 3
    report_md = run_record.render(record)
    assert "## Outcome\n\nThe plan ran Gap analysis (composed): evaluate → analyze." in report_md
    assert (
        "5 tuning-set samples analysed; 3 have at least one failure (60%). ReferringGapAnalyzer 1.1.0 found "
        "9 failure groups of 3 kinds in the predictions of mask-grounding-dino; groups can overlap."
    ) in report_md
    assert "| referring.false_absence | 3 | 1 |" in report_md
    assert "The top 5 of 9 failure groups by the analyzer's rank (affected-hardness" in report_md
    first = "| 1 | referring.false_presence | the whole kind | 1 of 2 (50%) | 0.200 | [10, 1, 0] |"
    assert first in report_md
    assert "Limitations: Observed errors do not establish a cause" in report_md
    assert "The whole report: gap_report.json." in report_md


def test_a_gap_analysis_counted_by_a_hardness_threshold_gives_no_failed_count():
    report = json.loads(GAP_REPORT.read_text())
    report["gap_report"]["threshold"] = 0.5

    gap = run_record.build(_single(gap_report=report), run_record.FINAL)["outcome"]["gap_analysis"]

    assert (gap["failed"], gap["failed_share"], gap["analyzed"]) == (None, None, 5)


def test_a_group_that_lists_fewer_samples_than_it_affects_gives_a_lower_bound():
    report = json.loads(GAP_REPORT.read_text())
    for failure in report["failures"]:
        if failure["kind"] == "referring.low_mask_iou":
            failure.update(affected_count=2, affected_fraction=2 / 3)  # one of its two samples listed

    record = run_record.build(_single(gap_report=report), run_record.FINAL)

    rows = {row["kind"]: row for row in record["outcome"]["gap_analysis"]["by_kind"]}
    low_iou = rows["referring.low_mask_iou"]
    assert (low_iou["affected"], low_iou["at_least"]) == (1, True)
    assert "| referring.low_mask_iou | 3 | ≥ 1 |" in run_record.render(record)


def test_the_outcome_of_an_evaluation_lists_what_it_scored_with_the_kpi_first():
    metrics = {"pixel_accuracy": 0.93, "retrieval_map": 0.6, "flag": True}
    plan = _single(workflow={"id": "evaluate", "title": "Evaluation", "steps": ["evaluate"]}, metrics=metrics)

    record = run_record.build(plan, run_record.FINAL)

    evaluation = record["outcome"]["evaluation"]
    assert evaluation == {
        "data_role": "tuning",
        "checkpoint": run_record.START,
        "kpi": {
            "metric": "retrieval_map",
            "value": 0.6,
            "target": 0.9,
            "direction": "maximize",
            "met": False,
        },
        "metrics": {"pixel_accuracy": 0.93, "retrieval_map": 0.6},  # numbers only
    }
    assert record["outcome"]["gap_analysis"] is None and record["outcome"]["mining"] is None
    report = run_record.render(record)
    assert (
        "Scored the start checkpoint of siglip2-pas, as it is, on the tuning set: retrieval_map 0.600, "
        "short of the target ≥ 0.900 by 0.300."
    ) in report
    table = "| Metric | Value |\n|---|---|\n| retrieval_map (KPI) | 0.600 |\n| pixel_accuracy | 0.930 |"
    assert table in report
    assert "### Gap analysis" not in report and "### Mining" not in report


def test_an_evaluation_without_a_target_says_so():
    plan = _single(metrics={"retrieval_map": 0.6}, target=None, met=None)

    report = run_record.render(run_record.build(plan, run_record.FINAL))

    assert "retrieval_map 0.600, no target given." in report


def test_the_outcome_of_mining_says_what_was_mined_how_and_where_it_is():
    mined_round = _round(1, [], 0.60, 0.60, kept=None)
    mined_round["effect"]["metric_after"], mined_round["effect"]["map_change"] = {}, None
    mined_round["action"] = {
        "method": "knn_embedding",
        "min_similarity": 0.5,
        "max_samples": 200,
        "top_k": 5,
        "seeds": 3,
        "selected": 7,
        "similarity": {"min": 0.52, "max": 0.91},
    }
    by_kind = [{"kind": "referring.low_mask_iou", "failures": 2, "query_samples": 3}]
    mined = {
        "count": 7,
        "by_kind": by_kind,
        "selection": "mined_selection.json",
        "samples": "mined_samples.jsonl",
    }

    record = run_record.build(_single(MINING, rounds=[mined_round], mined=mined), run_record.FINAL)

    assert record["outcome"]["mining"] == {
        "mined": 7,
        "data_role": "pool",
        "method": "knn_embedding",
        "policy": {"top_k": 5, "max_samples": 200, "min_similarity": 0.5},
        "query_samples": 3,
        "similarity": {"min": 0.52, "max": 0.91},
        "by_kind": by_kind,
        "files": {"samples": "mined_samples.jsonl", "selection": "mined_selection.json"},
    }
    report = run_record.render(record)
    assert (
        "7 data-pool samples mined by knn_embedding (top_k 5, max_samples 200, min_similarity 0.500), "
        "searching from 3 failed tuning-set samples; similarity 0.520 to 0.910."
    ) in report
    assert "| referring.low_mask_iou | 2 | 3 |" in report
    assert "The mined pool samples: mined_samples.jsonl." in report
    assert "Their ids and the failures they were mined for: mined_selection.json." in report


def test_a_final_outcome_says_when_a_step_of_the_workflow_delivered_nothing():
    final = run_record.render(run_record.build(_single(MINING), run_record.FINAL))
    running = run_record.render(run_record.build({**_single(MINING), "delivered": None}, run_record.RUNNING))

    assert "No gap report was delivered." in final
    assert "Nothing was mined: the plan delivered no selection." in final
    assert "## Outcome" in running and "No gap report" not in running and "Nothing was mined" not in running


def test_the_deft_loop_has_no_outcome_section():
    record = run_record.build(_plan([_round(1, [], 0.60, 0.62)]), run_record.FINAL)

    assert record["outcome"] is None and "## Outcome" not in run_record.render(record)


def test_the_model_card_and_the_report_give_the_kpis_change_from_the_baseline(tmp_path):
    """A plan that found its candidate: its start checkpoint scored 0.70 on the tuning set and the
    delivered model 0.77 (a Data Gear session records the round; the scripted backend does not)."""
    scores = {"baseline": 0.70, "evaluate": 0.77}
    models = {MODEL_A: {step: {"metrics": {"miou": value}} for step, value in scores.items()}}
    models[MODEL_A]["latency"] = {"metrics": {"latency_ms": 20.0}}
    harness = Harness(tmp_path, scenario(models=models))
    kpi = {"objectives": [{"metric": "miou", "target": 0.75}], "guards": [LATENCY_GUARD]}
    plan_id = harness.create(task(kpi=kpi))
    status = harness.reconcile_until_decision(plan_id)
    trained = _round(1, [], 0.70, 0.77, execution_seconds=600.0)
    trained["effect"].update(metric_before={"miou": 0.70}, metric_after={"miou": 0.77})
    harness.record_session(plan_id, [trained])
    latest = judgment(status)
    candidate = {"attempt": latest["attempt"], "stage": latest["stage"]}
    decision = {"kind": "candidate_found", "judgment": latest, "reason": "met", "candidate": candidate}

    finished = harness.service.finish("finish-1", plan_id, decision)

    card = json.loads(Path(finished["delivery"]["model_card"]).read_text())
    assert card["kpi_change"] == {
        "metric": "miou",
        "data_role": "tuning",
        "baseline": 0.70,
        "candidate": 0.77,
        "absolute_change": pytest.approx(0.07),
        "relative_change": pytest.approx(0.10),
    }
    record = json.loads(Path(finished["delivery"]["record"]).read_text())
    headline = record["header"]["headline"]
    assert (headline["start"], headline["end"], headline["end_is"]) == (0.70, 0.77, "r1")
    assert (headline["absolute_change"], headline["relative_change"]) == pytest.approx((0.07, 0.10))
    assert record["header"]["schema_version"] == "khai.run-record.v0.16"
    assert record["outcome"] is None  # the DEFT loop reports its rounds instead
    report = Path(finished["delivery"]["report"]).read_text()
    assert "- **miou on the tuning set:** 0.700 → 0.770" in report
    assert "- **Change from the baseline:** +0.070 (+10.0%)" in report
    # what the plan supervisor's final report quotes
    assert (finished["delivery"]["kpi_change"], finished["delivery"]["outcome"]) == (card["kpi_change"], None)
    assert finished["delivery"]["rounds"] == run_record.rounds(record)
    assert [(row["round"], row["scores"]) for row in finished["delivery"]["rounds"]] == [
        ("start", {"miou": 0.70}),
        ("r1", {"miou": 0.77}),
    ]
    # and what the Feedback agent reads about the plan later
    (entry,) = harness.service.plan_facts([plan_id])["plans"]
    (facts_round,) = entry["facts"]["results"]["rounds"]
    assert (facts_round["mined"], facts_round["added"], facts_round["scores"]) == (600, 600, {"miou": 0.77})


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


# --- the test set: the sealed benchmark, scored once after the final checkpoint was chosen

SCORED = {
    "status": "scored",
    "metric": "retrieval_map",
    "winner": 0.66,
    "baseline": 0.60,
    "of": 500,
    "checkpoint": {"attempt": 1, "stage": "data"},
    "gpu_hours": 0.05,
}


def test_a_scored_benchmark_is_the_records_test_set_apart_from_the_tuning_kpi():
    record = run_record.build({**_plan([_round(1, [], 0.60, 0.62)]), "test": SCORED}, run_record.FINAL)

    assert record["final"]["test"] == {
        "status": "scored",
        "data_role": run_record.TEST,
        "dataset": "benchmark",
        "metric": "retrieval_map",
        "winner": 0.66,
        "baseline": 0.60,
        "change": pytest.approx(0.06),
        "original": None,
        "of": 500,
        "checkpoint": {"attempt": 1, "stage": "data"},
        "gpu_hours": 0.05,
        "times_used": None,  # nobody counts it in a plan that runs no workflow files
        "taken_from": [],
    }
    header = record["header"]
    assert header["headline"]["end"] == 0.62 and header["headline"]["data_role"] == run_record.TUNING
    assert header["test_set"] == (
        "retrieval_map 0.660 on the held-out benchmark, 500 queries, independent of tuning (scored once,"
        " after the final checkpoint was chosen); baseline 0.600, change +0.060"
    )
    assert "test set" not in header["main_caveat"] and "benchmark" not in header["main_caveat"]
    assert not any(item.startswith("the test set") for item in record["not_checked"])
    lines = run_record.render(record).splitlines()
    assert f"- **Test set:** {header['test_set']}" in lines
    assert "- **retrieval_map on the tuning set:** 0.600 → 0.620" in "\n".join(lines)


def test_a_test_set_that_only_scored_the_final_model_has_no_change():
    test = {**SCORED, "baseline": None}
    record = run_record.build({**_plan([_round(1, [], 0.60, 0.62)]), "test": test}, run_record.FINAL)
    found = record["final"]["test"]
    assert (found["winner"], found["baseline"], found["change"]) == (0.66, None, None)
    assert record["header"]["test_set"] == (
        "retrieval_map 0.660 on the held-out benchmark, 500 queries, independent of tuning (scored once,"
        " after the final checkpoint was chosen); the baseline has no score on it"
    )
    assert f"- **Test set:** {record['header']['test_set']}" in run_record.render(record).splitlines()


@pytest.mark.parametrize(
    ("test", "state", "test_set"),
    [
        (
            {"status": "failed", "reason": "CUDA out of memory"},
            run_record.FINAL,
            "failed: CUDA out of memory",
        ),
        (
            {"status": "not_scored", "reason": "the plan delivered no checkpoint"},
            run_record.FINAL,
            "not scored (the plan delivered no checkpoint)",
        ),
        ({"status": "scoring"}, run_record.RUNNING, run_record.TEST_SCORING),
        (None, run_record.RUNNING, run_record.TEST_PENDING),
        (None, run_record.FINAL, run_record.TEST_NOT_RECORDED),
    ],
)
def test_a_benchmark_not_scored_says_why_and_has_no_score(test, state, test_set):
    status = "running" if state == run_record.RUNNING else "exhausted"
    plan = {**_plan([_round(1, [], 0.60, 0.62)], status=status, card=state == run_record.FINAL), "test": test}

    record = run_record.build(plan, state)

    assert record["header"]["test_set"] == test_set
    assert "the test set: " + test_set in record["not_checked"]
    final = record["final"]
    if (test or {}).get("status") == "failed":
        failed = {"status": "failed", "data_role": run_record.TEST, "reason": "CUDA out of memory"}
        assert final["test"] == failed
    elif final is not None:
        assert final["test"] is None


def test_a_score_recorded_for_a_plan_given_no_benchmark_is_not_shown():
    plan = {**_plan([_round(1, [], 0.6, 0.62)]), "test": SCORED}
    plan["data"] = {role: location for role, location in DATA.items() if role != "benchmark"}

    record = run_record.build(plan, run_record.FINAL)

    assert (record["header"]["test_set"], record["final"]["test"]) == (run_record.TEST_NOT_GIVEN, None)


# ---- a plan with several gears -----------------------------------------------------------------------------
LINEAR = {"train.optim.scheduler": "linear"}


def _of_workflow(made, failed=None):
    """A round as the workflow engine's plans record it: with its own GPU-hours, and why it has failed."""
    effect = {**made["effect"], "failed": failed, "check": {"cause": None, "reasons": []}}
    return {**made, "effect": effect, "cost": {"gpu_hours": 0.1}}


def _trial(n, settings, before=None, after=None, kept=False, failed=None):
    """A trial of a search, which mines nothing. Without a score it has failed, or was cut off."""
    made = _of_workflow(_round(n, [], before or 0.0, after or 0.0, kept=kept), failed)
    if after is None:
        nothing = {"metric_before": {}, "metric_after": {}, "map_change": None, "kept": None}
        made["effect"] = {**made["effect"], **nothing}
    made["root_causes"].update(failures=[], failed_queries=None, analyzed_queries=None, grouped_queries=0)
    return {**made, "action": {"settings": settings, "trained_rows": 1200}}


def _gear(number, gear, rounds, stop, score):
    """One gear of a plan."""
    more = {"teacher": "siglip2-pas", "methods": {}, "rounds": rounds, "gpu_hours": 0.1 * len(rounds)}
    return {"number": number, "gear": gear, "stop": stop, "score": score, **more}


def _searched(*trials, data_stop="max_rounds", stop="max_trials", delivered=2, **changes):
    """A plan with two DEFT rounds, and then a search with these trials. ``delivered``: the number of the gear
    whose model is delivered."""
    first = _of_workflow(_round(1, [_group(*SHIRT, 20, 0.1, 0.3)], 0.60, 0.62))
    second = _of_workflow(_round(2, [_group(*GREY, 10, 0.2, 0.22)], 0.62, 0.64))
    plan = _plan([], value=0.7 if delivered == 2 else 0.64)
    plan["attempts"] = [
        _gear(1, "data", [first, second], data_stop, 0.64),
        _gear(2, "hpo", list(trials), stop, plan["kpi"]["value"]),
    ]
    plan["delivered"]["from"] = {"attempt": delivered, "stage": "data" if delivered == 1 else "hpo"}
    return {**plan, "stop": stop, **changes}


TRIALS = (
    _trial(1, {}, 0.64, 0.64),
    _trial(2, LINEAR, 0.64, 0.7, kept=True),
    _trial(3, {"train.optim.vision_lr": 0.000123456}, failed="out of memory (op_failed)"),
    _trial(4, {"train.optim.warmup_steps": 50}),  # the search has ended before it was over
)


def test_rounds_and_trials_of_a_plan_are_told_apart():
    record = run_record.build(_searched(*TRIALS), run_record.FINAL)
    assert list(record["iterations"]) == ["data.r1", "data.r2", "hpo.r1", "hpo.r2", "hpo.r3", "hpo.r4"]
    assert [row["round"] for row in run_record.rounds(record)] == ["data.start", "data.r1", "data.r2"]
    trials = run_record.trials(record)
    assert [(one["trial"], one["settings"], one["kept"], one.get("failed")) for one in trials] == [
        ("hpo.r1", {}, False, None),
        ("hpo.r2", LINEAR, True, None),
        ("hpo.r3", {"train.optim.vision_lr": 0.000123456}, None, "out of memory (op_failed)"),
        ("hpo.r4", {"train.optim.warmup_steps": 50}, None, None),
    ]
    # the fourth trial has not run to its end
    assert [(one["gear"], one["rounds"], one["stop"]) for one in record["gears"]] == [
        ("data", 2, "max_rounds"),
        ("hpo", 3, "max_trials"),
    ]
    headline = record["header"]["headline"]
    assert (headline["start"], headline["end"], headline["end_is"]) == (0.60, 0.7, "hpo.r2")

    report = run_record.render(record).splitlines()
    assert "| data | siglip2-pas | 2 rounds | max rounds | 0.640 | 0.200 |" in report
    assert "| hpo | siglip2-pas | 3 trials | max trials | 0.700 | 0.400 |" in report
    assert "- **Its training settings:** train.optim.scheduler linear; the others are the plan's" in report
    # the range belongs to the last step from 0.640, and not to the whole way from 0.600
    assert "- **retrieval_map on the tuning set:** 0.600 → 0.700; target ≥ 0.900, short by 0.200" in report
    [settings, better, failed, cut_off] = [line for line in report if line.startswith("| hpo.r")]
    assert settings.startswith("| hpo.r1 | the settings of the plan | 0.640 → 0.640 ")
    assert better.startswith("| hpo.r2 | train.optim.scheduler linear | 0.640 → 0.700 (+0.060 ± 0.010, ")
    assert failed.startswith("| hpo.r3 | train.optim.vision_lr 0.000123 | n/a → n/a |")
    assert [line.split(" | ")[-1] for line in (settings, better, failed, cut_off)] == [
        "no |",
        "yes |",
        "failed |",
        "n/a |",
    ]
    assert "- hpo.r3 failed: out of memory (op_failed)" in report


def test_a_search_without_a_better_trial_does_not_name_any_settings():
    record = run_record.build(_searched(TRIALS[0], delivered=1), run_record.FINAL)
    assert record["header"]["headline"]["end_is"] == "data.r2"
    assert "Its training settings" not in run_record.render(record)


def test_a_plan_with_one_gear_needs_no_table_of_its_gears():
    plan = _searched()
    plan["attempts"].pop()
    plan["delivered"]["from"] = {"attempt": 1, "stage": "data"}
    plan["kpi"]["value"] = 0.64
    record = run_record.build({**plan, "stop": "max_rounds"}, run_record.FINAL)
    assert list(record["iterations"]) == ["r1", "r2"] and run_record.trials(record) == []
    report = run_record.render(record)
    assert "## Gears" not in report and "## Trials" not in report


MORE_ROUNDS, OTHER_IMAGES = "allow more rounds", "add other images to the data pool, or allow another model"
MORE_TRIALS = "allow more trials in the search for better training settings"
OTHER_SETTINGS = "let the search try other training settings too"
SEARCH = "let KHAI search for better training settings (HPO)"


@pytest.mark.parametrize(
    ("data_stop", "stop", "advice"),
    [
        ("max_rounds", "max_trials", [MORE_TRIALS, MORE_ROUNDS]),
        ("no_gain", "no_settings_left", [OTHER_SETTINGS, OTHER_IMAGES]),
        ("max_rounds", "budget", [MORE_ROUNDS, "approve more GPU-hours"]),
        ("max_rounds", "target_met", []),
    ],
)
def test_what_to_do_next_depends_on_why_each_gear_has_ended(data_stop, stop, advice):
    plan = _searched(*TRIALS[:2], data_stop=data_stop, stop=stop)
    if stop == "target_met":
        plan["kpi"].update(target=0.7, met=True)
    record = run_record.build(plan, run_record.FINAL)
    assert [one["what"] for one in record["next_actions"] if one["from_cause"] is None] == advice


@pytest.mark.parametrize(
    ("stop", "advice"),
    [
        ("max_rounds", [MORE_ROUNDS, SEARCH]),
        ("no_gain", [OTHER_IMAGES, SEARCH]),
        ("budget", ["approve more GPU-hours"]),
        ("needs_review", ["look at the failures in the gap report: a kind of failure that no rule covers"]),
        ("target_met", []),
    ],
)
def test_a_search_is_only_suggested_when_the_rounds_have_done_their_work(stop, advice):
    plan = _searched(data_stop=stop, stop=stop, delivered=1, can_search=True)
    plan["attempts"].pop()
    if stop == "target_met":
        plan["kpi"].update(target=0.6, met=True)
    record = run_record.build(plan, run_record.FINAL)
    assert [one["what"] for one in record["next_actions"] if one["from_cause"] is None] == advice


def test_the_report_names_what_the_user_has_agreed_to_on_the_way():
    agreed = {"deft-train/train": {"dataset.train.batch_size": 16}, "deft-generate": {"count": 40}}
    record = run_record.build(_searched(*TRIALS, agreed=agreed), run_record.FINAL)
    line = "dataset.train.batch_size 16 (deft-train/train); count 40 (deft-generate)"
    assert f"- **Changed on the way, as you agreed:** {line}" in run_record.render(record).splitlines()
    assert "as you agreed" not in run_record.render(run_record.build(_searched(*TRIALS), run_record.FINAL))


# ---- a plan that builds on another one ---------------------------------------------------------------------
def _goes_on(**changes):
    """A plan that goes on from ``plan-0``: its first round was done there."""
    first = {**_of_workflow(_round(1, [], 0.60, 0.62)), "taken_from": ["plan-0"], "cost": {"gpu_hours": 0.0}}
    second = _of_workflow(_round(2, [_group(*GREY, 10, 0.2, 0.22)], 0.62, 0.64))
    plan = _plan([], value=0.64)
    plan["attempts"] = [_gear(1, "data", [first, second], "max_rounds", 0.64)]
    taken = [{"plan_id": "plan-0", "steps": 9, "gpu_hours": 1.5}]
    more = {"stop": "max_rounds", "continues": "plan-0", "taken_over": taken, "can_continue": True}
    return {**plan, **more, **changes}


def test_a_plan_that_goes_on_says_what_an_earlier_plan_had_done():
    record = run_record.build(_goes_on(), run_record.FINAL)
    header = record["header"]
    assert (header["continues"], header["parent_plan_id"], header["replaced_by"]) == ("plan-0", None, None)
    assert record["taken_over"] == [{"plan_id": "plan-0", "steps": 9, "gpu_hours": 1.5}]
    assert [one["taken_from"] for one in record["iterations"].values()] == [["plan-0"], []]
    assert [row.get("taken_from") for row in run_record.rounds(record)] == [None, ["plan-0"], None]
    observed = "2 rounds ran, 1 of them in an earlier plan; 1.20 of 2 GPU-hours used"
    assert header["stop"]["observed"] == observed
    [another] = [one for one in record["next_actions"] if one["who"] == "KHAI"]
    assert another["gpu_hours"] == 0.1  # as the round that this plan has done itself

    report = run_record.render(record).splitlines()
    assert report[4:6] == [
        "- **Goes on from:** plan-0",
        "- **Not done again:** 9 finished steps of plan-0 (1.500 GPU-hours)",
    ]
    assert "- r1: done in plan-0, not again here" in report


def test_a_plan_that_took_the_place_of_another_one_says_so():
    taken = [
        {"plan_id": "plan-0", "steps": 1, "gpu_hours": 0.5},
        {"plan_id": "plan-9", "steps": 2, "gpu_hours": 1},
    ]
    changed = _goes_on(continues=None, parent_plan_id="plan-0", taken_over=taken)
    report = run_record.render(run_record.build(changed, run_record.RUNNING)).splitlines()
    assert report[4:6] == [
        "- **Takes the place of:** plan-0",
        "- **Not done again:** 1 finished step of plan-0 (0.500 GPU-hours), 2 finished steps of plan-9"
        " (1 GPU-hours)",
    ]


def test_a_plan_that_begins_from_nothing_names_no_other_plan():
    record = run_record.build(_searched(*TRIALS), run_record.FINAL)
    assert (record["taken_over"], record["header"]["continues"]) == ([], None)
    report = run_record.render(record)
    assert "Goes on from" not in report and "Not done again" not in report and "not again here" not in report


@pytest.mark.parametrize(
    ("changes", "said"),
    [
        (
            {},
            "This plan has ended. To go on, ask KHAI for a new plan that goes on from plan-1. It does not"
            " repeat the finished steps.",
        ),
        (
            {"status": "failed", "resumable": True, "stop": "not_repaired"},
            "ask KHAI to resume plan-1, or ask KHAI for a new plan that goes on from plan-1",
        ),
        (
            {"status": "stopped", "stop": "user_stop", "can_continue": False, "replaced_by": "plan-2"},
            "Plan plan-2 has taken the place of this one.",
        ),
        (
            {"status": "running", "stop": "running", "can_continue": False, "delivered": None},
            "This plan is still running.",
        ),
        ({"can_continue": False}, "This plan has ended; start a new plan to continue."),
    ],
    ids=["ended", "failed", "replaced", "running", "before-workflows"],
)
def test_a_report_says_how_to_go_on(changes, said):
    report = run_record.render(run_record.build(_goes_on(**changes), run_record.FINAL)).splitlines()
    assert report[report.index("## Resume") + 2] == said


@pytest.mark.parametrize(
    ("changes", "said"),
    [
        (
            {"times_used": 1},
            "independent of tuning (scored once, after the final checkpoint was chosen); baseline 0.600,"
            " change +0.060",
        ),
        (
            {"times_used": 3},
            "independent of tuning (scored after the final checkpoint was chosen); baseline 0.600, change"
            " +0.060; 3 plans have used this test set, so its score is a weaker proof than at first",
        ),
        (
            {"times_used": 1, "taken_from": ["plan-0"]},
            "independent of tuning (the score is the one of plan-0, for the same checkpoint); baseline 0.600,"
            " change +0.060",
        ),
    ],
    ids=["first", "third", "taken over"],
)
def test_a_report_says_how_often_the_test_set_was_used(changes, said):
    record = run_record.build(_goes_on(test={**SCORED, **changes}), run_record.FINAL)
    found = record["final"]["test"]
    assert (found["times_used"], found["taken_from"]) == (
        changes["times_used"],
        changes.get("taken_from", []),
    )
    assert record["header"]["test_set"].endswith(said)


def test_a_record_from_before_plans_could_go_on_can_still_be_shown():
    record = run_record.build(_searched(*TRIALS, test=SCORED), run_record.FINAL)
    older = json.loads(json.dumps(record))
    older["header"]["schema_version"] = "khai.run-record.v0.13"
    del older["taken_over"], older["resume"]["new_plan"]
    for name in ("parent_plan_id", "continues", "replaced_by"):
        del older["header"][name]
    for name in ("times_used", "taken_from"):
        del older["final"]["test"][name]
    for one in older["iterations"].values():
        del one["taken_from"]
    run_record.check(older)
    assert run_record.render(older) == run_record.render(record)
    assert run_record.trials(older) == run_record.trials(record)


# ---- small copies of the best model ------------------------------------------------------------------------
FIRST, SECOND, START_MODEL = "a" * 64, "b" * 64, "0" * 64  # the checkpoints of the two rounds, and the first
GPU = "NVIDIA RTX PRO 6000"
SLOW = {"latency_ms": 8.0, "memory_mb": 900.0}


def _small(n, precision, after, misses, measured, *, before=0.64, made_from=SECOND, failed=None):
    """A small copy of a model that scored ``before``. ``misses`` None: nobody has judged it."""
    made = _of_workflow(_round(n, [], before, after or 0.0, kept=None), failed)
    if after is None:
        made["effect"].update(metric_after={}, map_change=None)
    made["effect"]["kept"] = None if misses is None else not misses
    made["root_causes"].update(failures=[], failed_queries=None, analyzed_queries=None, grouped_queries=0)
    where = GPU if measured else None
    copy = {"precision": precision, "made_from": made_from, "measured": measured, "measured_on": where}
    return {**made, "action": {"settings": None, "trained_rows": None}, "copy": {**copy, "misses": misses}}


def _with_copies(*copies, stop="target_met", **changes):
    """A plan with two DEFT rounds, and then a Model Gear with these small copies. The last one is delivered
    when it was taken, and else the model of the second round."""
    plan, taken = _searched(delivered=1), copies[-1]["effect"]["kept"] is True
    data = plan["attempts"][0]
    for one, checkpoint in zip(data["rounds"], (FIRST, SECOND)):
        one["effect"]["checkpoint"] = checkpoint
    plan["attempts"] = [data, _gear(2, "model", list(copies), stop, 0.63 if taken else None)]
    plan["delivered"]["from"] = {"attempt": 2 if taken else 1, "stage": "model" if taken else "data"}
    plan["kpi"].update(target=0.62, value=0.63 if taken else 0.64, met=True)
    speed = {"metric": "latency_ms", "target": 5, "direction": "minimize"}
    value = copies[-1]["copy"]["measured"]["latency_ms"] if taken else None
    plan["other_targets"] = [{**speed, "value": value, "met": taken}]
    return {**plan, "status": "candidate_found" if taken else "exhausted", "stop": stop, **changes}


FP16 = _small(1, "fp16", 0.639, ["latency_ms"], SLOW)
INT8 = _small(2, "int8", 0.63, [], {"latency_ms": 4.0, "memory_mb": 500.0})


def test_a_small_copy_is_no_round_and_no_trial():
    record = run_record.build(_with_copies(FP16, INT8), run_record.FINAL)
    assert list(record["iterations"]) == ["data.r1", "data.r2", "model.r1", "model.r2"]
    assert [row["round"] for row in run_record.rounds(record)] == ["data.start", "data.r1", "data.r2"]
    assert run_record.trials(record) == []
    shown = ("copy", "precision", "made_from", "misses", "kept")
    assert [[one[name] for name in shown] for one in run_record.copies(record)] == [
        ["model.r1", "fp16", "data.r2", ["latency_ms"], False],
        ["model.r2", "int8", "data.r2", [], True],
    ]
    checkpoints = record["final"]["checkpoints"]
    assert (checkpoints["delivered"], checkpoints["made_from"]) == ("model.r2", "data.r2")
    rules = f"{run_record.KEEP_BEST_RULE}; then {run_record.SMALL_COPY_RULE}"
    assert checkpoints["selection_rule"] == rules
    headline = record["header"]["headline"]
    assert (headline["start"], headline["end"], headline["end_is"]) == (0.60, 0.63, "model.r2")

    report = run_record.render(record).splitlines()
    assert "| model | siglip2-pas | 2 small copies | target met | 0.630 | 0.200 |" in report
    report = report[report.index("## Small copies") :]
    assert f"measured of its TensorRT engines on {GPU}. The engines themselves were not" in report[2]
    assert [line for line in report if line.startswith(("| Copy", "| model.r"))] == [
        "| Copy | Precision | Made from | Tuning retrieval_map, its model → this copy | latency_ms"
        " | memory_mb | GPU-hours | Taken | Misses |",
        "| model.r1 | fp16 | data.r2 | 0.640 → 0.639 (-0.001 ± 0.010, 100 searches) | 8.000 | 900 | 0.100 |"
        " no | latency_ms |",
        "| model.r2 | int8 | data.r2 | 0.640 → 0.630 (-0.010 ± 0.010, 100 searches) | 4.000 | 500 | 0.100 |"
        " yes | nothing |",
    ]


def test_a_report_never_hides_that_the_engines_were_not_scored():
    record = run_record.build(_with_copies(FP16, INT8), run_record.FINAL)
    assert record["header"]["main_caveat"].startswith(run_record.ENGINES_NOT_SCORED)
    assert f"the accuracy of the engines: {run_record.ENGINES_NOT_SCORED}" in record["not_checked"]
    # a plan that delivers no copy has no engine to speak of
    record = run_record.build(_with_copies(FP16, stop="no_fit"), run_record.FINAL)
    assert run_record.ENGINES_NOT_SCORED not in record["header"]["main_caveat"]
    assert not any("engines" in one for one in record["not_checked"])


@pytest.mark.parametrize(
    ("made_from", "whose"),
    [
        (SECOND, "the model of data.r2"),
        (FIRST, "the model of data.r1"),
        (START_MODEL, "the start checkpoint"),
    ],
)
def test_a_report_says_which_model_a_copy_was_made_from(made_from, whose):
    fits = _small(1, "fp16", 0.63, [], {"latency_ms": 4.0}, made_from=made_from)
    report = run_record.render(run_record.build(_with_copies(fits), run_record.FINAL))
    [use] = [line for line in report.splitlines() if line.startswith("- **Model to use:**")]
    assert f"(round model.r1, a small copy of {whose}, " in use


def test_copies_that_all_miss_leave_the_trained_model():
    last = _small(2, "int8", 0.6, ["retrieval_map"], {"latency_ms": 4.0, "memory_mb": 500.0})
    record = run_record.build(_with_copies(FP16, last, stop="no_fit"), run_record.FINAL)
    checkpoints = record["final"]["checkpoints"]
    assert (checkpoints["delivered"], checkpoints["made_from"]) == ("data.r2", None)
    assert record["header"]["stop"]["observed"].startswith("2 rounds and 2 small copies ran; ")
    assert [one["what"] for one in record["next_actions"] if one["from_cause"] is None] == [
        "relax what the small copies miss (latency_ms, retrieval_map), or allow another model",
        MORE_ROUNDS,
    ]
    report = run_record.render(record).splitlines()
    assert "- **latency_ms:** measured only of the small copies; target ≤ 5" in report


def test_a_copy_that_has_failed_says_why():
    failed = _small(1, "fp16", None, None, {}, failed="no such layer (op_failed)")
    record = run_record.build(_with_copies(failed, stop="supervisor"), run_record.FINAL)
    [only] = run_record.copies(record)
    assert (only["kept"], only["misses"], only["failed"]) == (None, None, "no such layer (op_failed)")
    report = run_record.render(record)
    assert "| model.r1 | fp16 | data.r2 | 0.640 → n/a | 0.100 | failed | n/a |" in report
    assert "- model.r1 failed: no such layer (op_failed)" in report
    assert "were measured of its TensorRT engines" not in report  # nobody has measured one


def test_a_model_that_is_only_accurate_enough_says_what_is_missing():
    plan = _with_copies(FP16)
    plan["attempts"].pop()
    plan["other_targets"][0]["value"] = None
    record = run_record.build({**plan, "stop": "accuracy_met"}, run_record.FINAL)
    assert record["header"]["stop"]["observed"].startswith("2 rounds ran; ")
    assert [one["what"] for one in record["next_actions"]] == [
        MORE_ROUNDS,
        "measure the other targets where the model will run, or let KHAI make small copies of it",
    ]


def test_a_record_from_before_there_were_small_copies_can_still_be_shown():
    test = {"status": "scored", "metric": "retrieval_map", "winner": 0.6, "baseline": 0.5}
    record = run_record.build(_searched(*TRIALS, test=test), run_record.FINAL)
    older = json.loads(json.dumps(record))
    older["schema"] = "khai.run-record.v0.12"
    del older["final"]["checkpoints"]["made_from"], older["final"]["test"]["original"]
    for one in older["iterations"].values():
        del one["copy"]
    run_record.check(older)
    assert run_record.render(older) == run_record.render(record)
    assert run_record.copies(older) == []


# ---- the steps of the site's own skills --------------------------------------------------------------------
def _added(*results, **changes):
    """A step of the site's own that has given these ``results``: the gear, the round, and what it gave."""
    step = {
        "uses": "label-check",
        "purpose": "Check the captions\nof the mined rows",
        "settings": {"min_score": 0.25, "words": "${plan.model}"},
        "type": "docker",
        "gpus": 1,
    }
    given = [{"gear": gear, "round": round, "gave": gave} for gear, round, gave in results]
    return {**step, **changes, "results": given}


def test_the_report_shows_what_each_step_of_the_site_gave():
    counts = {"rows": 3, "share": 0.33333, "names": ["é", "b"]}
    first = {"selection": {"rows": 2}, "report": counts, "note": "two\nlines", "seen": True}
    step = _added(("data", 1, first), ("data", 2, {"note": "none"}), ("data", None, {}))
    plan = {**_plan([]), "extra_steps": [step, _added(uses="advice", settings={})]}
    rounds = [_of_workflow(_round(number, [], 0.60, 0.62)) for number in (1, 2)]
    plan["attempts"] = [_gear(1, "data", rounds, "max_rounds", 0.62)]
    record = run_record.build(plan, run_record.FINAL)

    assert [one["uses"] for one in record["extra_steps"]] == ["label-check", "advice"]
    assert record["extra_steps"][0]["settings"] == step["settings"]
    assert record["extra_steps"][0]["results"] == [
        {"gear": "data", "round": "r1", "gave": first},
        {"gear": "data", "round": "r2", "gave": {"note": "none"}},
        {"gear": "data", "round": None, "gave": {}},
    ]
    assert "extra_steps" in record["vocabulary"]
    lines = run_record.render(record).splitlines()
    at = lines.index("## Steps that this site has added")
    assert lines[at + 2 : at + 8] == [
        "- label-check (min_score 0.25): Check the captions of the mined rows",
        '  - r1: selection: rows 2; report: rows 3, share 0.333, names ["é", "b"]; note: two lines;'
        " seen: true",
        "  - r2: note: none",
        "  - data: done",
        "- advice: Check the captions of the mined rows",
        "  - it has no result",
    ]


def test_the_rounds_of_such_a_step_have_the_names_of_the_report():
    step = _added(("data", 2, {"note": "a"}), ("data-2", 1, {"note": "b"}))
    plan = _searched(*TRIALS, extra_steps=[step])
    plan["attempts"].append(_gear(3, "data-2", [_of_workflow(_round(1, [], 0.7, 0.71))], "max_rounds", 0.71))
    record = run_record.build(plan, run_record.FINAL)
    named = [one["round"] for one in record["extra_steps"][0]["results"]]
    assert named == ["data.r2", "data-2.r1"]
    assert set(named) <= set(record["iterations"])


def test_the_record_says_whom_such_a_step_can_ask():
    asks = _added(uses="ask", type="agent", servers=["image_checker", "vision_model"])
    looks, advises = _added(uses="look", servers=["vision_model"]), _added(uses="advice", type="agent")
    plan = {**_plan([]), "extra_steps": [_added(), looks, advises, asks]}
    record = run_record.build(plan, run_record.FINAL)
    program, agent = run_record.SENT_BY_PROGRAM, run_record.SENT_BY_AGENT
    sent = [(one["method"], one["sends"]) for one in record["constraints"]["data_sent_off_site"]]
    assert sent[1:] == [  # the first is KHAI's own gap analysis
        ("look", program.format("vision_model")),
        ("advice", agent),
        ("ask", agent),
        ("ask", program.format("image_checker and vision_model")),
    ]


def test_a_record_without_such_steps_has_no_section_for_them():
    record = run_record.build(_plan([_round(1, [], 0.60, 0.62)]), run_record.FINAL)
    assert record["extra_steps"] == []
    text = run_record.render(record)
    assert "this site has added" not in text
    older = json.loads(json.dumps(record))
    older["header"]["schema_version"] = "khai.run-record.v0.15"
    del older["extra_steps"]
    run_record.check(older)
    assert run_record.render(older) == text


def test_the_test_set_says_what_the_copy_has_lost():
    test = {"status": "scored", "metric": "retrieval_map", "winner": 0.6, "baseline": 0.5, "original": 0.61}
    record = run_record.build(_with_copies(FP16, INT8, test=test), run_record.FINAL)
    assert record["final"]["test"]["original"] == 0.61
    assert record["header"]["test_set"].endswith("; the model that this small copy was made from has 0.610")

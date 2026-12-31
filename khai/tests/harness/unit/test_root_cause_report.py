# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The root-cause report of one iteration, printed from the gap analysis's root-cause ledger."""

import json

import pytest

from khai.harness.cv.report import root_causes as report


def _attempt(round_number, rate):
    return {"round": round_number, "model_error_rate": rate}


def _cause(name, attempts, status="open", suggestion=None):
    return {"name": name, "attempts": attempts, "status": status, "suggestion": suggestion}


def _ledger(causes, latest=3, pool_used=None):
    return {
        "schema_version": report.SCHEMA_VERSION,
        "latest_round": latest,
        "summary": {"found": len(causes)},
        "rounds": [{"round": latest, "pool_used": pool_used}],
        "causes": causes,
    }


LEDGER = _ledger(
    {
        "RC-01": _cause(
            "shoe color=grey",
            [_attempt(1, 0.116), _attempt(2, 0.05), _attempt(3, 0.05)],
            suggestion={"action": "mine", "reason": "The rate fell by more than half.", "source": "vlm"},
        ),
        "RC-02": _cause(
            "top outer type=shirt",
            [_attempt(1, 0.04), _attempt(3, 0.04)],
            suggestion={"action": "generate", "reason": "Flat | no gain.", "source": "vlm"},
        ),
        "RC-03": _cause("accessory=red bag", [_attempt(1, 0.056)], status="fixed"),
        "RC-04": _cause("bottom type=dress", [_attempt(3, 0.03)], suggestion=None),
    },
    pool_used=0.45,
)


def test_the_report_has_one_row_per_root_cause_with_its_rate_in_every_round_and_its_next_round():
    text = report.render(LEDGER)

    assert text.startswith("# Root-cause report, round 3\n")
    assert "4 root causes: 1 fixed, 1 mine, 1 sdg, 1 without a suggestion." in text
    head = "| ID | Failure group | R1 (baseline) | R2 | R3 | Change vs baseline "
    assert f"{head}| Next round | Why (VLM) |" in text
    rows = [line for line in text.splitlines() if line.startswith("| RC-")]
    assert [row.split(" | ")[0] for row in rows] == ["| RC-01", "| RC-02", "| RC-03", "| RC-04"]
    assert "| RC-01 | shoe color=grey | 11.6% | 5.0% | 5.0% | -57% | mine | The rate fell by more than half. |" in text
    flat = "| RC-02 | top outer type=shirt | 4.0% | – | 4.0% | +0% | sdg | Flat \\| no gain. |"
    assert flat in text  # a round without the group is a dash; a pipe in the reason is escaped


def test_a_cause_seen_once_has_no_change_and_a_late_one_starts_in_its_first_round():
    text = report.render(LEDGER)

    assert "| RC-03 | accessory=red bag | 5.6% | – | gone | – | fixed | No longer found. |" in text
    assert "| RC-04 | bottom type=dress | – | – | 3.0% | – | none |  |" in text


def test_a_cause_proved_gone_in_the_latest_round_says_gone_there():
    gone = _cause("accessory=red bag", [_attempt(1, 0.05), _attempt(2, 0.04)], status="fixed")
    text = report.render(_ledger({"RC-01": gone}))

    assert "| 5.0% | 4.0% | gone | -20% | fixed |" in text


def test_the_rates_of_a_group_fall_round_by_round_in_one_row():
    moving = _cause("shoe color=black", [_attempt(1, 0.10), _attempt(2, 0.04), _attempt(3, 0.03)])
    text = report.render(_ledger({"RC-01": moving}))

    assert "| 10.0% | 4.0% | 3.0% | -70% |" in text


def test_the_first_round_has_one_column():
    text = report.render(_ledger({"RC-01": _cause("shoe color=black", [_attempt(1, 0.1)])}, latest=1))

    assert "| ID | Failure group | R1 (baseline) | Change vs baseline |" in text
    assert "| RC-01 | shoe color=black | 10.0% | – | none |" in text


def test_a_fixed_cause_says_what_proved_it_gone_and_an_unlisted_open_one_why_it_is_not_fixed():
    gone = _cause("accessory=red bag", [_attempt(1, 0.05), _attempt(2, 0.04)], status="fixed")
    gone["checked_in_latest"] = {"decided": 12, "confirmed": 1}
    stale = _cause("accessory=blue backpack", [_attempt(1, 0.17), _attempt(2, 0.086)],
                   suggestion={"action": "generate", "reason": "Stalled.", "source": "vlm"})
    stale["checked_in_latest"] = {"decided": 2, "confirmed": 2}
    unchecked = _cause("accessory=green bag", [_attempt(1, 0.11)],
                       suggestion={"action": "mine", "reason": "r", "source": "vlm"})
    text = report.render(_ledger({"RC-01": gone, "RC-02": stale, "RC-03": unchecked}, latest=3))

    assert "| 5.0% | 4.0% | gone | -20% | fixed | Gone: 1 of 12 checked claims are model errors. |" in text
    assert ("| 17.0% | 8.6% | – | -49% | sdg | Not in the list, not proved gone "
            "(2 of 2 checked claims are model errors). Stalled. |") in text
    assert "| 11.0% | – | – | – | mine | Not in the list, not proved gone (not checked). r |" in text


def test_the_pool_share_is_named_when_the_ledger_has_it():
    assert "Mining pool used: 45%." in report.render(LEDGER)
    assert "Mining pool used" not in report.render(_ledger({}, pool_used=None))


def test_a_ledger_from_before_the_pool_share_was_kept_still_prints():
    ledger = _ledger({})
    del ledger["rounds"][0]["pool_used"]

    assert "Mining pool used" not in report.render(ledger)


def test_a_ledger_of_another_schema_is_refused():
    ledger = {**LEDGER, "schema_version": "khai.root-cause-ledger.v2"}

    with pytest.raises(ValueError, match="schema"):
        report.render(ledger)


def test_each_round_has_its_own_report_file_and_nothing_is_left_half_written(tmp_path):
    first = report.write(_ledger({}, latest=1), tmp_path)
    second = report.write(LEDGER, tmp_path)

    assert (first.name, second.name) == ("root_cause_report_round_01.md", "root_cause_report_round_03.md")
    assert first.read_text().startswith("# Root-cause report, round 1")
    assert second.read_text() == report.render(LEDGER)
    assert not list(tmp_path.glob("*.tmp"))


def test_the_ledger_file_is_read_as_json(tmp_path):
    path = tmp_path / "root_cause_ledger.json"
    path.write_text(json.dumps(LEDGER))

    assert report.read(path) == LEDGER


def test_a_cause_fixed_by_its_fall_shows_its_rate_not_gone_and_says_how_far_it_fell():
    cause = _cause("shoe color=black", [_attempt(1, 0.126), _attempt(2, 0.015)], status="fixed")
    cause["fixed_by"] = "reduction"
    text = report.render(_ledger({"RC-01": cause}, latest=2))

    assert "| 12.6% | 1.5% | -88% | fixed | Fixed: model-error rate down 88% since the baseline. |" in text


def test_a_cause_for_review_shows_its_rate_of_all_failures_and_is_never_mined_or_called_fixed():
    review = _cause(
        "Suspected label error",
        [{"round": 1, "model_error_rate": 0.0, "violation_rate": 0.097}, {"round": 2, "model_error_rate": 0.0, "violation_rate": 0.074}],
        status="review",
        suggestion={"action": "review_labels", "reason": "Looks like label errors.", "source": "gap_skill"},
    )
    mine = _cause("Garment colour", [_attempt(1, 0.1), _attempt(2, 0.05)], suggestion={"action": "mine", "reason": "r", "source": "vlm"})
    text = report.render(_ledger({"RC-01": mine, "RC-02": review}, latest=2))

    assert "2 root causes: 0 fixed, 1 mine, 0 sdg, 1 to review." in text
    assert "| RC-02 | Suspected label error | 9.7% | 7.4% | -24% | review labels | Rate of all failures of this type" in text
    assert "Looks like label errors." in text
    assert "never called fixed" in text


def _round(number, failed, groups, suggestions, pool_used=None):
    """A round of the ledger: its failing tuning queries of 100, its weak groups and the router's suggestions."""
    return {
        "round": number,
        "failed_queries": failed,
        "queries": 100,
        "pool_used": pool_used,
        "groups": dict.fromkeys(groups, {}),
        "suggestions": {name: {"action": action, "source": source} for name, action, source in suggestions},
    }


def _standing_ledger():
    """Round 1 sends all to mine while little of the pool is used; by round 3 one cause is fixed, one still
    improves, one has plateaued, one is no longer listed, and one is for a person."""
    mine = {"action": "mine", "reason": "Still falling.", "source": "vlm"}
    generate = {"action": "generate", "reason": "Flat since round 2.", "source": "vlm"}
    fixed = _cause("shoe color=black", [_attempt(1, 0.126), _attempt(3, 0.015)], status="fixed")
    fixed["fixed_by"] = "reduction"
    review = _cause(
        "Suspected label error",
        [{"round": 1, "model_error_rate": 0.0, "violation_rate": 0.097},
         {"round": 3, "model_error_rate": 0.0, "violation_rate": 0.074}],
        status="review",
        suggestion={"action": "review_labels", "reason": "Label errors.", "source": "gap_skill"},
    )
    causes = {
        "RC-01": fixed,
        "RC-02": _cause("bottom color=grey", [_attempt(1, 0.30), _attempt(2, 0.25), _attempt(3, 0.20)],
                        suggestion=mine),
        "RC-03": _cause("viewpoint=front view", [_attempt(1, 0.35), _attempt(2, 0.25), _attempt(3, 0.24)],
                        suggestion=generate),
        "RC-04": _cause("shoe color=red", [_attempt(1, 0.31)], suggestion=mine),
        "RC-05": review,
    }
    for cause in causes.values():
        cause["attempts"][-1]["vlm_decided"] = 10
    below = "pool_below_threshold"
    rounds = [
        _round(1, 50, ["a", "b", "c", "d", "e"], [(n, "mine", below) for n in "abcd"], pool_used=0.1),
        _round(2, 40, ["a", "b", "c"], [("a", "mine", "vlm"), ("b", "generate", "vlm")], pool_used=0.5),
        _round(3, 30, ["a", "b", "c"], [("a", "mine", "vlm"), ("b", "generate", "vlm")], pool_used=0.6),
    ]
    return {**_ledger(causes, latest=3), "rounds": rounds}


def test_where_the_root_causes_stand_is_told_in_groups_with_the_rate_of_each_from_first_to_last():
    standing = report.standing(_standing_ledger())
    groups = standing["groups"]

    assert [one["group"] for one in groups["fixed"]] == ["shoe color=black"]
    assert [one["group"] for one in groups["mine"]] == ["bottom color=grey"]
    assert [one["group"] for one in groups["sdg"]] == ["viewpoint=front view"]
    assert [one["group"] for one in groups["unseen"]] == ["shoe color=red"]  # open, not in round 3's list
    assert [one["group"] for one in groups["review"]] == ["Suspected label error"]
    assert groups["review"][0]["last"] == 0.074  # all its failures: it has no model errors
    assert groups["sdg"][0]["change"] == pytest.approx((0.24 - 0.35) / 0.35)
    assert standing["baseline"] == {"round": 1, "found": 5, "actions": {"mine": 4}, "below_pool": True}
    assert standing["rounds"][1] == {
        "round": 2, "failed": 40, "queries": 100, "pool_used": 0.5, "weak": 3,
        "actions": {"mine": 1, "generate": 1},
    }
    assert standing["checked"] == 40  # the claims decided in round 3: of the four causes it has


def test_the_analysis_has_the_baseline_each_group_with_its_rates_the_largest_left_takeaway_and_caveats():
    lines = report.analysis_lines(report.standing(_standing_ledger()), "Most of the gain comes in r1.")

    assert lines[0] == (
        "The router tracks 5 root causes (RCs). Round 1 sets the baseline: 50 of 100 tuning queries fail "
        "(50.0%); it finds 5 RCs and routes 4 to *mine*, because too little of the data pool was mined for "
        "generating to be worth it."
    )
    assert "By round 3, 30 of 100 tuning queries fail (30.0%):" in lines
    bullets = [line for line in lines if line.startswith("- ")]
    assert bullets == [
        "- **1 RC is fixed** (their rate fell far enough, or they are proved gone): shoe color=black "
        "(12.6% → 1.5%, −88%).",
        "- **1 RC is still improving with mining:** bottom color=grey (30.0% → 20.0%, −33%). The router "
        "keeps it on *mine*.",
        "- **1 RC has plateaued and is routed to generate (SDG):** viewpoint=front view (35.0% → 24.0%, "
        "−31%). Their rates stopped moving, so mining more data is not helping.",
        "- **1 RC is no longer among the weak groups**, not proved gone: shoe color=red (31.0%, round 1 "
        "only).",
        "- **1 RC is marked for review:** Suspected label error (9.7% → 7.4%, −24%). Their rates count "
        "all failures of that type, not model errors, so they are never called fixed.",
        # the largest one still listed, not the one last seen in round 1
        '- **The largest remaining item is RC-03, "viewpoint=front view"** (35.0% → 24.0%, −31%).',
    ]
    assert (
        "**Takeaway:** Most of the gain comes in r1. The next effort should go to generating data for "
        "viewpoint=front view, mining for the 1 that still improve, a label review for RC-05 and checking "
        "that the 1 no longer listed are gone."
    ) in lines
    assert lines[-1].startswith("**Caveats:** the numbers are estimates from the 40 claims the VLM decided")
    assert "`min_reduction`" in lines[-1]


def test_a_long_group_is_named_in_part_and_the_rest_left_to_the_table():
    standing = report.standing(_standing_ledger())
    standing["groups"]["mine"] = standing["groups"]["mine"] * 7
    [mine] = [line for line in report.analysis_lines(standing) if "still improving" in line]

    assert mine.count("bottom color=grey") == 5 and "and 2 more (see the table)." in mine


def test_the_report_of_a_round_has_its_table_then_its_analysis():
    text = report.render(_standing_ledger())

    # the count goes by the next round: the cause no longer listed is still mined for
    assert text.startswith("# Root-cause report, round 3\n\n5 root causes: 1 fixed, 2 mine, 1 sdg")
    assert "darker = higher." in text and "R1 is the baseline" in text
    parts = ("| ID | Failure group |", "## Root cause analysis", "**Caveats:**")
    where = [text.index(part) for part in parts]
    assert where == sorted(where)


def test_a_ledger_whose_rounds_do_not_count_their_queries_still_has_an_analysis():
    text = "\n".join(report.analysis_lines(report.standing(LEDGER)))

    assert "its failing queries are not known" in text and "**Takeaway:**" in text

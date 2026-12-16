# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The root-cause report of one iteration, printed from the gap analysis's root-cause ledger."""

import json

import pytest

from khai.harness.cv.loop import root_cause_report as report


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
    assert "| ID | Failure group | R1 | R2 | R3 | Change vs baseline | Next round | Why (VLM) |" in text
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

    assert "| ID | Failure group | R1 | Change vs baseline |" in text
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

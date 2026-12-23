# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``harness.cv.loop.evidence``: a round's failure groups bound to a verified file."""

import hashlib
import json

import pytest

from khai.core.errors import ValidationError
from khai.harness.cv.loop import evidence, run_record
from tests.harness.unit.test_run_record import _group, _plan, _round


def _failure(label, failing, of=100, examples=("q1", "q2", "q3"), kind="attribute.violation"):
    return {
        "id": f"failure_{label}",
        "group": label,
        "kind": kind,
        "failing": failing,
        "of": of,
        "examples": list(examples),
        "group_map": {"before": 0.1, "after": 0.3, "of": of},
    }


def _outcome(rounds):
    return {"signals": {"rounds": rounds}, "targets": {"retrieval_map": 0.9}}


def _round_record(failures, analyzed=100):
    return {
        "iteration": 1,
        "root_causes": {
            "failures": failures,
            "failed_queries": 60,
            "analyzed_queries": analyzed,
            "grouped_queries": 50,
        },
        "effect": {"kept": True},
    }


def test_summarize_causes_orders_by_failing_then_group_and_counts_kinds():
    failures = [
        _failure("b", 10, kind="retrieval.miss"),
        _failure("a", 30),
        _failure("c", 30),
        _failure("d", 30, kind="retrieval.miss"),
    ]

    summary = evidence.summarize_causes(failures, 2)

    assert [row["ref"] for row in summary["top_failures"]] == ["F01", "F02"]
    assert [row["group"] for row in summary["top_failures"]] == ["a", "c"]
    row = summary["top_failures"][0]
    assert (row["kind"], row["failing"], row["of"]) == ("attribute.violation", 30, 100)
    assert row["group_map"] == {"before": 0.1, "after": 0.3, "of": 100}
    assert row["examples"] == ["q1", "q2"]  # the group's sha id stays out; examples capped at two
    assert "id" not in row
    assert summary["failure_count"] == 4
    assert summary["failures_by_kind"] == {"attribute.violation": 2, "retrieval.miss": 2}


def test_bound_outcome_writes_the_full_list_and_replaces_it_with_the_summary(tmp_path):
    failures = [_failure("a", 30), _failure("b", 10)]
    outcome = _outcome([_round_record(failures), {"iteration": 2, "decisions": []}])

    bounded = evidence.bound_outcome(outcome, tmp_path, attempt=1, gear="data", top=15)

    causes = bounded["signals"]["rounds"][0]["root_causes"]
    assert "failures" not in causes
    assert [row["group"] for row in causes["top_failures"]] == ["a", "b"]
    assert causes["failure_count"] == 2
    assert causes["analyzed_queries"] == 100  # the other root_causes keys stay
    ref = causes["failures_ref"]
    assert ref["schema"] == evidence.FAILURES_SCHEMA
    written = json.loads((tmp_path / "evidence/a1-data-r1-failures.json").read_text())
    assert written == failures  # sort_keys JSON, complete
    assert ref["uri"] == str(tmp_path / "evidence/a1-data-r1-failures.json")
    assert ref["sha256"] == hashlib.sha256(
        (tmp_path / "evidence/a1-data-r1-failures.json").read_bytes()
    ).hexdigest()
    assert bounded["signals"]["rounds"][1] == {"iteration": 2, "decisions": []}
    assert bounded["targets"] == {"retrieval_map": 0.9}


def test_bound_outcome_leaves_an_outcome_without_rounds_untouched(tmp_path):
    outcome = {"signals": {"heartbeat": "gone"}, "targets": {}}

    bounded = evidence.bound_outcome(outcome, tmp_path, attempt=1, gear="model", top=15)

    assert bounded == outcome and not (tmp_path / "evidence").exists()


def test_round_failures_reads_the_verified_file(tmp_path):
    failures = [_failure("a", 30)]
    bounded = evidence.bound_outcome(
        _outcome([_round_record(failures)]), tmp_path, attempt=2, gear="model", top=15
    )

    assert evidence.round_failures(bounded["signals"]["rounds"][0], tmp_path) == failures


def test_round_failures_falls_back_to_an_old_outcome_s_inline_list(tmp_path):
    record = _round_record([_failure("a", 30)])

    assert evidence.round_failures(record, tmp_path) == [_failure("a", 30)]


def test_round_failures_refuses_a_tampered_file(tmp_path):
    bounded = evidence.bound_outcome(
        _outcome([_round_record([_failure("a", 30)])]), tmp_path, attempt=1, gear="data", top=15
    )
    record = bounded["signals"]["rounds"][0]
    (tmp_path / "evidence/a1-data-r1-failures.json").write_text("[]")

    with pytest.raises(ValidationError) as error:
        evidence.round_failures(record, tmp_path)
    assert error.value.code == "evidence_corrupt"


def test_outcome_view_summarizes_an_old_outcome_s_inline_failures():
    failures = [_failure("a", 30)] * 30
    outcome = _outcome([_round_record(failures)])

    view = evidence.outcome_view(outcome, 15)

    causes = view["signals"]["rounds"][0]["root_causes"]
    assert "failures" not in causes and causes["failure_count"] == 30
    assert len(causes["top_failures"]) == 15
    assert causes["analyzed_queries"] == 100  # untouched


def test_outcome_view_passes_a_bounded_or_missing_outcome_through(tmp_path):
    bounded = evidence.bound_outcome(
        _outcome([_round_record([_failure("a", 30)])]), tmp_path, attempt=1, gear="data", top=15
    )

    assert evidence.outcome_view(bounded, 15) == bounded
    assert evidence.outcome_view(None, 15) is None
    assert evidence.outcome_view({"signals": {}}, 15) == {"signals": {}}


def _plan_with_bounded_round(tmp_path):
    record = _round(
        1,
        [_group("failure_shirt", "top outer type=shirt", 20, 0.1, 0.3),
         _group("failure_grey", "bottom color=grey", 10, 0.2, 0.22)],
        0.60,
        0.62,
    )
    bounded = evidence.bound_outcome(
        _outcome([record]), tmp_path, attempt=1, gear="data", top=15
    )
    return _plan(bounded["signals"]["rounds"])


def test_the_run_record_still_lists_every_cause_of_a_bounded_round(tmp_path):
    record = run_record.build(
        _plan_with_bounded_round(tmp_path), run_record.FINAL, tmp_path
    )

    names = {cause["name"] for cause in record["root_causes"].values()}
    assert names == {"top outer type=shirt", "bottom color=grey"}

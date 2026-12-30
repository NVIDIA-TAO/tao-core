# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""QA edge cases: khai knowledge evaluate / requests / stale."""

import io
import json

import pytest
from test_knowledge import QUESTIONS, _knowledge_command, _questions

from khai.apps.cli.main import main

BUILD = ("build", "--generated", "--collection", "khai-gpu", "--snapshot", "g1", "--approved-by", "gen")


def _evaluate(tmp_path, *extra, collections="khai-gpu", rows=QUESTIONS):
    questions = _questions(tmp_path, rows)
    return _knowledge_command(tmp_path, collections, "evaluate", "--questions", str(questions), *extra)


@pytest.fixture
def staged(tmp_path):
    code, _, error = _knowledge_command(tmp_path, "khai-gpu", *BUILD)
    assert code == 0, error
    return tmp_path


def test_evaluate_with_no_question_on_a_configured_collection_is_refused(tmp_path):
    rows = [row for row in QUESTIONS if row["id"] == "other"]
    code, result, error = _evaluate(tmp_path, rows=rows)
    assert code != 0 and "No question" in error and result is None


def test_evaluate_snapshot_without_collection_is_refused(tmp_path):
    code, _, error = _evaluate(tmp_path, "--snapshot", "g1")
    assert code != 0 and "--collection" in error


@pytest.mark.parametrize("floor", ["1.0000001", "-0.1", "nan"])
def test_evaluate_refuses_floors_outside_zero_one(staged, floor):
    code, _, error = _evaluate(
        staged, "--collection", "khai-gpu", "--snapshot", "g1", "--staged", "--min-recall", floor
    )
    assert code != 0 and "floor" in error.lower()


@pytest.mark.parametrize("limit", ["0", "101"])
def test_evaluate_refuses_k_outside_1_100(staged, limit):
    code, _, error = _evaluate(staged, "--limit", limit)
    assert code != 0 and "--limit" in error


def test_evaluate_accepts_the_floor_boundaries(staged):
    code, result, error = _evaluate(
        staged,
        "--collection",
        "khai-gpu",
        "--snapshot",
        "g1",
        "--staged",
        "--min-recall",
        "0",
        "--min-no-answer",
        "1",
        "--limit",
        "100",
    )
    assert result is not None, error
    assert result["floors"] == {"recall_at_k": 0.0, "no_answer_accuracy": 1.0}
    assert code == (0 if result["passed"] else 1)


def test_evaluate_refuses_a_similarity_floor_that_is_not_a_cosine(staged):
    code, _, error = _evaluate(
        staged, "--collection", "khai-gpu", "--snapshot", "g1", "--staged", "--min-similarity", "2"
    )
    assert code != 0 and error


def test_evaluate_with_a_floor_of_one_finds_identical_vectors(staged):
    # the apps fixture embeds every text to (1, 0, 0): cosine 1 everywhere
    code, result, error = _evaluate(
        staged, "--collection", "khai-gpu", "--snapshot", "g1", "--staged", "--min-similarity", "1"
    )
    assert result is not None, error
    assert result["case_count"] == 2


@pytest.mark.parametrize("limit", ["0", "1001"])
def test_requests_limit_out_of_bounds_is_a_clean_error(tmp_path, limit):
    code, _, error = _knowledge_command(tmp_path, "cv-docs", "requests", "--limit", limit)
    assert code == 1 and "invalid_request_limit" in error


def test_requests_limit_at_the_bounds(tmp_path):
    for limit in ("1", "1000"):
        code, result, error = _knowledge_command(tmp_path, "cv-docs", "requests", "--limit", limit)
        assert code == 0, error
        assert result == {"requests": []}


def _local(*args):
    out, err = io.StringIO(), io.StringIO()
    code = main(["knowledge", *args], environment={"KHAI_ENV_FILE": "/absent.env"}, stdout=out, stderr=err)
    return code, json.loads(out.getvalue()) if out.getvalue() else None, err.getvalue()


@pytest.mark.parametrize("command", ["refresh", "build"])
def test_shipped_cards_take_no_site_file(tmp_path, command):
    """Cards hold what the release ships: no command takes a site file."""
    with pytest.raises(SystemExit) as raised:
        _local(command, "--out", str(tmp_path / "cards"), "--site", str(tmp_path / "site.json"))
    assert raised.value.code == 2


def test_stale_with_a_negative_window_or_bad_date_is_refused():
    assert _local("stale", "--days", "-1")[0] == 1
    assert _local("stale", "--as-of", "12/09/2026")[0] == 1
    for days in ("1000000", "99999999999"):  # QA2: a raw OverflowError traceback before
        code, _, error = _local("stale", "--days", days)
        assert code == 1 and "invalid_staleness" in error and "Traceback" not in error

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from khai_eval.record import append_line, read_lines, sha256, summary, write_json


def row(grade, s=None, gain=None, infra=False, gpu=None, tokens=None, provisional=False):
    return {"task": "pas", "khai": "v0.1", "variant": "full", "grade": grade, "s": s, "gain": gain,
            "provisional": provisional, "infra_invalid": infra, "cost": {"gpu_hours": gpu, "tokens": tokens}}


def cells(rows):
    return [cell.strip() for cell in summary(rows).splitlines()[2].strip("|").split("|")]


def test_spoiled_and_unscored_trials_are_counted_but_not_averaged():
    found = cells([row("T", 1.0, 0.2, gpu=10, tokens=100), row("W", 0.5, 0.1, gpu=20, tokens=300),
                   row(None, infra=True, gpu=99), row(None, gpu=99)])
    assert found == ["pas", "v0.1", "full", "2", "0 / 1 / 1", "0.750 ± 0.354", "0.150 ± 0.071",
                     "15.00 ± 7.07", "200 ± 141", "1", "1"]


def test_a_missing_number_is_shown_as_not_measured():
    assert cells([row("F")])[5:9] == ["-"] * 4
    assert cells([row("W", gain=0.1), row("F")])[6] == "0.100 (n=1)"


def test_provisional_grades_are_said_to_be():
    assert "provisional" in summary([row("W", provisional=True)])
    assert "provisional" not in summary([row("W")])


def test_files_round_trip(tmp_path):
    results = tmp_path / "new" / "results.jsonl"
    append_line(results, {"note": "tiếng Việt"})
    append_line(results, {"n": 2})
    assert read_lines(results) == [{"note": "tiếng Việt"}, {"n": 2}]
    write_json(tmp_path / "a.json", {"n": 1})
    assert [path.name for path in tmp_path.glob("a.json*")] == ["a.json"]
    assert sha256(tmp_path / "a.json") == sha256(tmp_path / "a.json")

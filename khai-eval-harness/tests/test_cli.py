# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import pytest

from khai_eval.cli import main
from khai_eval.record import RESULTS, append_line

ROOT = Path(__file__).parents[1]
PAS = str(ROOT / "tasks" / "pas-retrieval-01.yaml")


@pytest.fixture(autouse=True)
def locations(monkeypatch, tmp_path):
    for name in ("EVAL_PAS_DATA", "EVAL_PAS_HIDDEN", "EVAL_KHAI_CHECKOUT", "EVAL_KHAI_ENV_FILE",
                 "EVAL_HARNESS"):
        monkeypatch.setenv(name, str(tmp_path))


def test_the_files_in_the_repo_are_valid(capsys):
    tasks = [part for path in sorted((ROOT / "tasks").glob("*.yaml")) for part in ("--task", str(path))]
    assert main(["check", *tasks, "--run", str(ROOT / "runs" / "v0.1.yaml")]) == 0
    printed = capsys.readouterr().out
    assert printed.count(": ok") == 3
    assert "anchors.start is not measured" in printed


def test_a_location_that_is_not_set_is_named(monkeypatch, capsys):
    monkeypatch.delenv("EVAL_PAS_HIDDEN")
    assert main(["check", "--task", PAS]) == 2
    assert "EVAL_PAS_HIDDEN is not set" in capsys.readouterr().err


def test_score_reads_finished_predictions(tmp_path, capsys):
    rows = [{"sample_id": "g", "role": "gallery"}, {"sample_id": "q", "role": "query"}]
    shared = {"dataset": "A", "query_type": "easy", "caption": "c", "image_attr_values": [1], "text_attr_values": [1]}
    (tmp_path / "annotations.jsonl").write_text("".join(json.dumps({**shared, **row}) + "\n" for row in rows))
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text("".join(json.dumps({"sample_id": n, "embedding": [1, 0]}) + "\n" for n in "gq"))
    assert main(["score", "--task", PAS, "--predictions", str(predictions)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert (printed["grade"], printed["metrics"]["retrieval_map"], printed["s"]) == ("T", 1.0, None)


def test_score_of_a_checkpoint_needs_a_run_file(capsys, tmp_path):
    assert main(["score", "--task", PAS, "--checkpoint", str(tmp_path)]) == 2
    assert "--run" in capsys.readouterr().err


def test_summary_prints_the_table(tmp_path, capsys):
    append_line(tmp_path / RESULTS, {"task": "pas", "khai": "v0.1", "variant": "full", "grade": "T", "s": 1.0,
                                     "gain": 0.2, "provisional": False, "infra_invalid": False,
                                     "cost": {"gpu_hours": 3, "tokens": 5}})
    assert main(["summary", str(tmp_path)]) == 0
    assert "0 / 0 / 1" in capsys.readouterr().out
    assert main(["summary", str(tmp_path / "none")]) == 2

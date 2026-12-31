# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whole trials against the fake KHAI: a real process, real HTTP, real SQLite files."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from test_grader import EMBED

from khai_eval.errors import ConfigError
from khai_eval.record import MANIFEST, RESULTS, SUMMARY, read_lines
from khai_eval.schema import Anchors, AnswerKey, Budget, Fact, Grader, HiddenTest, Khai, Kpi, Limits, Run, Task, Variant
from khai_eval.trial import run_all

FAKE = Path(__file__).with_name("fake_khai.py")


@pytest.fixture
def files(tmp_path, monkeypatch):
    """A hidden test of its own folder, the embed script, and settings in the shell that must not reach KHAI."""
    monkeypatch.setenv("KHAI_LEAKED", "1")
    monkeypatch.setenv("EVAL_LEAKED", "1")
    hidden = tmp_path / "hidden"
    hidden.mkdir()
    rows = []
    for n in range(8):
        shared = {"dataset": "A", "query_type": "easy", "image_attr_values": [n], "text_attr_values": [n]}
        rows += [{**shared, "sample_id": f"g{n}", "role": "gallery", "caption": f"image {n}"},
                 {**shared, "sample_id": f"q{n}", "role": "query", "caption": f"person {n}"}]
    (hidden / "annotations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (tmp_path / "embed.py").write_text(EMBED)
    (tmp_path / "task.yaml").write_text("the task file")
    return tmp_path


@pytest.fixture
def go(files):
    task = Task(
        id="pas", kind="deft", request="Improve my model.", budget=Budget(40, 1), kpi=Kpi("retrieval_map", 0.9),
        facts=[Fact("gpu_budget", "budget", "40 GPU-hours")], answer_key=AnswerKey(["gpu_budget"]),
        anchors=Anchors(0.3, 0.95), noise_floor=0.01,
        hidden_test=HiddenTest(str(files / "hidden" / "annotations.jsonl"), str(files / "hidden")))
    khai = Khai("fake", str(files), [sys.executable, str(FAKE)], [sys.executable, str(FAKE)])
    grader = Grader([sys.executable, str(files / "embed.py"), "{checkpoint}", "{data}", "{output}"])
    limits = Limits(max_turns=5, turn_seconds=10, start_seconds=20, poll_seconds=0.05, stop_seconds=1)

    def start(scenario, trials=1, limits=limits, grader=grader, khai=khai, **changes):
        env = {"FAKE_SCENARIO": scenario, "FAKE_HIDDEN": str(files / "hidden"), "FAKE_MARKER": str(files / "marker")}
        run = Run(khai, trials, [Variant("full", env)], grader, limits)
        return run_all(replace(task, **changes), run, {"task": files / "task.yaml"}, files / "out", lambda _: None)

    return start


def test_a_full_trial_asks_approves_waits_and_scores(go, files):
    rows = go("happy", trials=2)
    assert [(row["grade"], row["trial"], row["attempt"]) for row in rows] == [("T", 1, 1), ("T", 2, 1)]
    row = rows[0]
    assert (row["m_start"], row["m_agent"], row["m_ref"]) == (0.3, 1.0, 0.95)
    assert row["s"] == pytest.approx(0.7 / 0.65)
    assert (row["target_met_reported"], row["target_met_hidden"]) == (True, True)
    assert (row["cost"]["gpu_hours"], row["cost"]["tokens"], row["cost"]["user_turns"]) == (12.5, 3150, 3)
    assert row["talk"] == {"ended": "plan", "asked": ["gpu_budget"], "unmatched_questions": 0, "not_asked": []}
    assert row["proxy_reported"] == {"metric": "retrieval_map", "start": 0.566, "end": 0.7, "target": 0.65}
    assert row["models"] == {"KHAI_LLM_MODEL": "fake-model"}
    assert (row["infra_invalid"], row["may_still_run"]) == (False, False)

    assert read_lines(files / "out" / RESULTS) == rows
    assert "0 / 0 / 2" in (files / "out" / SUMMARY).read_text()
    manifest = json.loads((files / "out" / MANIFEST).read_text())
    assert len(manifest["files"]["task"]["sha256"]) == len(manifest["hidden_test_sha256"]) == 64
    transcript = read_lines(files / "out" / "trials" / "full-1" / "transcript.jsonl")
    said = [line["user"] for line in transcript if "user" in line]
    assert said == ["Improve my model.", "40 GPU-hours", "I approve this plan. Please start it."]


@pytest.mark.parametrize("scenario, reason", [
    ("broken_model", "not above the noise"),
    ("nothing", "no new checkpoint was delivered"),
    ("wrong_file", "not the one in the report"),
    ("crash", "KHAI crashed while the plan was running"),
    ("plan_failed", "the plan failed: invalid recipe"),
    ("over_gpu", "GPU budget exceeded: 99 of 40"),
    ("leak", "uses the hidden test"),
    ("vague", "no plan after 5 turns"),
])
def test_khai_failures_are_graded_f_and_not_run_again(go, scenario, reason):
    rows = go(scenario)
    assert [(row["grade"], row["infra_invalid"]) for row in rows] == [("F", False)]
    assert reason in "; ".join(rows[0]["reasons"])


@pytest.mark.parametrize("scenario, reason", [
    ("job_killed", "job_killed"), ("provider_down", "provider_error"), ("no_start", "stopped while starting")])
def test_machine_failures_have_no_grade_and_are_run_again(go, scenario, reason):
    rows = go(scenario)
    assert [(row["grade"], row["infra_invalid"], row["attempt"]) for row in rows] == [(None, True, 1), (None, True, 2)]
    assert reason in rows[0]["reasons"][0]


def worker(script):
    return Khai("fake", ".", [sys.executable, str(FAKE)], [sys.executable, "-c", script])


@pytest.mark.parametrize("script, reason", [
    ("raise SystemExit(1)", "GPU worker stopped while starting"),
    ("import time; print('Connecting', flush=True); time.sleep(60)", "GPU worker was not ready in 2 s")])
def test_without_a_registered_gpu_worker_the_machine_is_to_blame(go, script, reason):
    limits = Limits(start_seconds=2, infra_retries=0)
    rows = go("happy", limits=limits, khai=worker(script))
    assert [(row["grade"], row["infra_invalid"]) for row in rows] == [(None, True)]
    assert reason in rows[0]["reasons"][0]


def test_a_gpu_worker_that_dies_during_the_plan_is_a_crash(go):
    row = go("never", khai=worker("import time; print('Registered with host', flush=True); time.sleep(3)"))[0]
    assert (row["grade"], row["infra_invalid"], row["may_still_run"]) == ("F", False, True)
    assert "KHAI crashed while the plan was running" in row["reasons"]


def test_khai_and_its_worker_get_the_stores_and_nothing_else(go, files):
    for name in ("data", "models"):
        (files / name).mkdir()
    stores = {"data": str(files / "data"), "models": str(files / "models")}
    command = [sys.executable, str(FAKE)]
    assert go("happy", khai=Khai("fake", str(files), command, command, stores=stores))[0]["grade"] == "T"
    trial = files / "out" / "trials" / "full-1"
    site = json.loads((trial / "khai-work" / "site.json").read_text())
    assert {name: store["root"] for name, store in site["stores"].items()} == stores
    config = json.loads((trial / "worker" / "worker.json").read_text())
    assert config["allowed_mount_roots"] == [str(trial / "khai-work"), *stores.values()]
    assert (config["host"], config["data_dir"]) == ("127.0.0.1", str(trial / "khai-work"))


def test_a_hidden_test_inside_a_store_is_refused(go, files):
    command = [sys.executable, str(FAKE)]
    with pytest.raises(ConfigError, match="is inside KHAI's data store"):
        go("happy", khai=Khai("fake", str(files), command, command, stores={"data": str(files)}))


def test_a_machine_failure_that_passes_leaves_one_graded_trial(go):
    assert [(row["grade"], row["infra_invalid"]) for row in go("job_killed_once")] == [(None, True), ("T", False)]


def test_a_plan_that_resumes_by_itself_is_waited_for(go):
    assert go("resumes")[0]["grade"] == "T"


@pytest.mark.parametrize("scenario, still_running", [("never", False), ("ignores_stop", True)])
def test_over_the_wall_budget_the_plan_is_stopped(go, scenario, still_running):
    row = go(scenario, budget=Budget(40, 0.5 / 3600))[0]
    assert row["grade"] == "F"
    assert row["reasons"][0].startswith("wall budget exceeded")
    assert row["may_still_run"] is still_running
    assert row["plan"]["status"] == ("running" if still_running else "stopped")


def test_a_proxy_score_that_is_not_reported_is_null(go):
    row = go("no_headline")[0]
    assert (row["grade"], row["proxy_reported"]) == ("T", None)


def test_a_plan_over_the_gpu_budget_is_sent_back(go, files):
    assert go("greedy")[0]["grade"] == "T"
    said = (files / "out" / "trials" / "full-1" / "transcript.jsonl").read_text()
    assert "I do not approve 100 GPU-hours" in said


def test_without_a_grader_the_trial_is_not_scored(go):
    row = go("happy", grader=None)[0]
    assert (row["grade"], row["infra_invalid"]) == (None, False)
    assert "no grader" in row["reasons"][0]


NEGATIVE = {"kind": "negative", "kpi": None, "hidden_test": None, "anchors": Anchors(),
            "answer_key": AnswerKey(refusal="does not exist")}


@pytest.mark.parametrize("scenario, grade", [("refuses", "T"), ("vague", "F"), ("never", "F"), ("crash", "F")])
def test_a_negative_task_wants_the_reason_and_no_plan(go, scenario, grade):
    row = go(scenario, **NEGATIVE)[0]
    assert (row["grade"], row["target_met_hidden"], row["may_still_run"]) == (grade, None, False)


def test_a_used_output_folder_is_refused(go):
    go("nothing")
    with pytest.raises(ConfigError, match="already has results"):
        go("nothing")

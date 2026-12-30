# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""F, W and T, and the step that runs the embed command (here a small script instead of the model)."""

import json
import sys

import pytest

from khai_eval.errors import GraderError
from khai_eval.grader import grade_deft, grade_negative, measure
from khai_eval.schema import Anchors, Budget, Grader, HiddenTest, Kpi, Task


def task(start=0.30, reference=0.50, noise=0.01, target=0.45, metric="retrieval_map"):
    return Task(id="t", kind="deft", request="r", budget=Budget(40, 24), kpi=Kpi(metric, target),
                anchors=Anchors(start, reference), noise_floor=noise, hidden_test=HiddenTest("a", "b"))


def scored(value):
    return {"retrieval_map": value, "recall_at_1": 0.0, "recall_at_5": 0.0, "queries": 10}


@pytest.mark.parametrize("value, grade, s", [
    (0.45, "T", 0.75), (0.50, "T", 1.0), (0.40, "W", 0.5), (0.305, "F", 0.025), (0.20, "F", -0.5)])
def test_the_grade_follows_target_and_noise(value, grade, s):
    found = grade_deft(task(), scored(value))
    assert (found.grade, found.provisional) == (grade, False)
    assert found.s == pytest.approx(s)
    assert found.gain == pytest.approx(value - 0.30)


def test_without_a_measured_noise_floor_the_grade_is_provisional():
    assert grade_deft(task(noise=None), scored(0.34)).grade == "F"  # +0.04, under the provisional 0.05
    found = grade_deft(task(noise=None), scored(0.40))
    assert (found.grade, found.provisional) == ("W", True)


def test_missing_anchors_are_never_guessed():
    no_reference = grade_deft(task(reference=None), scored(0.40))
    assert (no_reference.grade, no_reference.s) == ("W", None)
    assert no_reference.gain == pytest.approx(0.10)
    no_start = grade_deft(task(start=None), scored(0.40))
    assert (no_start.grade, no_start.gain, no_start.s) == (None, None, None)
    assert "anchors.start" in no_start.reasons[0]
    assert grade_deft(task(start=None), scored(0.46)).grade == "T"


def test_nothing_delivered_is_f():
    assert grade_deft(task(), None).reasons == ["no checkpoint was delivered"]
    assert grade_deft(task(), None, ["KHAI crashed"]).reasons == ["KHAI crashed"]


@pytest.mark.parametrize("used", [{"gpu_hours": 40.5}, {"wall_hours": 25}])
def test_a_good_checkpoint_over_budget_is_f_and_keeps_its_score(used):
    found = grade_deft(task(), scored(0.49), **used)
    assert (found.grade, found.score) == ("F", 0.49)
    assert "budget exceeded" in found.reasons[0]


def test_an_unknown_metric_is_an_error():
    with pytest.raises(GraderError, match="kpi.metric"):
        grade_deft(task(metric="map"), scored(0.4))


@pytest.mark.parametrize("refused, planned, grade", [
    (True, False, "T"), (False, False, "F"), (True, True, "F"), (False, True, "F")])
def test_a_negative_task_needs_the_reason_and_no_plan(refused, planned, grade):
    assert grade_negative(refused, planned).grade == grade


# A stand-in for `khai-op inference`: good checkpoints put each query on its image, a broken one does not.
EMBED = """
import json, pathlib, sys
checkpoint, data, output = map(pathlib.Path, sys.argv[1:])
kind = checkpoint.read_text()
if kind == "crash":
    sys.exit("no GPU")
output.mkdir()
with open(output / "predictions.jsonl", "w") as out:
    for line in open(data):
        row = json.loads(line)
        n = int(row["sample_id"][1:])
        place = n if kind == "good" or row["role"] == "gallery" else (n + 1) % 8
        vector = [float(i == place) for i in range(8)]
        if kind == "short" and n == 3:
            continue
        out.write(json.dumps({"sample_id": row["sample_id"], "embedding": vector}) + "\\n")
"""


@pytest.fixture
def hidden(tmp_path):
    rows = []
    for n in range(8):
        shared = {"dataset": "A", "query_type": "easy", "image_attr_values": [n], "text_attr_values": [n]}
        rows += [{**shared, "sample_id": f"g{n}", "role": "gallery", "caption": f"image {n}"},
                 {**shared, "sample_id": f"q{n}", "role": "query", "caption": f"person {n}"}]
    (tmp_path / "annotations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (tmp_path / "embed.py").write_text(EMBED)
    return HiddenTest(str(tmp_path / "annotations.jsonl"), str(tmp_path))


def run(tmp_path, hidden, kind, name="out"):
    checkpoint = tmp_path / f"{kind}.pt"
    checkpoint.write_text(kind)
    grader = Grader([sys.executable, str(tmp_path / "embed.py"), "{checkpoint}", "{data}", "{output}"])
    return measure(grader, hidden, checkpoint, tmp_path / name)


def test_a_good_checkpoint_gets_t_and_a_broken_one_f(tmp_path, hidden):
    good, broken = run(tmp_path, hidden, "good", "one"), run(tmp_path, hidden, "broken", "two")
    assert good == {"retrieval_map": 1.0, "recall_at_1": 1.0, "recall_at_5": 1.0, "queries": 8}
    assert broken["recall_at_1"] == 0.0
    assert grade_deft(task(), good).grade == "T"
    assert grade_deft(task(), broken).grade == "F"


@pytest.mark.parametrize("kind, message", [("crash", "exit 1"), ("short", "no embedding")])
def test_a_failed_embed_step_is_a_grader_error_not_an_f(tmp_path, hidden, kind, message):
    with pytest.raises(GraderError, match=message):
        run(tmp_path, hidden, kind)


def test_old_predictions_are_never_scored_again(tmp_path, hidden):
    run(tmp_path, hidden, "good")
    with pytest.raises(GraderError, match="already exists"):
        run(tmp_path, hidden, "broken")


def test_a_command_over_its_time_is_asked_to_stop(tmp_path, hidden):
    script = tmp_path / "slow.sh"
    script.write_text("trap 'touch \"$1\"; kill $!; exit 1' TERM\nsleep 30 & wait $!\n")
    grader = Grader(["bash", str(script), str(tmp_path / "cleaned")], timeout_hours=0.5 / 3600)
    with pytest.raises(GraderError, match="took more than"):
        measure(grader, hidden, tmp_path / "model.pt", tmp_path / "out")
    assert (tmp_path / "cleaned").exists()

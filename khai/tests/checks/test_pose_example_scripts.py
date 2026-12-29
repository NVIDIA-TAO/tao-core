# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The two programs of the example ``khai/examples/pose-pipeline``: ``score.py``, which a step runs, and
``truth.py``, which a user runs before. Each one runs here as it does there."""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "pose-pipeline"
SCORE = EXAMPLE / "pose-score" / "scripts" / "score.py"
TRUTH = EXAMPLE / "pose-finetune" / "scripts" / "truth.py"
AXES = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}  # the two directions that a turn about an axis changes


def pose(axis="z", degrees=0.0, place=(0.0, 0.0, 0.5)):
    """A pose that is turned about an axis of the camera."""
    turn = [[float(row == column) for column in range(3)] for row in range(3)]
    a, b = AXES[axis]
    turn[a][a] = turn[b][b] = math.cos(math.radians(degrees))
    turn[b][a] = math.sin(math.radians(degrees))
    turn[a][b] = -turn[b][a]
    return [*([*row, part] for row, part in zip(turn, place)), [0.0, 0.0, 0.0, 1.0]]


def name(number, **changes):
    """The object in the image ``number``."""
    return {"scene_id": 1, "im_id": number, "obj_id": 7, "gt_id": 0, **changes}


def write(file, rows):
    file.write_text("".join(f"{json.dumps(row)}\n" for row in rows))
    return file


def run(program, *given):
    """What a program says, and how it ends."""
    done = subprocess.run([sys.executable, "-I", program, *given], capture_output=True, text=True)
    return done.returncode, done.stdout.strip(), done.stderr.strip()


# ---- score.py ----------------------------------------------------------------------------------------------
@pytest.fixture
def score(tmp_path):
    """Scores the rows ``poses`` against the rows ``truth``: what ``metrics.json`` says, or the error."""

    def make(poses, truth, angle=5, distance=0.05):
        files = [write(tmp_path / "poses.jsonl", poses), write(tmp_path / "truth.jsonl", truth)]
        limits = [f"--max-angle={angle}", f"--max-distance={distance}"]
        code, _, error = run(
            SCORE, f"--poses={files[0]}", f"--truth={files[1]}", *limits, f"--out={tmp_path}"
        )
        if code:
            assert not (tmp_path / "metrics.json").exists()
            return error
        return json.loads((tmp_path / "metrics.json").read_text())

    return make


TRUE = [{**name(number), "pose": pose()} for number in range(4)]


def test_equal_poses_are_all_right(score):
    others = [{**name(number), "pose": pose(), "status": "ok"} for number in (3, 1, 0, 2)]
    assert score(others, TRUE) == {
        "share_right": 1.0,
        "poses": 4,
        "median_angle_deg": pytest.approx(0, abs=1e-4),
        "median_distance_m": 0.0,
    }


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("degrees", [4, 90, 179, -30])
def test_the_angle_between_two_poses(score, axis, degrees):
    found = score([{**name(0), "pose": pose(axis, degrees)}], TRUE[:1])
    assert found["median_angle_deg"] == pytest.approx(abs(degrees))
    assert found["share_right"] == float(abs(degrees) <= 5)


def test_a_right_pose_keeps_to_both_limits(score):
    away = (0.024, 0.0, 0.532)  # 4 centimetres from (0, 0, 0.5)
    poses = [pose(), pose(degrees=6), pose(place=away), pose(degrees=6, place=away)]
    rows = [{**name(number), "pose": one} for number, one in enumerate(poses)]
    assert score(rows, TRUE) == {
        "share_right": 0.5,
        "poses": 4,
        "median_angle_deg": pytest.approx(3),
        "median_distance_m": pytest.approx(0.02),
    }
    assert score(rows, TRUE, distance=0.03)["share_right"] == 0.25
    assert score(rows, TRUE, angle=7)["share_right"] == 1.0


def test_rounding_cannot_make_an_angle_impossible(score):
    rounded = pose()
    rounded[0][0] = 1.0000001
    assert score([{**name(0), "pose": rounded}], TRUE[:1])["median_angle_deg"] == 0.0


def test_objects_are_told_apart_by_every_part_of_their_name(score):
    names = [name(0), name(1), name(0, scene_id=2), name(0, obj_id=8), name(0, gt_id=1)]
    truth = [{**one, "pose": pose(degrees=20 * number)} for number, one in enumerate(names)]
    assert score(truth[::-1], truth)["share_right"] == 1.0


@pytest.mark.parametrize(
    "poses, truth, error",
    [
        (
            TRUE[:2],
            TRUE,
            "poses.jsonl lacks 2 of the objects. The first one is scene_id 1, im_id 2, obj_id 7, ",
        ),
        (
            TRUE,
            TRUE[:3],
            "truth.jsonl lacks 1 of the objects. The first one is scene_id 1, im_id 3, obj_id 7, ",
        ),
        ([*TRUE, TRUE[1]], TRUE, "poses.jsonl has two poses for the object scene_id 1, im_id 1, obj_id 7, "),
        ([], [], "Both lists are empty: there is no pose to score"),
    ],
    ids=["missing", "not asked", "twice", "empty"],
)
def test_lists_that_do_not_fit_each_other_get_no_score(score, poses, truth, error):
    assert score(poses, truth).startswith(error)


# ---- truth.py ----------------------------------------------------------------------------------------------
NOTE = {"obj_id": 7, "cam_R_m2c": [0, -1, 0, 1, 0, 0, 0, 0, 1], "cam_t_m2c": [10, -20.5, 500]}


@pytest.fixture
def truth(tmp_path):
    """Makes the true poses of ``rows`` in a data set whose scene 1 has ``notes`` in ``split``."""

    def make(rows, notes, *given, split="train_pbr"):
        scene = tmp_path / "bop" / split / "000001"
        scene.mkdir(parents=True)
        (scene / "scene_gt.json").write_text(json.dumps(notes))
        file = write(tmp_path / "val.jsonl", rows)
        out = tmp_path / "truth.jsonl"
        code, said, error = run(
            TRUTH, f"--images={tmp_path / 'bop'}", f"--rows={file}", f"--output={out}", *given
        )
        if code:
            assert not out.exists()
            return error
        assert said == f"Wrote {len(rows)} poses to {out}"
        return [json.loads(line) for line in out.read_text().splitlines()]

    return make


def test_the_true_poses_are_in_metres(truth):
    row = {
        **name(3, gt_id=1),
        "image_id": "000001/000003/000001",
        "file_name": "train_pbr/000001/rgb/000003.png",
    }
    [found] = truth([row], {"3": [{**NOTE, "obj_id": 8}, NOTE]})
    assert found == {
        **name(3, gt_id=1),
        "pose": [[0, -1, 0, 0.01], [1, 0, 0, -0.0205], [0, 0, 1, 0.5], [0, 0, 0, 1]],
    }


def test_the_scenes_can_be_in_another_folder_of_the_data_set(truth):
    assert len(truth([name(0)], {"000000": [NOTE]}, "--split=real", split="real")) == 1


def test_a_list_of_another_data_set_gets_no_poses(truth):
    error = truth([name(0)], {"0": [{**NOTE, "obj_id": 9}]})
    assert "scene_gt.json has the object 9 in the place of this row: {'scene_id': 1, 'im_id': 0, " in error


def test_an_empty_line_is_no_object(truth, tmp_path):
    assert len(truth([name(0)], {"0": [NOTE]})) == 1
    lists = [tmp_path / "val.jsonl", tmp_path / "truth.jsonl"]
    for file in lists:
        file.write_text(f"\n{file.read_text()}\n")
    given = [f"--images={tmp_path / 'bop'}", f"--rows={lists[0]}", f"--output={tmp_path / 'again.jsonl'}"]
    assert run(TRUTH, *given)[1].startswith("Wrote 1 poses to ")
    both = [f"--{which}={lists[1]}" for which in ("poses", "truth")]
    limits = ["--max-angle=5", "--max-distance=0.05", f"--out={tmp_path}"]
    assert run(SCORE, *both, *limits) == (0, "1 of 1 poses are right", "")


def test_the_score_reads_what_the_other_program_writes(truth, score):
    rows = truth([name(0), name(1)], {"0": [NOTE], "1": [NOTE]})
    assert score(rows, rows)["share_right"] == 1.0

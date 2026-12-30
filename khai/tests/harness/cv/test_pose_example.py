# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whole plans for the example ``khai/examples/pose-pipeline``: train FoundationPose, predict, and score.

Its cards, its workflow file and its scripts run as a site copies them. Only the model is made up
(``pose_image``): the poses of its start heads are turned by 16 degrees, and each epoch halves this. A pose
is right up to 5 degrees, so two epochs are enough. The data set has two scenes with three frames, and two
objects in each frame. The model is trained on the first scene, and scored on the second one.
"""

import json
import math
import subprocess
import sys
from pathlib import Path

import pose_image
import pytest
from container_support import LocalDocker, Machine, benches
from cv_bench_support import WorkerImages
from cv_gateway_support import CvGateway, Folder, GatewayBench, outputs
from plan_support import ANNA, PlanBench
from workflow_support import RTX

from khai.core.cv.container import ENTRYPOINT

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "pose-pipeline"
PIPELINE = "pose-finetune"
START = 16  # degrees that the start heads are wrong by
OBJECTS = 6  # in each scene


class PoseImages(WorkerImages):
    """The worker images, of which the one for PyTorch has the made-up FoundationPose."""

    def process(self, argv, environment):
        if argv[0] == ENTRYPOINT:
            argv = [sys.executable, pose_image.__file__, *argv[1:]]
        return LocalDocker.process(self, argv, environment)


def turn(degrees):
    """A turn about the axis of the camera, as BOP writes it."""
    cos, sin = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return [cos, -sin, 0.0, sin, cos, 0.0, 0.0, 0.0, 1.0]


def write_scenes(folder, split="train_pbr"):
    """A BOP data set in ``folder``, and the files that a user makes from it, as the ``SKILL.md`` says: the
    answers about the data."""
    images, lists = folder / "bop", []
    for scene in range(2):
        notes = {
            str(image): [
                {
                    "obj_id": number + 1,
                    "cam_R_m2c": turn(40 * scene + 10 * image + number),
                    "cam_t_m2c": [10.0 * image, 5.0, 400.0 + number],
                }
                for number in range(2)
            ]
            for image in range(3)
        }
        place = images / split / f"{scene:06d}"
        place.mkdir(parents=True)
        (place / "scene_gt.json").write_text(json.dumps(notes))
        rows = [
            {"scene_id": scene, "im_id": int(image), "gt_id": number, "obj_id": note["obj_id"]}
            for image, objects in notes.items()
            for number, note in enumerate(objects)
        ]
        assert len(rows) == OBJECTS
        lists.append(folder / f"list-{scene}.jsonl")
        lists[-1].write_text("".join(f"{json.dumps(row)}\n" for row in rows))
    truth = folder / "val_truth.jsonl"
    program = EXAMPLE / PIPELINE / "scripts" / "truth.py"
    given = [f"--images={images}", f"--split={split}", f"--rows={lists[1]}", f"--output={truth}"]
    subprocess.run([sys.executable, program, *given], check=True, capture_output=True)
    files = {"train_list": lists[0], "val_list": lists[1], "val_truth": truth}
    return {"images": str(images), **{name: str(file) for name, file in files.items()}}


class PoseGateway(CvGateway):
    """A gateway whose site has the example."""

    def __init__(self, site):
        super().__init__(site)
        self.heads = site.models / "heads.pth"
        self.heads.write_text(json.dumps({"off": START}))

    def approve(self, owner=ANNA, continues=None, *, data=None, **answers):
        """Ask for the pipeline and approve it; the plan's id."""
        data = data or write_scenes(self.site.data)
        values = {"start_checkpoint": str(self.heads), "data": data, **answers}
        task = {"pipeline": PIPELINE, "values": values, "budget": {"gpu_hours": 2}}
        return PlanBench.approve(self, owner, continues, **task)

    def write(self, plan_id, gear=PIPELINE):
        return self.plans.pipelines[gear].written_for(plan_id)

    def finish(self, plan_id, gear=PIPELINE):
        return super().finish(plan_id, gear)


@pytest.fixture
def gateway(tmp_path, server_keys):
    with benches(tmp_path, GatewayBench, lambda: Machine("w1", RTX, runtime=PoseImages)) as make:
        yield PoseGateway(make(own_skills=[EXAMPLE]))


def test_the_model_is_trained_and_its_poses_are_scored(gateway):
    plan_id = gateway.start(epochs=2)
    view = gateway.finish(plan_id)
    assert (view["status"], view["delivery"]["stop"]) == ("completed", "completed")
    folder = Folder(gateway, plan_id)
    assert view["delivery"]["files"] == ["results/model.pth", "results/score.json"]
    assert folder.read("results/model.pth") == {"off": START / 4}
    assert folder.read("results/score.json") == {
        "share_right": 1.0,
        "poses": OBJECTS,
        "median_angle_deg": pytest.approx(START / 4),
        "median_distance_m": pytest.approx(START / 4 / 1000),
    }
    assert [one["loss"] for one in outputs(gateway, plan_id, "train")["log"]] == [START, START / 2]
    [*_, (event, text)] = gateway.told(plan_id)
    assert event == "ended"
    assert "- score: median_angle_deg 4, median_distance_m 0.004, poses 6, share_right 1" in text


def test_a_training_that_is_too_short_shows_in_the_score(gateway):
    plan_id = gateway.start(epochs=1)
    assert gateway.finish(plan_id)["status"] == "completed"
    score = Folder(gateway, plan_id).read("results/score.json")
    assert (score["share_right"], score["median_angle_deg"]) == (0.0, pytest.approx(START / 2))


def test_the_scenes_can_be_in_another_folder(gateway):
    data = write_scenes(gateway.site.data, split="real")
    plan_id = gateway.start(data={**data, "split": "real"})
    assert gateway.finish(plan_id)["status"] == "completed"
    assert Folder(gateway, plan_id).read("results/score.json")["poses"] == OBJECTS


def test_a_wrong_file_stops_the_plan_with_the_words_of_the_program(gateway):
    gateway.heads.write_text("only one head")
    plan_id = gateway.start()
    gateway.run(plan_id, PIPELINE)
    gateway.carry_on(plan_id)
    assert gateway.status(plan_id) == "awaiting_decision"
    [run] = gateway.engine_store.runs(plan_id)
    [failed] = gateway.engine_store.tries(run.run_id)
    assert (failed.key.step, failed.error["cause"]) == ("train", "program_error")
    assert "Expected a FoundationPose pair" in failed.error["message"]

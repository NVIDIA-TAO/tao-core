# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plans that only make synthetic images, of groups that the user has named."""

import json
import shutil

import pytest
from cv_gateway_support import ALWAYS, EXAMPLES, Folder, intent, outputs

from khai.harness.cv.methods import IMAGE_CHECKER, IMAGE_GENERATOR, VISION_MODEL
from khai.harness.cv.report import record

SHOES, BAGS = "shoe color=grey", "accessory=black bag"


def images(*groups, **changes):
    """A request for images of these groups. The model's own method makes two of each."""
    params = {"candidates": 10, "count": 2, **changes.pop("params", {})}
    method = {"synthetic": {"name": "zimage_t2i_v2", "params": params}}
    return {**intent(generate=list(groups)), "roles": ("proxy",), "methods": method, **changes}


def issues(error):
    return " | ".join(error.info.details["issues"])


def test_a_plan_can_only_make_images(cv_gateway):
    gateway = cv_gateway()
    plan_id = gateway.start(**images(SHOES, BAGS))
    gear = gateway.view(plan_id)["next_gears"][0]
    assert (gear["start_from"], gear["leave_out"]) == ("workflows/generate-only.yaml", ())
    view, folder = gateway.finish(plan_id), Folder(gateway, plan_id)

    found = view["delivery"]
    assert (view["status"], found["model"], found["stop"]) == ("completed", None, "completed")
    rows = [
        json.loads(line) for line in (folder.path / "generated/annotations.jsonl").read_text().splitlines()
    ]
    made = {f"generated/images/{row['file_name']}" for row in rows}
    assert len(rows) == 4 and folder.files == {*ALWAYS, "generated/annotations.jsonl", *made}
    card = folder.read("model_card.json")
    assert (card["generated"]["images"], card["generated"]["groups"]) == (4, [SHOES, BAGS])
    assert card["files"] == {"generated_annotations": "generated/annotations.jsonl"}
    assert f"It has made 4 synthetic images of {SHOES} and {BAGS}" in gateway.told(plan_id)[-1][1]
    assert "### Synthetic images" in folder.report and "in more than one line" not in folder.report
    assert "- **Model to use:** none: the plan only makes images" in folder.report


def test_the_report_says_when_one_image_counts_for_several_groups():
    both = [{"group": group, "tried": 40, "images": 29} for group in (SHOES, BAGS)]
    made = {"images": 29, "rows": 87, "tried": 40, "by_group": both}
    lines = record._generation_lines(made)
    assert "29 synthetic images of 40 tried passed every check: 87 training rows." in lines
    assert lines[-1] == "One image can show several groups, so it can count in more than one line."


def test_such_a_plan_needs_no_start_model_and_no_gpu(cv_gateway):
    gateway = cv_gateway()
    plan_id = gateway.start(**images(SHOES))
    gateway.finish(plan_id)
    assert [uri for uri in gateway.site.files.asked if not uri.startswith("ngc://nvidia/tao/peoplenet")] == []
    tries = gateway.engine_store.tries(gateway.engine_store.runs(plan_id)[-1].run_id)
    assert {one.key.step: one.gpu_seconds for one in tries} == {"groups": 0, "images": 0}


def test_the_images_of_two_plans_can_be_put_together(cv_gateway):
    """Rows with the same names cannot be in one training."""
    gateway, names = cv_gateway(), []
    for _ in range(2):
        plan_id = gateway.start(**images(SHOES))
        gateway.finish(plan_id)
        names += outputs(gateway, plan_id, "images")["rows"]["sample_ids"]
    assert len(set(names)) == len(names) == 4


def test_the_user_sees_what_will_be_made(desk):
    draft = desk.draft(**images(SHOES))["summary"]
    shown = draft["synthetic_data"]
    assert (shown["used"], shown["groups"]) == (True, [SHOES])
    assert "10 images in all" in shown["per_round"]
    assert set(draft["execution_constraints"]["servers"]) == {IMAGE_GENERATOR, IMAGE_CHECKER, VISION_MODEL}


@pytest.mark.parametrize(
    ("request_", "says"),
    [
        (images("shoe color=pink", SHOES), "zimage_t2i_v2 cannot make shoe color=pink. It can make: "),
        (images(SHOES, params={"count": 20, "milestone": 10}), "count (20, the images for each group)"),
        ({**images(SHOES), "methods": {"synthetic": {"name": "copy_paste"}}}, "has only copy_paste"),
        (images(SHOES, gears={"model": {}}), "only a model with a score can be copied"),
    ],
    ids=["a group it does not know", "more of one group than in all", "another method", "small copies"],
)
def test_images_that_cannot_be_made_are_refused_before_the_proposal(cv_gateway, request_, says):
    assert says in issues(cv_gateway().refused(**request_))


def test_no_gear_comes_after_a_plan_that_only_makes_images(cv_gateway):
    gateway = cv_gateway(own_skills=[EXAMPLES.parent / "own-gear"])
    error = gateway.refused(**images(SHOES, gears={"polish": {"extra_epochs": 4}}))
    assert "nothing can come after them: polish" in issues(error)


def test_images_need_their_services_and_the_vocabulary(cv_gateway):
    gateway = cv_gateway()
    vision, services = gateway.site.servers.vlm_endpoint, gateway.site.servers.sdg_endpoint
    gateway.site.servers.vlm_endpoint = None
    assert "only a vision model can check" in issues(gateway.refused(**images("bottom type=dress")))
    gateway.site.servers.vlm_endpoint, gateway.site.servers.sdg_endpoint = vision, None
    assert "/model sdg sets them" in issues(gateway.refused(**images(SHOES)))
    gateway.site.servers.sdg_endpoint = services
    shutil.rmtree(gateway.site.data / "vocab")
    assert "need the vocabulary of the data" in issues(gateway.refused(**images(SHOES)))

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whole CV plans with a gear of one's own next to DEFT: the example ``polish``, which is only a ``SKILL.md``
and a ``workflow.yaml``. Nothing in KHAI's code knows it."""

import json

from cv_gateway_support import EXAMPLES, Folder, follow, outputs

from khai.harness.workflow.documents import read_yaml

GEAR = EXAMPLES.parent / "own-gear"
REQUEST = {"deft_mining": {"iterations": 1}, "gears": {"polish": {"extra_epochs": 4}}}


def finish(gateway, plan_id):
    """Run the gear with its ready file, changed as the status of the plan says, until the plan ends."""
    [choice] = [one for one in gateway.view(plan_id)["next_gears"] if one["gear"] == "polish"]
    file = GEAR / choice["skill"] / choice["start_from"]
    gateway.run(plan_id, "polish", follow(choice, read_yaml(file.read_text(), file.name)))
    gateway.carry_on(plan_id)
    return gateway.view(plan_id)


def test_a_plan_goes_on_with_a_gear_that_is_only_a_skill(cv_gateway):
    gateway = cv_gateway(own_skills=[GEAR], model={"again": 0.2})
    plan_id = gateway.start(**REQUEST, kpi={"objectives": [{"target": 0.7}]})
    limits = gateway.view(plan_id)["execution_constraints"]
    assert limits["gears"] == {"polish": {"extra_epochs": 4}}

    first = gateway.finish(plan_id)
    [choice] = first["next_gears"]
    assert (choice["gear"], choice["skill"], choice["start_from"]) == ("polish", "polish", "workflow.yaml")
    assert first["plan_values"]["polish"]["extra_epochs"] == 4

    view, folder = finish(gateway, plan_id), Folder(gateway, plan_id)
    assert (view["status"], view["reason"]) == (
        "candidate_found",
        "the gear polish has ended (target_met), and no other gear is left: retrieval_map is 0.730, and the"
        " target is 0.7 or more",
    )
    # KHAI has trained the model of the loop for as long as the user said, and scored the result
    made = outputs(gateway, plan_id, "train")
    log = json.loads(gateway.site.objects.path(made["log"]["training_log.jsonl"]).read_text())
    assert log["epochs"] == 4
    assert view["delivery"]["round"] == "polish.r1"
    assert view["delivery"]["test"]["score"] == view["delivery"]["test"]["score"] | {
        "winner": 0.73,
        "baseline": 0.5,
    }
    # the report has a part about it, with the general rules
    assert "## Gear polish" in folder.report
    assert any(line.startswith("| polish.r1 | 0.530 → 0.730") for line in folder.report)
    assert any(line.startswith("| polish | siglip2-pas | 1 round | target met |") for line in folder.report)


def test_a_gear_without_a_better_result_leaves_the_model_of_the_loop(cv_gateway):
    gateway = cv_gateway(own_skills=[GEAR])
    plan_id = gateway.start(**REQUEST)
    gateway.finish(plan_id)
    view, folder = finish(gateway, plan_id), Folder(gateway, plan_id)
    assert (view["status"], view["delivery"]["round"]) == ("exhausted", "data.r1")
    assert "1 round and 1 round of polish ran" in "\n".join(folder.report)


def test_a_plan_without_a_test_set_leaves_out_what_reads_it(cv_gateway):
    gateway = cv_gateway(own_skills=[GEAR])
    plan_id = gateway.start(**REQUEST, roles=("proxy", "mining_pool"))
    [choice] = gateway.finish(plan_id)["next_gears"]
    assert choice["leave_out"] == ("benchmark", "best-on-benchmark", "start-on-benchmark")
    assert finish(gateway, plan_id)["delivery"]["round"] == "data.r1"

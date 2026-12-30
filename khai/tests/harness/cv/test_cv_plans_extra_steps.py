# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Steps of the site's own skills in whole CV plans: the examples ``label-check`` and ``image-edit`` that KHAI
ships with, whose programs run as they are, and an agent of the site's own.

The file of each gear is made as the plan's status and the ``SKILL.md`` of the example say. A round mines the
next 3 rows of the pool that are not used yet, and every row has a caption of ten words here unless a test
gives it another one. The example's stand-in for a model wants two words when its ``min_score`` is 0.25.
"""

import json
import shutil

import pytest
import worker_image
from agent_support import Models, ScriptSandbox
from container_support import IMAGE
from cv_gateway_support import EXAMPLES, Folder, follow, outputs
from cv_plan_support import inner
from plan_support import ANNA

from khai.op.components.data import read_jsonl, write_jsonl

CHECK = "label-check"
ASK = {"uses": CHECK, "purpose": "Check the captions of the mined rows"}
ONE_ROUND = {"roles": ("proxy", "mining_pool"), "deft_mining": {"iterations": 1}}
MORE = {"deft_mining": {"iterations": 2}}  # as a change of that request
TWO_ROUNDS = {**ONE_ROUND, **MORE}
RIGHT, WRONG = "a person with a black hat and a red coat", "hat"
SEEN = {
    "purpose": ASK["purpose"],
    "settings": {"min_score": 0.25},
    "type": "docker",
    "image": "label_check",
    "gpus": 1,
}
STAND_IN = "the stand-in of the example, which only counts the words of the caption"


@pytest.fixture
def checking(cv_gateway):
    """Makes a gateway that has the example. ``captions``: those of some rows of its pool. ``skills``: the
    folder with the site's own skills."""

    def make(captions=None, skills=EXAMPLES, **options):
        gateway = cv_gateway(own_skills=[skills], own_images={"label_check": IMAGE}, **options)
        describe(gateway, captions or {})
        return gateway

    return make


def describe(gateway, captions):
    """Give every row of the pool a caption."""
    file = gateway.site.data / "mining_pool" / worker_image.MANIFEST
    write_jsonl(file, [{**row, "caption": captions.get(row["sample_id"], RIGHT)} for row in read_jsonl(file)])


def ask(**settings):
    """What a request says about the example."""
    return {"extra_steps": [{**ASK, **({"settings": settings} if settings else {})}]}


def ids(gateway, plan_id, step, round, name="selection"):
    """The rows that a step has handed on."""
    return outputs(gateway, plan_id, f"rounds.{step}", round)[name]["sample_ids"]


def newest(gateway, plan_id, step, round=1):
    """The newest try of a step in the loop."""
    tries = gateway.engine_store.tries(gateway.engine_store.runs(plan_id)[-1].run_id)
    return [one for one in tries if (one.key.step, one.key.round) == (f"rounds.{step}", round)][-1]


# ---- the example -------------------------------------------------------------------------------------------
def test_a_loop_trains_only_on_the_rows_that_the_step_has_kept(checking):
    gateway = checking({"p2": WRONG, "p5": "a hat"})
    plan_id = gateway.start(**TWO_ROUNDS, **ask())
    view = gateway.view(plan_id)
    assert view["execution_constraints"]["extra_steps"] == {CHECK: SEEN}
    [choice] = view["next_gears"]
    assert choice["change"][-1] == (
        f"Add a step that uses {CHECK}: {ASK['purpose']}. Its skill says where it goes"
    )
    found = gateway.finish(plan_id)["delivery"]

    # a row that the step takes out is not used, so the next round finds it again
    assert [ids(gateway, plan_id, "mine", round) for round in (1, 2)] == [
        ["p1", "p2", "p3"],
        ["p2", "p4", "p5"],
    ]
    assert [ids(gateway, plan_id, "clean", round) for round in (1, 2)] == [["p1", "p3"], ["p4", "p5"]]
    trained_on = outputs(gateway, plan_id, "rounds.collect", 2)["rows"]["selection"]
    assert sorted(trained_on["sample_ids"]) == ["p1", "p3", "p4", "p5"]

    report = {"rows": 3, "removed": 1, "scored_with": STAND_IN}
    results = [
        {"gear": "data", "round": f"r{round}", "gave": {"selection": {"rows": 2}, "report": report}}
        for round in (1, 2)
    ]
    assert found["extra_steps"] == [
        {"uses": CHECK, "purpose": ASK["purpose"], "settings": {"min_score": 0.25}, "results": results}
    ]
    folder = Folder(gateway, plan_id)
    assert folder.read("report.json")["extra_steps"] == found["extra_steps"]
    place = folder.report.index("## Steps that this site has added")
    assert folder.report[place + 2] == f"- {CHECK} (min_score 0.25): {ASK['purpose']}"
    assert folder.report[place + 3] == (
        f"  - r1: selection: rows 2; report: removed 1, rows 3, scored_with {STAND_IN}"
    )
    # whoever compares plans later reads it too
    [past] = gateway.plans.past_plans.facts([plan_id])["plans"]
    assert past["facts"]["results"]["extra_steps"] == found["extra_steps"]


def test_a_plan_without_the_step_does_not_know_of_it(checking):
    gateway = checking({"p2": WRONG})
    plan_id = gateway.start(**ONE_ROUND)
    [choice] = gateway.view(plan_id)["next_gears"]
    assert not [line for line in choice["change"] if CHECK in line]
    found = gateway.finish(plan_id)["delivery"]
    assert "extra_steps" not in found
    assert not [line for line in Folder(gateway, plan_id).report if "this site has added" in line]
    assert outputs(gateway, plan_id, "rounds.collect", 1)["added"] == 3


def test_a_loop_ends_when_the_step_leaves_nothing_to_train_on(checking):
    gateway = checking(dict.fromkeys(("p1", "p2", "p3"), WRONG))
    plan_id = gateway.start(**TWO_ROUNDS, **ask())
    view = gateway.finish(plan_id)
    assert (view["status"], view["delivery"]["stop"]) == ("exhausted", "no_data_left")
    [result] = view["delivery"]["extra_steps"][0]["results"]
    assert result["gave"]["selection"] == {"rows": 0}
    assert (result["gave"]["report"]["rows"], result["gave"]["report"]["removed"]) == (3, 3)


def test_the_setting_of_the_user_holds_in_every_round(checking):
    gateway = checking({"p2": WRONG, "p5": WRONG})
    plan_id = gateway.start(**TWO_ROUNDS, **ask(min_score=0.125))
    found = gateway.finish(plan_id)["delivery"]
    assert [one["gave"]["report"]["removed"] for one in found["extra_steps"][0]["results"]] == [0, 0]
    [run] = gateway.engine_store.runs(plan_id)
    for round in (1, 2):
        request = json.loads((run.folder / f"steps/rounds.clean/r{round}/request.json").read_text())
        assert request["with"] == {"min_score": 0.125}


# ---- the workflow file -------------------------------------------------------------------------------------
def test_a_file_that_leaves_the_step_out_or_changes_its_setting_is_refused(checking):
    gateway = checking()
    plan_id = gateway.start(**ONE_ROUND, **ask())
    document = gateway.write(plan_id)
    inner(document, "clean")["with"] = {"min_score": 0.9}
    assert gateway.compile(plan_id, document=document)["problems"] == [
        "rounds.clean: min_score is 0.9, but the approved plan says 0.25. Leave the line out"
    ]

    without = gateway.write(plan_id)
    loop = next(step for step in without["steps"] if "loop" in step)["loop"]
    loop["steps"] = [step for step in loop["steps"] if step["id"] != "clean"]
    inner(without, "collect")["inputs"]["mined"] = "${steps.mine.outputs.selection}"
    assert gateway.compile(plan_id, document=without)["problems"] == [
        f'steps: the user has approved the step {CHECK} ("{ASK["purpose"]}"), but no step of the file uses'
        " it. Its skill says where it goes"
    ]


# ---- when the program fails --------------------------------------------------------------------------------
def test_an_admin_repairs_the_program_and_the_plan_goes_on(checking, tmp_path):
    """The gateway reads the skills when it starts. The step then needs the file to be compiled again, because
    the compiled one names the program that was there before."""
    skills = tmp_path / "my-skills"
    shutil.copytree(EXAMPLES, skills)
    program = skills / CHECK / "scripts" / "check.py"
    right = program.read_text()
    start = "def main() -> None:\n"
    program.write_text(right.replace(start, f"{start}    raise SystemExit('no model')\n"))
    gateway = checking(skills=skills)
    plan_id = gateway.start(**ONE_ROUND, **ask())
    gateway.run(plan_id)
    gateway.carry_on(plan_id)
    assert gateway.status(plan_id) == "awaiting_decision"
    failed = newest(gateway, plan_id, "clean")
    assert (failed.error["cause"], failed.key.attempt) == ("program_error", 1)
    assert "no model" in failed.error["message"]

    program.write_text(right)
    gateway.restart()
    gateway.run(plan_id, document=gateway.written(plan_id))
    gateway.carry_on(plan_id)
    assert gateway.status(plan_id) == "exhausted"
    assert ids(gateway, plan_id, "clean", 1) == ["p1", "p2", "p3"]
    assert newest(gateway, plan_id, "mine").key.attempt == 1  # what had ended well stays


def test_a_plan_that_ends_after_the_step_has_failed_still_gets_its_report(checking, tmp_path):
    skills = tmp_path / "my-skills"
    shutil.copytree(EXAMPLES, skills)
    (skills / CHECK / "scripts" / "check.py").write_text("raise SystemExit('no model')\n")
    gateway = checking(skills=skills)
    plan_id = gateway.start(**ONE_ROUND, **ask())
    gateway.run(plan_id)
    gateway.carry_on(plan_id)
    gateway.service.finish(ANNA, gateway.key(), plan_id, "The program has no model.")
    gateway.carry_on(plan_id)
    view = gateway.view(plan_id)
    assert (view["status"], view["delivery"]["extra_steps"][0]["results"]) == ("exhausted", [])
    report = Folder(gateway, plan_id).report
    place = report.index("## Steps that this site has added")
    assert report[place + 2 : place + 4] == [
        f"- {CHECK} (min_score 0.25): {ASK['purpose']}",
        "  - it has no result",
    ]


# ---- a change of the plan ----------------------------------------------------------------------------------
def test_the_user_approves_a_step_that_a_change_adds(checking):
    gateway = checking()
    plan_id = gateway.start(**ONE_ROUND)
    answer = gateway.change(plan_id, ask(), "check the captions too")
    assert answer["approval_needed"] == [
        f"the plan also runs the step {CHECK} of this site: {ASK['purpose']}"
    ]
    assert answer["summary"]["execution_constraints"]["extra_steps"] == {CHECK: SEEN}


def test_a_step_can_go_without_an_approval(checking):
    gateway = checking({"p2": WRONG})
    plan_id = gateway.start(**ONE_ROUND, **ask())
    after = gateway.change(plan_id, {"extra_steps": None}, "no check after all")["plan_id"]
    gateway.carry_on(plan_id)
    gateway.service.start(ANNA, after, "executor-1")
    gateway.carry_on(after)
    found = gateway.finish(after)["delivery"]
    assert "extra_steps" not in found
    assert [row["added"] for row in found["rounds"] if row["round"] == "r1"] == [3]


# ---- plans that go on from another one ---------------------------------------------------------------------
def test_a_plan_that_goes_on_uses_what_the_step_has_made(checking):
    gateway = checking({"p2": WRONG, "p5": WRONG})
    first = gateway.start(**ONE_ROUND, **ask())
    gateway.finish(first)
    second = gateway.start(continues=first, **MORE)
    assert gateway.view(second)["execution_constraints"]["extra_steps"] == {CHECK: SEEN}
    found = gateway.finish(second)["delivery"]
    assert [newest(gateway, second, "clean", round).reused_from is None for round in (1, 2)] == [False, True]
    assert [one["gave"]["selection"] for one in found["extra_steps"][0]["results"]] == [
        {"rows": 2},
        {"rows": 1},
    ]


def test_another_setting_of_the_step_only_repeats_what_depends_on_it(checking):
    gateway = checking({"p2": WRONG})
    first = gateway.start(**ONE_ROUND, **ask())
    gateway.finish(first)
    second = gateway.start(continues=first, **ask(min_score=0.1))
    gateway.finish(second)
    new = {name: newest(gateway, second, name).reused_from is None for name in ("mine", "clean", "train")}
    assert new == {"mine": False, "clean": True, "train": True}


# ---- an agent of the site ----------------------------------------------------------------------------------
ADVICE = """
apiVersion: khai.skill/v1
name: advice
version: 1.0.0
description: Say what the failures of a round have in common.
task: {type: agent, tools: [read_input, exec_python, submit_result]}
requirements: {sandbox: gateway}
inputs: {gaps: {format: khai.gap-analysis}}
params: {language: {type: string, enum: [en, de], default: en}}
outputs: {note: {type: string}}
on_error: {use: {note: The agent had nothing to say.}}
"""
ADVICE_TEXT = """---
name: advice
description: Say what the failures of a round have in common.
---

Read the gaps, and name what most of the failed queries share.
"""
NOTE = {"uses": "advice", "purpose": "A note on the failures of each round"}
# The user wants no limit for the rows of a round, so no agent of KHAI has a say in that
NO_LIMIT = {"methods": {"mining": {"name": "knn_embedding", "params": {"max_samples": None}}}}


# ---- a third path beside mining and generation -------------------------------------------------------------
EDIT, THIRD_PATH = "image-edit", EXAMPLES.parent / "third-path"
HATS, BAGS = "accessory=black hat", "accessory=black bag"  # what the made-up model fails on


@pytest.fixture
def editing(cv_gateway):
    """Runs a plan of two rounds that makes images for ``groups`` with the example. The analysis advises to
    mine for the hats, and from the second round on to generate for the bags."""

    def run(*groups, count=2):
        gateway = cv_gateway(own_skills=[THIRD_PATH], own_images={"image_edit": IMAGE})
        settings = {"groups": list(groups), "count": count}
        step = {"uses": EDIT, "purpose": "Make more images for them", "settings": settings}
        plan_id = gateway.start(**TWO_ROUNDS, extra_steps=[step])
        gateway.run(plan_id)
        gateway.carry_on(plan_id)
        return gateway, plan_id

    return run


def paths(gateway, plan_id, round):
    """Where the failures of a round went."""
    given = outputs(gateway, plan_id, "rounds.route", round)
    return {name for name in ("to_mine", "to_generate", "to_own") if given[name]}


def made_rows(gateway, plan_id, round):
    """The sets of made rows that a round trained on: how many rows each has."""
    rows = outputs(gateway, plan_id, "rounds.collect", round)["rows"]
    return [one["count"] for one in rows["generated"] or ()]


def test_a_step_makes_training_rows_for_the_groups_that_the_user_names(editing):
    gateway, plan_id = editing(HATS)
    assert gateway.view(plan_id)["status"] == "candidate_found"
    assert paths(gateway, plan_id, 1) == {"to_mine", "to_own"}
    assert paths(gateway, plan_id, 2) == {"to_generate", "to_own"}
    assert (made_rows(gateway, plan_id, 1), made_rows(gateway, plan_id, 2)) == ([2], [2, 100, 2])
    made = outputs(gateway, plan_id, "rounds.edit", 1)
    assert made["report"]["images"] == {HATS: 2}
    # the images are in the file store, each under the name that its row has
    objects = gateway.site.objects
    files = objects.read_json(made["rows"]["dataset"])["files"]
    rows = read_jsonl(objects.path(files["annotations.jsonl"]))
    assert [row["sample_id"] for row in rows] == ["edit-r1-g0-0", "edit-r1-g0-1"]
    for number, row in enumerate(rows):
        image = objects.path(files[f"images/{row['file_name']}"]).read_bytes()
        assert image.endswith(f"edited for {HATS}, number {number}".encode())

    record = Folder(gateway, plan_id).read("report.json")
    rounds = record["iterations"].values()
    assert [(one["generated"], one["training_synthetic"]) for one in rounds] == [(2, 2), (102, 104)]
    assert [one["aimed_at"] for one in rounds] == [f"{HATS}; the other failed samples", f"{HATS}; {BAGS}"]
    causes = {one["name"]: one["attempts"] for one in record["root_causes"].values()}
    assert [one["route"] for one in causes[HATS]] == ["make training rows with a step of the site"] * 2


def test_a_round_without_the_groups_of_the_step_goes_on_without_it(editing):
    gateway, plan_id = editing("accessory=red scarf")
    assert paths(gateway, plan_id, 1) == {"to_mine"}
    assert paths(gateway, plan_id, 2) == {"to_mine", "to_generate"}
    assert (made_rows(gateway, plan_id, 1), made_rows(gateway, plan_id, 2)) == ([], [100])


def advised(gateway, plan_id):
    """The file of a loop in which the agent looks at the gaps of each round."""
    [choice] = gateway.view(plan_id)["next_gears"]
    [*others, own] = choice["change"]
    assert own == f"Add a step that uses advice: {NOTE['purpose']}. Its skill says where it goes"
    document = follow({**choice, "change": others})
    loop = next(step for step in document["steps"] if "loop" in step)["loop"]
    place = [step["id"] for step in loop["steps"]].index("gap") + 1
    loop["steps"].insert(
        place, {"id": "advise", "uses": "advice", "inputs": {"gaps": "${steps.gap.outputs.gaps}"}}
    )
    return document


@pytest.fixture
def advising(cv_gateway, tmp_path):
    """Makes a gateway whose site has a skill with an agent step, for this language model."""
    folder = tmp_path / "my-skills" / "advice"
    folder.mkdir(parents=True)
    (folder / "skill.yaml").write_text(ADVICE)
    (folder / "SKILL.md").write_text(ADVICE_TEXT)
    return lambda models: cv_gateway(
        own_skills=[folder.parent], agents=models, sandbox=ScriptSandbox(tmp_path / "sandboxes")
    )


def says(note):
    """An agent that gives this note, whatever it is asked."""

    def script():
        while True:
            yield "submit_result", {"note": note}

    return script


def test_an_agent_of_the_site_works_in_a_loop(advising):
    models = Models(says("they all wear hats"))
    gateway = advising(models)
    plan_id = gateway.start(**ONE_ROUND, **NO_LIMIT, extra_steps=[NOTE])
    seen = gateway.view(plan_id)["execution_constraints"]["extra_steps"]["advice"]
    assert (seen["type"], seen["settings"], seen["gpus"]) == ("agent", {"language": "en"}, 0)
    gateway.run(plan_id, document=advised(gateway, plan_id))
    gateway.carry_on(plan_id)
    found = gateway.view(plan_id)["delivery"]
    [result] = found["extra_steps"][0]["results"]
    assert result == {"gear": "data", "round": "r1", "gave": {"note": "they all wear hats"}}
    [asked] = models.asked
    assert "name what most of the failed queries share" in asked.requests[0].messages[0].content
    assert models.task()["settings"] == {"language": "en"}
    folder = Folder(gateway, plan_id)
    assert "  - r1: note: they all wear hats" in folder.report
    sent = folder.read("report.json")["constraints"]["data_sent_off_site"]
    assert [one for one in sent if one["method"] == "advice"]


def test_an_agent_of_the_site_that_fails_does_not_stop_the_loop(advising):
    gateway = advising(Models(says(None)))  # a note has to be a text
    plan_id = gateway.start(**ONE_ROUND, **NO_LIMIT, extra_steps=[NOTE])
    gateway.run(plan_id, document=advised(gateway, plan_id))
    gateway.carry_on(plan_id)
    view = gateway.view(plan_id)
    assert (view["status"], view["delivery"]["stop"]) == ("exhausted", "max_rounds")
    [result] = view["delivery"]["extra_steps"][0]["results"]
    assert result["gave"] == {"note": "The agent had nothing to say."}

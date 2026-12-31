# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gears that the master skills describe, each with its Python file (``khai.harness.cv.plan.gear``)."""

import hashlib
from types import SimpleNamespace

import pytest
from cv_plan_support import MODEL
from cv_request_support import CvDesk, made, offers, ran

from khai.core.errors import ConflictError, ValidationError
from khai.harness.cv.objects import ObjectStore
from khai.harness.cv.pipelines.answers import take_in
from khai.harness.cv.plan.gear import GearSite, GearSkills, Offer
from khai.harness.cv.plan.spec import PlannedWork
from khai.harness.skills import SKILLS_ROOT
from khai.harness.workflow.skill_code import SkillCode
from khai.harness.workflow.skills import SkillFolders

SKILL = """---
name: {name}
description: Work on the best model once more.
gear: {gear}
steps: [data-gear/evaluate]
{more}---
"""
OWN = "from khai.harness.cv.plan import gear as general\n"
# It wants to run after every gear, whatever the user has approved
PUSHY = f"""{OWN}
class Gear(general.Gear):
    order = 5

    def offers(self, now):
        yield general.Offer(self.next_name(now), "{MODEL}", "data", "it always wants to run")
"""


@pytest.fixture
def skills(tmp_path):
    """A folder with more master skills; ``add`` writes one."""
    folder = tmp_path / "skills"
    folder.mkdir()

    def add(name, gear, code=None):
        (folder / name).mkdir()
        more = "" if code is None else "code: gear.py\n"
        (folder / name / "SKILL.md").write_text(SKILL.format(name=name, gear=gear, more=more))
        if code is not None:
            (folder / name / "gear.py").write_text(code)

    return SimpleNamespace(folder=folder, add=add)


def gears_of(*roots):
    return GearSkills(SkillCode(SkillFolders(*roots)))


def refused(*roots):
    with pytest.raises(ValidationError) as error:
        gears_of(*roots)
    assert error.value.code in ("invalid_master_skill", "invalid_skill_code")
    return error.value.message


def test_khai_finds_its_gears_in_the_folders_of_their_skills():
    gears = gears_of(SKILLS_ROOT).at(GearSite(None, None))
    assert [(gear.name, gear.skill.name) for gear in gears] == [
        ("data", "data-gear"),
        ("hpo", "hpo-gear"),
        ("model", "model-gear"),
    ]
    assert gears.main.name == "data" and [gear.name for gear in gears.extra] == ["hpo", "model"]


def test_a_new_folder_is_a_new_gear(skills):
    skills.add("polish", "polish")
    skills.add("trim", "cut", PUSHY)
    gears = gears_of(SKILLS_ROOT, skills.folder).at(GearSite(None, None))
    assert [gear.name for gear in gears] == ["data", "cut", "hpo", "model", "polish"]  # by ``order``
    assert gears.of("cut-2") is gears.of("cut")


def test_two_skills_cannot_have_the_same_gear(skills):
    skills.add("tuning", "hpo")
    assert refused(SKILLS_ROOT, skills.folder) == (
        "The skills hpo-gear and tuning both have the gear hpo. A plan needs one of them"
    )


def test_one_gear_does_the_work_that_a_request_describes(skills):
    said = "One skill needs the gear that does the work of a request (takes_workflow), but "
    assert refused(skills.folder) == f"{said}none does"
    skills.add("polish", "polish", f"{OWN}\nclass Gear(general.Gear):\n    takes_workflow = True\n")
    assert refused(SKILLS_ROOT, skills.folder) == f"{said}these do: data-gear, polish"


@pytest.mark.parametrize(
    ("code", "problem"),
    [
        ("Gear = 3\n", "Gear in gear.py of the skill polish has to be a class that extends"),
        ("class Gear:\n    pass\n", "Gear in gear.py of the skill polish has to be a class that extends"),
        ("def polish():\n    pass\n", "Gear"),
        ("import no_such_package\n", "no_such_package"),
    ],
    ids=["no class", "another class", "nothing with this name", "it cannot be loaded"],
)
def test_a_wrong_file_is_refused_with_its_skill(skills, code, problem):
    skills.add("polish", "polish", code)
    message = refused(SKILLS_ROOT, skills.folder)
    assert problem in message and "polish" in message


# ---- when a gear may run -----------------------------------------------------------------------------------
@pytest.fixture
def polish(skills, tmp_path):
    """A site with a gear that has no code of its own."""
    skills.add("polish", "polish")
    desk = CvDesk(tmp_path / "site")
    desk.use_gears(gears_of(SKILLS_ROOT, skills.folder))
    return desk


@pytest.fixture
def pushy(skills, tmp_path):
    """A site with a gear that wants to run after every other one."""
    skills.add("polish", "polish", PUSHY)
    desk = CvDesk(tmp_path / "site")
    desk.use_gears(gears_of(SKILLS_ROOT, skills.folder))
    return desk


def test_a_gear_that_the_user_has_not_approved_never_runs(pushy):
    assert offers(pushy, {}, made(0.5), data=MODEL) == []
    # not wanted is not approved either
    assert offers(pushy, {"gears": {"polish": None}}, made(0.5), data=MODEL) == []


def test_a_gear_without_code_has_something_to_do_once_for_each_best_model(polish):
    wanted, data = {"gears": {"polish": {}}}, made(0.5)
    assert offers(polish, wanted, data, data=MODEL) == [("polish", MODEL, "data")]
    # it has made nothing, or no better model: once more would do the same again
    assert offers(polish, wanted, data, ran("polish", 2), data=MODEL, polish=MODEL) == []
    assert offers(polish, wanted, data, made(0.4, "polish", 2), data=MODEL, polish=MODEL) == []
    # its own model is the best one now
    assert offers(polish, wanted, data, made(0.6, "polish", 2), data=MODEL, polish=MODEL) == []
    # another gear has made a better model since
    better = [data, made(0.6, "polish", 2), made(0.7, "hpo", 3)]
    models = {"data": MODEL, "polish": MODEL, "hpo": MODEL}
    assert offers(polish, wanted, *better, **models) == [("polish-2", MODEL, "hpo")]


def test_a_plan_can_begin_with_any_gear_that_reads_no_other_one(polish):
    """No code says which one comes first. The plan supervisor chooses."""
    wanted = {"gears": {"polish": {}}}
    assert offers(polish, wanted) == [("data", MODEL, None), ("polish", MODEL, None)]
    # the work that the user has described is still to do after it
    assert offers(polish, wanted, ran("polish"), polish=MODEL) == [("data", MODEL, None)]


def test_a_gear_can_say_itself_when_it_runs(pushy):
    wanted = {"gears": {"polish": {}}}
    assert ("polish", MODEL, "data") in offers(pushy, wanted)
    again = offers(pushy, wanted, made(0.5), ran("polish", 2), data=MODEL, polish=MODEL)
    assert again == [("polish-2", MODEL, "data")]


def test_a_plan_never_tries_more_models_than_approved(pushy, monkeypatch):
    offer = Offer("data-2", MODEL, None, "one more")
    monkeypatch.setattr(pushy.requests.gears.main, "offers", lambda now: iter([offer]))
    assert offers(pushy, {}, made(0.5), data=MODEL) == []


# ---- a gear without Python code ----------------------------------------------------------------------------
CARD = """apiVersion: khai.skill/v1
name: relabel
version: 1.0.0
description: Correct the labels.
task:
  type: docker
  image: pytorch
  command:
    - python3
    - relabel.py
    - "--best=${inputs.best}"
    - "--labels=${inputs.labels}"
    - "--images=${inputs.images}"
    - "--share=${with.share}"
    - "--rounds=${with.rounds}"
inputs:
  best: {format: model-checkpoint}
  labels: {format: file}
  images: {format: folder}
params:
  share: {type: number, min: 0, max: 1, description: The share of the labels to look at}
  rounds: {type: integer, min: 1, max: 5, default: 2}
outputs: {score: {type: json, path: score.json}}
"""
FILE = """apiVersion: khai.workflow/v1
kind: Workflow
metadata: {name: relabel, plan: plan-1, gear: relabel, skill: relabel-gear}
steps:
  - id: relabel
    uses: relabel
    inputs:
      best: ${gears.data.best.checkpoint}
      labels: ${plan.data.labels}
      images: ${plan.data.proxy}
    with: {share: "${plan.share}", rounds: "${plan.times}"}
deliver: {score: "${steps.relabel.outputs.score}"}
"""


@pytest.fixture
def relabel(skills, tmp_path):
    """A site with a gear that is only a skill, which reads a file of the user."""
    for name, files in {
        "relabel": {"skill.yaml": CARD, "SKILL.md": "---\nname: relabel\ndescription: Correct.\n---\n"},
        "relabel-gear": {
            "workflow.yaml": FILE,
            "SKILL.md": "---\nname: relabel-gear\ndescription: Correct them.\ngear: relabel\n---\n",
        },
    }.items():
        (skills.folder / name).mkdir()
        for file, text in files.items():
            (skills.folder / name / file).write_text(text)
    desk = CvDesk(tmp_path / "site")
    desk.use_gears(gears_of(SKILLS_ROOT, skills.folder))
    desk.labels = desk.data / "labels.json"
    desk.labels.write_text("{}")
    return desk


def test_what_the_user_is_asked_comes_from_the_step_cards(relabel):
    asks = relabel.requests.gears.of("relabel").catalog()["asks"]
    assert set(asks) == {"data.labels", "share", "times"}  # the proxy set is one of the plan itself
    assert asks["share"]["max"] == 1 and "look at" in asks["share"]["description"]
    assert (asks["times"]["default"], asks["data.labels"]["format"]) == (2, "file")


def test_the_answers_are_completed_and_the_files_pinned(relabel):
    answers = {"share": 0.5, "data": {"labels": str(relabel.labels)}}
    draft = relabel.draft(gears={"relabel": answers})
    assert "gears.relabel.times = 2 (the default of the gear relabel)" in draft["defaults_applied"]
    limits = draft["summary"]["execution_constraints"]["gears"]["relabel"]
    assert (limits["share"], limits["times"]) == (0.5, 2)
    assert limits["data"]["labels"] == {
        "path": str(relabel.labels),
        "sha256": hashlib.sha256(b"{}").hexdigest(),
        "size_bytes": 2,
    }
    said = draft["summary"]["execution_disclosure"]
    assert f"the gear relabel (data.labels {relabel.labels}, share 0.5, times 2)" in said


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"share": 2}, "gears/relabel/share: "),
        ({"share": None}, "gears/relabel/share: the gear relabel needs an answer to this question (number)"),
        ({"colour": "red"}, "gears/relabel/colour: there is no such question"),
        ({"data": {"labels": "/etc/hostname"}}, "is outside the site's data store"),
        ({"data": {"labels": "labels.json"}}, "must be the full path of a file"),
        ({"data": None}, "gears/relabel/data/labels: the gear relabel needs the full path of a file"),
    ],
)
def test_a_wrong_answer_is_refused_in_code(relabel, change, problem):
    answers = {"share": 0.5, "data": {"labels": str(relabel.labels)}, **change}
    [found] = relabel.refused(gears={"relabel": answers})
    assert problem in found


def test_a_gear_waits_for_the_one_that_its_file_reads(relabel):
    wanted = {"gears": {"relabel": {"share": 0.5, "data": {"labels": str(relabel.labels)}}}}
    assert relabel.requests.gears.of("relabel").own.goes_on_from == "data"
    assert offers(relabel, wanted) == [("data", MODEL, None)]
    assert offers(relabel, wanted, made(0.5), data=MODEL) == [("relabel", MODEL, "data")]


def test_its_file_may_use_its_own_step_cards_and_the_answers(relabel):
    answers = {"share": 0.5, "data": {"labels": str(relabel.labels)}}
    new = relabel.plan(gears={"relabel": answers})
    work = PlannedWork.of_plan(new.spec, relabel.context.workflows)
    gear = relabel.requests.gears.of("relabel")
    assert gear.own.rounds is None and gear.reads(work) == frozenset()
    [(name, file)] = gear.files(work).items()
    assert (name, file["schema"], file["name"]) == ("data.labels", "file", "labels.json")
    assert gear.owns("relabel") and not gear.owns("data-gear/evaluate")


def test_a_file_that_has_changed_since_the_approval_is_refused(relabel, tmp_path):
    answers = {"share": 0.5, "data": {"labels": str(relabel.labels)}}
    new = relabel.plan(gears={"relabel": answers})
    work = PlannedWork.of_plan(new.spec, relabel.context.workflows)
    [file] = relabel.requests.gears.of("relabel").files(work).values()
    pinned = work.extra_gears["relabel"]["data"]["labels"]
    objects = ObjectStore(tmp_path / "objects")
    taken = take_in(objects, pinned, file, lambda text: None)
    assert objects.has(taken["sha256"]) and taken["name"] == "labels.json"
    relabel.labels.write_text('{"p1": "hat"}')
    with pytest.raises(ConflictError, match="is not the file any more"):
        take_in(ObjectStore(tmp_path / "others"), pinned, file, lambda text: None)


@pytest.mark.parametrize(
    ("old", "new", "problem"),
    [
        ("uses: relabel", "uses: re-label", "KHAI has no step card re-label"),
        ("deliver: {score", "delivers: {score", "workflow.yaml of the skill relabel-gear has problems"),
        ('share: "${plan.share}"', 'share: "${plan.share}-x"', "no step card says what that is"),
    ],
)
def test_files_that_do_not_fit_together_are_refused(relabel, skills, old, new, problem):
    file = skills.folder / "relabel-gear" / "workflow.yaml"
    file.write_text(FILE.replace(old, new))
    assert problem in refused(SKILLS_ROOT, skills.folder)

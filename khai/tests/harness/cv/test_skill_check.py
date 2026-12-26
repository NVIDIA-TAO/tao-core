# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``check_skills``: what is wrong with a skill, before a gateway loads it or a user asks for its step."""

import shutil

import pytest
from container_support import IMAGE
from cv_gateway_support import EXAMPLES, site_config
from cv_plan_support import SITE_CONFIG

from khai.core.errors import ValidationError
from khai.harness.cv.plan.gateway import CvPlans
from khai.harness.cv.site import CvConfig
from khai.harness.cv.skill_check import ERROR, NOTE, OK, check_skills
from khai.harness.skills import SKILLS_ROOT

ALLOW = "each worker has to allow its image: KHAI_ALLOWED_IMAGES={} at its setup"
READABLE = "an agent can read it"
RUNS = "runs a program in the image label_check (min_score 0.25; 1 GPU)"


@pytest.fixture
def mine(tmp_path):
    """Changes the example ``label-check``: each pair of texts goes into the file that has the first one."""
    folder = tmp_path / "my-skills" / "label-check"
    shutil.copytree(EXAMPLES / "label-check", folder)

    def change(*changes):
        for old, new in changes:
            files = [file for file in (folder / "skill.yaml", folder / "SKILL.md") if old in file.read_text()]
            assert files, f"no file has {old!r}"
            files[0].write_text(files[0].read_text().replace(old, new, 1))
        return folder

    return change


def config(folder, *, skills=("my-skills",), images=("label_check",)):
    return site_config(
        folder, skills=[folder / one for one in skills], images={name: IMAGE for name in images}
    )


def lines(found, level=None):
    """The answer as tuples; with a ``level``, the texts of that level only."""
    if level is None:
        return [(one.level, one.about, one.text) for one in found]
    return [one.text for one in found if one.level == level]


def refused(make):
    with pytest.raises(ValidationError) as error:
        make()
    return error.value


# ---- a skill that is right ---------------------------------------------------------------------------------
def test_the_example_has_no_mistake(tmp_path, mine):
    mine()
    assert lines(check_skills(config(tmp_path))) == [
        (OK, "label-check/SKILL.md", READABLE),
        (OK, "label-check", RUNS),
        (NOTE, "label-check", ALLOW.format(IMAGE.partition("@")[0])),
        (OK, "site.json", "the gateway loads this skill when it starts"),
    ]


def test_every_skill_of_khai_passes(tmp_path):
    """They have the rules, the servers and the test set that a skill of a site cannot have."""
    found = check_skills(config(tmp_path, skills=(), images=()), SKILLS_ROOT)
    assert lines(found, ERROR) == []
    assert {(one.about, one.text.partition(",")[0]) for one in found if one.level == NOTE} == {
        ("deft-analyze", "it calls vision_model"),
        ("deft-generate", "it calls image_checker"),
        ("deft-review", "its agent runs scripts"),
    }
    assert {one.about for one in found} >= {"deft/SKILL.md", "deft-mine", "deft-review", "model-ladder/pick"}
    texts = {one.about: one.text for one in found if one.level == OK}
    assert texts["deft-route"] == "runs the rule deft.route of KHAI (no GPU)"
    assert texts["deft-review"] == "an agent does it (no GPU)"
    assert texts["deft-train/train"].endswith("hyperparameters null; as many GPUs as the plan gets)")
    assert "site.json" not in texts


# ---- which skills ------------------------------------------------------------------------------------------
def test_a_folder_can_have_several_skills(tmp_path, mine):
    folder = mine()
    shutil.copytree(folder, folder.with_name("word-check"))
    for name in ("SKILL.md", "skill.yaml"):
        text = (folder / name).read_text().replace("name: label-check", "name: word-check")
        (folder.with_name("word-check") / name).write_text(
            text.replace("uses: label-check", "uses: word-check")
        )
    (folder.parent / "README.md").write_text("what these are")
    (folder.parent / ".git").mkdir()
    both = check_skills(config(tmp_path))
    assert lines(both) == lines(check_skills(config(tmp_path), folder.parent))
    assert [one.about for one in both if one.level == OK and "SKILL" in one.about] == [
        "label-check/SKILL.md",
        "word-check/SKILL.md",
    ]
    one = check_skills(config(tmp_path), folder)
    assert lines(one) == lines(both)[:4]


def test_every_folder_beside_a_skill_has_to_be_one(tmp_path, mine):
    """The gateway does not start with a folder that is none."""
    folder = mine().with_name("notes")
    folder.mkdir()
    wrong = [(ERROR, "notes/SKILL.md", "The skill 'notes' is invalid: it has no SKILL.md")]
    for found in (check_skills(config(tmp_path)), check_skills(config(tmp_path), folder.parent)):
        assert [one for one in lines(found) if one[0] == ERROR] == wrong


def test_it_says_when_there_is_no_skill(tmp_path):
    site = config(tmp_path, skills=(), images=())
    error = refused(lambda: check_skills(site))
    assert error.code == "no_skill"
    assert error.message == (
        f"{tmp_path / 'site.json'} names no folder with skills of the site. Name one:"
        " khai workflow check <folder>"
    )
    error = refused(lambda: check_skills(site, tmp_path / "gone"))
    assert (error.code, error.message) == ("no_skill", f"There is no folder {tmp_path / 'gone'}")
    (tmp_path / "empty" / "notes").mkdir(parents=True)
    error = refused(lambda: check_skills(site, tmp_path / "empty"))
    assert error.code == "no_skill"
    assert error.message.startswith(f"There is no skill in {tmp_path / 'empty'}. ")


# ---- the site file -----------------------------------------------------------------------------------------
def test_it_says_what_to_write_in_the_site_file(tmp_path, mine):
    """Before the admin has told the site, a missing image is no mistake of the skill."""
    folder, file = mine(), tmp_path / "site.json"
    text = f"the gateway does not load this skill yet. Write in {file}: "
    skills = '"skills": {"extra": ["my-skills"]}'
    image = '"images": {"label_check": "<its repository>@sha256:<its digest>"}'
    told = check_skills(config(tmp_path, skills=()), folder)
    assert lines(told)[1:] == [
        (OK, "label-check", RUNS),
        (NOTE, "label-check", ALLOW.format(IMAGE.partition("@")[0])),
        (NOTE, "site.json", f"{text}{skills}. Then check it again"),
    ]
    file.unlink()
    assert lines(check_skills(CvConfig.load(SITE_CONFIG, tmp_path), folder))[1:] == [
        (OK, "label-check", RUNS),
        (NOTE, "site.json", f'{text}"plans": "workflows", {skills}, {image}. Then check it again'),
    ]


def test_a_folder_that_is_not_beside_the_site_file_has_its_whole_path(tmp_path):
    (tmp_path / "work").mkdir()
    found = check_skills(config(tmp_path / "work", skills=()), EXAMPLES / "label-check")
    assert f'"skills": {{"extra": ["{EXAMPLES}"]}}. Then' in found[-1].text


def test_a_skill_that_the_scripts_of_agents_may_change_is_refused(tmp_path, mine):
    folder = mine()
    there = tmp_path / "derived" / "my-skills"
    shutil.copytree(folder.parent, there)
    found = check_skills(config(tmp_path, skills=()), there / "label-check")
    assert lines(found, ERROR) == [
        f"the gateway does not load this skill: agents' scripts may change what is in {tmp_path / 'derived'}."
        " Put the skills into another folder"
    ]
    error = refused(lambda: check_skills(config(tmp_path, skills=("derived/my-skills",))))
    assert error.code == "invalid_config"
    assert "agents' scripts may change what is in" in error.message


# ---- what the gateway refuses at its start -----------------------------------------------------------------
@pytest.mark.parametrize(
    "change, about, text",
    [
        (
            ("name: label-check\ndescription: >-", "name: label\ndescription: >-"),
            "label-check/SKILL.md",
            "name",
        ),
        (("version: 1.0.0\n", ""), "label-check/skill.yaml", "version"),
        (("format: khai.selection}  #", "form: khai.selection}  #"), "label-check/skill.yaml", "form"),
        (("  - --pool=${inputs.pool}\n", ""), "label-check/skill.yaml", "pool"),
    ],
)
def test_what_keeps_the_gateway_from_starting_is_an_error(tmp_path, mine, change, about, text):
    mine(change)
    site = config(tmp_path)
    found = [one for one in check_skills(site) if one.level == ERROR]
    assert {one.about for one in found} == {about}
    assert text in found[0].text


def test_every_mistake_of_a_card_has_its_own_line(tmp_path, mine):
    mine(("version: 1.0.0\n", ""), ("gpu: 1", "gpus: 1"), ("timeout: 1h", "timeout: soon"))
    found = [one for one in check_skills(config(tmp_path)) if one.level == ERROR]
    assert len(found) == 3
    assert all(one.about == "label-check/skill.yaml" for one in found)


def test_a_skill_without_instructions_is_refused(tmp_path, mine):
    (mine() / "SKILL.md").unlink()
    found = lines(check_skills(config(tmp_path)))
    assert [one[:2] for one in found] == [
        (ERROR, "label-check/SKILL.md"),
        (OK, "label-check"),
        (NOTE, "label-check"),
        (OK, "site.json"),
    ]


def test_a_name_that_khai_uses_is_refused(tmp_path, mine):
    folder = mine().rename(tmp_path / "my-skills" / "deft-mine")
    for file in ("SKILL.md", "skill.yaml"):
        (folder / file).write_text(
            (folder / file).read_text().replace("name: label-check", "name: deft-mine")
        )
    found = check_skills(config(tmp_path, skills=()), folder)
    assert lines(found)[0] == (
        ERROR,
        "deft-mine",
        f"{SKILLS_ROOT / 'deft-mine'} has this name already. Choose another one",
    )
    for name in ("data", "models"):
        (tmp_path / name).mkdir()
    assert refused(lambda: CvPlans(config(tmp_path), None, None, None)).code == "invalid_step_card"
    assert refused(lambda: check_skills(config(tmp_path))).code == "invalid_step_card"


# ---- what only shows when a user asks for the step ---------------------------------------------------------
def errors(tmp_path, mine, *changes, **site):
    mine(*changes)
    found = check_skills(config(tmp_path, **site))
    assert {one.about for one in found if one.level == ERROR} <= {"label-check"}
    assert (OK, "label-check") not in {(one.level, one.about) for one in found}
    return lines(found, ERROR)


def test_an_image_that_the_site_does_not_have(tmp_path, mine):
    assert errors(tmp_path, mine, images=("other",)) == [
        "this site has no image label_check. It has pytorch, deploy, data_services and other"
    ]


@pytest.mark.parametrize(
    "change, text",
    [
        (
            ("{format: khai.selection}", "{format: khai.selecton}"),
            "its input selection takes khai.selecton, but no step gives that. Do you mean khai.selection?",
        ),
        (
            ("{format: khai.selection}", "{format: words}"),
            "its input selection takes words, but no step gives that.",
        ),
        (
            ("{format: khai.selection, path", "{format: khai.selections, path"),
            "its output selection has the format khai.selections, but no step takes that."
            " Do you mean khai.selection?",
        ),
        (
            ("retry:", "after: [deft-mined]\nretry:"),
            "it comes after deft-mined, but there is no such step. Do you mean deft-mine?",
        ),
        (
            ("default: 0.25", "default: '${plan.modle}'"),
            "it needs ${plan.modle}, but a plan has no such value. Do you mean ${plan.model}?",
        ),
        (
            ("default: 0.25", "default: '${plan.colour}'"),
            "it needs ${plan.colour}, but a plan has no such value.",
        ),
        (
            ("default: 0.25", "default: '${plan.data.benchmark}'"),
            "it reads the test set (${plan.data.benchmark}), which only the score at the end may do",
        ),
        (
            ("default: 0.25", "default: '${plan.data}'"),
            "it reads the test set (${plan.data}), which only the score at the end may do",
        ),
        (("scripts/check.py", "scripts/chek.py"), "the skill has no file scripts/chek.py"),
        (
            ("pool: {format: khai.dataset.v1}", "pool: {format: khai.dataset.v1, added_by: khai}"),
            "its input pool is for KHAI to add, but KHAI adds nothing to a step of the site",
        ),
    ],
)
def test_a_mistake_in_the_card(tmp_path, mine, change, text):
    change = (change[0], change[1])
    if "default" in change[0]:
        assert errors(tmp_path, mine, ("type: number\n    min: 0\n    max: 1", "type: string"), change) == [
            text
        ]
    else:
        assert errors(tmp_path, mine, change) == [text]


def test_a_value_of_the_plan_that_there_is(tmp_path, mine):
    change = (
        "type: number\n    min: 0\n    max: 1\n    default: 0.25",
        "type: string\n    default: '${plan.data.proxy}'",
    )
    mine(change)
    found = check_skills(config(tmp_path))
    assert lines(found, ERROR) == []
    assert found[1].text == "runs a program in the image label_check (min_score ${plan.data.proxy}; 1 GPU)"


def test_steps_of_the_same_site_can_give_each_other_a_format_of_their_own(tmp_path, mine):
    """The format has a name that KHAI does not know."""
    folder = mine()
    other = shutil.copytree(folder, folder.with_name("word-check"))
    for file in (other / "SKILL.md", other / "skill.yaml"):
        text = file.read_text().replace("label-check", "word-check")
        file.write_text(
            text.replace("selection: {format: khai.selection}", "selection: {format: site.words.v1}")
        )
    mine(("{type: json, path: report.json}", "{format: site.words.v1, path: report.json}"))
    assert lines(check_skills(config(tmp_path)), ERROR) == []
    shutil.rmtree(folder)
    assert lines(check_skills(config(tmp_path)), ERROR) == [
        "its input selection takes site.words.v1, but no step gives that."
    ]


# ---- things to know ----------------------------------------------------------------------------------------
def test_a_setting_without_a_default(tmp_path, mine):
    mine(("    default: 0.25\n", ""))
    assert check_skills(config(tmp_path))[1].text == (
        "runs a program in the image label_check (the user has to give min_score; 1 GPU)"
    )


@pytest.mark.parametrize(
    "gpu, text", [("0", "no GPU"), ("2", "2 GPUs"), ("plan", "as many GPUs as the plan gets")]
)
def test_the_gpus(tmp_path, mine, gpu, text):
    mine(("gpu: 1", f"gpu: {gpu}"))
    assert check_skills(config(tmp_path))[1].text.endswith(f"(min_score 0.25; {text})")


def test_the_servers(tmp_path, mine):
    mine(("network: none", "network: [vision_model]"))
    assert "it calls vision_model, so the gateway needs that in its settings (/model)" in lines(
        check_skills(config(tmp_path)), NOTE
    )


def test_an_image_of_khai_needs_nothing_from_the_workers(tmp_path, mine):
    mine(("image: label_check", "image: pytorch"))
    assert lines(check_skills(config(tmp_path, images=())), NOTE) == []


@pytest.mark.parametrize(
    "where, needs, text",
    [
        ("gateway", "", "its agent runs scripts, so the gateway needs a sandbox for them"),
        (
            "gpu",
            "    image: label_check\n",
            "its agent runs scripts on a worker, so one has to allow that: KHAI_AGENT_SANDBOXES=true at its"
            " setup",
        ),
    ],
)
def test_the_sandbox_of_an_agent(tmp_path, mine, where, needs, text):
    folder = mine()
    (folder / "skill.yaml").write_text(f"""\
apiVersion: khai.skill/v1
name: label-check
version: 1.0.0
description: Look at the mined rows.
task:
    type: agent
{needs}    tools: [exec_python, write_output, submit_result]
requirements: {{gpu: {int(where == "gpu")}, sandbox: {where}}}
inputs:
    selection: {{format: khai.selection}}
    pool: {{format: khai.dataset.v1}}
outputs:
    selection: {{format: khai.selection}}
""")
    found = check_skills(config(tmp_path))
    assert lines(found, ERROR) == []
    assert text in lines(found, NOTE)
    assert found[1].text == f"an agent does it ({'1 GPU' if where == 'gpu' else 'no GPU'})"


def test_a_skill_without_a_step_only_explains(tmp_path, mine):
    (mine() / "skill.yaml").unlink()
    assert lines(check_skills(config(tmp_path)))[:2] == [
        (OK, "label-check/SKILL.md", READABLE),
        (NOTE, "label-check", "it has no skill.yaml, so it only explains something to an agent"),
    ]


# ---- the YAML in SKILL.md ----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "change, text",
    [
        (
            ("    selection: ${steps.mine", "    rows: ${steps.mine"),
            [
                "its YAML gives label-check the input rows. The card has selection, pool",
                "its YAML gives label-check no input selection",
            ],
        ),
        (
            ("- id: collect", "  with: {min: 0.3}\n- id: collect"),
            ["its YAML gives label-check the setting min. The card has min_score"],
        ),
        (
            ("${steps.clean.outputs.selection}", "${steps.clean.outputs.rows}"),
            ["its YAML reads ${steps.clean.outputs.rows}. The card has the outputs selection, report"],
        ),
    ],
)
def test_the_yaml_in_the_instructions_has_to_fit_the_card(tmp_path, mine, change, text):
    mine(change)
    found = [one for one in check_skills(config(tmp_path)) if one.level == ERROR]
    assert [one.text for one in found] == text
    assert {one.about for one in found} == {"label-check/SKILL.md"}


@pytest.mark.parametrize(
    "wrong, text",
    [
        ("${clean.outputs.selection}", "its YAML: ${clean.outputs.selection} points nowhere: "),
        ("${step.outputs}", "its YAML has ${step.outputs}, but that is only for a step card"),
        (
            "${steps.clean.output.selection}",
            "its YAML reads ${steps.clean.output.selection}. The card has the outputs selection, report",
        ),
        ("${steps.clean}", "its YAML reads ${steps.clean}. The card has the outputs selection, report"),
        (
            "${steps.clean.outputs}",
            "its YAML reads ${steps.clean.outputs}. The card has the outputs selection, report",
        ),
    ],
)
def test_a_wrong_reference_in_the_yaml(tmp_path, mine, wrong, text):
    mine(("${steps.clean.outputs.selection}", wrong))
    (found,) = lines(check_skills(config(tmp_path)), ERROR)
    assert found.startswith(text)


def test_the_yaml_may_leave_out_what_the_card_does_not_need(tmp_path, mine):
    """An input that is optional, or that only a loop needs. And a method has settings of its own."""
    mine(
        ("{format: khai.dataset.v1}", "{format: khai.dataset.v1, required: in_loop}"),
        ("    pool: ${steps.pool.outputs.dataset}\n- id: collect", "  with: {depth: 3}\n- id: collect"),
        ("outputs:\n", "params_from: mining\noutputs:\n"),
    )
    assert lines(check_skills(config(tmp_path)), ERROR) == []


def test_a_mistake_in_the_yaml_is_told_once(tmp_path, mine):
    """Also when the same block uses the step twice."""
    again = "- id: again\n  uses: label-check\n  inputs: {rows: '${clean.rows}'}\n- id: collect"
    mine(("- id: collect", again))
    found = lines(check_skills(config(tmp_path)), ERROR)
    assert len(found) == len(set(found)) == 4


def test_other_yaml_in_the_instructions_is_not_checked(tmp_path, mine):
    folder = mine()
    with (folder / "SKILL.md").open("a") as file:
        file.write("\n```yaml\nwords: [a, b]\n```\n\n- a list:\n\n  ```yaml\n  not: [yaml\n  ```\n")
    assert lines(check_skills(config(tmp_path)), ERROR) == []


def test_instructions_without_yaml_are_a_note(tmp_path, mine):
    folder = mine()
    text = (folder / "SKILL.md").read_text()
    before, _, after = text.partition("```yaml")
    (folder / "SKILL.md").write_text(before + after.partition("```\n")[2])
    assert "SKILL.md has no YAML with this step, so the plan supervisor must guess where it goes" in lines(
        check_skills(config(tmp_path)), NOTE
    )

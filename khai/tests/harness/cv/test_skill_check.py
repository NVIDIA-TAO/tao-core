# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``check_skills``: what is wrong with a skill, before a gateway loads it or a user asks for its step."""

import shutil

import pytest
from container_support import IMAGE
from cv_gateway_support import EXAMPLES, site_config
from skill_support import with_own

from khai.core.errors import ValidationError
from khai.harness.cv.findings import ERROR, NOTE, OK
from khai.harness.cv.skill_check import check_skills
from khai.harness.skills import SKILLS_ROOT, load_skills

LOADED = "the gateway loads this skill when it starts"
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


def check(folder, name=None, *, is_loaded=True, images=("label_check",), models=None):
    """What there is to say on a site of its own in ``folder``: of the skill or the folder ``name``, or of
    every skill that KHAI does not bring along. ``is_loaded``: the skills of ``mine`` were copied to KHAI's
    own. ``images``: the names that an admin has added to the front matter of ``data-gear``."""
    own = [folder / "my-skills"] if is_loaded and (folder / "my-skills").is_dir() else []
    root = with_own(folder / "skills", own, dict.fromkeys(images, IMAGE), models)
    return check_skills(site_config(folder), name, root)


def lines(found, level=None):
    """The answer as tuples; with a ``level``, the texts of that level only."""
    if level is None:
        return [(one.level, one.about, one.text) for one in found]
    return [one.text for one in found if one.level == level]


def refused(make):
    with pytest.raises(ValidationError) as error:
        make()
    return error.value


def test_a_rule_that_khai_does_not_know(tmp_path):
    folder = tmp_path / "changed" / "data-gear/route"
    shutil.copytree(SKILLS_ROOT / "data-gear/route", folder)
    card = folder / "skill.yaml"
    card.write_text(card.read_text().replace("rule: deft.route", "rule: deft.rout"))
    assert (
        "KHAI knows no rule deft.rout. Do you mean deft.route? Leave the line out for a rule of your own"
        in lines(check(tmp_path, folder, is_loaded=False, images=()), ERROR)
    )


# ---- a skill that is right ---------------------------------------------------------------------------------
def test_the_example_has_no_mistake(tmp_path, mine):
    mine()
    assert lines(check(tmp_path)) == [
        (OK, "label-check/SKILL.md", READABLE),
        (OK, "label-check", RUNS),
        (OK, "label-check", LOADED),
    ]


def test_every_skill_of_khai_passes(tmp_path):
    """They have the rules, the servers and the test set that a skill of a site cannot have."""
    found = check_skills(site_config(tmp_path), SKILLS_ROOT)
    assert lines(found, ERROR) == []
    assert {(one.about, one.text.partition(",")[0]) for one in found if one.level == NOTE} == {
        ("data-gear/analyze", "it calls vision_model"),
        ("data-gear/generate", "it calls image_checker"),
        ("data-gear/review", "its agent runs scripts"),
    }
    assert {one.about for one in found} >= {
        "data-gear/SKILL.md",
        "data-gear/mine",
        "data-gear/review",
        "model-gear/quantize",
    }
    texts = {one.about: one.text for one in found if one.level == OK}
    assert texts["data-gear/route"] == "calls scripts/route.py:route inside KHAI (no GPU)"
    assert texts["data-gear/review"] == "an agent does it (no GPU)"
    assert texts["data-gear/train/train"].endswith("hyperparameters null; as many GPUs as the plan gets)")
    assert LOADED not in texts.values()


# ---- a gear ------------------------------------------------------------------------------------------------
@pytest.fixture
def polish(tmp_path):
    """The example of a gear, beside no other skill."""
    return shutil.copytree(EXAMPLES.parent / "own-gear" / "polish", tmp_path / "gears" / "polish")


def test_a_gear_says_what_it_runs_and_asks(tmp_path, polish):
    [readable, what, place] = lines(check(tmp_path, polish, is_loaded=False))
    assert readable == (OK, "polish/SKILL.md", READABLE)
    assert what == (
        OK,
        "polish",
        "the gear polish, for after the DEFT loop. It runs data-gear/data/snapshot,"
        " data-gear/data/check_disjoint, data-gear/train/train, data-gear/evaluate and"
        " data-gear/keep-best/keep. The user can give extra_epochs",
    )
    assert place[0] == NOTE and "the gateway does not load this skill yet" in place[2]


@pytest.mark.parametrize(
    ("file", "old", "new", "problem"),
    [
        (
            "SKILL.md",
            "gear: polish",
            "gear: hpo",
            "another skill has the gear hpo already. Choose another name",
        ),
        (
            "workflow.yaml",
            "uses: data-gear/evaluate",
            "uses: data-gear/evalu",
            "KHAI has no step card data-gear/evalu",
        ),
        ("SKILL.md", "gear: polish", "gear: polish\ncode: gear.py", "gear.py"),
    ],
)
def test_a_gear_that_no_plan_can_have(tmp_path, polish, file, old, new, problem):
    path = polish / file
    path.write_text(path.read_text().replace(old, new))
    assert any(problem in one for one in lines(check(tmp_path, polish, is_loaded=False), ERROR))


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
    both = check(tmp_path)
    one = check_skills(site_config(tmp_path), tmp_path / "skills" / "label-check", tmp_path / "skills")
    assert len(one) == 3
    assert lines(one) == lines(both)[:3]
    beside = lines(check(tmp_path, folder.parent, is_loaded=False))
    assert [one for one in beside if "the gateway " not in one[2]] == [
        one for one in lines(both) if "the gateway " not in one[2]
    ]
    assert [one.about for one in both if one.level == OK and "SKILL" in one.about] == [
        "label-check/SKILL.md",
        "word-check/SKILL.md",
    ]


def test_every_folder_beside_a_skill_has_to_be_one(tmp_path, mine):
    """The gateway does not start with a folder that is none."""
    folder = mine().with_name("notes")
    folder.mkdir()
    wrong = [(ERROR, "notes/SKILL.md", "The skill 'notes' is invalid: it has no SKILL.md")]
    found = check(tmp_path, folder.parent, is_loaded=False)
    assert [one for one in lines(found) if one[0] == ERROR] == wrong
    assert lines(check(tmp_path), ERROR) == [wrong[0][2]]
    assert "it has no SKILL.md" in refused(lambda: load_skills(tmp_path / "skills")).message


def test_it_says_when_there_is_no_skill(tmp_path):
    error = refused(lambda: check(tmp_path))
    assert error.code == "no_skill"
    assert error.message == (
        f"{tmp_path / 'skills'} has only the skills that KHAI brings along. Name another one:"
        " khai workflow check <folder>"
    )
    error = refused(lambda: check(tmp_path, tmp_path / "gone"))
    assert (error.code, error.message) == ("no_skill", f"There is no folder {tmp_path / 'gone'}")
    (tmp_path / "empty" / "notes").mkdir(parents=True)
    error = refused(lambda: check(tmp_path, tmp_path / "empty"))
    assert error.code == "no_skill"
    assert error.message.startswith(f"There is no skill in {tmp_path / 'empty'}. ")


# ---- the place of the skill --------------------------------------------------------------------------------
def test_it_says_what_there_is_to_do_before_the_gateway_loads_it(tmp_path, mine):
    """Until then, a missing image is no mistake of the skill."""
    folder, root = mine(), tmp_path / "skills"
    copy = f"the gateway does not load this skill yet. Copy its folder to {root}"
    assert lines(check(tmp_path, folder, is_loaded=False))[1:] == [
        (OK, "label-check", RUNS),
        (NOTE, "label-check", f"{copy}. Then check it again"),
    ]
    write = (
        f"Write in the front matter of {root / 'data-gear' / 'SKILL.md'}:"
        " images: {label_check: <its address>}"
    )
    assert lines(check(tmp_path, folder, is_loaded=False, images=()))[1:] == [
        (OK, "label-check", RUNS),
        (NOTE, "label-check", f"{copy}. {write}. Then check it again"),
    ]
    assert lines(check(tmp_path, images=()))[1:] == [
        (
            ERROR,
            "label-check",
            "the master skill names no image label_check. It has pytorch, data_services, deploy,"
            " pytorch_int8 and deploy_jetson",
        ),
        (NOTE, "label-check", f"{write}. Then check it again"),
    ]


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
    folder = mine(change)
    found = [one for one in check(tmp_path, folder, is_loaded=False) if one.level == ERROR]
    assert {one.about for one in found} == {about}
    assert text in found[0].text
    if about.endswith("skill.yaml"):
        assert refused(lambda: check(tmp_path)).code == "invalid_step_card"


def test_every_mistake_of_a_card_has_its_own_line(tmp_path, mine):
    folder = mine(("version: 1.0.0\n", ""), ("gpu: 1", "gpus: 1"), ("timeout: 1h", "timeout: soon"))
    found = [one for one in check(tmp_path, folder, is_loaded=False) if one.level == ERROR]
    assert len(found) == 3
    assert all(one.about == "label-check/skill.yaml" for one in found)


def test_a_skill_without_instructions_is_refused(tmp_path, mine):
    folder = mine()
    (folder / "SKILL.md").unlink()
    found = lines(check(tmp_path, folder, is_loaded=False))
    assert [one[:2] for one in found] == [
        (ERROR, "label-check/SKILL.md"),
        (OK, "label-check"),
        (NOTE, "label-check"),
    ]


def test_a_name_that_khai_uses_is_refused(tmp_path, mine):
    folder = mine().rename(tmp_path / "my-skills" / "run-code")
    for file in ("SKILL.md", "skill.yaml"):
        (folder / file).write_text(
            (folder / file).read_text().replace("name: label-check", "name: run-code")
        )
    found = check(tmp_path, folder, is_loaded=False)
    assert lines(found)[0] == (
        ERROR,
        "run-code",
        f"{tmp_path / 'skills' / 'run-code'} has this name already. Choose another one",
    )


def test_a_step_that_somebody_has_put_into_a_gear(tmp_path, mine):
    """Its name has both folders, and it is no skill of KHAI, though the gear is."""
    folder = mine()
    root = with_own(tmp_path / "skills", images={"label_check": IMAGE})
    inside = shutil.copytree(folder, root / "data-gear" / folder.name)
    found = check_skills(site_config(tmp_path), None, root)
    assert lines(found, ERROR) == []
    assert (OK, "data-gear/label-check", LOADED) in lines(found)
    assert {one.about.partition("/skill")[0] for one in found} <= {
        "data-gear/label-check",
        "data-gear/label-check/SKILL.md",
    }
    assert check_skills(site_config(tmp_path), inside, root) == found
    (tmp_path / "new" / "data-gear").mkdir(parents=True)
    shutil.copy(root / "data-gear" / "SKILL.md", tmp_path / "new" / "data-gear")
    new = shutil.copytree(folder, tmp_path / "new" / "data-gear" / "caption-check")
    for file in ("SKILL.md", "skill.yaml"):
        (new / file).write_text((new / file).read_text().replace("label-check", "caption-check"))
    place = check_skills(site_config(tmp_path), new, root)[-1]
    assert place.about == "data-gear/caption-check"
    assert f"Copy its folder to {root / 'data-gear'}. " in place.text


# ---- what only shows when a user asks for the step ---------------------------------------------------------
def errors(tmp_path, mine, *changes, **site):
    mine(*changes)
    found = check(tmp_path, **site)
    assert {one.about for one in found if one.level == ERROR} <= {"label-check"}
    assert not [text for text in lines(found, OK) if text.startswith("runs a program")]
    return lines(found, ERROR)


def test_an_image_that_the_site_does_not_have(tmp_path, mine):
    assert errors(tmp_path, mine, images=("other",)) == [
        "the master skill names no image label_check. It has pytorch, data_services, deploy, other,"
        " pytorch_int8 and deploy_jetson"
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
            ("retry:", "after: [data-gear/mined]\nretry:"),
            "it comes after data-gear/mined, but there is no such step. Do you mean data-gear/mine?",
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
        (
            ("default: 0.25", "default: '${plan.data.proxy}'"),
            "its command reads ${plan.data.proxy}, which is no text and no number. It has to be an input of"
            " the step",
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
        "type: string\n    default: '${plan.methods.mining}'",
    )
    mine(change)
    found = check(tmp_path)
    assert lines(found, ERROR) == []
    settings = "min_score ${plan.methods.mining}"
    assert found[1].text == f"runs a program in the image label_check ({settings}; 1 GPU)"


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
    assert lines(check(tmp_path), ERROR) == []
    shutil.rmtree(folder)
    assert lines(check(tmp_path), ERROR) == [
        "its input selection takes site.words.v1, but no step gives that."
    ]


# ---- things to know ----------------------------------------------------------------------------------------
def test_a_setting_without_a_default(tmp_path, mine):
    mine(("    default: 0.25\n", ""))
    assert check(tmp_path)[1].text == (
        "runs a program in the image label_check (the user has to give min_score; 1 GPU)"
    )


@pytest.mark.parametrize(
    "gpu, text", [("0", "no GPU"), ("2", "2 GPUs"), ("plan", "as many GPUs as the plan gets")]
)
def test_the_gpus(tmp_path, mine, gpu, text):
    mine(("gpu: 1", f"gpu: {gpu}"))
    assert check(tmp_path)[1].text.endswith(f"(min_score 0.25; {text})")


def test_the_servers(tmp_path, mine):
    mine(("network: none", "network: [vision_model]"))
    assert "it calls vision_model, so the gateway needs that in its settings (/model)" in lines(
        check(tmp_path), NOTE
    )


def test_an_image_of_khai_needs_nothing_from_the_workers(tmp_path, mine):
    mine(("image: label_check", "image: pytorch"))
    assert lines(check(tmp_path, images=()), NOTE) == []


@pytest.mark.parametrize(
    "where, needs, text",
    [
        ("gateway", "", "its agent runs scripts, so the gateway needs a sandbox for them"),
        (
            "gpu",
            "    image: label_check\n",
            "its agent runs scripts on a worker, so one of them needs OpenShell: khai worker list shows which"
            " ones can run scripts",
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
    found = check(tmp_path)
    assert lines(found, ERROR) == []
    assert text in lines(found, NOTE)
    assert found[1].text == f"an agent does it ({'1 GPU' if where == 'gpu' else 'no GPU'})"


def test_a_skill_without_a_step_only_explains(tmp_path, mine):
    (mine() / "skill.yaml").unlink()
    assert lines(check(tmp_path))[:2] == [
        (OK, "label-check/SKILL.md", READABLE),
        (
            NOTE,
            "label-check",
            "it has no skill.yaml and no workflow.yaml, so it only explains something to an agent",
        ),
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
    found = [one for one in check(tmp_path) if one.level == ERROR]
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
    (found,) = lines(check(tmp_path), ERROR)
    assert found.startswith(text)


def test_the_yaml_may_leave_out_what_the_card_does_not_need(tmp_path, mine):
    """An input that is optional, or that only a loop needs. And a method has settings of its own."""
    mine(
        ("{format: khai.dataset.v1}", "{format: khai.dataset.v1, required: in_loop}"),
        ("    pool: ${steps.pool.outputs.dataset}\n- id: collect", "  with: {depth: 3}\n- id: collect"),
        ("outputs:\n", "params_from: mining\noutputs:\n"),
    )
    assert lines(check(tmp_path), ERROR) == []


def test_a_mistake_in_the_yaml_is_told_once(tmp_path, mine):
    """Also when the same block uses the step twice."""
    again = "- id: again\n  uses: label-check\n  inputs: {rows: '${clean.rows}'}\n- id: collect"
    mine(("- id: collect", again))
    found = lines(check(tmp_path), ERROR)
    assert len(found) == len(set(found)) == 4


def test_other_yaml_in_the_instructions_is_not_checked(tmp_path, mine):
    folder = mine()
    with (folder / "SKILL.md").open("a") as file:
        file.write("\n```yaml\nwords: [a, b]\n```\n\n- a list:\n\n  ```yaml\n  not: [yaml\n  ```\n")
    assert lines(check(tmp_path), ERROR) == []


def test_instructions_without_yaml_are_a_note(tmp_path, mine):
    folder = mine()
    text = (folder / "SKILL.md").read_text()
    before, _, after = text.partition("```yaml")
    (folder / "SKILL.md").write_text(before + after.partition("```\n")[2])
    assert "SKILL.md has no YAML with this step, so the plan supervisor must guess where it goes" in lines(
        check(tmp_path), NOTE
    )

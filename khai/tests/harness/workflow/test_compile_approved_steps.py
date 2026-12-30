# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Steps that the user has asked for by name and approved with the plan (``ApprovedStep``): the file has to
use each one, it has to change something, and it has to be what the user has seen."""

from dataclasses import replace

import pytest
from compile_support import _HEAD, OFFER, PLAN, compiled, inner, problems, workflow
from workflow_support import RTX, worker

from khai.core.contracts.worker_channels import NO_SANDBOXES
from khai.core.workflow.cards import parse_cards
from khai.core.workflow.names import StepType
from khai.harness.workflow.compile import ApprovedStep
from khai.harness.workflow.documents import read_yaml

PURPOSE = "Take the bad rows out"
CLEAN = """
name: toy-clean
description: Take bad rows out.
task: {type: docker, image: tools, command: [clean, "${inputs.rows}", "${with.strength}", "${with.words}"]}
requirements: {gpu: 1, network: [painter]}
inputs: {rows: {format: toy.rows}}
params:
  strength: {type: number, min: 0, max: 1, default: 0.5}
  words: {type: string, default: "${plan.words}"}
outputs: {rows: {format: toy.rows, path: rows.json}, report: {type: json, path: report.json}}
"""
APPROVED = {"toy-clean": ApprovedStep(PURPOSE, StepType.DOCKER, 1, frozenset({"painter"}))}
SETTINGS = {"toy-clean": {"strength": 0.25}}


def site(text=CLEAN, **changes):
    """The site with one more skill, which the plan allows only for its approved steps."""
    document = read_yaml(_HEAD + text, "skill.yaml")
    more = {card.uses: card for card in parse_cards(document, document["name"])}
    return replace(OFFER, cards={**OFFER.cards, **more}, **changes)


def with_clean(rewired=True, **lines):
    """The right file with the step after ``find``. ``rewired``: ``collect`` takes its rows."""
    document = workflow()
    steps = next(step["loop"]["steps"] for step in document["steps"] if "loop" in step)
    place = [step["id"] for step in steps].index("collect")
    new = {"id": "clean", "uses": "toy-clean", "inputs": {"rows": "${steps.find.outputs.rows}"}}
    steps.insert(place, {**new, **lines})
    if rewired:
        inner(document, "collect")["inputs"]["found"] = "${steps.clean.outputs.rows}"
    return document


def said(document, *, offer=None, steps=APPROVED, settings=SETTINGS, **changes):
    """What the compile step finds wrong."""
    return problems(document, offer=offer or site(), steps=steps, settings=settings, **changes)


# ---- in the file
def test_a_file_with_the_approved_step_gets_exactly_the_approved_settings():
    lock = compiled(with_clean(), offer=site(), steps=APPROVED, settings=SETTINGS).document
    step = inner(lock, "rounds.clean")
    assert step["with"] == {"strength": 0.25, "words": "some text"}
    assert step["needs"] == ["find"]
    assert inner(lock, "rounds.collect")["needs"] == ["clean"]


def test_a_file_without_an_approved_step_is_refused():
    assert said(workflow()) == [
        f'steps: the user has approved the step toy-clean ("{PURPOSE}"), but no step of the file uses it.'
        " Its skill says where it goes"
    ]


def test_a_step_of_the_site_that_nobody_has_approved_is_refused():
    [problem] = said(with_clean(), steps={}, settings={})
    assert problem.startswith(
        "rounds.clean: the approved plan does not allow toy-clean. It allows toy-data/take"
    )


def test_a_skill_with_several_steps_is_allowed_only_for_the_approved_one():
    way = """
    task: {type: docker, image: tools, command: [clean, "${inputs.rows}"]}
    inputs: {rows: {format: toy.rows}}
    outputs: {rows: {format: toy.rows, path: rows.json}}
"""
    text = f"name: toy-clean\ndescription: Two ways.\nsteps:\n  soft:{way}  hard:{way}"
    steps = {"toy-clean/soft": ApprovedStep(PURPOSE)}
    compiled(with_clean(uses="toy-clean/soft"), offer=site(text), steps=steps)
    assert (
        "rounds.clean: there is no step card toy-clean/hard. The cards of toy-clean are toy-clean/soft"
        in said(with_clean(uses="toy-clean/hard"), offer=site(text), steps=steps, settings={})
    )


# ---- its settings
def test_a_file_cannot_change_an_approved_setting():
    [problem] = said(with_clean(**{"with": {"strength": 0.9}}))
    assert problem.startswith("rounds.clean: strength is 0.9, but the approved plan says 0.25.")


def test_a_file_cannot_give_a_setting_that_the_user_has_not_seen():
    [problem] = said(with_clean(**{"with": {"words": "other text"}}))
    assert problem.startswith("rounds.clean: words is other text, but the approved plan says some text.")


def test_a_file_cannot_choose_a_setting_that_the_approved_plan_leaves_empty():
    """A setting that may stay empty is not in the limits of the plan, so the user does not know of it."""
    text = CLEAN.replace("params:\n", "params:\n  most: {type: integer, required: false}\n")
    text = text.replace('"${with.words}"]', '"${with.words}", "--most=${with.most}"]')
    compiled(with_clean(), offer=site(text), steps=APPROVED, settings=SETTINGS)
    assert said(with_clean(**{"with": {"most": 5}}), offer=site(text)) == [
        'rounds.clean: the user has approved no value for "most", so no file can choose it. Leave the line'
        " out, or ask the user to change the plan"
    ]


# ---- it changes something
def test_a_step_that_nothing_reads_is_refused():
    assert said(with_clean(rewired=False)) == [
        "rounds.clean: no step reads its result, so it changes nothing. Let a later step take its output rows"
        " in place of what it takes now"
    ]


@pytest.mark.parametrize("reader", ["deliver", "a value of the loop"])
def test_what_the_gear_hands_on_counts_as_read(reader):
    document = with_clean(rewired=False)
    if reader == "deliver":  # only from outside the loop
        document["steps"].insert(-1, document["steps"][-1]["loop"]["steps"].pop(2))
        inner(document, "clean")["inputs"]["rows"] = "${steps.first.outputs.rows}"
        document["steps"].insert(
            -2, {"id": "first", "uses": "toy-draw", "inputs": {"score": "${steps.baseline.outputs.score}"}}
        )
        document["deliver"]["rows"] = "${steps.clean.outputs.rows}"
    else:
        loop = document["steps"][-1]["loop"]
        loop["vars"]["rows"]["next"] = "${steps.clean.outputs.rows}"
    compiled(document, offer=site(), steps=APPROVED, settings=SETTINGS)


def test_a_step_that_only_writes_a_report_needs_no_reader():
    text = CLEAN.replace("rows: {format: toy.rows, path: rows.json}, report", "report")
    compiled(with_clean(rewired=False), offer=site(text), steps=APPROVED, settings=SETTINGS)


# ---- it is what the user has seen
CHANGED = {
    "more GPUs": (("gpu: 1", "gpu: 2"), "takes 2 GPUs instead of 1"),
    "as many GPUs as the plan": (("gpu: 1", "gpu: plan"), "takes 2 GPUs instead of 1"),
    "another server": (("[painter]", "[painter, writer]"), "calls writer"),
    "both": (
        ("gpu: 1, network: [painter]", "gpu: 2, network: [writer]"),
        "takes 2 GPUs instead of 1 and calls writer",
    ),
}


@pytest.mark.parametrize("change, text", CHANGED.values(), ids=CHANGED)
def test_a_card_that_does_more_now_needs_the_user(change, text):
    offer = site(CLEAN.replace(*change), servers=frozenset({"painter", "writer"}))
    assert said(with_clean(), offer=offer) == [
        f"rounds.clean: toy-clean has changed since the user has approved it: now it {text}. Ask the user"
    ]


def test_a_card_that_does_less_now_is_fine():
    offer = site(CLEAN.replace("requirements: {gpu: 1, network: [painter]}\n", ""))
    compiled(with_clean(), offer=offer, steps=APPROVED, settings=SETTINGS)


def test_a_program_that_became_an_agent_needs_the_user():
    text = """
name: toy-clean
description: Take bad rows out.
task: {type: agent, tools: [read_input, write_output, submit_result]}
inputs: {rows: {format: toy.rows}}
params: {strength: {type: number, default: 0.5}}
outputs: {rows: {format: toy.rows}}
"""
    [problem] = said(with_clean(), offer=site(text))
    assert problem == (
        "rounds.clean: toy-clean has changed since the user has approved it: now it runs an agent instead of"
        " a program. Ask the user"
    )


# ---- the site
def test_a_step_that_the_site_does_not_have_any_more_is_told_once():
    assert said(with_clean(), offer=OFFER) == [
        f'steps: the user has approved the step toy-clean ("{PURPOSE}"), but this site does not have it any'
        " more. Ask the user"
    ]


@pytest.mark.parametrize(
    "change, text",
    [
        ({"images": {"gpu_tools": "x"}}, "the master skill names no image tools. It has gpu_tools"),
        ({"servers": frozenset()}, "this site has no server painter"),
        ({"runs": frozenset({StepType.CODE, StepType.AGENT})}, "this site cannot run docker steps"),
    ],
)
def test_nobody_is_told_to_leave_out_a_step_that_the_user_has_approved(change, text):
    found = [one for one in said(with_clean(), offer=site(**change)) if one.startswith("rounds.clean")]
    assert found == [f"rounds.clean: {text}. The user has approved this step, so ask the user"]


@pytest.mark.parametrize("approved", [True, False])
def test_a_note_says_when_no_worker_can_run_the_scripts_of_its_agent(approved):
    steps = {"toy-try": ApprovedStep("Try it on a few rows", StepType.AGENT, 1)} if approved else {}
    skills = PLAN.skills - {"toy-try"} if approved else PLAN.skills
    document = workflow()
    document["steps"].insert(-1, {"id": "try", "uses": "toy-try", "inputs": {"model": "${plan.start_model}"}})
    without = replace(worker("w1", RTX, RTX), sandbox_error=NO_SANDBOXES)
    offer = replace(OFFER, sandboxes=frozenset({"gateway", "gpu"}), workers=(without,))
    [note] = compiled(document, offer=offer, steps=steps, skills=skills).notes
    assert "so try would wait for one" in note
    assert ("Leave the step out" in note) is not approved

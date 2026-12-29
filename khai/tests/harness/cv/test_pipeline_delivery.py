# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the user gets from a plan for a pipeline, whatever kind of thing its steps make, and the sentences
that tell about it (``khai.harness.cv.pipelines.{delivery,texts}``)."""

import json

import pytest
from cv_gateway_support import Folder
from cv_request_support import ran
from pipeline_support import PIPELINE

from khai.core.workflow.names import Reason, RunState
from khai.harness.cv.pipelines.texts import limits_text, result_text, round_text, why
from khai.harness.workflow.plans.domain import Verdict
from khai.harness.workflow.store import DONE, FAILED_ROUND, RoundRecord

# A pipeline with one step, which makes one thing of each kind
MASTER = """
description: Make one of everything.
"""
MAKES = """
description: Make one of everything.
task:
  type: docker
  image: signs
  command:
    - python
    - -c
    - |
      import json, sys
      from pathlib import Path
      out, rows = Path(sys.argv[1]), Path(sys.argv[2]).read_text().splitlines()
      for name in ("all.tar.gz", "best.pth", "notes"):
          (out / name).write_text(name)
      files = {"best": ("best.pth", "model-checkpoint"), "other": ("notes", "signs.notes")}
      made = {
          "count": 1234.5, "words": "all of\\nthem", "names": ["stop", "go"], "set": {"rows": len(rows)},
          "report": {key: {"path": path, "schema": schema} for key, (path, schema) in files.items()},
          "many": {f"score_{n}": n for n in range(9)}, "long": {"text": "x" * 1000, "rows": 3},
          "mixed": {"right": True, "share": 0.25, "set": "check"},
      }
      for name, value in made.items():
          (out / f"{name}.json").write_text(json.dumps(value))
    - ${step.outputs}
    - ${inputs.rows}
inputs: {rows: {format: file}}
outputs:
  packed: {format: signs.packed, path: all.tar.gz}
  count: {type: number, path: count.json}
  words: {type: string, path: words.json}
  names: {type: array, path: names.json}
  set: {format: khai.dataset.v1, path: set.json}
  report: {type: json, path: report.json}
  many: {type: json, path: many.json}
  long: {type: json, path: long.json}
  mixed: {type: json, path: mixed.json}
  left: {type: json, path: left.json, required: false}
timeout: 10m
"""
WORKFLOW = """
apiVersion: khai.workflow/v1
kind: Workflow
metadata: {name: sign-reader, plan: plan-2b8c40, gear: sign-reader, skill: sign-reader}
steps:
  - {id: make, uses: sign-train, inputs: {rows: "${plan.rows}"}}
deliver:
  packed: ${steps.make.outputs.packed}
  count: ${steps.make.outputs.count}
  words: ${steps.make.outputs.words}
  names: ${steps.make.outputs.names}
  set: ${steps.make.outputs.set}
  best: ${steps.make.outputs.report.best}
  other: ${steps.make.outputs.report.other}
  many: ${steps.make.outputs.many}
  long: ${steps.make.outputs.long}
  mixed: ${steps.make.outputs.mixed}
  left: ${steps.make.outputs.left}
"""


@pytest.fixture
def delivered(sign_gateway):
    """A plan whose pipeline has made one of everything."""
    gateway = sign_gateway(files={"master": MASTER, "workflow": WORKFLOW, "sign_train": MAKES})
    values = {"rows": gateway.signs["truth"]}
    gateway.service.propose("anna", gateway.key(), {"pipeline": PIPELINE, "values": values})
    plan_id = gateway.service.approve("anna", gateway.key())["plan_id"]
    gateway.service.start("anna", plan_id, "executor-1")
    gateway.carry_on(plan_id)
    assert gateway.finish(plan_id)["status"] == "completed"
    return gateway, plan_id


# ---- the delivery folder -----------------------------------------------------------------------------------
def test_each_result_is_delivered_as_what_it_is(delivered):
    gateway, plan_id = delivered
    found, folder = gateway.view(plan_id)["delivery"], Folder(gateway, plan_id)

    def file(name):
        return f"results/{name} ({(folder.path / 'results' / name).stat().st_size:,} bytes)"

    assert {name: one["text"] for name, one in found["results"].items()} == {
        "packed": file("packed.tar.gz"),
        "count": "1,234",
        "words": "all of them",
        "names": file("names.json"),
        "set": file("set.json"),
        "best": file("best.model"),
        "other": file("other"),
        "many": file("many.json"),
        "long": file("long.json"),
        "mixed": "right true, share 0.25 (all of it: results/mixed.json)",
    }
    assert found["missing"] == ["left"]
    assert (folder.path / "results/best.model").read_text() == "best.pth"
    assert folder.read("results/names.json") == ["stop", "go"]
    assert folder.read("results/set.json") == {"rows": 6}
    ended = dict(gateway.told(plan_id))["ended"]
    assert "- count: 1,234\n- words: all of them\n" in ended
    assert "\n- not made: left\n" in ended


def test_the_report_holds_only_short_values(delivered):
    gateway, plan_id = delivered
    results = Folder(gateway, plan_id).read("report.json")["outcome"]["results"]
    assert results["many"]["value"]["score_8"] == 8
    assert "value" not in results["long"]
    assert results["long"]["file"] == "results/long.json"
    assert {one["from"] for one in results.values()} == {"make"}


def test_what_an_earlier_end_has_delivered_goes_away(delivered):
    """The user can resume a failed plan, and its last end is what counts. Their own files stay."""
    gateway, plan_id = delivered
    folder = Folder(gateway, plan_id)
    record = folder.read("report.json")
    record["outcome"]["results"]["older"] = {"file": "results/older.bin"}
    (folder.path / "report.json").write_text(json.dumps(record))
    for name in ("older.bin", "mine.txt"):
        (folder.path / "results" / name).write_text(name)
    before = folder.files
    facts = gateway.parts.facts(gateway.store.plan(plan_id))
    again = gateway.plans.domain(plan_id).deliver(facts, Verdict(facts.plan.status, "it is done"))
    assert before - folder.files == {"results/older.bin"}
    assert again == gateway.view(plan_id)["delivery"]


@pytest.mark.parametrize("text", [None, "[]", '{"outcome": null}'])
def test_a_report_that_nobody_can_read_does_not_matter(delivered, text):
    gateway, plan_id = delivered
    folder = Folder(gateway, plan_id)
    report = folder.path / "report.json"
    report.unlink()
    if text is not None:
        report.write_text(text)
    facts = gateway.parts.facts(gateway.store.plan(plan_id))
    gateway.plans.domain(plan_id).deliver(facts, Verdict(facts.plan.status, "it is done"))
    assert folder.read("report.json")["header"]["plan_id"] == plan_id


# ---- the sentences -----------------------------------------------------------------------------------------
def step(gpus=0, type="docker", **more):
    """A step as a proposal shows it."""
    return {"gpus": gpus, "type": type, **more}


@pytest.mark.parametrize(
    ("steps", "said"),
    [
        ({"a": step(), "b": step()}, "no step uses a GPU"),
        ({"a": step(2), "b": step(2), "c": step()}, "a step on a GPU gets 2 GPUs"),
        ({"a": step(4), "b": step(1)}, "a gets 4 GPUs and b gets 1 GPU"),
        ({"a": step(), "b": step(type="agent")}, "Its steps are a and b. An agent does b."),
        (
            {"a": step(servers=["one", "two"]), "b": step(servers=["one"])},
            "Its steps are a and b. a calls one and two; b calls one.",
        ),
    ],
)
def test_the_limits_name_the_steps_and_their_gpus(signs, steps, said):
    constraints = signs.draft()["summary"]["execution_constraints"]
    assert said in limits_text({**constraints, "steps": steps})


@pytest.mark.parametrize(
    ("state", "variables", "said"),
    [
        (DONE, {"model": {"name": "a.pth"}, "score": 0.51234}, "round 2 of 5 has ended (score 0.512)"),
        (DONE, {"ok": False, "rows": 12_345}, "round 2 of 5 has ended (ok false, rows 12345)"),
        (DONE, {"model": {"name": "a.pth"}}, "round 2 of 5 has ended"),
        (DONE, {f"score_{n}": n for n in range(9)}, "round 2 of 5 has ended"),
        (DONE, None, "round 2 of 5 has ended"),
        (FAILED_ROUND, {"score": 0.5}, "round 2 of 5 has failed, and the plan goes on without it"),
    ],
)
def test_a_round_is_told_by_the_numbers_that_it_hands_on(state, variables, said):
    assert round_text(RoundRecord(2, state, variables, {}, None, 0.0, 1.0), 5) == said


@pytest.mark.parametrize(
    ("reason", "said"),
    [
        (None, "every step has run"),
        (Reason.COMPLETED.value, "every step has run"),
        (Reason.MAX_ROUNDS.value, "every round has run"),
        (Reason.USER.value, "the user stopped it"),
        ("no_signs_left", "a step of the workflow said so (no signs left)"),
    ],
)
def test_why_a_pipeline_has_ended(reason, said):
    assert why(ran(PIPELINE, 1, reason=reason)) == said


def test_a_failure_is_the_reason_whoever_ends_the_plan_after_it():
    failure = {"step": "score", "round": 0, "message": "no truth", "cause": "program_error"}
    for reason, state in ((None, RunState.ATTENTION), (Reason.SUPERVISOR.value, RunState.ENDED)):
        run = ran(PIPELINE, 1, state=state, reason=reason, detail={"failures": [failure]})
        assert why(run).startswith("score: no truth")


@pytest.mark.parametrize(
    ("result", "said"),
    [
        ({"value": 0.1239}, "0.124"),
        ({"value": True}, "true"),
        ({"value": 12}, "12"),
        ({"value": {"a": 1, "b": 2.5}, "file": "results/x.json", "size": "9 bytes"}, "a 1, b 2.5"),
        ({"value": [1, 2], "file": "results/x.json", "size": "9 bytes"}, "results/x.json (9 bytes)"),
        ({"file": "results/model.pth", "size": "1.2 GB"}, "results/model.pth (1.2 GB)"),
    ],
)
def test_a_result_is_told_by_its_numbers_or_its_place(result, said):
    assert result_text(result) == said

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A small made-up field of work for the tests of the compile step: its step cards, its kit, a plan, a site
and one workflow file that is right. A test changes one thing and looks at what the compile step says.
"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from typing import Any

import pytest
from workflow_support import RTX, worker

from khai.core.errors import ValidationError
from khai.core.workflow.cards import StepCard, parse_cards
from khai.core.workflow.names import StepType
from khai.harness.workflow.compile import (
    Approved,
    Compiled,
    Draft,
    Offer,
    OwnSettings,
    compile_workflow,
)
from khai.harness.workflow.documents import read_yaml

_HEAD = "apiVersion: khai.skill/v1\nversion: 1.2.0\n"
CARDS = {
    "toy-data": """
name: toy-data
description: Take in a folder, and compare two of them.
steps:
  take:
    task: {type: docker, image: tools, command: [take, "${inputs.folder}", "--as=${with.role}"]}
    inputs: {folder: {format: folder}}
    params: {role: {type: string, enum: [train, test]}}
    outputs: {data: {format: toy.data, path: data.json}}
  compare:
    task: {type: docker, image: tools, command: [compare, "${inputs.one}", "${inputs.other}"]}
    inputs: {one: {format: toy.data}, other: {format: toy.data, required: false}}
    outputs: {report: {type: json, path: report.json}}
""",
    "toy-score": """
name: toy-score
description: Score a model.
task: {type: docker, image: gpu_tools, command: [score, "${inputs.model}", "${inputs.data}", "${plan.model}"]}
requirements: {gpu: plan, shm: 8g}
inputs: {model: {format: toy.model}, data: {format: toy.data}}
outputs: {score: {format: toy.score, path: score.json}, value: {type: number, path: value.json}}
timeout: 4h
retry: {max_attempts: 2, on: [worker_lost]}
""",
    "toy-find": """
name: toy-find
description: Find rows.
task:
  type: docker
  image: gpu_tools
  command:
    [find, "${inputs.score}", "${inputs.used}", "${inputs.held_out}", "${with.method}", "${with.width}"]
requirements: {gpu: plan}
after: [toy-data/compare]
inputs:
  score: {format: toy.score}
  used: {format: toy.rows, required: in_loop}
  held_out: {format: toy.data, added_by: khai}
params:
  method: {type: string, enum: [near, far], default: "${plan.methods.find}"}
  max_rows: {type: integer, min: 1, max: 1000, required: false}
params_from: find
outputs: {rows: {format: toy.rows, path: rows.json}}
""",
    "toy-train": """
name: toy-train
description: Collect rows, and train on them.
steps:
  collect:
    task: {type: code, function: toy.collect}
    inputs: {before: {format: toy.rows, required: in_loop}, found: {format: toy.rows, required: false}}
    outputs: {rows: {format: toy.rows}, added: {type: integer}}
    stop_if: [{value: "${outputs.added}", equals: 0, reason: no_rows_left}]
  train:
    task:
      type: docker
      image: gpu_tools
      command: [train, "${inputs.model}", "${inputs.rows}", "${with.epochs}"]
    requirements: {gpu: plan}
    inputs: {model: {format: toy.model}, rows: {format: toy.rows}}
    params: {epochs: {type: integer, min: 1, max: 100, default: "${plan.epochs}", required: false}}
    outputs: {model: {format: toy.model, path: model.bin}}
""",
    "toy-best": """
name: toy-best
description: Keep the better model.
steps:
  check:
    task: {type: code, function: toy.check, request: {target: "${plan.target}"}}
    inputs: {score: {format: toy.score}}
    outputs: {met: {type: boolean}}
    stop_if: [{value: "${outputs.met}", equals: true, reason: target_met}]
  keep:
    task: {type: code, function: toy.keep, request: {target: "${plan.target}"}}
    inputs: {best: {format: toy.score}, candidate: {format: toy.score}}
    params: {strict: {type: boolean, added_by: khai}}
    outputs: {best: {format: toy.score}, better: {type: boolean}}
    stop_if: [{value: "${outputs.better}", equals: false, in_a_row: "${plan.patience}", reason: no_gain}]
""",
    "toy-advice": """
name: toy-advice
description: Look at a score, and choose how many rows to find.
task: {type: agent, tools: [read_input, exec_python, submit_result]}
requirements: {sandbox: gateway}
inputs: {score: {format: toy.score}, rows: {format: toy.rows, required: false}}
outputs: {max_rows: {type: integer, min: 1, required: false}, note: {type: string}}
on_error: {use: {max_rows: null, note: none}}
""",
    "toy-try": """
name: toy-try
description: Try the model on a few rows with small programs on a GPU.
task: {type: agent, image: gpu_tools, tools: [exec_python, submit_result]}
requirements: {sandbox: gpu, gpu: 1}
inputs: {model: {format: toy.model}}
outputs: {note: {type: string}}
""",
    "toy-draw": """
name: toy-draw
description: Make rows with a server.
task: {type: docker, image: tools, command: [draw, "${inputs.score}"]}
requirements: {network: [painter], secrets: [painter]}
inputs: {score: {format: toy.score}}
outputs: {rows: {format: toy.rows, path: rows.json}}
""",
    "toy-ship": """
name: toy-ship
description: Build the model for the GPU that it will run on.
task: {type: docker, image: tools, command: [ship, "${inputs.model}"]}
requirements: {gpu: 1, gpu_type: "${plan.device}"}
inputs: {model: {format: toy.model}}
outputs: {report: {type: json, path: report.json}}
""",
}

FILE = """
apiVersion: khai.workflow/v1
kind: Workflow
metadata: {name: toy, plan: plan-1, gear: data, skill: toy}
steps:
  - {id: train_set, uses: toy-data/take, inputs: {folder: "${plan.data.train}"}, with: {role: train}}
  - {id: test_set, uses: toy-data/take, inputs: {folder: "${plan.data.test}"}, with: {role: test}}
  - id: compare
    uses: toy-data/compare
    inputs: {one: "${steps.train_set.outputs.data}", other: "${steps.test_set.outputs.data}"}
  - id: baseline
    uses: toy-score
    inputs: {model: "${plan.start_model}", data: "${steps.train_set.outputs.data}"}
  - {id: target, uses: toy-best/check, inputs: {score: "${steps.baseline.outputs.score}"}}
  - id: rounds
    loop:
      max_rounds: ${plan.rounds}
      vars:
        best: {start: "${steps.baseline.outputs.score}", next: "${steps.keep.outputs.best}"}
        rows: {start: null, next: "${steps.collect.outputs.rows}"}
      steps:
        - {id: advice, uses: toy-advice, inputs: {score: "${vars.best}", rows: "${vars.rows}"}}
        - id: find
          uses: toy-find
          inputs: {score: "${vars.best}", used: "${vars.rows}"}
          with: {max_rows: "${steps.advice.outputs.max_rows}"}
        - id: collect
          uses: toy-train/collect
          inputs: {before: "${vars.rows}", found: "${steps.find.outputs.rows}"}
        - id: train
          uses: toy-train/train
          inputs: {model: "${plan.start_model}", rows: "${steps.collect.outputs.rows}"}
          with: {epochs: "${plan.epochs}"}
        - id: evaluate
          uses: toy-score
          inputs: {model: "${steps.train.outputs.model}", data: "${steps.train_set.outputs.data}"}
        - id: keep
          uses: toy-best/keep
          inputs: {best: "${vars.best}", candidate: "${steps.evaluate.outputs.score}"}
final:
  - id: best_on_test
    uses: toy-score
    inputs: {model: "${vars.best.model}", data: "${steps.test_set.outputs.data}"}
deliver:
  best: ${vars.best}
  rows: ${vars.rows}
"""

MODEL = {"uri": "file:///m", "sha256": "a" * 64, "schema": "toy.model"}
PLAN = Approved(
    plan_id="plan-1",
    gear="data",
    values={
        "model": "toy-net",
        "start_model": MODEL,
        "data": {"train": "/data/train", "test": "/data/test"},
        "target": {"value": 0.9},
        "methods": {"find": "near"},
        "rounds": 2,
        "epochs": 1,
        "patience": 1,
        "device": "L4",
        "words": "some text",
    },
    kinds={"start_model": "toy.model", "data.train": "folder", "data.test": "folder"},
    skills=frozenset(CARDS),
    gpus=2,
    rounds="rounds",
)


def cards() -> dict[str, StepCard]:
    """The cards by the name that a file uses."""
    found = [
        card for name, text in CARDS.items() for card in parse_cards(read_yaml(_HEAD + text, name), name)
    ]
    return {card.uses: card for card in found}


def no_such_code(skill: str, function: str) -> str | None:
    """Why the made-up site has no such function."""
    known = ("toy.collect", "toy.check", "toy.keep")
    return None if function in known else f"The code of the skill {skill}: there is no {function}"


OFFER = Offer(
    cards=cards(),
    fingerprint=lambda skill: f"files-of-{skill}",
    images={"tools": "site/tools@sha256:1", "gpu_tools": "site/gpu-tools@sha256:2"},
    servers=frozenset({"painter"}),
    code_problem=no_such_code,
    runs=frozenset(StepType),
    sandboxes=frozenset({"gateway"}),
    workers=(worker("w1", RTX, RTX),),
)


class ToyKit:
    """The rules of the made-up field. ``near`` has a width and a depth; the plan may say the depth. The steps
    of ``toy-train`` have the runtime setting ``loaders``. The test set may only be compared, held out and
    scored in the ``final`` part."""

    def __init__(self, depth: Any = None) -> None:
        self.depth = depth

    def settings(self, card: StepCard, approved: Approved) -> OwnSettings:
        """The settings of the method ``near``."""
        depth = {
            "type": "integer",
            "required": False,
            "default": self.depth,
            "approved": self.depth is not None,
        }
        own = {"width": {"type": "integer", "default": 25}, "depth": depth, "max_rows": {"type": "integer"}}
        return OwnSettings(
            own if card.body["params_from"] == "find" else {},
            frozenset({"loaders"} if card.uses == "toy-train/train" else ()),
        )

    def fields(self, kind: str) -> Mapping[str, str | None] | None:
        """What is inside the formats of the field."""
        return {"toy.score": {"model": "toy.model", "values": "json"}, "toy.rows": {}, "toy.data": {}}.get(
            kind
        )

    def finish(self, draft: Draft, approved: Approved) -> list[str]:
        """Connect the test set where rows are found, and keep it out of everything else."""
        found = []
        for step in draft.steps:
            if step.card.uses == "toy-find" and draft.step("test_set"):
                step.inputs["held_out"] = "${steps.test_set.outputs.data}"
            if step.card.uses == "toy-best/keep":
                step.settings["strict"] = True
            if step.card.uses == "toy-score" and step.part.value != "final":
                origins = [reference.path[0] for reference in draft.origins(step.inputs.get("data"))]
                if "test_set" in origins:
                    found.append(f"{step.name}: the test set may not enter this step")
        return found

    def settings_problem(self, card: StepCard, settings: Mapping[str, Any]) -> str | None:
        """An odd width does not go with a depth."""
        odd = settings.get("width", 0) % 2 == 1
        return "an odd width takes no depth" if odd and "depth" in settings else None


def workflow() -> dict[str, Any]:
    """The workflow file that is right, to be changed."""
    return deepcopy(read_yaml(FILE, "workflow.yaml"))


def inner(document: Mapping[str, Any], id: str) -> dict[str, Any]:
    """A step of the loop, or one outside it."""
    steps = document["steps"]
    loop = next((step["loop"]["steps"] for step in steps if "loop" in step), [])
    return next(step for step in (*steps, *loop, *document.get("final", [])) if step["id"] == id)


def compiled(
    document: Mapping[str, Any], *, kit: Any = None, offer: Offer = OFFER, **changes: Any
) -> Compiled:
    """The file compiled for the plan with ``changes``."""
    return compile_workflow(document, replace(PLAN, **changes), offer, kit or ToyKit())


def problems(document: Mapping[str, Any], **options: Any) -> list[str]:
    """What the compile step finds wrong with the file."""
    with pytest.raises(ValidationError) as refused:
        compiled(document, **options)
    assert refused.value.code == "invalid_workflow_file"
    return list(refused.value.detail["problems"])


def plan_values(**changes: Any) -> dict[str, Any]:
    """The plan's values with some of them changed."""
    return {**PLAN.values, **changes}

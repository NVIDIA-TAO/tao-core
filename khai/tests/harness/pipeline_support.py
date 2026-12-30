# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A pipeline that a site has added, for the tests: ``sign-reader`` learns to read signs, and is scored.

``write_skills`` puts its four skills into a folder, as an admin does. The programs run as they are, and need
only Python. A sign is a small text file, and a list of signs has one JSON row for each. The made-up model
counts how many signs it has seen (rows times epochs), and it reads as many signs right. A sign ``broken`` in
the folder makes the training fail.

``SignDesk`` is a site where requests for it are planned, and ``SignGateway`` one that also runs the plans.
"""

import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from container_support import IMAGE
from cv_gateway_support import CvGateway
from cv_plan_support import PLAN_ID, SERVERS
from cv_request_support import cv_context
from plan_support import ANNA, PlanBench
from workflow_support import RTX, worker

from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.errors import KhaiError
from khai.core.workflow.names import PlanStatus
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.pipelines.pipeline import Pipeline, read_pipelines
from khai.harness.cv.pipelines.request import PipelineRequests
from khai.harness.workflow.compile import Offer
from khai.harness.workflow.plans.domain import Header, NewPlan, PlanFacts
from khai.harness.workflow.plans.records import Plan, Proposal
from khai.harness.workflow.skills import SkillFolders
from khai.harness.workflow.store import RunRecord

PIPELINE, TRAIN, READ, SCORE = "sign-reader", "sign-train", "sign-read", "sign-score"
IMAGES = {"signs": IMAGE}
WORDS = ("stop", "go", "left", "right", "slow", "exit")
SCRIPT = """
import argparse, json, sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("work")
parser.add_argument("start", nargs="?", type=Path)
for name in ("signs", "rows", "model", "found", "out"):
    parser.add_argument(f"--{name}", type=Path)
parser.add_argument("--epochs", type=int)
given = parser.parse_args()
rows = [json.loads(line) for line in given.rows.read_text().splitlines()]


def write(name, value):
    (given.out / name).write_text(json.dumps(value))


if given.work == "train":
    if (given.signs / "broken").exists():
        sys.exit("a sign is broken")
    seen = json.loads(given.start.read_text())["seen"] if given.start else 0
    write("model.signs", {"seen": seen + given.epochs * len(rows)})
    write("log.json", {"epochs": given.epochs, "rows": len(rows), "loss": 1 / (1 + given.epochs)})
if given.work == "read":
    seen = json.loads(given.model.read_text())["seen"]
    texts = [(given.signs / row["sign"]).read_text() for row in rows]
    found = [{**row, "text": text if n < seen else "?"} for n, (row, text) in enumerate(zip(rows, texts))]
    (given.out / "found.jsonl").write_text("".join(json.dumps(row) + "\\n" for row in found))
if given.work == "score":
    truth = {row["sign"]: row["text"] for row in rows}
    found = [json.loads(line) for line in given.found.read_text().splitlines()]
    right = sum(truth[row["sign"]] == row["text"] for row in found)
    write("scores.json", {"accuracy": right / len(found), "signs": len(found), "set": "check"})
    write("accuracy.json", right / len(found))
    write("perfect.json", right == len(found))
print("done")
"""
_HEAD = "apiVersion: khai.skill/v1\nname: {name}\nversion: 1.0.0\n"
CARDS = {
    TRAIN: """
description: Train a reader of signs.
task:
  type: docker
  image: signs
  command: [python, "${skill.dir}/signs.py", train, "${inputs.start}", "--signs=${inputs.signs}",
    "--rows=${inputs.rows}", "--epochs=${with.epochs}", "--out=${step.outputs}"]
requirements: {gpu: plan}
inputs: {signs: {format: folder}, rows: {format: file}, start: {format: signs.model, required: false}}
params: {epochs: {type: integer, min: 1, max: 20, default: 1}}
outputs: {model: {format: signs.model, path: model.signs}, log: {type: json, path: log.json}}
timeout: 1h
""",
    READ: """
description: Read signs with a trained reader.
task:
  type: docker
  image: signs
  command: [python, "${skill.dir}/signs.py", read, "--signs=${inputs.signs}", "--rows=${inputs.rows}",
    "--model=${inputs.model}", "--out=${step.outputs}"]
requirements: {gpu: 1}
inputs: {signs: {format: folder}, rows: {format: file}, model: {format: signs.model}}
outputs: {found: {format: signs.found, path: found.jsonl}}
timeout: 1h
""",
    SCORE: """
description: Compare what was read with the truth.
task:
  type: docker
  image: signs
  command: [python, "${skill.dir}/signs.py", score, "--rows=${inputs.truth}", "--found=${inputs.found}",
    "--out=${step.outputs}"]
inputs: {found: {format: signs.found}, truth: {format: file}}
outputs:
  scores: {type: json, path: scores.json}
  accuracy: {type: number, path: accuracy.json}
  perfect: {type: boolean, path: perfect.json}
stop_if: [{value: "${outputs.perfect}", equals: true, reason: all_right}]
timeout: 10m
""",
}
MASTER = """
description: Learn to read signs, and score it.
asks:
  start_model: {format: signs.model, required: false, description: the reader to go on from}
  data: {signs: folder, train_list: file, check_list: file, truth: file}
  epochs: {type: integer, min: 1, max: 10, default: 2, description: how often the reader sees each sign}
"""
WORKFLOW = """
apiVersion: khai.workflow/v1
kind: Workflow
metadata: {name: sign-reader, plan: plan-2b8c40, gear: sign-reader, skill: sign-reader}
steps:
  - id: train
    uses: sign-train
    inputs: {signs: "${plan.data.signs}", rows: "${plan.data.train_list}", start: "${plan.start_model}"}
    with: {epochs: "${plan.epochs}"}
  - id: read
    uses: sign-read
    inputs:
      {signs: "${plan.data.signs}", rows: "${plan.data.check_list}", model: "${steps.train.outputs.model}"}
  - id: score
    uses: sign-score
    inputs: {found: "${steps.read.outputs.found}", truth: "${plan.data.truth}"}
deliver:
  model: ${steps.train.outputs.model}
  scores: ${steps.score.outputs.scores}
"""
# The same pipeline with a loop: each round trains the reader of the round before, until it reads every sign
LOOP_MASTER = """
description: Learn to read signs in rounds, until every sign is read right.
asks:
  data: {signs: folder, train_list: file, check_list: file, truth: file}
  epochs: {type: integer, min: 1, max: 10, default: 1}
  rounds: {type: integer, min: 1, max: 9, default: 2}
"""
LOOP = """
apiVersion: khai.workflow/v1
kind: Workflow
metadata: {name: sign-reader, plan: plan-2b8c40, gear: sign-reader, skill: sign-reader}
steps:
  - id: rounds
    loop:
      max_rounds: ${plan.rounds}
      vars:
        model: {start: null, next: "${steps.train.outputs.model}"}
        accuracy: {start: null, next: "${steps.score.outputs.accuracy}"}
      steps:
        - id: train
          uses: sign-train
          inputs: {signs: "${plan.data.signs}", rows: "${plan.data.train_list}", start: "${vars.model}"}
          with: {epochs: "${plan.epochs}"}
        - id: read
          uses: sign-read
          inputs:
            signs: ${plan.data.signs}
            rows: ${plan.data.check_list}
            model: ${steps.train.outputs.model}
        - id: score
          uses: sign-score
          inputs: {found: "${steps.read.outputs.found}", truth: "${plan.data.truth}"}
deliver: {model: "${vars.model}", accuracy: "${vars.accuracy}"}
"""


def write_skills(
    folder: Path,
    *,
    master: str = MASTER,
    workflow: str | None = WORKFLOW,
    images: Mapping[str, str] = IMAGES,
    **steps: str,
) -> Path:
    """The folder with the site's own skills. ``master``: the front matter of the pipeline, without its name
    and its ``images``. ``workflow``: its workflow file; None: it has none. ``steps``: other step cards, such
    as ``sign_train``."""
    cards = {**CARDS, **{name.replace("_", "-"): text for name, text in steps.items()}}
    for name, text in cards.items():
        place = folder / name
        place.mkdir(parents=True, exist_ok=True)
        (place / "skill.yaml").write_text(_HEAD.format(name=name) + text)
        about = f"A step of {PIPELINE}."
        (place / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {about}\n---\n\n{about}\n")
        (place / "signs.py").write_text(SCRIPT)
    place = folder / PIPELINE
    place.mkdir(exist_ok=True)
    front = f"name: {PIPELINE}\nimages: {json.dumps(dict(images))}\n{master.strip()}"
    (place / "SKILL.md").write_text(f"---\n{front}\n---\n\nLearns to read signs.\n")
    if workflow is None:
        (place / "workflow.yaml").unlink(missing_ok=True)
    else:
        (place / "workflow.yaml").write_text(workflow)
    return folder


def write_signs(data: Path) -> dict[str, str]:
    """The answers to the questions about the data, with their files in the site's store: the reader is
    trained on two signs, and has to read all six."""
    folder = data / "signs"
    folder.mkdir()
    for word in WORDS:
        (folder / f"{word}.txt").write_text(word)
    rows = {name: [{"sign": f"{word}.txt"} for word in words] for name, words in _LISTS.items()}
    rows["truth"] = [{"sign": f"{word}.txt", "text": word} for word in WORDS]
    for name, one in rows.items():
        (data / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in one))
    return {"signs": str(folder), **{name: str(data / f"{name}.jsonl") for name in rows}}


_LISTS = {"train_list": WORDS[:2], "check_list": WORDS}


def ask(data: Mapping[str, str], **changes: Any) -> dict[str, Any]:
    """A request for the pipeline with the answers ``data`` about its data. ``changes``: other fields of the
    request; ``values`` has more answers."""
    values = {"data": dict(data), **(changes.pop("values", None) or {})}
    return {"pipeline": PIPELINE, "values": values, "budget": {"gpu_hours": 2}, **changes}


class SignDesk:
    """Where requests for the pipeline are planned, on a site without a gateway: its data (``signs``), and its
    ``workers``, one with two GPUs unless told otherwise. ``files``: see ``write_skills``."""

    def __init__(self, folder: Path, *workers: WorkerRegistration, **files: Any) -> None:
        self.folder, self.data, self.models = folder, folder / "data", folder / "models"
        self.data.mkdir()
        self.models.mkdir()
        self.signs = write_signs(self.data)
        self.workers = list(workers) or [worker("w1", RTX, RTX)]
        self.site, self.defaults = {}, SiteDefaults({})
        self.context = cv_context(self.data, self.models)
        self.rewrite(**files)

    def rewrite(self, **files: Any) -> None:
        """The site has these files from now on."""
        skills = SkillFolders(write_skills(self.folder / "own", **files))
        self.cards = skills.cards()
        self.pipelines: dict[str, Pipeline] = read_pipelines(skills, self.cards)

    @property
    def pipeline(self) -> Pipeline:
        """The pipeline as the site has it now."""
        return self.pipelines[PIPELINE]

    @property
    def offer(self) -> Offer:
        """What the site has for a workflow file. ``site``: what a test changes about it."""
        found = Offer(
            cards=self.cards,
            fingerprint=lambda skill: skill,
            servers=frozenset(SERVERS),
            workers=tuple(self.workers),
        )
        return replace(found, **self.site)

    @property
    def requests(self) -> PipelineRequests:
        """The requests on the site as it is now."""
        return PipelineRequests(self.context, self.defaults, self.pipelines, lambda context: self.offer)

    def draft(self, **changes: Any) -> dict[str, Any]:
        """The complete request (``ask``)."""
        return self.requests.draft(ask(self.signs, **changes))

    def refused(self, **changes: Any) -> list[str]:
        """Why a request is refused."""
        try:
            self.draft(**changes)
        except KhaiError as error:
            assert error.code == "invalid_task"
            return [str(issue) for issue in error.detail["issues"]]
        raise AssertionError("KHAI has accepted the request")

    def plan(self, draft: Mapping[str, Any] | None = None, **replaces: str) -> NewPlan:
        """The plan of a ``draft`` that the user has approved. ``replaces``: see ``Header``."""
        draft = draft or self.draft()
        proposal = Proposal(ANNA, draft["task"], draft["digest"], draft, 1_000.0)
        header = Header(PLAN_ID, "2026-12-27T10:00:00Z", {"requests": []}, replaces or None)
        return self.requests.create(proposal, header)

    def facts(self, new: NewPlan, *runs: RunRecord, **changes: Any) -> PlanFacts:
        """An approved plan that runs, with its ``runs``. ``changes``: other fields of the plan."""
        plan = Plan(
            plan_id=PLAN_ID,
            owner=ANNA,
            status=PlanStatus.RUNNING,
            reason="it runs",
            spec=new.spec,
            limits=new.limits,
            created_at=1_000.0,
            since=1_000.0,
            started_at=1_000.0,
        )
        return PlanFacts(replace(plan, **changes), runs, self.folder / "plans" / PLAN_ID)


class SignGateway(CvGateway):
    """A gateway whose site has the pipeline and its data (``signs``)."""

    def __init__(self, site: Any) -> None:
        super().__init__(site)
        self.signs = write_signs(site.data)

    def approve(self, owner: str = ANNA, continues: str | None = None, **changes: Any) -> str:
        """Propose a request and approve it; the plan's id. ``changes``: see ``ask``, or of the request of the
        plan ``continues``."""
        return PlanBench.approve(self, owner, continues, **(changes if continues else self.task(**changes)))

    def task(self, **changes: Any) -> dict[str, Any]:
        """A request on the data of this site."""
        return ask(self.signs, **changes)

    def finish(self, plan_id: str, gear: str = PIPELINE) -> dict[str, Any]:
        """Run the pipeline to its end; the plan's status."""
        return super().finish(plan_id, gear)

    def write(self, plan_id: str, gear: str = PIPELINE) -> dict[str, Any]:
        """Its file, as it lies in the folder of the skill."""
        return self.plans.pipelines[gear].written_for(plan_id)


__all__ = [
    "CARDS",
    "IMAGES",
    "LOOP",
    "LOOP_MASTER",
    "MASTER",
    "PIPELINE",
    "READ",
    "SCORE",
    "SignDesk",
    "SignGateway",
    "TRAIN",
    "WORDS",
    "WORKFLOW",
    "ask",
    "write_signs",
    "write_skills",
]

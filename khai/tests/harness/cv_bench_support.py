# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A site that runs CV workflow files from start to end (``container_support.Bench``).

The plan, the step cards and the compile step are KHAI's own (``cv_plan_support``). So is the program that a
worker starts: ``khai-op``, with a made-up model that needs no GPU (``worker_image``).
"""

import json
import os
import sys
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Any

import worker_image
from container_support import OF_IMAGE, Bench, LocalDocker, Machine
from cv_plan_support import IMAGES, PLAN_ID, ROLES, SERVERS, CvPlan, cv_plan, default_models, methods
from skill_support import KHAIS_CODE
from workflow_support import RTX

from khai.core.cv.container import ENTRYPOINT, JOB_FILE, RESULT_FILE
from khai.core.cv.validation import atomic_json
from khai.core.cv.vocab import ArtifactSchema
from khai.core.workflow.names import StepType
from khai.harness.cv.jobs import JOB_FOLDER, JobTask
from khai.harness.cv.objects import ObjectStore
from khai.harness.workflow.services import Services
from khai.harness.workflow.steps.code import CodeSteps, skill_rules
from khai.harness.workflow.store import NewRun, RunLimits

KEYS = tuple(server.key for server in SERVERS.values())
ROWS = {"proxy": ("q", 6), "mining_pool": ("p", 12), "benchmark": ("b", 4), "training": ("t", 5)}
# Groups of failures of the made-up model, by the names of the real ones
_KIND = {"kind": "attribute.violation"}
HATS = {**_KIND, "name": "accessory=black hat", "queries": ["q1", "q2"], "advice": "mine"}
BAGS = {**_KIND, "name": "accessory=black bag", "queries": ["q3"], "advice": "generate"}
# What the made-up start model can do (``worker_image``)
WEIGHTS = {"rows": 0, "base": 0.5, "gain": 0.01, "mines": 3, "groups": [HATS, BAGS]}


class WorkerImages(LocalDocker):
    """The CV worker images of a machine. ``failures``: how the next tries of a Job end, by its step id
    (``rounds.train.r1``); see ``worker_image.FAILURE``. ``answers``: what an image says about itself
    (``khai-op describe``), by its reference; any other one fails when it is asked."""

    def __init__(self, folder: Path, answers: Mapping[str, Any] | None = None) -> None:
        super().__init__(folder)
        self.answers: dict[str, Any] = dict(answers or {})
        self.images |= {*IMAGES.values(), *self.answers}
        self.failures: dict[str, list[dict[str, Any]]] = {}
        self.programs_folder = folder / "bin"
        self.programs_folder.mkdir()
        program = self.programs_folder / ENTRYPOINT
        program.write_text(
            f'#!/bin/sh\nif [ "$1" = describe ]; then exec cat "${worker_image.ANSWER}"; fi\n'
            f'exec "{sys.executable}" -B "{worker_image.__file__}" "$@"\n'
        )
        program.chmod(0o755)

    def process(self, argv: list[str], environment: dict[str, str]) -> Any:
        """``khai-op`` with the made-up model, or any other program. Over object storage a shell runs it."""
        if ENTRYPOINT in argv:
            job = json.loads(Path(argv[argv.index("--job") + 1]).read_text())
            left = self.failures.get(job["step_id"])
            environment |= {worker_image.FAILURE: json.dumps(left.pop(0))} if left else {}
        if (image := environment[OF_IMAGE]) in self.answers:
            answer = self.programs_folder / f"{image.rpartition(':')[2]}.json"
            environment[worker_image.ANSWER] = str(atomic_json(answer, self.answers[image]))
        if argv[0] == ENTRYPOINT:
            return worker_image.starter().start(argv[1:], environment)
        paths = {
            "PATH": f"{self.programs_folder}:{environment['PATH']}",
            "PYTHONPATH": os.pathsep.join(sys.path),
        }
        return super().process(argv, {**environment, **paths})


class CvBench(Bench):
    """A site with the CV worker images, the data folders of a plan and its start model. ``model`` changes
    what the made-up model can do (``worker_image``). One pool row and one test row show the same person."""

    FILE_STORE = ObjectStore

    def __init__(
        self, folder: Path, *machines: Machine, model: Mapping[str, Any] | None = None, **options: Any
    ):
        super().__init__(folder, *machines, services=Services(SERVERS), **{"keys": KEYS, **options})
        people = {"b1": "someone", "p1": "someone"}
        for role, (first, count) in ROWS.items():
            worker_image.write_data(self.data, role, count, first, people)
        (self.data / "words").mkdir()
        (self.data / "words" / worker_image.VOCABULARY).write_text("{}")
        (self.models / "people.pth").write_text("a model that finds people")
        self.start_model = self.objects.put_json({**WEIGHTS, **(model or {})}, ArtifactSchema.CHECKPOINT)

    def tasks(self) -> dict[str, Any]:
        """``command:`` and ``job:``."""
        job = JobTask(self.objects, lambda plan_id: self.services, default_models())
        return {**super().tasks(), "job": job}

    def runners(self) -> dict[StepType, Any]:
        """Container steps, and the fixed rules of every gear."""
        rules = CodeSteps(skill_rules(KHAIS_CODE), self.objects, default_models())
        return {**super().runners(), StepType.CODE: rules}

    def methods(self, *args: Any, **changes: Any) -> dict[str, Any]:
        """``cv_plan_support.methods`` with this site's folders."""
        return methods(*args, vocab_dir=self.data / "words", models=self.models, **changes)

    def plan(
        self,
        *precisions: str,
        roles: tuple[str, ...] = ROLES,
        values: Mapping[str, Any] | None = None,
        make: Callable[..., CvPlan] = cv_plan,
        **changes: Any,
    ) -> CvPlan:
        """An approved plan on the data and the model of this site: ``cv_plan``, or ``copy_plan`` with its
        ``precisions``."""
        folders = {role: str(self.data / role) for role in roles}
        given = {"data": folders, "start_checkpoint": self.start_model, **(values or {})}
        config = {"gap_options": {"vocab_dir": str(self.data / "words")}}
        return make(*precisions, roles=roles, values=given, config=config, **changes)

    def trained(self, **changes: Any) -> dict[str, Any]:
        """What a Data Gear hands on: its best model, which was trained on 6 rows. ``changes``: what else the
        model can do."""
        weights = {**self.objects.read_json(self.start_model), "rows": 6, **changes}
        return {"data": {"best": {"checkpoint": self.objects.put_json(weights, ArtifactSchema.CHECKPOINT)}}}

    def start(
        self,
        plan: CvPlan,
        document: Mapping[str, Any],
        *,
        limits: RunLimits | None = None,
        handed: Mapping[str, Any] | None = None,
    ) -> str:
        """Compile ``document`` for ``plan`` and save its run; the run's id. ``handed``: what the gears before
        it have handed on."""
        compiled = plan.compile(document)
        assert compiled.document["metadata"]["plan"] == PLAN_ID
        run = NewRun(
            run_id="run-1",
            plan_id=PLAN_ID,
            gear=compiled.document["metadata"]["gear"],
            number=1,
            folder=self.folder / "runs" / "run-1",
            source=json.dumps(document),
            lock=compiled.document,
            limits=limits or RunLimits(),
            handed=handed or {},
        )
        self.engine.create(run)
        return run.run_id

    def drive(self, plan: CvPlan, document: Mapping[str, Any], **options: Any) -> Any:
        """Compile, start and drive ``document`` until it ends or stands still."""
        return self.engine.advance(self.start(plan, document, **options))

    # ---- what a test asks
    def job(self, name: str, attempt: int = 1) -> dict[str, Any]:
        """``job.json`` of a step (``baseline``, ``rounds.train#2``)."""
        step, _, number = name.partition("#")
        folder = self.step_folder(step) / (f"r{number}" if number else "")
        folder /= f"try-{attempt}" if attempt > 1 else ""
        return json.loads((folder / JOB_FOLDER / JOB_FILE).read_text())

    def answer(self, name: str) -> Any:
        """What the Job of a step answered, as its program wrote it."""
        step, _, number = name.partition("#")
        folder = self.step_folder(step) / (f"r{number}" if number else "") / JOB_FOLDER
        report = json.loads((folder / RESULT_FILE).read_text())["report"]
        return self.objects.read_json(self.objects.held(Path(report).name, ArtifactSchema.RESULT))

    def request(self, name: str) -> dict[str, Any]:
        """What the Job of a step was asked."""
        options = self.job(name)["payload"]["options"]
        return options["request"] if "component" in options else options


def machine(
    worker_id: str = "w1", *gpus: str, answers: Mapping[str, Any] | None = None, **options: Any
) -> Machine:
    """A worker machine with the CV worker images, and one GPU unless told otherwise. ``answers``: what other
    images say about themselves (``WorkerImages``)."""
    runtime = partial(WorkerImages, answers=answers)
    return Machine(worker_id, *(gpus or (RTX,)), runtime=runtime, **options)


__all__ = ["BAGS", "HATS", "KEYS", "ROWS", "WEIGHTS", "CvBench", "WorkerImages", "machine"]

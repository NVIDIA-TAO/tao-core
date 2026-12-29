# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The models that the images of a site bring along.

A master skill names a model and the image that has it (``models``, see ``khai.core.workflow.masters``). What
the model is like only the image knows: its task, its data format, its settings. So KHAI asks the image, with
``khai-op describe`` in a container on a worker. The answer belongs to the address of the image and is kept,
so no address is asked twice.

A question is a workflow with one step, and the engine runs it like any other: it waits for a worker, which
pulls the image, it takes another worker when one is lost, and it goes on after a restart.

A model can be used as soon as its image has described it (``SiteModels.known``). Until then KHAI says what it
waits for, or what is wrong (``SiteModels.waiting``).
"""

import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, SchemaError

from khai.core.cv.container import CV_CONTRACT, ENTRYPOINT, MANIFESTS, VERSIONS, Describe
from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.cv.schema.packs import CONTRACT_VERSION, PackManifest
from khai.core.cv.validation import digest
from khai.core.workflow.files import REUSE_NEVER
from khai.core.workflow.names import LOCK_VERSION, WORKFLOW_KIND, Cause, RunState, StepState, StepType
from khai.harness.cv.registries.models import (
    BindingRequest,
    KnownModels,
    ModelRegistry,
    ModelSpec,
    catalog_specs,
)
from khai.harness.cv.registries.tasks import default_tasks
from khai.harness.logs import bind, log_event
from khai.harness.workflow.engine import WorkflowEngine
from khai.harness.workflow.plans.records import timestamp
from khai.harness.workflow.store import NewRun, RunRecord, TryRecord, WorkflowStore

_LOGGER = logging.getLogger(__name__)
PLAN_ID = "images"  # under which the engine keeps the questions. No plan has this id
_DESCRIBE, _ANSWER = "describe", "answer"  # the one step of a question, and its one output
_ANSWER_FILE = "models.json"
_ASK_SECONDS = 600  # an image takes seconds to answer, but the first start on a slow disk can take minutes
_AGAIN = (Cause.WORKER_LOST, Cause.WORKER_NOT_READY, Cause.IMAGE_PULL_FAILED)
PAUSES = (300.0, 600.0, 1200.0, 1800.0, *[3600.0] * 23)  # about a day


@dataclass(frozen=True)
class Answer:
    """What an image says about its models. ``specs``: those that KHAI can use, by their ids. ``problems``:
    what is wrong with the description of each other one. ``problem``: why KHAI can use nothing of the answer.
    A problem is said of the image: it "was built with an older KHAI"."""

    specs: Mapping[str, ModelSpec] = field(default_factory=dict)
    problems: Mapping[str, str] = field(default_factory=dict)
    problem: str | None = None

    def problem_of(self, model_id: str) -> str | None:
        """Why KHAI cannot use this model of the image; None when it can."""
        if model_id in self.specs:
            return None
        if self.problem is not None:
            return self.problem
        if model_id in self.problems:
            return f"describes it in a way that KHAI cannot use: {self.problems[model_id]}"
        others = ", ".join(sorted([*self.specs, *self.problems]))
        return f"does not have it. It has{f': {others}' if others else ' no models'}"


def read_answer(document: Any) -> Answer:
    """The models in what an image has said (``Describe``). A wrong description spoils only its own model."""
    try:
        Describe.check(document, _DESCRIBE)
    except ValueError as error:
        return Answer(problem=f"does not answer as an image of KHAI does: {error}")
    told = document["capabilities"]
    versions = told.get(VERSIONS)
    version = versions.get(CV_CONTRACT) if isinstance(versions, Mapping) else None
    if version != CONTRACT_VERSION:
        return Answer(
            problem=f"follows version {version} of KHAI's CV contract, and this KHAI needs version"
            f" {CONTRACT_VERSION}. Build it again"
        )
    if MANIFESTS not in told:
        return Answer(
            problem="was built with an older KHAI, and cannot tell what its models are like. Build it again"
        )
    specs, problems = {}, {}
    for model_id, manifest in told[MANIFESTS].items():
        try:
            specs[model_id] = _spec(model_id, manifest)
        except SchemaError as error:
            problems[model_id] = error.message
        except ValueError as error:  # also the ValidationError of KHAI
            problems[model_id] = str(error)
    return Answer(specs, problems)


def _spec(model_id: str, manifest: Any) -> ModelSpec:
    """The model that ``manifest`` describes. ``ValueError`` or ``SchemaError`` when no plan could use it."""
    PackManifest.check(manifest, "description")
    if manifest["id"] != model_id:
        raise ValueError(f"it is the description of {manifest['id']}")
    Draft202012Validator.check_schema(manifest.get("config_schema") or {})
    spec = ModelSpec.from_manifest(manifest, default_tasks())
    ModelRegistry([spec], defaults=load_cv_defaults()).bind(BindingRequest(model_id))  # with its own settings
    return spec


@dataclass(frozen=True)
class Question:
    """How KHAI asks an image for its models: with the run ``run_id`` of the compiled workflow file ``lock``.
    Both follow from the image with its digest, and not from its ``name`` on the site."""

    name: str
    run_id: str
    lock: Mapping[str, Any]

    @classmethod
    def about(cls, name: str, image: str) -> "Question":
        """The question for ``image``."""
        # Into a file: what a program prints is a log, of which KHAI keeps only the end
        command = [
            "sh",
            "-c",
            f'{ENTRYPOINT} describe > "$1"',
            _DESCRIBE,
            f"${{step.outputs}}/{_ANSWER_FILE}",
        ]
        lock = {
            "apiVersion": LOCK_VERSION,
            "kind": WORKFLOW_KIND,
            "metadata": {"name": "ask an image for its models", "plan": PLAN_ID, "gear": _DESCRIBE},
            "steps": [
                {
                    "id": _DESCRIBE,
                    "uses": f"{PLAN_ID}/{_DESCRIBE}",
                    "skill": {"version": "1", "fingerprint": ""},
                    "needs": [],
                    "task": {"type": StepType.DOCKER.value, "image": image, "command": command},
                    "requirements": {"gpu": 0},
                    "outputs": {_ANSWER: {"type": "json", "path": _ANSWER_FILE}},
                    "timeout": _ASK_SECONDS,
                    "retry": {"max_attempts": 3, "on": [cause.value for cause in _AGAIN]},
                    "reuse": REUSE_NEVER,
                }
            ],
            "final": [],
            "deliver": {_ANSWER: f"${{steps.{_DESCRIBE}.outputs.{_ANSWER}}}"},
        }
        return cls(name, f"{PLAN_ID}-{digest(lock)[:16]}", lock)


class SiteModels:
    """The models of a site: KHAI's own, and those of its images as far as they have answered.

    ``wanted``: the models that the master skills name, each with the name of its image. ``images``: the
    addresses of the images by name. ``store``: the engine's database, which keeps the answers."""

    def __init__(self, wanted: Mapping[str, str], images: Mapping[str, str], store: WorkflowStore) -> None:
        self._wanted, self._store = dict(wanted), store
        self._questions = {
            name: Question.about(name, images[name]) for name in sorted(set(self._wanted.values()))
        }
        self._answers: dict[str, Answer] = {}  # by run, in the order in which KHAI asked for them
        self._next: dict[str, float] = {}  # when KHAI asks an image again, by run
        self._lock = threading.Lock()
        self.read()

    def read(self) -> None:
        """Take in the answers that were saved since the last time."""
        with self._lock:
            for run in self._store.runs(PLAN_ID):
                if run.run_id not in self._answers and run.state is RunState.ENDED:
                    self._answers[run.run_id] = read_answer(run.delivered[_ANSWER])
            own = {spec.id: spec for spec in catalog_specs()}
            earlier = {
                **own,
                **{name: spec for one in self._answers.values() for name, spec in one.specs.items()},
            }
            specs = {name: spec for name, spec in own.items() if name not in self._wanted}
            for model_id, image in self._wanted.items():
                answer = self._answers.get(self._questions[image].run_id)
                if answer is None:  # a plan that uses it goes on with the image as it is now
                    described, place = earlier, earlier
                else:
                    described, place = answer.specs, specs
                if model_id in described:
                    place[model_id] = replace(described[model_id], image=image)
            self._known = KnownModels(tuple(specs.values()), tuple(earlier.values()), self.waiting)
            self._registry = ModelRegistry.of(self._known, defaults=load_cv_defaults())

    def tell(self, image: str, answer: Answer) -> None:
        """Take in what the image with this name says, when somebody else has asked it."""
        with self._lock:
            self._answers[self._questions[image].run_id] = answer
        self.read()

    def known(self) -> KnownModels:
        """The models as they are now."""
        return self._known

    def get(self, model_id: str) -> ModelSpec:
        """One model, also for a plan of before (``ModelRegistry.get``)."""
        return self._registry.get(model_id)

    def questions(self) -> list[Question]:
        """How to ask the images that have not answered yet, each one once."""
        waiting = {one.run_id: one for one in self._questions.values() if one.run_id not in self._answers}
        return list(waiting.values())

    def asks_again(self, question: Question, at: float | None) -> None:
        """Keep when KHAI asks an image again. None: not before the gateway starts again, unless it is being
        asked now."""
        self._next.pop(question.run_id, None)
        if at is not None:
            self._next[question.run_id] = at

    def waiting(self) -> dict[str, str]:
        """Why a model of the site cannot be used now, by its id."""
        why = {model_id: self._why(model_id, image) for model_id, image in self._wanted.items()}
        return {model_id: reason for model_id, reason in why.items() if reason is not None}

    def _why(self, model_id: str, image: str) -> str | None:
        question = self._questions[image]
        answer = self._answers.get(question.run_id)
        if answer is not None:
            problem = answer.problem_of(model_id)
            return None if problem is None else f"its image {image} {problem}"
        last = _last_try(self._store, question)
        if last is None:
            return f"KHAI has not asked its image {image} yet what it is like"
        if last.state is not StepState.FAILED:
            waits = f", and that waits for {last.waiting_for}" if last.waiting_for else ""
            return f"KHAI asks its image {image} what it is like{waits}"
        at = self._next.get(question.run_id)
        again = "when the gateway starts" if at is None else f"at {timestamp(at)}"
        problem = last.error["message"].removesuffix(".")
        return f"KHAI could not ask its image {image} what it is like: {problem}. It asks again {again}"


class ImageQuestions:
    """Asks the images of a site for their models, side by side and in the background.

    ``folder``: where the files of the questions go, each in ``<folder>/<run id>``. ``changed`` is called when
    an image has answered. ``pauses``: how long KHAI waits before it asks an image again after a problem that
    has nothing to do with the image. After the last one, and after any other problem, it does not ask again
    before the gateway starts again."""

    def __init__(
        self,
        models: SiteModels,
        engine: WorkflowEngine,
        folder: Path,
        *,
        changed: Callable[[], None],
        pauses: Sequence[float] = PAUSES,
    ) -> None:
        self.models, self.engine, self.folder = models, engine, folder
        self._changed, self._pauses = changed, tuple(pauses)
        self._stopping, self._numbers = threading.Event(), threading.Lock()
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        """Ask every image that has not answered yet."""
        for question in self.models.questions():
            thread = threading.Thread(target=self._ask, args=(question,), name=question.run_id, daemon=True)
            self._threads.append(thread)
            thread.start()

    def asking(self) -> bool:
        """Whether an image is being asked, or will be asked again."""
        return any(thread.is_alive() for thread in self._threads)

    def stop(self, timeout: float) -> None:
        """Ask no more. The engine has to be closed already. What runs on a worker goes on."""
        self._stopping.set()
        until = time.monotonic() + timeout
        for thread in self._threads:
            thread.join(max(0.0, until - time.monotonic()))

    def _ask(self, question: Question) -> None:
        with bind(run_id=question.run_id):
            for pause in (*self._pauses, None):
                self.models.asks_again(question, None)
                if not self._ask_once(question) or pause is None:
                    return
                self.models.asks_again(question, time.time() + pause)
                if self._stopping.wait(pause):
                    return

    def _ask_once(self, question: Question) -> bool:
        """Ask an image. Whether it can help to do it again later."""
        try:
            run = self._advance(question)
            if run.state is RunState.ENDED:
                self.models.read()
                self._changed()
                log_event(_LOGGER, "image.answered", image=question.name)
                return False
        except Exception as error:  # a mistake in KHAI must not leave a model waiting without an end
            if self._stopping.is_set():
                _LOGGER.info("The gateway stopped while it asked the image %s: %s", question.name, error)
                return False
            _LOGGER.exception("The image %s could not be asked for its models", question.name)
            return True
        if run.state is not RunState.ATTENTION:  # the gateway stops, and the next one goes on with it
            return False
        last = _last_try(self.engine.store, question)
        log_event(_LOGGER, "image.not_asked", level=logging.WARNING, image=question.name, **last.error)
        return last.cause.outside

    def _advance(self, question: Question) -> RunRecord:
        """Go on with the question, or begin it, until it is answered or cannot be asked now."""
        with self._numbers:  # each run has a number of its own
            number = len(self.engine.store.runs(PLAN_ID)) + 1
            folder = self.folder / question.run_id
            run = self.engine.create(
                NewRun(question.run_id, PLAN_ID, _DESCRIBE, number, folder, "", question.lock)
            )
        if run.state is RunState.ATTENTION:
            self.engine.retry(run.run_id, repair=False)
        return self.engine.advance(run.run_id)


def _last_try(store: WorkflowStore, question: Question) -> TryRecord | None:
    """The newest try to ask an image; None when nobody has tried yet."""
    return store.last_try(question.run_id, _DESCRIBE, 0)


__all__ = ["PLAN_ID", "Answer", "ImageQuestions", "Question", "SiteModels", "read_answer"]

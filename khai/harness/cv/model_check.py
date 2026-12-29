# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check a model before a user plans with it, for ``khai workflow check --model``.

A model that KHAI does not know comes in an image, and the image says what the model is like
(``khai.harness.cv.site_models``). ``check_model`` shows what KHAI makes of that. It plans one round of the
DEFT loop with the model and compiles the workflow of the plan. It does so with the code of a real gateway
(``CvPlans``), but on a site that it makes up in a folder of its own. Nothing runs, and no worker, server or
registry is asked. So it cannot show whether the programs of the model work.
"""

import json
import tempfile
import uuid
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, NoReturn

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import GpuInfo, OutdatedWorker, WorkerRegistration
from khai.core.cv.validation import atomic_json
from khai.core.cv.vocab import ErrorCode, Operation, Role
from khai.core.errors import KhaiError, ProviderError, ValidationError
from khai.core.workflow.references import references
from khai.harness.cv.context import ENDPOINT_PARAMS
from khai.harness.cv.findings import (
    ERROR,
    NOTE,
    OK,
    SKILL,
    Finding,
    in_front_matter,
    needs_servers,
)
from khai.harness.cv.methods import IMAGE_CHECKER, IMAGE_GENERATOR, VISION_MODEL
from khai.harness.cv.plan.gateway import DATABASE, CvPlans
from khai.harness.cv.plan.models import TASK_OPTIONS
from khai.harness.cv.plan.spec import EXTRA_GEARS
from khai.harness.cv.planner.model_catalog import CvModelCatalog
from khai.harness.cv.registries.bindings import HostBinding, starting_checkpoint
from khai.harness.cv.site import CvConfig
from khai.harness.cv.site_models import Answer, read_answer
from khai.harness.cv.site_skills import SiteSkills
from khai.harness.cv.task import ONE_GPU_MODEL
from khai.harness.skills import SKILL_FILE, SKILLS_ROOT
from khai.harness.workflow.compile import called
from khai.harness.workflow.documents import read_yaml, write_yaml
from khai.harness.workflow.plans.records import PlanStatus
from khai.harness.workflow.store import copy_database

_OWNER = "khai workflow check"
_STORES = ("data", "models")
_ROLES = (Role.PROXY, Role.MINING_POOL, Role.BENCHMARK)
_DESCRIBED = "described"  # the name of the image of a model that only a file describes
_REQUEST = "a request"  # what a note is about that is for the user of the model


def check_model(
    config: CvConfig, model_id: str, description: Path | None = None, root: Path = SKILLS_ROOT
) -> list[Finding]:
    """What there is to say about a model on the site of ``config``: one of KHAI's own, or one that a master
    skill in ``root`` names and whose image has answered. ``description``: a file with what an image says
    about its models (``khai-op describe``). With it the site does not need to know the model."""
    answer = None if description is None else read_answer(_read(description))
    if answer is not None and (problem := answer.problem_of(model_id)) is not None:
        return [Finding(ERROR, model_id, f"the image of {description.name} {problem}")]
    with tempfile.TemporaryDirectory(prefix="khai-check-") as folder:
        skills = SiteSkills.of(config, root)
        with closing(_plans(config, skills, model_id, answer, Path(folder))) as plans:
            image = f"the image of {description.name}" if description else None
            return list(_Check(plans, skills, model_id, image, Path(folder)).lines())


class _Check:
    """The check of one model. ``plans``: those of the site that is made up in ``folder``. ``image``: what to
    call the image of the model when only a file describes it; None when the ``skills`` of the site have the
    model."""

    def __init__(
        self, plans: CvPlans, skills: SiteSkills, model_id: str, image: str | None, folder: Path
    ) -> None:
        self.plans, self.skills, self.model_id = plans, skills, model_id
        self.image, self.folder = image, folder

    def lines(self) -> Iterator[Finding]:
        """Everything that there is to say."""
        try:
            host = CvModelCatalog(self.plans.requests().context).get(self.model_id)
            options = self._missing_options(host)
            request = self._request(host, options)
            summary = self.plans.service.propose(_OWNER, "propose", request)["summary"]
            lock, left_out = self._compiled()
        except KhaiError as error:
            yield from self._refused(error)
            return
        yield Finding(OK, self.model_id, _what_it_is(host, summary))
        yield from self._steps(lock)
        yield from self._not_generated(left_out, summary)
        yield from self._other_gears(request)
        if starting_checkpoint(host) is None:
            yield Finding(NOTE, _REQUEST, "has to name the file of a start model: the model brings none")
        for name, rule in options.items():
            what = f": {rule['description']}" if "description" in rule else ""
            place = f"scoring/{host.binding.profile}/{name}"
            yield Finding(NOTE, _REQUEST, f"has to give {place}{what}")
        yield from self._site()

    # ---- the plan ----------------------------------------------------------------------------------------
    def _request(self, host: HostBinding, options: Mapping[str, Any]) -> dict[str, Any]:
        """A request for one round of the DEFT loop."""
        start = self.folder / "models" / "start-model"
        start.write_text("a start model for the check")
        scoring = {host.binding.profile: {name: _example(rule) for name, rule in options.items()}}
        return {
            "model": {"id": self.model_id, "checkpoint": str(start)},
            "data": {role.value: str(self.folder / "data" / role) for role in _ROLES},
            "kpi": {"objectives": [{"target": 0.5}]},
            "deployment": {"device": "gpu", "runtime": "trt"},
            "budget": {"gpu_hours": 1},
            "workflow": "deft_mining",
            "deft_mining": {"iterations": 1},
            **({"scoring": scoring} if options else {}),
        }

    def _missing_options(self, host: HostBinding) -> dict[str, Any]:
        """What the score has to know and the model does not say itself, by name: the rule of each value."""
        schema = self.plans.requests().context.tasks.describe(host.binding.profile)["options_schema"]
        given = host.binding.config.get(TASK_OPTIONS) or {}
        return {
            name: schema["properties"][name] for name in schema.get("required") or () if name not in given
        }

    def _compiled(self) -> tuple[Mapping[str, Any], list[str]]:
        """The compiled workflow of the plan, and the step cards of the ready file that it has no use for."""
        service = self.plans.service
        plan_id = service.approve(_OWNER, "approve")["plan_id"]
        service.start(_OWNER, plan_id, _OWNER)
        self.plans.work.carry_on(plan_id)
        view = self.plans.backend.status(_OWNER, plan_id)
        if view["status"] != PlanStatus.AWAITING_DECISION:
            raise ValidationError("not_prepared", view["reason"])
        [choice] = view["next_gears"]
        document, left_out = _workflow_file(self.skills.root, choice, plan_id)
        answer = service.compile(_OWNER, "compile", plan_id, choice["gear"], write_yaml(document))
        if answer["version"] is None:
            message = "The workflow of the plan has problems"
            raise ValidationError("invalid_workflow", message, {"problems": answer["problems"]})
        return self.plans.store.files(plan_id)[-1].lock, left_out

    # ---- what to say ---------------------------------------------------------------------------------------
    def _refused(self, error: KhaiError) -> Iterator[Finding]:
        """Why nobody can plan with the model."""
        yield from (Finding(ERROR, self.model_id, text) for text in _problems(error))
        if error.code == ErrorCode.MODEL_NOT_READY:
            yield Finding(
                NOTE,
                self.model_id,
                "somebody can ask the image by hand too: docker run --rm <image> describe > models.json. Then"
                f" check it with khai workflow check --model {self.model_id} --description models.json",
            )

    def _steps(self, lock: Mapping[str, Any]) -> Iterator[Finding]:
        """Each step whose program is made for the model, with that program and the servers that it calls."""
        images = {reference: f"the image {name}" for name, reference in self.plans.skills.images.items()}
        if self.image is not None:
            images[self.plans.skills.images[_DESCRIBED]] = self.image
        found = {}  # in the order of the file. The loop scores a model in several steps
        for step in _every_step(lock):
            job = step["task"].get("job", {})
            if "component" in job:
                line = f"{job['component']} in {images[step['task']['image']]}"
                found[step["uses"], line] = called(step["requirements"])
        for (uses, line), servers in found.items():
            yield Finding(OK, uses, line)
            if servers:
                yield Finding(NOTE, uses, needs_servers(servers))

    def _not_generated(self, left_out: Iterable[str], summary: Mapping[str, Any]) -> Iterator[Finding]:
        """Why the loop makes no images with this model."""
        cards = self.plans.skills.folders.cards()
        for uses in left_out:
            if cards[uses].body["task"].get("job", {}).get("operation") == Operation.GENERATE:
                yield Finding(NOTE, uses, f"not in the workflow: {summary['synthetic_data']['reason']}")

    def _other_gears(self, request: Mapping[str, Any]) -> Iterator[Finding]:
        """Whether a plan can go on with each of the other gears."""
        for gear in self.plans.requests().cv.gears.extra:
            skill = gear.skill.name
            try:
                draft = self.plans.service.draft(_OWNER, {**request, EXTRA_GEARS: {gear.name: {}}})
            except KhaiError as error:
                for text in _problems(error):
                    yield Finding(NOTE, skill, f"not for this model: {text.partition(': ')[2] or text}")
                continue
            settings = draft["summary"]["execution_constraints"][EXTRA_GEARS][gear.name]
            yield Finding(OK, skill, gear.model_text(settings))

    def _site(self) -> Iterator[Finding]:
        """What the site needs for a model that is not one of KHAI's."""
        file, name = f"{SKILL}/{SKILL_FILE}", self.skills.models.get(self.model_id)
        if name is not None:
            yield Finding(OK, file, f"the gateway takes this model from the image {name}")
        elif self.image is not None:
            lines = "images: {<a name>: <its address>}", f"models: {{{self.model_id}: <that name>}}"
            text = in_front_matter(self.skills.root, *lines)
            yield Finding(
                NOTE,
                file,
                f"the gateway does not take this model from {self.image} yet. {text}. Then start it again",
            )


def _what_it_is(host: HostBinding, summary: Mapping[str, Any]) -> str:
    one = summary["gpu"]["count_basis"] == ONE_GPU_MODEL
    gpus = "Each step runs on one GPU" if one else "Its training can use several GPUs"
    return f"it reads {host.binding.format} data, and its score is {host.binding.spec.metric['id']}. {gpus}"


def _problems(error: KhaiError) -> list[str]:
    """What is wrong, one by one."""
    found = error.detail.get("issues") or error.detail.get("problems") or [error.message]
    return [one if isinstance(one, str) else one["message"] for one in found]


def _example(rule: Mapping[str, Any]) -> Any:
    """A value that fits this part of a schema."""
    if "default" in rule:
        return rule["default"]
    if rule.get("enum"):
        return rule["enum"][0]
    if rule["type"] == "array":
        return [_example(rule["items"])]
    least = {"integer": rule.get("minimum", 1), "number": rule.get("minimum", 0.5), "boolean": True}
    return least.get(rule["type"], "a")


# ---- the workflow file -------------------------------------------------------------------------------------
def _workflow_file(root: Path, choice: Mapping[str, Any], plan_id: str) -> tuple[dict[str, Any], list[str]]:
    """The ready file of a gear for this plan, as the plan supervisor would write it, and the step cards of
    the steps that are not in it any more."""
    path = root / choice["skill"] / choice["start_from"]
    document, gone = read_yaml(path.read_text(encoding="utf-8"), path.name), set(choice["leave_out"])
    left_out = [step["uses"] for step in _every_step(document) if step["id"] in gone]
    _drop(document, gone)
    names = {"name": "check", "plan": plan_id, "gear": choice["gear"], "skill": choice["skill"]}
    return {**document, "metadata": names}, left_out


def _drop(document: dict[str, Any], gone: Collection[str]) -> None:
    """Take steps out of a workflow file, and what other steps read of them."""
    for steps in _step_lists(document):
        steps[:] = [step for step in steps if step["id"] not in gone]
        for step in steps:
            for block in ("inputs", "with"):
                if block in step:
                    step[block] = {
                        name: value for name, value in step[block].items() if not _reads(value, gone)
                    }


def _reads(value: Any, steps: Collection[str]) -> bool:
    return any(one.source == "steps" and one.path[0] in steps for one in references(value))


def _step_lists(document: Mapping[str, Any]) -> list[list[dict[str, Any]]]:
    loops = [step["loop"]["steps"] for step in document["steps"] if "loop" in step]
    return [document["steps"], *loops, document.get("final") or []]


def _every_step(document: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    """The steps of a workflow file, also of a compiled one."""
    return (step for steps in _step_lists(document) for step in steps if "loop" not in step)


# ---- the site that is made up ------------------------------------------------------------------------------
def _plans(
    config: CvConfig, skills: SiteSkills, model_id: str, answer: Answer | None, folder: Path
) -> CvPlans:
    """The plans of a gateway in ``folder`` that has the images and the models of the site. ``answer``: what
    the image of the model says, when the site does not need to know it."""
    for name in (*_STORES, *(f"data/{role}" for role in _ROLES)):
        (folder / name).mkdir()
    site = folder / "site.json"
    stores = {name: {"backend": "local", "root": str(folder / name)} for name in _STORES}
    atomic_json(site, {"stores": stores})
    if answer is not None:
        skills = skills.with_model(model_id, _DESCRIBED, f"{_DESCRIBED}@sha256:{'0' * 64}")
    elif skills.models:  # what their images have said is in the database of the gateway
        copy_database(config.db.with_name(DATABASE), folder / DATABASE)
    made_up = replace(
        config,
        db=folder / config.db.name,
        workspace=folder / "work",
        site=site,
        data_gear_root=folder / "gears",
    )
    plans = CvPlans(
        made_up,
        _Worker(),
        _Servers,
        lambda: [_key(name) for name in (VISION_MODEL, IMAGE_GENERATOR, IMAGE_CHECKER)],
        skills=skills,
        model_store=lambda root, sources: _Files(folder),
    )
    if answer is not None:
        plans.models.tell(_DESCRIBED, answer)
    return plans


def _read(description: Path) -> Any:
    try:
        return json.loads(description.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValidationError(
            "invalid_description",
            f"{description} cannot be read as what an image says about its models: {error}",
            {"path": str(description)},
        ) from error


def _endpoint(name: str) -> dict[str, str]:
    return dict(zip(ENDPOINT_PARAMS, (name, "http://localhost/v1", _key(name)), strict=True))


def _key(name: str) -> str:
    return f"{name.upper()}_KEY"


@dataclass(frozen=True)
class _Servers:
    """A server for every kind of step that calls one."""

    llm_endpoint: Mapping[str, str] | None = None
    vlm_endpoint: Mapping[str, str] | None = field(default_factory=lambda: _endpoint(VISION_MODEL))
    sdg_endpoint: Mapping[str, Any] | None = field(
        default_factory=lambda: {
            "generator": _endpoint(IMAGE_GENERATOR),
            "verifier": _endpoint(IMAGE_CHECKER),
        }
    )
    vlm_check: None = None


class _Worker:
    """The workers of the site: one with a GPU. Nothing runs on it."""

    def workers(self) -> Sequence[WorkerRegistration]:
        """The one worker."""
        name = "check"
        return (
            WorkerRegistration(
                worker_id=name,
                instance_id=uuid.uuid4().hex,
                scope=AccessScope(user_id=name, workspace_id=name),
                target_id=name,
                gpus=(GpuInfo(index=0, name="a GPU"),),
            ),
        )

    def outdated_workers(self) -> Sequence[OutdatedWorker]:
        """None."""
        return ()

    def for_worker(self, worker_id: str) -> NoReturn:
        """No compute."""
        raise ProviderError("no_worker", "The check of a model runs nothing")


@dataclass(frozen=True)
class _Files:
    """The site's folder of model files, for a plan that only needs to know where they would be."""

    folder: Path
    pinned: str = "not downloaded"

    def ensure(self, uri: str, progress: Any) -> "_Files":
        """A folder for the files of ``uri``."""
        return self

    def file(self, name: str | None) -> Path:
        """The place of a file."""
        return self.folder / (name or "model")


__all__ = ["check_model"]

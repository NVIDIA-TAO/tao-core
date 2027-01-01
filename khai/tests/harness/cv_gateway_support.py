# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A gateway with CV plans, on a site that runs the workflow files (``GatewayBench``).

Everything from the request to the delivery is KHAI's own, and so is how the parts are put together
(``CvPlans``). Only the model is made up (``worker_image``), and the place where its files come from
(``ModelFolder``). ``CvGateway.write`` plays the plan supervisor: it makes the file of a gear exactly as the
status of the plan says.
"""

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import worker_image
from agent_support import Models, ScriptSandbox
from container_support import STORAGE_URL, Machine
from cv_bench_support import CvBench
from cv_plan_support import FILES, drop, endpoint, inner, step_lists, workflow_file
from cv_request_support import cv_request
from plan_support import ANNA, PlanBench
from script_support import Script, call
from skill_support import with_own
from workflow_support import until

from khai.core.errors import KhaiError
from khai.harness.cv.context import CvContext
from khai.harness.cv.methods import IMAGE_CHECKER, IMAGE_GENERATOR, VISION_MODEL
from khai.harness.cv.plan.data import VOCABULARY
from khai.harness.cv.plan.gateway import CvPlans
from khai.harness.cv.registries.bindings import BindingCatalog, catalog_bindings
from khai.harness.cv.site import CvConfig
from khai.harness.cv.site_skills import SiteSkills
from khai.harness.skills import SKILLS_ROOT
from khai.harness.workflow.documents import read_yaml, write_yaml
from khai.harness.workflow.engine import WorkflowEngine
from khai.harness.workflow.plans.parts import PlanOptions

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "skills"  # skills that a site can copy
STORES = ("data", "models")
TRAINING = ("proxy", "training", "benchmark")  # the data of a plan that only trains
NOT_A_NUMBER = {"code": "op_failed", "message": "the loss is not a number"}  # how a training can fail
# The files that a user gets: from every plan, from one that has made a model, and from a gap analysis
ALWAYS = frozenset({"model_card.json", "report.json", "report.md", "request_trace.json"})
MODEL_FILES = frozenset({"siglip2-pas.model", "training/training_log.jsonl"})
FAILURES = frozenset({"gap_report.json", "root_cause_ledger.json"})


@dataclass
class MadeUpRelease:
    """The files of one model; a file is made when somebody asks for it."""

    folder: Path
    content: bytes
    pinned: str = "revision-1"

    def file(self, name: str | None) -> Path:
        """The file ``name``."""
        path = self.folder / (name or "model.pth")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.content)
        return path


@dataclass
class ModelFolder:
    """The site's model files. Every start model has ``content``. ``asked``: the models that KHAI asked for.
    ``play``: what happens at each of them (its URI, and how KHAI hears of the progress)."""

    folder: Path
    content: bytes = b""
    asked: list[str] = field(default_factory=list)
    play: Callable[[str, Callable[..., None]], None] = lambda uri, progress: None

    def ensure(self, uri: str, progress: Callable[[str, int, int | None], None]) -> MadeUpRelease:
        """The files of ``uri``."""
        self.asked.append(uri)
        self.play(uri, progress)
        folder = self.folder / re.sub(r"\W+", "-", uri)
        folder.mkdir(parents=True, exist_ok=True)
        return MadeUpRelease(folder, self.content)


class _Plans(CvPlans):
    """The plans of a gateway whose catalog has more models than KHAI's own (``bindings``)."""

    bindings: Sequence[Mapping[str, Any]] = ()

    def context(self, servers: Mapping[str, Any]) -> CvContext:
        """The site, with the models of the test."""
        context = super().context(servers)
        if not self.bindings:
            return context
        models = context.models
        catalog = BindingCatalog(
            models, [*catalog_bindings(models), *self.bindings], defaults=context.defaults
        )
        return replace(context, bindings=catalog)


def site_config(
    folder: Path,
    *,
    servers: Mapping[str, Any] | None = None,
    **data_gear: Any,
) -> CvConfig:
    """KHAI's own configuration for a site in ``folder``, with the site file as an admin writes it.
    It names the folders for data and models. ``servers``: those that the steps of the site call.
    ``data_gear``: that section of the file."""
    stores = {name: {"backend": "local", "root": str(folder / name)} for name in STORES}
    site: dict[str, Any] = {"data_gear": data_gear, "stores": stores}
    if servers:
        site["servers"] = dict(servers)
    (folder / "site.json").write_text(json.dumps(site))
    return CvConfig.load(folder)


class GatewayBench(CvBench):
    """A site whose engine belongs to the plans of its gateway (``plans``). ``servers``: what the gateway's
    settings name now. ``used``: what a plan has used of the planning model. ``files``: where model files come
    from. ``bindings``: more models for the catalog. ``execution``: what the site file says about containers.
    ``plan_options``: see ``PlanOptions``. ``agents``: the language model for the agents of steps, and
    ``sandbox`` where their scripts run (``agent_support``); None: the gateway has none. ``own_skills``,
    ``own_images``, ``own_models``: what the admin has added to KHAI's skills (``skill_support.with_own``).
    ``own_servers``: the servers in the site file."""

    STATE, JOBS = "gears", "steps"  # as KHAI's own configuration has it

    def __init__(
        self,
        folder: Path,
        *machines: Machine,
        plan_options: PlanOptions = PlanOptions(),
        bindings: Sequence[Mapping[str, Any]] = (),
        execution: Mapping[str, Any] | None = None,
        agents: Models | None = None,
        sandbox: ScriptSandbox | None = None,
        own_skills: Sequence[Path] = (),
        own_images: Mapping[str, str] | None = None,
        own_models: Mapping[str, str] | None = None,
        own_servers: Mapping[str, Any] | None = None,
        **options: Any,
    ) -> None:
        self.plan_options, self.bindings, self.execution = plan_options, bindings, dict(execution or {})
        self.agents, self.sandbox = agents, sandbox
        self.own_skills, self.own_images = own_skills, dict(own_images or {})
        self.own_models, self.own_servers = dict(own_models or {}), dict(own_servers or {})
        self.used: dict[str, int] | None = None
        self.files = ModelFolder(folder / "models")
        self.servers = SimpleNamespace(
            llm_endpoint=None,
            vlm_endpoint=endpoint(VISION_MODEL),
            sdg_endpoint={"generator": endpoint(IMAGE_GENERATOR), "verifier": endpoint(IMAGE_CHECKER)},
            vlm_check=None,
        )
        super().__init__(folder, *machines, **options)
        (self.data / VOCABULARY).mkdir()
        (self.data / VOCABULARY / worker_image.VOCABULARY).write_text("{}")
        self.files.content = self.objects.path(self.start_model).read_bytes()

    def _engine(self) -> WorkflowEngine:
        storage = {"transfers_url": STORAGE_URL} if self.storage else {}
        config = site_config(
            self.folder,
            servers=self.own_servers,
            execution={"min_free_gb": 0, **storage, **self.execution},
        )
        own = (self.own_skills, self.own_images, self.own_models)
        root = with_own(self.folder / "skills", *own) if any(own) else SKILLS_ROOT
        self.computes = self._computes()
        self.plans = plans = _Plans(
            config,
            self.computes,
            lambda: self.servers,
            lambda: self.keys,
            skills=SiteSkills.of(config, root),
            model_store=lambda root, sources: self.files,
            agent_model=lambda plan_id: self.agents(plan_id) if self.agents else None,
            sandbox=lambda: self.sandbox,
            usage=lambda plan_id: self.used,
            clock=self.clock,
            options=self.plan_options,
            driver=self.options,
        )
        plans.bindings = self.bindings
        self.store, self.steps, self.objects = plans.engine_store, plans.steps, plans.objects
        return plans.engine

    def _close_parts(self) -> None:
        self.plans.close()


class CvGateway(PlanBench):
    """The plans of the gateway on ``site``. The clock runs, because the workers are real ones."""

    def __init__(self, site: GatewayBench) -> None:
        self.site, self.options, self.clock = site, site.plan_options, site.clock
        self.calls, self.driven = 0, False
        self._open()

    def _open(self) -> None:
        plans = self.plans = self.site.plans
        self.engine_store, self.engine, self.store = plans.engine_store, plans.engine, plans.store
        self.parts, self.work = plans.parts, plans.work
        self.service, self.backend = plans.service, plans.backend

    def restart(self) -> None:
        """Close the gateway and start it again."""
        self.site.restart()
        self._open()

    # ---- the user
    def task(self, **changes: Any) -> dict[str, Any]:
        """A request (``cv_request``) on the data of this site."""
        return cv_request(self.site.data, **changes)

    def approve(self, owner: str = ANNA, continues: str | None = None, **changes: Any) -> str:
        """Propose a request and approve it; the plan's id. ``changes``: of the site's request (``task``), or
        of the request of the plan ``continues`` that the new one goes on from."""
        return super().approve(owner, continues, **(changes if continues else self.task(**changes)))

    def refused(self, owner: str = ANNA, **changes: Any) -> KhaiError:
        """Why a request cannot become a plan."""
        try:
            self.service.propose(owner, self.key(), self.task(**changes))
        except KhaiError as error:
            return error
        raise AssertionError("KHAI has accepted the request")

    # ---- the gateway, in the background
    def ask_images(self) -> None:
        """Ask the site's own images which models they have, until each has answered or is asked no more."""
        self.plans.questions.start()
        until(lambda: not self.plans.questions.asking(), "every image has answered")

    # ---- the plan supervisor
    def file(self, plan_id: str, gear: str = "data", document: Mapping[str, Any] | None = None) -> str:
        """The workflow file of a gear: the one that the plan's status describes, or ``document``."""
        return super().file(plan_id, gear, document or self.write(plan_id, gear))

    def write(self, plan_id: str, gear: str = "data") -> dict[str, Any]:
        """The file of a gear that may run next, just as the plan's status says."""
        return follow(next(one for one in self.view(plan_id)["next_gears"] if one["gear"] == gear))

    def written(self, plan_id: str) -> dict[str, Any]:
        """The newest file of the plan, as the supervisor wrote it."""
        text = self.backend.view.workflow_file(self.store.plan(plan_id))["workflow"]
        return read_yaml(text, "workflow.yaml")

    def finish(self, plan_id: str, gear: str = "data") -> dict[str, Any]:
        """Run a gear that needs no repair, and let KHAI end the plan when nothing is left; its status."""
        self.run(plan_id, gear)
        self.carry_on(plan_id)
        return self.view(plan_id)


class Folder:
    """The folder that the user of a plan gets."""

    def __init__(self, gateway: CvGateway, plan_id: str) -> None:
        self.path = gateway.parts.folder(plan_id) / "delivery"

    @property
    def files(self) -> set[str]:
        """The names of its files."""
        return {str(one.relative_to(self.path)) for one in self.path.rglob("*") if one.is_file()}

    def read(self, name: str) -> Any:
        """A JSON file of the folder."""
        return json.loads((self.path / name).read_text())

    @property
    def report(self) -> list[str]:
        """The lines of ``report.md``."""
        return (self.path / "report.md").read_text().splitlines()


# ---- what a test does with a plan --------------------------------------------------------------------------
def intent(**wishes: Any) -> dict[str, Any]:
    """A request for steps that the user has chosen."""
    return {"workflow": {"intent": wishes}}


def train(**wishes: Any) -> dict[str, Any]:
    """A request that trains once on the user's own rows."""
    return {**intent(train="training", **wishes), "roles": TRAINING}


def fails_once(gateway: CvGateway, *steps: str) -> None:
    """The next try of each of these steps fails (``rounds.train.r1``)."""
    gateway.site.docker().failures = {step: [dict(NOT_A_NUMBER)] for step in steps}


def outputs(gateway: CvGateway, plan_id: str, step: str, round: int = 0) -> Mapping[str, Any]:
    """What a step of the plan's newest gear has made."""
    run = gateway.engine_store.runs(plan_id)[-1]
    tries = gateway.engine_store.tries(run.run_id)
    return [one for one in tries if (one.key.step, one.key.round) == (step, round)][-1].outputs


# ---- how the supervisor writes a file ----------------------------------------------------------------------
def writes_the_next_file(plan_id: str, gear: str = "") -> Script:
    """The plan supervisor's way of the skills ``next-gear`` and ``workflow-yaml``: read how the plan stands,
    load the skills and the ready file, change it as the status says, check it and start it. ``gear``: the one
    that it chooses; without a name there has to be only one. When an earlier plan has run the gear, its file
    is the one to start, as it is."""
    status = yield from call("status", plan_id=plan_id)
    [choice] = [one for one in status["next_gears"] if gear in ("", one["gear"])]
    skills = ["next-gear", "workflow-yaml", choice["skill"]]
    loaded = yield from call("skill_load", names=skills)
    assert [one["skill"] for one in loaded["skills"]] == skills
    if "earlier_file" in choice:
        earlier = yield from call("workflow_file", plan_id=plan_id, gear=choice["gear"])
        assert earlier["from_plan"] == choice["earlier_file"]["plan_id"]
        text = earlier["workflow"]
    else:
        ready = yield from call("skill_load", name=choice["skill"], file=choice["start_from"])
        own = {}
        for uses in [found[1] for found in map(_ADDS.fullmatch, choice["change"]) if found]:
            own[uses] = (yield from call("skill_load", name=uses))["instructions"]
        document = follow(choice, read_yaml(ready["content"], choice["start_from"]), own)
        document["metadata"] |= {"plan": plan_id, "gear": choice["gear"], "skill": choice["skill"]}
        document["images"] = loaded["skills"][-1]["images"]
        text = write_yaml(document)
    name = choice["gear"]
    checked = yield from call(
        "workflow_compile", plan_id=plan_id, gear=name, workflow=text, idempotency_key=f"check-{name}"
    )
    assert checked.get("problems") is None, checked
    version, key = checked["version"], f"run-{name}"
    yield from call("workflow_run", plan_id=plan_id, version=version, idempotency_key=key)
    return f"I started the gear {name}."


def follow(
    choice: Mapping[str, Any],
    document: dict[str, Any] | None = None,
    skills: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The workflow file that a choice of the next gear describes (``GearChoice``), made of its ready file.
    ``document``: that file, and ``skills``: the ``SKILL.md`` of each step of the site, when an agent has read
    them already."""
    if document is None:
        file = f"{choice['skill']}/{choice['start_from']}"
        document = workflow_file(next(name for name, path in FILES.items() if str(path).endswith(file)))
    gone = choice["leave_out"]
    drop(document, *gone)
    for line, value in list(document["deliver"].items()):
        if any(f"steps.{id}." in value for id in gone):
            del document["deliver"][line]
    if not document.get("final"):
        document.pop("final", None)
    for sentence in choice["change"]:
        if match := _ADDS.fullmatch(sentence):
            text = (skills or {}).get(match[1])
            if text is None:
                (example,) = EXAMPLES.parent.glob(f"*/{match[1]}/SKILL.md")
                text = example.read_text()
            _add_example(document, match[1], text)
        else:
            _change(document, sentence)
    return document


_ADDS = re.compile(r"Add a step that uses (\S+): .+\. Its skill says where it goes")


def _change(document: dict[str, Any], sentence: str) -> None:
    """Do what a sentence of ``GearChoice.change`` says."""
    if sentence.startswith("Write only the lines under metadata anew: "):
        return  # these lines are new in every file
    if match := re.fullmatch(
        r"Leave out the line (\S+) of the step (\S+): the user has agreed to .+ since", sentence
    ):
        del inner(document, match[2])["with"][match[1]]
        return
    if match := re.fullmatch(
        r"Read the gear (\S+): write (\$\{gears\.\1\.)…\} for every (\$\{gears\.\w+\.)…\}", sentence
    ):
        document.update(json.loads(json.dumps(document).replace(match[3], match[2])))
        return
    if match := re.fullmatch(r"Write (\$\{\S+\}) for every (\$\{\S+\})", sentence):
        document.update(json.loads(json.dumps(document).replace(match[2], match[1])))
        return
    if match := re.fullmatch(
        r"In the step (\w+), write (\$\{\S+\}) for (\$\{\S+\}), and role: (\w+)", sentence
    ):
        step = inner(document, match[1])
        [name] = [name for name, value in step["inputs"].items() if value == match[3]]
        step["inputs"][name], step["with"]["role"] = match[2], match[4]
        return
    if match := re.fullmatch(r"In the step (\w+), the name of the line (\w+) becomes (\w+)", sentence):
        given = inner(document, match[1])["inputs"]
        given[match[3]] = given.pop(match[2])
        return
    said, reference = re.fullmatch(r"(.*?)(\$\{[^}]+\})", sentence).groups()
    if match := re.fullmatch(r"Under deliver, (\w+) is ", said):
        document["deliver"][match[1]] = reference
    elif match := re.fullmatch(r"Under deliver, add the line  (\w+): ", said):
        document["deliver"][match[1]] = reference
    elif match := re.fullmatch(r"Under final, the checkpoint of (\S+) is ", said):
        inner(document, match[1])["inputs"]["checkpoint"] = reference
    elif match := re.fullmatch(
        r"Add the step (\w+) of (\S+) after the last step\. Its input (\w+) is ", said
    ):
        path = next(path for path in FILES.values() if str(path).endswith(match[2]))
        step = inner(read_yaml(path.read_text(), path.name), match[1])
        document["steps"].append({**step, "inputs": {match[3]: reference}})
    else:
        raise AssertionError(f"nobody knows how to do this: {sentence}")


def _add_example(document: dict[str, Any], uses: str, skill: str) -> None:
    """Put a step of the site into a file just as its ``skill`` (the ``SKILL.md``) shows it: the new step, and
    after it the one that reads it now."""
    shown = re.search(r"```yaml\n(.*?)```", skill, re.DOTALL)[1]
    new, reader = read_yaml(shown, uses)
    assert new["uses"] == uses
    ids = [[step["id"] for step in steps] for steps in step_lists(document)]
    there = {new["id"], *sum(ids, [])}  # the example also reads steps that this file may not have
    for name, value in list(reader["inputs"].items()):
        if (source := re.match(r"\$\{steps\.([\w-]+)\.", value)) and source[1] not in there:
            del reader["inputs"][name]
    [steps] = [one for one, names in zip(step_lists(document), ids, strict=True) if reader["id"] in names]
    place = [step["id"] for step in steps].index(reader["id"])
    steps[place : place + 1] = [new, reader]


__all__ = [
    "ALWAYS",
    "CvGateway",
    "EXAMPLES",
    "FAILURES",
    "Folder",
    "GatewayBench",
    "MODEL_FILES",
    "MadeUpRelease",
    "ModelFolder",
    "TRAINING",
    "fails_once",
    "follow",
    "intent",
    "outputs",
    "site_config",
    "train",
    "writes_the_next_file",
]

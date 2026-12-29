# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Requests for CV plans, and a site where they are planned (``CvDesk``).

The catalog, the CV defaults and the checks are KHAI's own. The folders with the data are made up, and so are
the workers and the addresses of the servers (``cv_plan_support``). Nothing runs here.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import worker_image
from container_support import IMAGE
from cv_bench_support import ROWS
from cv_plan_support import CARDS, IMAGES, MODEL, PLAN_ID, ROLES, SERVERS, endpoint
from plan_support import ANNA
from skill_support import KHAIS_GEARS
from workflow_support import RTX, lock, step, worker

from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.cv.container import MANIFESTS
from khai.core.cv.defaults import load
from khai.core.errors import KhaiError
from khai.core.workflow.cards import StepCard, parse_cards
from khai.core.workflow.names import PlanStatus, Reason, RunState
from khai.harness.cv.context import CvContext
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.methods import IMAGE_CHECKER, IMAGE_GENERATOR, VISION_MODEL
from khai.harness.cv.plan.data import VOCABULARY
from khai.harness.cv.plan.extra_steps import ExtraSteps
from khai.harness.cv.plan.gear import GearSkills
from khai.harness.cv.plan.models import GEARS
from khai.harness.cv.plan.offers import Offers
from khai.harness.cv.plan.request import Requests
from khai.harness.cv.plan.spec import PlannedWork
from khai.harness.cv.registries.bindings import BindingCatalog, catalog_bindings
from khai.harness.cv.registries.models import KnownModels, ModelRegistry, ModelSpec, catalog_specs
from khai.harness.cv.registries.tasks import default_tasks
from khai.harness.cv.schema import merged
from khai.harness.cv.stores import Stores
from khai.harness.workflow.compile import Offer
from khai.harness.workflow.documents import read_yaml
from khai.harness.workflow.plans.domain import Header, NewPlan, PlanFacts
from khai.harness.workflow.plans.records import Plan, Proposal
from khai.harness.workflow.store import MAIN, RunLimits, RunRecord
from khai.op.container import describe

# The quickest plan with a step that calls a server: it scores the start model, and asks the vision model what
# its failures have in common
ANALYSIS = {
    "workflow": {"intent": {"analyze": True}},
    "methods": {"gap_analysis": {"name": "astra_attribute"}},
}


def one_gpu_specs() -> tuple[ModelSpec, ...]:
    """KHAI's own models as ones that run on one GPU, like most models of the PyTorch image: they have no
    settings that say on how many."""

    def without(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {name: without(one) for name, one in value.items() if name not in ("num_gpus", "gpu_ids")}
        return value

    changed = ("defaults", "config_schema")
    return tuple(
        replace(spec, manifest={**spec.manifest, **{name: without(spec.manifest[name]) for name in changed}})
        for spec in catalog_specs()
    )


def renamed(model_id: str, like: str = MODEL, **changes: Any) -> ModelSpec:
    """A model that KHAI does not know: it is as the model ``like`` of KHAI, but has another id.
    ``changes``: other lines of its description."""
    known = next(spec for spec in catalog_specs() if spec.id == like)
    manifest = {**known.manifest, "sources": known.sources, **changes, "id": model_id}
    return ModelSpec.from_manifest(manifest, default_tasks())


def image_answer(*specs: ModelSpec, **capabilities: Any) -> dict[str, Any]:
    """What an image with these models says when KHAI asks it (``khai-op describe``). ``capabilities``: other
    lines of that part."""
    manifests = {
        spec.id: {**spec.manifest, **({"sources": spec.sources} if spec.sources else {})} for spec in specs
    }
    told = describe()
    models = {"models": list(manifests), MANIFESTS: manifests}
    return {**told, "capabilities": {**told["capabilities"], **models, **capabilities}}


def write_site_data(data: Path) -> None:
    """The folders of the roles in ``data``, and the vocabulary beside them."""
    for role, (first, count) in ROWS.items():
        worker_image.write_data(data, role, count, first)
    (data / VOCABULARY).mkdir()
    (data / VOCABULARY / worker_image.VOCABULARY).write_text("{}")


def cv_context(
    data: Path,
    models: Path,
    *,
    bindings: Sequence[Mapping[str, Any]] = (),
    defaults: Mapping[str, Any] | None = None,
    known: KnownModels | None = None,
    **changes: Any,
) -> CvContext:
    """KHAI's own catalog on a site with these folders, and with the servers of ``cv_plan_support``.
    ``bindings``: more models for the catalog. ``known``: other models than KHAI's own."""
    values = load(defaults)
    registry = ModelRegistry.of(known or KnownModels(catalog_specs()), defaults=values)
    catalog = BindingCatalog(registry, [*catalog_bindings(registry), *bindings], defaults=values)
    servers = {
        "vlm_endpoint": endpoint(VISION_MODEL),
        "sdg_endpoint": {"generator": endpoint(IMAGE_GENERATOR), "verifier": endpoint(IMAGE_CHECKER)},
    }
    return CvContext(catalog, **{"defaults": values, "stores": Stores(data, models), **servers, **changes})


def cv_request(data: Path, /, *, roles: Sequence[str] = ROLES, **changes: Any) -> dict[str, Any]:
    """A request for two rounds of the DEFT loop, with the folders of these ``roles`` in ``data``. A change
    that is None takes its block out; one with a ``workflow`` of its own also takes out the settings of the
    loop."""
    request = {
        "model": {"id": MODEL},
        "data": {role: str(data / role) for role in roles},
        "kpi": {"objectives": [{"target": 0.85}]},
        "deployment": {"device": "orin", "runtime": "trt"},
        "budget": {"gpu_hours": 5},
        "workflow": "deft_mining",
        "deft_mining": {"iterations": 2},
    }
    gone = {name for name, value in changes.items() if value is None}
    if "workflow" in changes:
        gone |= {"workflow", "deft_mining"} - set(changes)
        request["workflow"] = changes["workflow"]
    if "candidates" in (changes.get("model") or {}):
        request["model"] = {}  # instead of the one ``id``
    request = {name: value for name, value in request.items() if name not in gone}
    return merged(request, {name: value for name, value in changes.items() if value is not None})


class CvDesk:
    """Where requests are planned, on a site without a gateway: its data, KHAI's catalog and its ``workers``
    (one with one GPU, unless told otherwise). ``context`` changes the site (``cv_context``)."""

    def __init__(self, folder: Path, *workers: WorkerRegistration, **context: Any) -> None:
        self.data, self.models = folder / "data", folder / "models"
        self.models.mkdir(parents=True)
        write_site_data(self.data)
        self.workers = list(workers) or [worker("w1", RTX)]
        self.checked: list[tuple[str, str]] = []  # the vision models that KHAI asked about
        self.own_cards: dict[str, StepCard] = {}
        self.offered: dict[str, Any] = {}
        self.gears = KHAIS_GEARS
        self.change(**context)

    def change(self, **context: Any) -> None:
        """The site is configured in another way from now on."""
        self.context = cv_context(self.data, self.models, **context)
        self._configure()

    def use_gears(self, gears: GearSkills) -> None:
        """From now on the site has these gears."""
        self.gears = gears
        self._configure()

    def own_skills(self, *cards: str, **offer: Any) -> None:
        """From now on the site has a skill of its own for each of these ``cards`` (the YAML after its
        version). ``offer``: what the site has for them (``workflow.compile.Offer``), unless it is an image
        ``tools``, the servers of ``cv_plan_support`` and the desk's workers."""
        self.own_cards, self.offered = {}, offer
        for text in cards:
            document = read_yaml(f"apiVersion: khai.skill/v1\nversion: 1.0.0\n{text}", "skill.yaml")
            self.own_cards |= {card.uses: card for card in parse_cards(document, document["name"])}
        self._configure()

    def pull(self, **images: str) -> None:
        """From now on the master skills name other addresses for these images."""
        self.offered = {**self.offered, "images": {**self._offer().images, **images}}
        self._configure()

    def _configure(self) -> None:
        own = {card.skill for card in self.own_cards.values()}
        self.requests = Requests(
            self.context,
            SiteDefaults({}),
            self.gears,
            lambda: self.workers,
            lambda model, url: self.checked.append((model, url)),
            ExtraSteps(own, self._offer) if own else None,
            offer=self._offer,
        )

    def _offer(self) -> Offer:
        site = {
            "cards": {**CARDS, **self.own_cards},
            "fingerprint": lambda skill: skill,
            "images": {**IMAGES, "tools": IMAGE},
            "servers": frozenset(SERVERS),
            "workers": self.workers,
        }
        return Offer(**{**site, **self.offered})

    def draft(self, **changes: Any) -> dict[str, Any]:
        """The complete request (``cv_request``)."""
        return self.requests.draft(cv_request(self.data, **changes))

    def refused(self, **changes: Any) -> list[str]:
        """Why a request is refused."""
        try:
            self.draft(**changes)
        except KhaiError as error:
            return [str(issue) for issue in error.detail["issues"]]
        raise AssertionError("KHAI has accepted the request")

    def work(self, **changes: Any) -> PlannedWork:
        """The work of a request."""
        return PlannedWork.of_draft(self.draft(**changes), self.context.workflows)

    def plan(self, plan_id: str = PLAN_ID, **changes: Any) -> NewPlan:
        """The plan of a request that was approved."""
        return self.create(cv_request(self.data, **changes), plan_id=plan_id)

    def create(
        self, task: Mapping[str, Any], draft: Mapping[str, Any] | None = None, *, plan_id: str = PLAN_ID
    ) -> NewPlan:
        """The plan of the request ``task`` with the ``draft`` that the user has approved."""
        draft = draft or self.requests.draft(task)
        proposal = Proposal(ANNA, task, draft["digest"], draft, 1_000.0)
        header = Header(plan_id, "2026-12-24T10:00:00Z", {"requests": [], "file": "request_trace.json"})
        return self.requests.create(proposal, header)

    def facts(self, new: NewPlan, *runs: RunRecord, **changes: Any) -> PlanFacts:
        """An approved plan that runs, with the ``runs`` of its gears (``ran``). ``changes``: other fields of
        the plan."""
        plan = Plan(
            plan_id=new.spec["plan_id"],
            owner=ANNA,
            status=PlanStatus.RUNNING,
            reason="it runs",
            spec=new.spec,
            limits=new.limits,
            created_at=1_000.0,
            since=1_000.0,
            started_at=1_000.0,
        )
        return PlanFacts(replace(plan, **changes), runs, self.data.parent / "plans" / plan.plan_id)


def ran(gear: str = "data", number: int = 1, **changes: Any) -> RunRecord:
    """The run of a gear that is over: all its rounds have run, and it has made nothing."""
    run = RunRecord(
        run_id=f"{PLAN_ID}-{number}-{gear}",
        plan_id=PLAN_ID,
        gear=gear,
        number=number,
        state=RunState.ENDED,
        reason=Reason.MAX_ROUNDS.value,
        detail={},
        part=MAIN,
        version=1,
        folder=Path("/runs") / f"{number}-{gear}",
        limits=RunLimits(),
        handed={},
        stop_request=None,
        delivered={},
        created_at=1_000.0,
        started_at=1_000.0,
        ended_at=2_000.0,
    )
    return replace(run, **changes)


def scored(
    value: float, *, model: str = "a", data: str = "proxy", protocol: str = "p1", settings: str = "s1"
) -> dict[str, Any]:
    """An evaluation of a model on the proxy set."""
    return {
        "metrics": {"retrieval_map": value, "recall_at_1": value},
        "protocol": protocol,
        "checkpoint": weights(model),
        "provenance": {"dataset": {"sha256": data}, "dataset_role": "proxy", "binding_digest": settings},
    }


def weights(model: str) -> dict[str, str]:
    """The file of a model."""
    return {"uri": f"file:///{model}", "sha256": model * 64, "schema": "model-checkpoint"}


def made(value: float, gear: str = "data", number: int = 1, *, rows: bool = False, **more: Any) -> RunRecord:
    """The run of a gear that hands on a model with this score, and with ``rows`` also what it was trained
    on. ``more``: see ``scored``."""
    delivered = {"best": scored(value, **more)}
    if rows:
        delivered["rows"] = {"uri": f"file:///rows-of-{gear}", "sha256": "d" * 64, "schema": "json"}
    return ran(gear, number, delivered=delivered)


def small(precision: str, value: float, *misses: str, **measured: float) -> dict[str, Any]:
    """A small copy of a model with its score on the proxy set, the metrics that it ``misses``, and what was
    ``measured`` of its engine (such as ``latency_ms=8.0``)."""
    return {
        "precision": precision,
        "checkpoint": weights({"fp16": "1", "int8": "8"}[precision]),
        "metrics": scored(value)["metrics"],
        "measured": measured,
        "misses": list(misses),
    }


def copied(*copies: Mapping[str, Any], gear: str = "model", number: int = 2, **changes: Any) -> RunRecord:
    """The run of a Model Gear that has judged these copies (``small``). It hands on the last one, if that one
    misses nothing."""
    delivered, last = {"tried": {"copies": list(copies)}}, copies[-1]
    if not last["misses"]:
        score = scored(last["metrics"]["retrieval_map"])
        delivered["best"] = {
            "precision": last["precision"],
            "checkpoint": last["checkpoint"],
            "evaluation": {**score, "checkpoint": last["checkpoint"]},
            "graphs": {},
            "engine": {},
            "measurement": {"measured": last["measured"]},
        }
    return ran(gear, number, delivered=delivered, **changes)


class NoSteps:
    """A store for gears whose result is in what they deliver."""

    def tries(self, run_id: str) -> None:
        """None: nobody asks a gear that has a best model."""
        raise AssertionError(f"the steps of {run_id} were read")


class NothingMade(NoSteps):
    """The store of a plan whose gears may have made nothing."""

    def tries(self, run_id):
        """No step of them has run."""
        return []

    def lock_document(self, run_id, version):
        """The file of such a gear."""
        return lock(step("baseline"))


def offers_after(desk, request, *runs, **prepared):
    """``Offers`` and what it needs to know of a plan, after these ``runs``. ``prepared``: the model of each
    gear that KHAI has prepared."""
    new = desk.plan(**request)
    facts = desk.facts(new, *runs, prepared={GEARS: prepared})
    work = PlannedWork.of_plan(new.spec, desk.context.workflows)
    return Offers(desk.context, NothingMade(), desk.requests.models, desk.requests.gears), work, facts


def offers(desk, request, *runs, **prepared):
    """The gears that may run after these ``runs``, each with its model and the gear that it goes on from."""
    found, work, facts = offers_after(desk, request, *runs, **prepared)
    return [(one.gear, one.model, one.after) for one in found.next(work, facts)]


__all__ = [
    "ANALYSIS",
    "CvDesk",
    "NoSteps",
    "copied",
    "cv_context",
    "cv_request",
    "made",
    "offers",
    "offers_after",
    "one_gpu_specs",
    "ran",
    "renamed",
    "scored",
    "small",
    "weights",
    "write_site_data",
]

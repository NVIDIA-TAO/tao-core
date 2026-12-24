# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A gateway with CV plans: the plan layer and KHAI's CV domain, on a site that runs the files (``CvBench``).

Everything from the request to the delivery is KHAI's own. Only the model is made up (``worker_image``), and
the place where its files come from (``ModelFolder``). ``CvGateway.write`` plays the plan supervisor: it makes
the file of the next gear exactly as the status of the plan says.
"""

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import worker_image
from cv_bench_support import CvBench
from cv_plan_support import CARDS, FILES, IMAGES, SKILLS, drop, inner, workflow_file
from cv_request_support import cv_context, cv_request
from plan_support import ANNA, PlanBench

from khai.core.errors import KhaiError
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.deft.steps import deft_rules
from khai.harness.cv.methods import site_servers
from khai.harness.cv.plan.data import VOCABULARY
from khai.harness.cv.plan.domain import CvDomain, CvSite
from khai.harness.cv.report.delivery import PlanReports
from khai.harness.workflow.compile import Offer
from khai.harness.workflow.documents import read_yaml
from khai.harness.workflow.plans.backend import WorkflowPlanBackend
from khai.harness.workflow.plans.parts import PlanOptions, PlanParts
from khai.harness.workflow.plans.service import PlanService
from khai.harness.workflow.plans.store import PlanStore
from khai.harness.workflow.plans.work import PlanWork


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
    content: bytes
    asked: list[str] = field(default_factory=list)
    play: Callable[[str, Callable[..., None]], None] = lambda uri, progress: None

    def ensure(self, uri: str, progress: Callable[[str, int, int | None], None]) -> MadeUpRelease:
        """The files of ``uri``."""
        self.asked.append(uri)
        self.play(uri, progress)
        folder = self.folder / re.sub(r"\W+", "-", uri)
        folder.mkdir(parents=True, exist_ok=True)
        return MadeUpRelease(folder, self.content)


class CvGateway(PlanBench):
    """The plans of a gateway on ``site``. The clock runs, because the workers are real ones."""

    def __init__(self, site: CvBench, *, options: PlanOptions = PlanOptions(), **context: Any) -> None:
        self.site, self.options, self.clock = site, options, site.clock
        self.calls, self.driven = 0, False
        (site.data / VOCABULARY).mkdir(exist_ok=True)
        (site.data / VOCABULARY / worker_image.VOCABULARY).write_text("{}")
        self.context = cv_context(site.data, site.models, **context)
        self.files = ModelFolder(site.models, site.objects.path(site.start_model).read_bytes())
        self._open()

    def _open(self) -> None:
        self.engine_store, self.engine = self.site.store, self.site.engine
        self.store = PlanStore(self.engine_store)
        self.site.earlier_plans = self.store.replaces
        reports = PlanReports(self.engine_store, self.site.objects, clock=self.clock)
        workers = self.site.listener.workers
        self.domain = CvDomain(
            self.context,
            SiteDefaults({}),
            CvSite(self.engine_store, self.site.objects, reports, self.files, workers),
        )
        self.parts = PlanParts(
            self.store,
            self.engine,
            lambda plan_id: self.domain,
            self.offer,
            self.site.folder / "plans",
            self.options,
        )
        self.work = PlanWork(self.parts)
        self.service = PlanService(self.parts)
        self.backend = WorkflowPlanBackend(self.service)

    def offer(self) -> Offer:
        """What the site has for a workflow file."""
        return Offer(
            cards=CARDS,
            fingerprint=SKILLS.fingerprint,
            images=IMAGES,
            servers=frozenset(site_servers(self.context)),
            rules=frozenset(deft_rules(self.site.objects)),
            workers=tuple(self.site.listener.workers()),
        )

    def restart(self) -> None:
        """Close the gateway and start it again."""
        self.site.restart()
        self._open()

    # ---- the user
    def task(self, **changes: Any) -> dict[str, Any]:
        """A request (``cv_request``) on the data of this site."""
        return cv_request(self.site.data, **changes)

    def approve(self, owner: str = ANNA, **changes: Any) -> str:
        """Propose a request (``task``) and approve it; the plan's id."""
        return super().approve(owner, **self.task(**changes))

    def refused(self, owner: str = ANNA, **changes: Any) -> KhaiError:
        """Why a request cannot become a plan."""
        try:
            self.service.propose(owner, self.key(), self.task(**changes))
        except KhaiError as error:
            return error
        raise AssertionError("KHAI has accepted the request")

    # ---- the plan supervisor
    def file(self, plan_id: str, gear: str = "data", document: Mapping[str, Any] | None = None) -> str:
        """The workflow file of a gear: the one that the plan's status describes, or ``document``."""
        return super().file(plan_id, gear, document or self.write(plan_id))

    def write(self, plan_id: str) -> dict[str, Any]:
        """The file of the next gear, just as the plan's status says."""
        return follow(self.view(plan_id)["next_gears"][0])

    def finish(self, plan_id: str, gear: str = "data") -> dict[str, Any]:
        """Run a gear that needs no repair, and let KHAI end the plan when nothing is left; its status."""
        self.run(plan_id, gear)
        self.carry_on(plan_id)
        return self.view(plan_id)


def follow(choice: Mapping[str, Any]) -> dict[str, Any]:
    """The workflow file that a choice of the next gear describes (``GearChoice``)."""
    name = next(name for name, path in FILES.items() if str(path).endswith(f"deft/{choice['start_from']}"))
    gone = choice["leave_out"]
    document = workflow_file(name)
    drop(document, *gone)
    for line, value in list(document["deliver"].items()):
        if any(f"steps.{id}." in value for id in gone):
            del document["deliver"][line]
    if not document.get("final"):
        document.pop("final", None)
    for sentence in choice["change"]:
        _change(document, sentence)
    return document


def _change(document: dict[str, Any], sentence: str) -> None:
    """Do what a sentence of ``GearChoice.change`` says."""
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


__all__ = ["CvGateway", "MadeUpRelease", "ModelFolder", "follow"]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A gateway with CV plans, on a site that runs the workflow files (``GatewayBench``).

Everything from the request to the delivery is KHAI's own, and so is how the parts are put together
(``CvPlans``). Only the model is made up (``worker_image``), and the place where its files come from
(``ModelFolder``). ``CvGateway.write`` plays the plan supervisor: it makes the file of the next gear exactly
as the status of the plan says.
"""

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import worker_image
from container_support import STORAGE_URL, Machine
from cv_bench_support import CvBench
from cv_plan_support import FILES, SITE_CONFIG, drop, endpoint, inner, workflow_file
from cv_request_support import cv_request
from plan_support import ANNA, PlanBench

from khai.core.errors import KhaiError
from khai.harness.cv.context import CvContext
from khai.harness.cv.methods import IMAGE_CHECKER, IMAGE_GENERATOR, VISION_MODEL
from khai.harness.cv.plan.data import VOCABULARY
from khai.harness.cv.plan.gateway import CvPlans
from khai.harness.cv.registries.bindings import BindingCatalog, catalog_bindings
from khai.harness.cv.site import CvConfig
from khai.harness.workflow.documents import read_yaml
from khai.harness.workflow.engine import WorkflowEngine
from khai.harness.workflow.plans.parts import PlanOptions

STORES = ("data", "models")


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


def site_config(folder: Path, *, stores: bool = True, **data_gear: Any) -> CvConfig:
    """KHAI's own configuration for a site in ``folder``, with the site file as an admin writes it.
    ``stores``: it names the folders for data and models. ``data_gear``: that section of the file."""
    site: dict[str, Any] = {"data_gear": data_gear}
    if stores:
        site["stores"] = {name: {"backend": "local", "root": str(folder / name)} for name in STORES}
    (folder / "site.json").write_text(json.dumps(site))
    return CvConfig.load(SITE_CONFIG, folder)


class GatewayBench(CvBench):
    """A site whose engine belongs to the plans of its gateway (``plans``). ``servers``: what the gateway's
    settings name now. ``used``: what a plan has used of the planning model. ``files``: where model files come
    from. ``bindings``: more models for the catalog. ``execution``: what the site file says about containers.
    ``plan_options``: see ``PlanOptions``."""

    STATE, JOBS = "gears", "steps"  # as KHAI's own configuration has it

    def __init__(
        self,
        folder: Path,
        *machines: Machine,
        plan_options: PlanOptions = PlanOptions(),
        bindings: Sequence[Mapping[str, Any]] = (),
        execution: Mapping[str, Any] | None = None,
        **options: Any,
    ) -> None:
        self.plan_options, self.bindings, self.execution = plan_options, bindings, dict(execution or {})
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
        config = site_config(self.folder, execution={"min_free_gb": 0, **storage, **self.execution})
        self.computes = self._computes()
        self.plans = plans = _Plans(
            config,
            self.computes,
            lambda: self.servers,
            lambda: self.keys,
            model_store=lambda root, sources: self.files,
            usage=lambda plan_id: self.used,
            clock=self.clock,
            options=self.plan_options,
            driver=self.options,
        )
        plans.bindings = self.bindings
        self.store, self.steps, self.objects = plans.engine_store, plans.steps, plans.objects
        return plans.engine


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

    def written(self, plan_id: str) -> dict[str, Any]:
        """The newest file of the plan, as the supervisor wrote it."""
        text = self.backend.view.workflow_file(self.store.plan(plan_id))["workflow"]
        return read_yaml(text, "workflow.yaml")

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


__all__ = ["CvGateway", "GatewayBench", "MadeUpRelease", "ModelFolder", "follow", "site_config"]
